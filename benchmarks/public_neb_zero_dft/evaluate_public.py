"""Endpoint-only generation, independent oracle scoring and counted ASE CI-NEB."""

from __future__ import annotations

import json
import os
import pickle
import socket
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from ase.calculators.singlepoint import SinglePointCalculator
from ase.mep import NEB
from ase.optimize import FIRE

from pxd_trans_jepa._idpp import _endpoints, _interpolate
from pxd_trans_jepa.alignment import free_mask_from_atoms
from pxd_trans_jepa.metrics_public import (
    active_atoms,
    dft_barriers,
    oracle_path_metrics,
    path_rmsd,
)
from pxd_trans_jepa.rollout import rollout_transition_path


def _now(oracle):
    device = torch.device(getattr(oracle, "device", "cpu"))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


def _refresh(oracle, images):
    """Fill ASE caches for changed frames only, counting single-image evaluations."""
    dirty = [im for im in images if im.calc is None or im.calc.check_state(im)]
    if not dirty:
        return
    for image in dirty:
        image.calc = None
    before = oracle.force_calls
    if hasattr(oracle, "energy_forces_batch"):
        values = oracle.energy_forces_batch(dirty)
    else:
        values = []
        for im in dirty:
            state = oracle.extract_state(im, compute_forces=True)
            values.append((float(state.energy), state.forces.detach().cpu().numpy()))
    for im, (energy, forces) in zip(dirty, values, strict=True):
        if not np.isfinite(energy) or not np.isfinite(forces).all():
            raise FloatingPointError("Nonfinite oracle output")
        im.calc = SinglePointCalculator(im, energy=float(energy), forces=forces)
    if oracle.force_calls - before != len(dirty):
        raise RuntimeError("Mismatch between oracle and single-image force counts")


def _inverse_bfgs(force, history, scale):
    """Apply the full inverse BFGS matrix without forming a slab-sized dense Hessian."""
    q = force.copy()
    alpha = []
    for dx, dy, rho in reversed(history):
        a = rho * (dx @ q)
        q -= a * dy
        alpha.append(a)
    q *= scale
    for (dx, dy, rho), a in zip(history, reversed(alpha), strict=True):
        q += (a - rho * (dy @ q)) * dx
    return q


def _relax(oracle, neb, fmax, steps):
    """Full-history BFGS on ASE's improved-tangent NEB, resetting on climb.

    Skip nonpositive curvature updates. Each iteration evaluates only changed
    geometries, but always recomputes tangents and all effective NEB forces.
    """
    neb.climb = False
    history = []
    previous = None
    scale = 0.04
    for step in range(steps + 1):
        _refresh(oracle, neb.images)
        force = neb.get_forces()
        if not neb.climb and (step >= 20 or np.linalg.norm(force, axis=1).max() < 0.15):
            neb.climb = True
            history.clear()
            previous = None
            force = neb.get_forces()
        peak = float(np.linalg.norm(force, axis=1).max())
        if not np.isfinite(peak):
            raise FloatingPointError("Nonfinite ASE NEB forces")
        if (neb.climb and peak <= fmax) or step == steps:
            return step, peak
        if step % 20 == 0:
            print(f"BFGS {step} max|F|={peak:.5g} calls={oracle.force_calls}", flush=True)
        x, f = neb.get_positions().ravel(), force.ravel()
        if previous is not None:
            x0, f0, peak0 = previous
            dx, dy = x - x0, f0 - f
            sy = dx @ dy
            if peak > 2.5 * peak0:
                history.clear()
                scale = max(0.01, 0.8 * scale)
            elif sy > max(1e-14, 1e-3 * np.linalg.norm(dx) * np.linalg.norm(dy)):
                history.append((dx, dy, 1.0 / sy))
        previous = (x, f, peak)
        disp = _inverse_bfgs(f, history, scale)
        disp *= min(1.0, 0.10 / max(np.linalg.norm(disp.reshape(-1, 3), axis=1).max(), 1e-15))
        neb.set_positions((x + disp).reshape(-1, 3))


def _continue_fire(oracle, neb, fmax, steps):
    """Move every interior image, retaining climbing and the original tolerance."""
    neb.climb = True
    with FIRE(neb, logfile=None, dt=0.08, dtmax=0.22, maxstep=0.2) as opt:
        for step in range(steps + 1):
            _refresh(oracle, neb.images)
            maxima = np.linalg.norm(neb.get_forces(), axis=1).reshape(-1, neb.natoms).max(1)
            peak = float(maxima.max())
            if not np.isfinite(peak):
                raise FloatingPointError("Nonfinite ASE CI-NEB residual")
            if peak <= fmax or step == steps:
                return step, peak
            if step % 20 == 0:
                print(
                    f"FIRE {step} max|F|={peak:.5g} calls={oracle.force_calls} "
                    f"i={maxima.argmax() + 1} climb={neb.imax} dt={opt.dt:.5f}",
                    flush=True,
                )
            # ASE reads the cached forces again, without another oracle call.
            opt.step()


def run_ci(oracle, first, last, intervals, *, fmax=0.05, steps=300, prior=None):
    """Run one counted IDPP + ASE CI-NEB, retaining all work across continuations."""
    if not np.allclose(first.cell.array, last.cell.array, atol=1e-7, rtol=0):
        raise ValueError("CI audit requires fixed-cell endpoints")
    if steps <= 0 or fmax <= 0:
        raise ValueError("Positive CI-NEB iteration budget and tolerance required")
    start, calls = _now(oracle), oracle.force_calls
    if prior is None:
        images, seed = _interpolate(first, last, intervals, idpp=True)
    else:
        if prior["converged"] or prior["tolerance_eV_A"] != fmax:
            raise ValueError("Expected an unconverged reference at the requested tolerance")
        images, _ = _interpolate(first, last, intervals, idpp=False)
        for im, positions in zip(images[1:-1], prior["continue_A"], strict=True):
            im.set_positions(positions)
        seed = {key: prior[key] for key in ("idpp_steps", "idpp_converged")}
    neb = NEB(images, method="improvedtangent", k=0.5)
    # Include setup, endpoint evaluations, failed segments and restarts.
    segments = []
    if prior:
        fields = ("wall_time_ms", "n_oracle_calls", "neb_steps", "neb_fmax_eV_A")
        segments = prior.get("segments") or [
            dict(
                optimizer="multisecant",
                blocks=len(prior.get("runs", [1])),
                **{k: prior[k] for k in fields},
            )
        ]
    remaining = steps
    phases = [("FIRE", _continue_fire)]
    if prior is None:
        phases.insert(0, ("BFGS", _relax))
    for i, (name, optimize) in enumerate(phases):
        budget = min(remaining, 80) if name == "BFGS" else remaining
        nsteps, residual = optimize(oracle, neb, fmax, budget)
        converged = bool(neb.climb and residual <= fmax)
        now = _now(oracle)
        segments = segments + [
            dict(
                optimizer=name,
                neb_steps=nsteps,
                neb_fmax_eV_A=residual,
                n_oracle_calls=oracle.force_calls - calls,
                wall_time_ms=(now - start) * 1000,
                blocks=int(i == 0),
            )
        ]
        remaining -= nsteps
        if converged or not remaining:
            break
        start, calls = now, oracle.force_calls
    result = dict(
        **seed,
        converged=converged,
        climb=bool(neb.climb),
        neb_fmax_eV_A=residual,
        tolerance_eV_A=fmax,
        oracle_barrier_eV=float(neb.energies.max() - neb.energies[0]),
        energies_eV=neb.energies.tolist(),
        segments=segments,
    )
    if not converged:
        result["continue_A"] = neb.get_positions().reshape(-1, neb.natoms, 3).tolist()
    for key in ("wall_time_ms", "n_oracle_calls", "neb_steps"):
        result[key] = sum(s[key] for s in segments)
    return result


def _generate(model, oracle, first, last, intervals):
    """No path metadata, reference intermediates, labels or cache enter this call."""
    generated = {}
    n = intervals + 1
    for method in ("search_free", "linear", "idpp"):
        start, calls = _now(oracle), oracle.force_calls
        parallel = method == "search_free" and getattr(model, "config", {}).get(
            "parallel_denoise", False
        )
        if method == "search_free":
            a, b = _endpoints(first, last)
            if parallel:
                setup_ms = (_now(oracle) - start) * 1000
            path = rollout_transition_path(
                model, oracle, a, b, max_steps=intervals, prealigned=True
            )
            images = path.images
            extra = {
                "parallel_denoise": parallel,
                "head_eV": path.predicted_barrier_eV,
                "committors": path.committors,
                "q_monotonicity": path.committor_monotonicity,
                "multipole_changes": path.multipole_changes,
                "adsorbate_multipole_changes": path.adsorbate_multipole_changes,
                "polar_effective_rank": path.polar_effective_rank,
            }
        else:
            images, extra = _interpolate(first, last, intervals, idpp=method == "idpp")
        if parallel:
            if path.proposal_ms is None or path.proposal_ms <= 0:
                raise ValueError("Missing parallel proposal timing")
            extra["generation_ms"] = setup_ms + path.proposal_ms
            extra["generation_oracle_calls"] = path.proposal_calls
        else:
            extra["generation_ms"] = (_now(oracle) - start) * 1000
            extra["generation_oracle_calls"] = oracle.force_calls - calls
        if method != "search_free":
            _refresh(oracle, images)
        extra["wall_time_ms"] = (_now(oracle) - start) * 1000
        extra["n_oracle_calls"] = oracle.force_calls - calls
        extra["neb_steps"] = 0
        if (
            extra["generation_oracle_calls"] != (n if method == "search_free" else 0)
            or extra["n_oracle_calls"] != (2 * n - 2 if parallel else n)
            or len(images) != n
            or not 0 < extra["generation_ms"] <= extra["wall_time_ms"]
        ):
            raise RuntimeError(f"Unexpected timing, image or force-call count for {method}")
        fixed = ~free_mask_from_atoms(first).numpy()
        if any(not np.array_equal(im.positions[fixed], first.positions[fixed]) for im in images):
            raise ValueError(f"Fixed-site drift in {method}")
        generated[method] = (images, extra)
    return generated


def evaluate_band(model, oracle, row, data, cache_path):
    reference = data["geometry"]
    first, last = reference[0], reference[-1]
    predictions = _generate(model, oracle, first, last, len(reference) - 1)

    # Delay even opening the feature cache until after all three generations.
    cache = torch.load(cache_path, weights_only=False, map_location="cpu")
    energies = np.array([float(s.energy) for s in cache["states"]])
    if energies.shape != (len(reference),) or not np.isfinite(energies).all():
        raise ValueError("Incomplete oracle reference")
    ref_barrier = float(energies.max() - energies[0])
    active = active_atoms(first, last, row.get("ion"))
    labels = dft_barriers(data["energy_eV"], data["energy_mask"])
    peak = labels["dft_peak_index"] if labels["internal_peak"] else None
    methods = {}
    for method, (images, result) in predictions.items():
        result.update(path_rmsd(images, reference, active, peak))
        result.update(
            oracle_path_metrics(
                [im.positions for im in images],
                [im.calc.results["energy"] for im in images],
                [im.calc.results["forces"] for im in images],
                free_mask_from_atoms(first),
                ref_barrier,
            )
        )
        result["oracle_dft_error_meV"] = (
            abs(result["oracle_barrier_eV"] - labels["dft_forward_eV"]) * 1000
        )
        if method == "search_free":
            result["head_error_meV"] = abs(result["head_eV"] - labels["dft_forward_eV"]) * 1000
            result["delta_coeff_peak"] = result["multipole_changes"][peak] if peak else None
            ads = result["adsorbate_multipole_changes"]
            result["adsorbate_delta_coeff_peak"] = ads[peak] if peak and ads else None
        methods[method] = result
    return {
        **labels,
        "geometry_gauge": "initial_cell",
        "max_cell_delta_A": max(
            float(np.max(np.abs(im.cell.array - first.cell.array))) for im in reference
        ),
        "dft_energies_eV": np.asarray(data["energy_eV"]).tolist(),
        "oracle_ref_eV": ref_barrier,
        "oracle_ref_energies_eV": energies.tolist(),
        "active_indices": np.flatnonzero(active).tolist(),
        "methods": methods,
    }


def evaluate_route(
    route,
    model,
    oracle,
    bands,
    cache_dir,
    output_dir,
    *,
    shard=0,
    shards=1,
    mode="eval",
    checkpoint_sha256=None,
    manifest_sha256=None,
):
    """Measure one or more eligible bands, keeping validation and test outputs separate."""
    if mode not in {"eval", "validate"} or not 0 <= shard < shards or route not in {"A", "B"}:
        raise ValueError("Invalid route, shard or evaluation mode")
    cache_dir = Path(cache_dir)
    splits = {"test", "external"} if route == "A" else {"ood"}
    if mode == "validate":
        splits = {"val"}
    selected = [r for r in bands if r["route"] == route and r["split"] in splits]
    # Apply the cap to the entire input, before sharding or opening any band.
    counts = Counter(r.get("dataset", r["key"][:2]) for r in selected)
    if max(counts.values(), default=0) > 50:
        raise ValueError("Maximum 50 rollout bands per dataset")
    folder = Path(output_dir) / mode
    if checkpoint_sha256:
        folder /= checkpoint_sha256
    folder.mkdir(parents=True, exist_ok=True)
    for row in selected[shard::shards]:
        key = row["key"]
        dest = folder / f"{key}.json"
        if dest.exists():
            prior = json.loads(dest.read_text())
            if (
                prior["key"] != key
                or prior.get("manifest_sha256") != manifest_sha256
                or prior.get("checkpoint_sha256") != checkpoint_sha256
            ):
                raise ValueError(f"Stale measurement {dest}")
            continue
        print(mode, key, row["path_id"], flush=True)
        with (cache_dir.parent / "bands" / f"{key}.pkl").open("rb") as f:
            data = pickle.load(f)
        result = evaluate_band(model, oracle, row, data, cache_dir / f"{key}.pt")
        result.update(
            key=key,
            checkpoint_sha256=checkpoint_sha256,
            manifest_sha256=manifest_sha256,
            runs=[dict(job_id=os.getenv("JH_JOBID"), host=socket.gethostname())],
        )
        temp = dest.with_suffix(".tmp")
        temp.write_text(json.dumps(result, allow_nan=False))
        temp.replace(dest)
        print(mode, key, "saved", flush=True)
