"""Autoregressive sampling, electronic diagnostics and counted ASE comparisons."""

from __future__ import annotations

from dataclasses import dataclass, fields
from time import perf_counter

import numpy as np
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from pxd_epc.sadl import representation_diagnostics

from ._ase_neb import NEBResult, run_neb
from ._path import Chain, generate_chain, neb_components
from .alignment import align_states
from .intent_operator import IsomorphicIntentOperator
from .oracle import FrozenPxDOracle
from .trainer import polar_rows


@dataclass
class TransitionPathResult:
    """Minimum evaluated barrier among the sampled paths. Costs include all branches."""

    images: list[Atoms]
    energies_eV: list[float]
    committors: list[float]
    predicted_barrier_eV: float
    evaluated_barrier_eV: float
    saddle_index: int
    max_perp_force_eV_A: float
    wall_time_ms: float
    n_oracle_calls: int
    multipole_changes: list[float]
    multipole_from_initial: list[float]
    polar_effective_rank: float
    branch_barriers_eV: list[float]
    selected_branch: int
    branch_images: list[list[Atoms]]

    @property
    def saddle_atoms(self) -> Atoms:
        return self.images[self.saddle_index]

    @property
    def committor_monotonicity(self) -> float:
        """Fraction of successive predictions that do not decrease."""
        return float((np.diff(self.committors) >= 0).mean())

    def summary(self) -> dict:
        """JSON-compatible raw data, excluding ASE objects."""
        result = {
            f.name: getattr(self, f.name)
            for f in fields(self)
            if f.name not in ("images", "branch_images")
        }
        result["committor_monotonicity"] = self.committor_monotonicity
        return result


def _frames(chain: Chain, initial: Atoms, q: list[float]) -> list[Atoms]:
    images = []
    for i, state in enumerate(chain.states):
        image = initial.copy()
        image.cell = state.cell.cpu().numpy()
        image.positions[:] = chain.positions[i].cpu().numpy()
        image.info["committor"] = q[i]
        image.calc = SinglePointCalculator(
            image, energy=float(state.energy), forces=chain.forces[i].cpu().numpy()
        )
        images.append(image)
    return images


@torch.no_grad()
def rollout_transition_path(
    model: IsomorphicIntentOperator,
    oracle: FrozenPxDOracle,
    atoms_initial: Atoms,
    atoms_final: Atoms,
    max_steps: int = 16,
    *,
    mode: str = "deterministic",
    flow_steps: int = 3,
    n_branches: int = 1,
    generator: torch.Generator | None = None,
    fixed_progress: bool = True,
    prealigned: bool = False,
) -> TransitionPathResult:
    """Generate K+1 images with 2 + n_branches*(K-1) frozen force calls,
    plus one midpoint probe per branch for chord-conditioned operators.

    Endpoints share a site order, lattice winding and COM gauge. Each flow
    branch receives fresh prior draws. No band optimization or reference NEB
    data enter this function. For a changing lattice the reported Cartesian
    normal force is a diagnostic only and omits cell degrees of freedom.
    Set prealigned only for unwrapped, fixed-cell, corresponding endpoints.
    """
    start = perf_counter()
    calls_before = oracle.force_calls
    if n_branches < 1 or (n_branches != 1 and mode != "flow"):
        raise ValueError("Use one deterministic branch or one or more flow branches")
    if atoms_initial.constraints or atoms_final.constraints:
        raise ValueError("Rollout requires unconstrained images")
    a = oracle.extract_state(atoms_initial)
    b = oracle.extract_state(atoms_final)
    best, barriers, branches = None, [], []
    q_final = float(model(b, b).committor)
    for branch in range(n_branches):
        chain = generate_chain(
            model,
            oracle,
            a,
            b,
            max_steps,
            create_graph=False,
            mode=mode,
            flow_steps=flow_steps,
            generator=generator,
            fixed_progress=fixed_progress,
            prealigned=prealigned,
        )
        if not torch.isfinite(chain.energies).all() or not torch.isfinite(chain.forces).all():
            raise FloatingPointError("Nonfinite path energy or force")
        committors = [float(x.committor) for x in chain.outputs] + [q_final]
        images = _frames(chain, atoms_initial, committors)
        branches.append(images)
        barrier = float(chain.energies.max() - a.energy)
        barriers.append(barrier)
        if best is None or barrier < best.evaluated_barrier_eV:
            perp, _ = neb_components(chain.positions, chain.energies, chain.forces)
            density = torch.stack(
                [s.coeff for s in chain.states[:-1]] + [b.coeff[chain.final_permutation]]
            )
            delta = [0.0] + density.diff(dim=0).flatten(1).norm(dim=1).tolist()
            relative = (density - density[0]).flatten(1).norm(dim=1).tolist()
            for frame, change in zip(images, delta):
                frame.info["multipole_change"] = change
            features = torch.cat([polar_rows(o.polar) for o in chain.outputs])
            rank = representation_diagnostics(features, center=False)["erank"]
            best = TransitionPathResult(
                images=images,
                energies_eV=chain.energies.tolist(),
                committors=committors,
                predicted_barrier_eV=float(chain.outputs[0].barrier),
                evaluated_barrier_eV=barrier,
                saddle_index=int(chain.energies.argmax()),
                max_perp_force_eV_A=float(perp.norm(dim=-1).max()),
                multipole_changes=delta,
                multipole_from_initial=relative,
                polar_effective_rank=float(rank),
                n_oracle_calls=0,
                branch_barriers_eV=barriers,
                selected_branch=branch,
                branch_images=branches,
                wall_time_ms=0.0,
            )
    best.n_oracle_calls = oracle.force_calls - calls_before
    best.wall_time_ms = 1000 * (perf_counter() - start)
    return best


def _neb_summary(band: NEBResult) -> dict:
    positions = torch.from_numpy(np.stack([im.positions for im in band.images]))
    energies = torch.tensor(band.energies_eV, dtype=positions.dtype)
    normal, _ = neb_components(positions, energies, torch.from_numpy(band.forces))
    return dict(
        energies_eV=band.energies_eV,
        evaluated_barrier_eV=float(energies.max() - energies[0]),
        saddle_index=int(energies.argmax()),
        max_perp_force_eV_A=float(normal.norm(dim=-1).max()),
        converged=band.converged,
        neb_fmax_eV_A=band.fmax_eV_A,
        neb_steps=band.n_steps,
        n_oracle_calls=band.n_oracle_calls,
        wall_time_ms=band.wall_time_ms,
    )


def compare_with_ase_neb(
    model: IsomorphicIntentOperator,
    oracle: FrozenPxDOracle,
    atoms_initial: Atoms,
    atoms_final: Atoms,
    max_steps: int = 16,
    *,
    fmax: float = 1e-3,
    neb_steps: int = 200,
    polish_steps: int = 3,
    interpolation: str = "linear",
    climb: bool = True,
    spring: float = 0.1,
    alpha: float = 1.0,
    maxstep: float = 0.05,
    **rollout_kwargs,
) -> dict:
    """Compare like-sized bands, returning JSON-ready measurements.

    The initial linear band is measured independently. Warm-start totals
    include rollout and an independent ASE evaluation of the supplied band.
    A nonconverged reference raises instead of reporting spurious accuracy.
    """
    if not 0 <= polish_steps <= 3:
        raise ValueError("Choose 0 (disabled) or 1–3 polish steps")
    if not np.allclose(atoms_initial.cell.array, atoms_final.cell.array, rtol=0, atol=1e-8):
        raise ValueError("ASE NEB requires a fixed periodic cell")
    pure = rollout_transition_path(
        model, oracle, atoms_initial, atoms_final, max_steps, **rollout_kwargs
    )
    config = dict(fmax=fmax, climb=climb, spring=spring, alpha=alpha, maxstep=maxstep)
    linear = run_neb(oracle, pure.images, steps=0, interpolation="linear", **config)
    reference = run_neb(oracle, pure.images, steps=neb_steps, interpolation=interpolation, **config)
    if not reference.converged:
        raise RuntimeError(
            f"ASE reference did not converge in {neb_steps} steps "
            f"(fmax={reference.fmax_eV_A:.6g} eV/Å)"
        )
    ref = _neb_summary(reference)
    ref_saddle = reference.images[ref["saddle_index"]]

    def compare(metrics, images):
        error = metrics["evaluated_barrier_eV"] - ref["evaluated_barrier_eV"]
        saddle = images[metrics["saddle_index"]]
        delta = align_states(ref_saddle, saddle).displacement
        metrics.update(
            barrier_error_meV=abs(error) * 1000,
            saddle_rmsd_A=float(delta.square().sum(-1).mean().sqrt()),
            force_call_speedup=ref["n_oracle_calls"] / metrics["n_oracle_calls"],
            wall_speedup=ref["wall_time_ms"] / metrics["wall_time_ms"],
        )
        return metrics

    result = dict(
        search_free=compare(dict(pure.summary(), neb_steps=0), pure.images),
        linear=compare(_neb_summary(linear), linear.images),
        reference=dict(
            ref,
            interpolation=interpolation,
            climb=climb,
            tolerance_eV_A=fmax,
            saddle_positions_A=ref_saddle.positions.tolist(),
        ),
    )
    if polish_steps:
        warm = run_neb(oracle, pure.images, steps=polish_steps, **config)
        polished = _neb_summary(warm)
        polished["n_oracle_calls"] += pure.n_oracle_calls
        polished["wall_time_ms"] += pure.wall_time_ms
        result["polished"] = compare(polished, warm.images)
    return result
