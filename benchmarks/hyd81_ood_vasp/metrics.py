"""Path diagnostics and Markdown tables from the Hyd81 benchmark archive."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def score(positions, energies, forces, reference_saddle=None) -> dict:
    """Score an unwrapped fixed-cell band in a common atom order and winding.

    The force projection is along one 3N-dimensional improved tangent per image.
    Bend and RMSD discard rigid translation, retaining the lattice orientation.
    A nonuniform parameterization of a straight line has zero bend.
    """
    import torch

    from pxd_trans_jepa._path import neb_components

    # Reversed bands can arrive as NumPy views with negative strides.
    x, e, f = (np.ascontiguousarray(v, dtype=float) for v in (positions, energies, forces))
    if (
        x.ndim != 3
        or x.shape[-1] != 3
        or not x.shape[1]
        or len(x) < 3
        or f.shape != x.shape
        or e.shape != (len(x),)
    ):
        raise ValueError("Expected (images, atoms, 3) positions and forces, one energy per image")
    if not all(np.isfinite(a).all() for a in (x, e, f)):
        raise ValueError("Nonfinite band")

    # Use the same improved tangents as the variational loss, including at the peak.
    normal, _ = neb_components(*(torch.as_tensor(a) for a in (x, e, f)))
    magnitudes = normal.norm(dim=-1)
    peak = int(e.argmax())
    rmsd = None
    if reference_saddle is not None:
        ref = np.asarray(reference_saddle, dtype=float)
        if ref.shape != x.shape[1:] or not np.isfinite(ref).all():
            raise ValueError("Expected one finite reference position per atom")
        diff = x[peak] - ref
        diff -= diff.mean(axis=0)
        rmsd = float(np.sqrt(np.mean(np.sum(diff**2, axis=-1))))

    displacement = x - x[0]
    displacement -= displacement.mean(axis=1, keepdims=True)
    chord = displacement[-1]
    length_sq = np.sum(chord**2)
    if length_sq == 0:
        raise ValueError("Endpoints have no internal displacement")
    progress = np.sum(displacement * chord, axis=(1, 2), keepdims=True) / length_sq
    bend = displacement - progress * chord
    return {
        "peak_index": peak,
        "barrier_meV": float(1000 * (e[peak] - e[0])),
        "saddle_rmsd_A": rmsd,
        "max_perp_eV_A": float(magnitudes.max()),
        "rms_perp_eV_A": float(magnitudes.square().mean().sqrt()),
        "max_bend_A": float(np.linalg.norm(bend, axis=-1).max()),
    }


_METHODS = {
    "linear": "Linear",
    "idpp": "IDPP",
    "zero_shot": "TransJEPA",
    "polished": "TransJEPA + CI",
    "reference": "ASE CI-NEB",
}
_COMMON = (
    "barrier_meV",
    "barrier_error_meV",
    "saddle_rmsd_A",
    "max_perp_eV_A",
    "rms_perp_eV_A",
    "max_bend_A",
    "neb_steps",
    "n_oracle_calls",
    "wall_time_ms",
    "force_call_speedup",
    "wall_speedup",
)
_OPERATOR = ("head_meV", "q_monotonicity", "q_peak", "pol_erank", "delta_coeff_peak")


def summarize(cases: dict) -> dict:
    """Arithmetic means over transitions. Each case contributes once, regardless of N."""
    result = {}
    for split in (1, 2):
        rows = [case["methods"] for case in cases.values() if int(case["split"]) == split]
        if not rows:
            continue
        means = {}
        for method in _METHODS:
            keys = _COMMON + (_OPERATOR if method == "zero_shot" else ())
            means[method] = {
                key: float(np.mean([row[method][key] for row in rows])) for key in keys
            }
        result[str(split)] = means
    return result


def markdown(report: dict) -> str:
    """Render measured case rows and unweighted split means, rounding only for display."""
    cases = {name: case["methods"] for name, case in report["cases"].items()}
    means = {f"**Split {key} mean**": rows for key, rows in report["means"].items()}
    paths = [
        "| Case | Method | Barrier (meV) | Abs. error (meV) | RMSD (Å) | "
        "Max F⊥ (eV/Å) | RMS F⊥ (eV/Å) | Bend (Å) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    costs = [
        "| Case | Method | NEB steps | Force calls | Wall ms | Calls × | Time × |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    heads = [
        "| Case | Barrier head (meV) | Nondecreasing fraction | q at peak | "
        "Polar effective rank | ‖Δc*‖ at peak |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for case, methods in (means | cases).items():
        for method, label in _METHODS.items():
            row = methods[method]
            paths.append(
                f"| {case} | {label} | {row['barrier_meV']:.2f} | {row['barrier_error_meV']:.2f} "
                f"| {row['saddle_rmsd_A']:.5f} | {row['max_perp_eV_A']:.5f} "
                f"| {row['rms_perp_eV_A']:.5f} | {row['max_bend_A']:.5f} |"
            )
            costs.append(
                f"| {case} | {label} | {round(row['neb_steps'], 2):g} "
                f"| {round(row['n_oracle_calls'], 2):g} | {row['wall_time_ms']:.1f} "
                f"| {row['force_call_speedup']:.2f} | {row['wall_speedup']:.2f} |"
            )
        row = methods["zero_shot"]
        heads.append(
            f"| {case} | {row['head_meV']:.2f} | {row['q_monotonicity']:.4f} "
            f"| {row['q_peak']:.4f} | {row['pol_erank']:.4f} | {row['delta_coeff_peak']:.5g} |"
        )
    return "\n".join(
        [
            "### Path accuracy",
            "",
            "Barriers use the highest sampled energy relative to the reactant. Absolute "
            "errors and peak RMSDs use the converged CI-NEB band as reference. RMSD removes "
            "uniform translation in a common atom order and periodic winding. Bend is the "
            "largest atomic deviation from the endpoint chord after translation removal. "
            "Normal force statistics cover per-atom vector norms over all interior images, "
            "including the peak, using improved tangents.",
            "",
            *paths,
            "",
            "### Cost per transition",
            "",
            "Each speedup divides the reference cost by the method cost for that transition. "
            "Split rows average the individual measurements and ratios with equal weight "
            "per transition.",
            "",
            *costs,
            "",
            "### Zero-shot operator diagnostics",
            "",
            "The barrier head reads the initial query. The progress proxy q is evaluated "
            "at the zero-shot energy peak. Monotonicity is the fraction of adjacent "
            "increments that are nonnegative.",
            "",
            *heads,
            "",
        ]
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    print(markdown(json.loads(parser.parse_args().archive.read_text(encoding="utf-8"))))
