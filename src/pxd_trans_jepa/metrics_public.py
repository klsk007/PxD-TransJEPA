"""Reference-only diagnostics for periodic public transition bands.

All distances are in Å and energies in eV unless a field explicitly says meV.
Site IDs and image indices are conserved. These functions perform no searches,
calculator calls or resampling of the predicted path.
"""

from __future__ import annotations

import numpy as np
import torch
from ase import Atoms
from ase.geometry import find_mic

from ._path import neb_components
from .alignment import free_mask_from_atoms


def _profile(energies):
    energy = np.asarray(energies, dtype=float)
    if energy.ndim != 1 or len(energy) < 3 or not np.isfinite(energy).all():
        raise ValueError("Need a finite energy for every image, including both endpoints")
    return energy


def dft_barriers(energies, energy_mask=None) -> dict:
    """Directional activation energies, with endpoint maxima flagged separately.

    An endpoint tied for the maximum does not establish an internal saddle.
    A maximum at an endpoint alone is insufficient to imply monotonicity.
    """
    e = _profile(energies)
    if energy_mask is not None:
        mask = np.asarray(energy_mask, dtype=bool)
        if mask.shape != e.shape or not mask.all():
            raise ValueError("Incomplete DFT energy profile")
    peak = int(e.argmax())
    internal = bool(e[peak] > max(e[0], e[-1]))
    return {
        "dft_forward_eV": float(e[peak] - e[0]),
        "dft_backward_eV": float(e[peak] - e[-1]),
        "dft_peak_index": peak,
        "internal_peak": internal,
        "monotonic": bool(np.all(np.diff(e) >= 0) or np.all(np.diff(e) <= 0)),
    }


def positions_in_initial_cell(atoms: Atoms, first: Atoms) -> np.ndarray:
    """Pull back homogeneous lattice deformation, leaving fractional sites intact."""
    if np.array_equal(atoms.cell.array, first.cell.array):
        return atoms.positions.copy()
    return atoms.get_scaled_positions(wrap=False) @ first.cell.array


def active_atoms(first: Atoms, last: Atoms, ion: str | None = None) -> np.ndarray:
    """Free tag-2 adsorbates, or the migrating ion with largest endpoint MIC."""
    free = free_mask_from_atoms(first).numpy()
    if not np.array_equal(first.numbers, last.numbers) or not np.array_equal(
        free, free_mask_from_atoms(last).numpy()
    ):
        raise ValueError("Expected identical free masks and species order")
    if ion is None:
        active = free & (first.get_tags() == 2)
    else:
        candidates = free & (np.array(first.get_chemical_symbols()) == ion)
        active = np.zeros_like(free)
        if candidates.any():
            displacement = positions_in_initial_cell(last, first) - first.positions
            lengths = find_mic(displacement, first.cell, first.pbc)[1]
            active[np.argmax(np.where(candidates, lengths, -1.0))] = True
    if not active.any():
        raise ValueError("No matching free ion / tagged adsorbate")
    return active


def path_rmsd(
    images: list[Atoms], reference: list[Atoms], active, saddle_index: int | None
) -> dict:
    """RMS vector error over intermediate image/atom pairs, at the same k.

    Reference sites are first mapped into the initial cell at fixed fractional
    coordinates. Each error uses sitewise MIC. A fully free cell permits a common
    mass-weighted translation, removed once for the whole image before slicing
    down to the active sites. Any fixed atom anchors the coordinate frame.
    """
    if len(images) != len(reference) or len(images) < 3:
        raise ValueError("Expected two bands of equal length with interior images")
    if saddle_index is not None and not 0 < saddle_index < len(images) - 1:
        raise ValueError("Use an interior saddle index or None")
    first = reference[0]
    free = free_mask_from_atoms(first).numpy()
    active = np.asarray(active, dtype=bool)
    if active.shape != free.shape or not active.any() or (active & ~free).any():
        raise ValueError("Active atoms must form a nonempty subset of the free mask")
    for im in (*images, *reference):
        if not np.array_equal(im.numbers, first.numbers) or not np.array_equal(
            free_mask_from_atoms(im).numpy(), free
        ):
            raise ValueError("Site order and free mask must agree in both bands")
    diff = np.stack(
        [
            im.positions - positions_in_initial_cell(ref, first)
            for im, ref in zip(images[1:-1], reference[1:-1])
        ]
    )
    delta = find_mic(diff.reshape(-1, 3), first.cell, first.pbc)[0].reshape(diff.shape)
    if free.all():
        delta -= np.average(delta, axis=1, weights=first.get_masses())[:, None]
    if not np.isfinite(delta).all():
        raise ValueError("Nonfinite geometry error")
    sq = np.sum(delta**2, axis=-1)
    free_mse = sq[:, free].mean(axis=1)
    active_mse = sq[:, active].mean(axis=1)
    return {
        "free_rmsd_A": float(np.sqrt(free_mse.mean())),
        "active_rmsd_A": float(np.sqrt(active_mse.mean())),
        "saddle_rmsd_A": None
        if saddle_index is None
        else float(np.sqrt(free_mse[saddle_index - 1])),
        "free_rmsd_by_image_A": np.sqrt(free_mse).tolist(),
        "active_rmsd_by_image_A": np.sqrt(active_mse).tolist(),
    }


def oracle_path_metrics(positions, energies, forces, free_mask, reference_barrier_eV) -> dict:
    """Score an unwrapped generated band on the same oracle as the reference."""
    e = _profile(energies)
    pos = torch.as_tensor(np.ascontiguousarray(positions, dtype=float))
    f = torch.as_tensor(np.ascontiguousarray(forces, dtype=float))
    mask = torch.as_tensor(free_mask, dtype=torch.bool)
    if not mask.any() or not torch.isfinite(f).all() or not torch.isfinite(pos).all():
        raise ValueError("Expected free sites and finite positions and forces")
    if not np.isfinite(reference_barrier_eV) or reference_barrier_eV < 0:
        raise ValueError("Invalid oracle reference barrier")
    normal, _ = neb_components(pos, torch.from_numpy(e.copy()), f, mask)
    barrier = float(e.max() - e[0])
    return {
        "oracle_barrier_eV": barrier,
        "oracle_error_meV": 1000 * abs(barrier - float(reference_barrier_eV)),
        "max_perp_eV_A": float(normal[:, mask].norm(dim=-1).max()),
        "energies_eV": e.tolist(),
    }
