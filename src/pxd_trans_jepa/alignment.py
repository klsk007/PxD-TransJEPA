"""Periodic same-species transport for row-vector ASE cells.

Image choices and exact assignments are discrete. Only those choices are made
outside autograd. The resulting vectors, including lattice shifts, are rebuilt
from live Cartesian coordinates and cells.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import TYPE_CHECKING, Literal

import numpy as np
import torch
from ase import Atoms
from ase.constraints import FixAtoms
from pxd_epc.graph import minimum_image_displacement as _lll_mid
from pxd_epc.graph import validate_periodic_atoms
from scipy.optimize import linear_sum_assignment
from torch import Tensor

if TYPE_CHECKING:
    from .oracle import ElectroAtomicState


FIXED_ATOL_A = 1e-5


def free_mask_from_atoms(atoms: Atoms, device=None) -> Tensor:
    """Return a Boolean site mask for the union of ASE FixAtoms constraints."""
    free = np.ones(len(atoms), dtype=bool)
    for constraint in atoms.constraints:
        if not isinstance(constraint, FixAtoms):
            raise ValueError("Only ASE FixAtoms constraints are supported")
        free[constraint.get_indices()] = False
    return torch.as_tensor(free, device=device)


@dataclass(frozen=True)
class _Geometry:
    pos: Tensor
    cell: Tensor
    z: Tensor
    masses: Tensor
    free_mask: Tensor | None

    @classmethod
    def from_atoms(cls, atoms: Atoms) -> _Geometry:
        validate_periodic_atoms(atoms)
        masses = atoms.get_masses()
        if not np.isfinite(masses).all() or (masses <= 0).any():
            raise ValueError("Masses must be finite and positive")
        return cls(
            torch.as_tensor(atoms.positions, dtype=torch.float64),
            torch.as_tensor(atoms.cell.array, dtype=torch.float64),
            torch.as_tensor(atoms.numbers, dtype=torch.long),
            torch.as_tensor(masses, dtype=torch.float64),
            free_mask_from_atoms(atoms) if atoms.constraints else None,
        )


def remove_acoustic_translation(
    disp: Tensor, masses: Tensor, free_mask: Tensor | None = None
) -> Tensor:
    """Project (..., N, 3) steps into the unconstrained or anchored frame.

    A fixed substrate defines the origin, so all free-site motion survives.
    With no fixed sites the mass-weighted translation is projected out.
    """
    if disp.shape[-2:] != (masses.numel(), 3):
        raise ValueError("Expected one mass per atomic displacement")
    if free_mask is not None:
        if free_mask.dtype != torch.bool or free_mask.shape != (masses.numel(),):
            raise ValueError("Expected a Boolean free_mask with one entry per atom")
        if not free_mask.all():
            return disp.masked_fill(~free_mask.to(disp.device)[:, None], 0)
    m = masses.to(disp).reshape(-1, 1)
    return disp - (disp * m).sum(dim=-2, keepdim=True) / m.sum()


def symmetric_strain(current_cell: Tensor, target_cell: Tensor) -> Tensor:
    """Linearized strain sym(C_current^{-1} C_target - I) in Cartesian axes."""
    change = torch.linalg.solve(current_cell, target_cell - current_cell)
    return 0.5 * (change + change.transpose(-1, -2))


def strain_to_irreps(strain: Tensor) -> Tensor:
    """Orthonormal 0e + 2e representation of the symmetric part of (...,3,3).

    The scalar is trace / sqrt(3). Shear components follow e3nn's real
    spherical harmonics on direct Cartesian (x, y, z), without a cyclic shift.
    """
    xx, yy, zz = strain.diagonal(dim1=-2, dim2=-1).unbind(-1)

    def shear(i: int, j: int) -> Tensor:
        return (strain[..., i, j] + strain[..., j, i]) / sqrt(2)

    return torch.stack(
        (
            (xx + yy + zz) / sqrt(3),
            shear(0, 2),
            shear(0, 1),
            (2 * yy - xx - zz) / sqrt(6),
            shear(1, 2),
            (zz - xx) / sqrt(2),
        ),
        dim=-1,
    )


def irreps_to_strain(x: Tensor) -> Tensor:
    """Invert :func:`strain_to_irreps` on symmetric tensors."""
    trace, xz, xy, a, yz, b = x.unbind(-1)
    iso, a, b = trace / sqrt(3), a / sqrt(6), b / sqrt(2)
    xz, xy, yz = xz / sqrt(2), xy / sqrt(2), yz / sqrt(2)
    return torch.stack(
        (iso - a - b, xy, xz, xy, iso + 2 * a, yz, xz, yz, iso - a + b),
        dim=-1,
    ).reshape(*x.shape[:-1], 3, 3)


def minimum_image_displacement(pos_a: Tensor, pos_b: Tensor, cell: Tensor) -> Tensor:
    """Broadcasting, piecewise differentiable LLL minimum image of a - b."""
    delta = pos_a - pos_b
    d = delta.detach().reshape(-1, 3).to("cpu", torch.float64).numpy()
    c = cell.detach().to("cpu", torch.float64).numpy()
    inv = np.linalg.inv(c)
    # At a Voronoi face the nearest vector is multivalued. Resolve numerical
    # ties by a tiny probe in the lattice frame, invariant to O(3) and wraps.
    # Only the selected integer is used, never the perturbed displacement.
    tol = max(1e-12, 8 * torch.finfo(delta.dtype).eps)
    # Reciprocal axes make the perturbation's projection on any nonzero
    # lattice vector proportional to n_1 + sqrt(2) n_2 + sqrt(3) n_3.
    probe = tol * (np.array([1.0, sqrt(2), sqrt(3)]) @ inv.T) / np.linalg.norm(inv, 2) ** 2
    shifts = np.empty_like(d)
    # Bound peak scratch space for the upstream Voronoi candidate array.
    for start in range(0, len(d), 2048):
        part = slice(start, start + 2048)
        mid = _lll_mid(d[part], np.broadcast_to(-probe, d[part].shape), c)
        shifts[part] = np.rint((d[part] + probe - mid) @ inv)
    shift = torch.as_tensor(shifts, device=delta.device, dtype=delta.dtype)
    return delta - (shift @ cell).reshape_as(delta)


def _common_free_mask(current, target) -> Tensor | None:
    """Check fixed Cartesian sites, allowing equivalent periodic images."""
    a = getattr(current, "free_mask", None)
    b = getattr(target, "free_mask", None)
    if a is None and b is None:
        return None
    if a is None:
        a = torch.ones_like(current.z, dtype=torch.bool)
    if b is None:
        b = torch.ones_like(target.z, dtype=torch.bool)
    if a.dtype != torch.bool or b.dtype != torch.bool or a.shape != current.z.shape:
        raise ValueError("Expected a Boolean free_mask with one entry per atom")
    if not torch.equal(a, b):
        raise ValueError("FixAtoms sites must match between endpoints")
    if a.all():
        return None
    fixed = ~a
    if not torch.equal(current.z[fixed], target.z[fixed]):
        raise ValueError("Fixed species must agree at each fixed site")
    first, last = current.pos[fixed], target.pos[fixed]
    if not torch.equal(first, last):
        delta = minimum_image_displacement(last, first, target.cell)
        if (delta.norm(dim=-1) > FIXED_ATOL_A).any():
            raise ValueError("Fixed coordinates differ between endpoints")
    return a


@dataclass(frozen=True)
class Alignment:
    """Target in the frame and site order of the current structure.

    In Sinkhorn mode permutation gives the hard optimum for diagnostics.
    Use apply() to transport site features with the actual soft plan.
    """

    displacement: Tensor
    strain: Tensor
    permutation: Tensor
    transport: Tensor | None = None

    def apply(self, values: Tensor) -> Tensor:
        """Align target site features of shape (N, ...) to the source."""
        if len(values) != len(self.permutation):
            raise ValueError("One target feature per atom is required")
        if self.transport is None:
            return values[self.permutation]
        out = self.transport @ values.to(self.transport).reshape(len(values), -1)
        return out.reshape_as(values)

    @property
    def strain_irreps(self) -> Tensor:
        return strain_to_irreps(self.strain)


def unwrapped_alignment(current: ElectroAtomicState, target: ElectroAtomicState) -> Alignment:
    """Preserve a supplied fixed-cell site correspondence and lattice winding.

    Use only after resolving the endpoint gauge. In a half-cell hop a second
    minimum-image choice can reverse the requested direction of travel.
    """
    if not torch.equal(current.z, target.z) or not torch.equal(current.cell, target.cell):
        raise ValueError("Unwrapped pairs require a common species order and fixed cell")
    free = _common_free_mask(current, target)
    return Alignment(
        remove_acoustic_translation(target.pos - current.pos, current.masses, free),
        torch.zeros_like(current.cell),
        torch.arange(len(current.z), device=current.pos.device),
    )


def _sinkhorn(cost: Tensor, temperature: float, iterations: int) -> Tensor:
    """Doubly stochastic entropic assignment with unit site marginals."""
    log_plan = -cost / temperature
    for _ in range(iterations):
        log_plan = log_plan - log_plan.logsumexp(dim=1, keepdim=True)
        log_plan = log_plan - log_plan.logsumexp(dim=0, keepdim=True)
    # For finite iterations, project any excess mass away and restore both
    # deficits by one rank-one update. This also preserves constant features.
    plan = log_plan.exp()
    plan = plan / plan.sum(1, keepdim=True).clamp_min(1)
    plan = plan / plan.sum(0, keepdim=True).clamp_min(1)
    rows = (1 - plan.sum(1)).clamp_min(0)
    cols = (1 - plan.sum(0)).clamp_min(0)
    return plan + torch.outer(rows, cols) / rows.sum().clamp_min(torch.finfo(cost.dtype).eps)


def _canonical_order(state: ElectroAtomicState | _Geometry) -> np.ndarray:
    """Break assignment ties in wrapped fractional order, independent of site IDs."""
    frac = state.pos.detach().double().cpu().numpy() @ np.linalg.inv(
        state.cell.detach().double().cpu().numpy()
    )
    decimals = 12 if state.pos.dtype == torch.float64 else 5
    x, y, z = np.round(frac % 1, decimals).T % 1
    return np.lexsort((z, y, x, state.z.detach().cpu().numpy()))


def align_states(
    current: ElectroAtomicState | Atoms,
    target: ElectroAtomicState | Atoms,
    *,
    method: Literal["hungarian", "sinkhorn"] = "hungarian",
    beta: float = 0.0,
    current_features: Tensor | None = None,
    target_features: Tensor | None = None,
    temperature: float = 0.05,
    sinkhorn_iters: int = 64,
) -> Alignment:
    """Align periodic endpoints with a fixed lattice correspondence.

    The cost is squared distance (Å²) plus beta times squared scalar-feature
    distance (defaults to s_1 for oracle states). Two ASE Atoms endpoints
    use FP64 on CPU. Temperature uses the same units as the cost.
    Fixed sites retain their indices and anchor the origin. Subtract the
    mass-weighted translation only for all-free systems. Use a common cell
    origin and small enough steps to resolve the desired winding.
    """
    if method not in ("hungarian", "sinkhorn"):
        raise ValueError("method must be 'hungarian' or 'sinkhorn'")
    if not (0 <= beta < np.inf and 0 < temperature < np.inf and sinkhorn_iters >= 1):
        raise ValueError("Require beta >= 0, temperature > 0 and sinkhorn_iters >= 1")
    if isinstance(current, Atoms) or isinstance(target, Atoms):
        if not isinstance(current, Atoms) or not isinstance(target, Atoms):
            raise TypeError("Use two ASE structures or two electro-atomic states")
        if beta and (current_features is None or target_features is None):
            raise ValueError("beta > 0 requires scalar features for both ASE endpoints")
        current, target = _Geometry.from_atoms(current), _Geometry.from_atoms(target)
    if current.pos.device != target.pos.device or current.pos.dtype != target.pos.dtype:
        raise ValueError("Endpoints must share a device and dtype")
    src = _canonical_order(current)
    dst = _canonical_order(target)
    species = current.z.detach().cpu().numpy()[src]
    if len(src) == 0 or not np.array_equal(species, target.z.detach().cpu().numpy()[dst]):
        raise ValueError("Endpoints must have identical, nonempty species counts")
    free = _common_free_mask(current, target)
    if beta:
        if current_features is None:
            current_features = current.s_1
        if target_features is None:
            target_features = target.s_1
        if current_features.shape != target_features.shape or len(current_features) != len(src):
            raise ValueError("Expected compatible per-site scalar features")

    device = current.pos.device
    mapped = target.pos @ torch.linalg.solve(target.cell, current.cell)
    displacement = torch.zeros_like(current.pos)
    permutation = torch.arange(len(src), device=device)
    transport = current.pos.new_zeros(len(src), len(src)) if method == "sinkhorn" else None
    if free is not None:
        if transport is not None:
            transport.diagonal()[~free] = 1
        # Filtering preserves canonical order within each species block.
        movable = free.cpu().numpy()
        species = species[movable[src]]
        src, dst = src[movable[src]], dst[movable[dst]]
    for z in np.unique(species):
        i = torch.as_tensor(src[species == z], device=device)
        j = torch.as_tensor(dst[species == z], device=device)
        vectors = minimum_image_displacement(
            mapped[j][None, :, :], current.pos[i][:, None, :], current.cell
        )
        cost = vectors.square().sum(-1)
        if beta:
            a = current_features[i].reshape(len(i), -1)
            b = target_features[j].reshape(len(j), -1)
            cost = cost + beta * (a[:, None] - b[None, :]).square().sum(-1)
        # Suppress roundoff at exactly degenerate assignments. The live soft
        # plan still uses the original unrounded differentiable cost.
        c = cost.detach().double().cpu().numpy()
        decimals = 12 if cost.dtype == torch.float64 else 5
        rows, exact = linear_sum_assignment(c)
        _, tie = linear_sum_assignment(np.round(c / max(1.0, c.max()), decimals))
        # A large outlier in c can coarsen rounding for the entire block.
        # Keep the true minimum unless totals agree at numerical precision.
        optimum = c[rows, exact].sum()
        tol = 32 * torch.finfo(cost.dtype).eps * max(1.0, optimum)
        cols = tie if c[rows, tie].sum() <= optimum + tol else exact
        columns = torch.as_tensor(cols, device=device)
        permutation[i] = j[columns]
        if transport is None:
            displacement[i] = vectors[torch.arange(len(i), device=device), columns]
        else:
            plan = _sinkhorn(cost, temperature, sinkhorn_iters)
            transport[i[:, None], j[None, :]] = plan
            displacement[i] = (plan.unsqueeze(-1) * vectors).sum(dim=1)
    return Alignment(
        remove_acoustic_translation(displacement, current.masses, free),
        symmetric_strain(current.cell, target.cell),
        permutation,
        transport,
    )


def aligned_atoms(a: Atoms, b: Atoms) -> Atoms:
    """Return b in a's site order and translational gauge, preserving b's cell.

    Map back from the current cell after the acoustic projection, so that
    a uniform cell deformation induces affine motion without internal drift.
    ASE slicing carries along site-specific data and reindexes constraints.
    """
    alignment = align_states(a, b)
    result = b[alignment.permutation.numpy()]
    positions = a.positions + alignment.displacement.numpy()
    result.positions[:] = positions @ np.linalg.solve(a.cell.array, b.cell.array)
    if a.constraints:
        fixed = ~free_mask_from_atoms(a).numpy()
        result.positions[fixed] = a.positions[fixed]
    return result
