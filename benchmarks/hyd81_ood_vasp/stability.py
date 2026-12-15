"""Fixed-cell Cartesian Hessian checks for relaxed vacancy endpoints.

Row-vector convention: site i maps to p[i] by x @ R + t, modulo the lattice.
Only signed Cartesian permutations can map a single force-difference column
to another column without mixing it with unknown columns.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product

import numpy as np
from ase import Atoms


@dataclass
class _Symmetry:
    rotation: np.ndarray
    permutation: np.ndarray
    shift: np.ndarray
    error: float

    def transform(self, vectors):
        result = np.empty_like(vectors)
        result[self.permutation] = vectors @ self.rotation
        return result

    def record(self):
        return dict(
            rotation=self.rotation.tolist(),
            permutation=self.permutation.tolist(),
            translation_A=self.shift.tolist(),
            max_mismatch_A=self.error,
        )


def _mappings(a, b, tol):
    """Yield verified lattice, species and positional symmetries a -> b."""
    cell = a.cell.array
    inv = np.linalg.inv(cell)
    same = a.numbers[:, None] == b.numbers
    same &= a.get_masses()[:, None] == b.get_masses()
    # Use a rare species to keep the set of candidate translations small.
    anchor = same.sum(axis=1).argmin()
    for axes in permutations(range(3)):
        for signs in product((1, -1), repeat=3):
            rotation = np.eye(3, dtype=int)[list(axes)] * np.array(signs)[:, None]
            basis_change = cell @ rotation @ inv
            if not np.allclose(basis_change, np.rint(basis_change), atol=1e-8, rtol=0):
                continue
            x = a.positions @ rotation
            for target in np.flatnonzero(same[anchor]):
                shift = b.positions[target] - x[anchor]
                delta = b.positions[None, :, :] - (x + shift)[:, None, :]
                # Only near-coincident periodic sites can match. Rounding here
                # tests lattice equivalence, not general triclinic shortest paths.
                delta -= np.rint(delta @ inv) @ cell
                candidates = same & (np.linalg.norm(delta, axis=2) <= 2 * tol)
                if not ((candidates.sum(0) == 1).all() and (candidates.sum(1) == 1).all()):
                    continue
                permutation = candidates.argmax(axis=1)
                offsets = delta[np.arange(len(a)), permutation]
                correction = offsets.mean(axis=0)
                error = float(np.linalg.norm(offsets - correction, axis=1).max())
                if error <= tol:
                    yield _Symmetry(rotation, permutation, shift + correction, error)


def _array(forces, atoms):
    if hasattr(forces, "detach"):
        forces = forces.detach().cpu().numpy()
    array = np.asarray(forces, dtype=np.float64)
    if array.shape != atoms.positions.shape or not np.isfinite(array).all():
        raise ValueError("Expected one finite force vector per atom")
    return array


def _spectrum(oracle, atoms, f0, step, tol):
    operations = list(_mappings(atoms, atoms, tol))
    n = 3 * len(atoms)
    hessian = np.zeros((n, n))
    counts = np.zeros(n, dtype=int)
    columns = []
    for col in range(n):
        if counts[col]:
            continue
        site, axis = divmod(col, 3)
        displaced = atoms.copy()
        displaced.positions[site, axis] += step
        derivative = (f0 - _array(oracle(displaced).forces, displaced)) / step
        columns.append([site, axis])
        # H S e_j = S H e_j. A signed permutation S sends e_j to ±e_k.
        # Average all equivalent estimates, including +/- when symmetry allows.
        for op in operations:
            other = np.abs(op.rotation[axis]).argmax()
            sign = op.rotation[axis, other]
            k = 3 * op.permutation[site] + other
            hessian[:, k] += sign * op.transform(derivative).ravel()
            counts[k] += 1
    if not counts.all():
        raise ValueError("Ambiguous or coincident sites, missing identity symmetry")
    hessian /= counts
    # Remove translations before diagonalizing, without discarding negative
    # or near-zero internal eigenvalues, and without any mass weighting.
    translation = np.tile(np.eye(3), (len(atoms), 1))
    basis = np.linalg.qr(translation, mode="complete")[0][:, 3:]
    internal = basis.T @ hessian @ basis
    values, vectors = np.linalg.eigh((internal + internal.T) * 0.5)
    return dict(
        lambda_min=float(values[0]),
        eigenvalues=values.tolist(),
        softest=(basis @ vectors[:, 0]).reshape(-1, 3).tolist(),
        max_skew_eV_A2=float(np.abs(internal - internal.T).max()),
        symmetry_count=len(operations),
        symmetries=[op.record() for op in operations],
        displaced_site_axes=columns,
        calls=len(columns),
        reused_from=None,
    )


def stability(oracle, a: Atoms, b: Atoms, *, forces=None, step=0.0015, tol=0.0005):
    """Return both projected Hessian spectra (eV/Å²) and normalized soft modes.

    Optional forces=(F_A, F_B) reuses raw, unperturbed oracle forces. Counts
    include only evaluations made here. Inspect fmax and the spectrum together.
    A near-zero curvature may require finer checks than forward differences.
    """
    if not (0 < step < np.inf and 0 < tol < np.inf):
        raise ValueError("Force difference step and site tolerance must be positive")
    if (
        len(a) < 2
        or len(b) != len(a)
        or not (a.pbc.all() and b.pbc.all())
        or not np.allclose(a.cell.array, b.cell.array, rtol=0, atol=1e-8)
        or not np.array_equal(np.sort(a.numbers), np.sort(b.numbers))
    ):
        raise ValueError("Expected periodic endpoints with identical cell and composition")
    baseline = int(forces is None)
    if forces is None:
        forces = (oracle(a).forces, oracle(b).forces)
    fa, fb = _array(forces[0], a), _array(forces[1], b)
    first = _spectrum(oracle, a, fa, step, tol)
    mapping = min(_mappings(a, b, tol), key=lambda op: op.error, default=None)
    if mapping is None:
        second = _spectrum(oracle, b, fb, step, tol)
    else:
        second = dict(
            lambda_min=first["lambda_min"],
            eigenvalues=first["eigenvalues"],
            softest=mapping.transform(np.asarray(first["softest"])).tolist(),
            reused_from="A",
            mapping=mapping.record(),
            symmetry_count=first["symmetry_count"],
            max_skew_eV_A2=first["max_skew_eV_A2"],
            calls=0,
        )
    for result, f0 in ((first, fa), (second, fb)):
        result["fmax"] = float(np.linalg.norm(f0, axis=1).max())
        result["calls"] += baseline
    return dict(
        A=first,
        B=second,
        calls=first["calls"] + second["calls"],
        baseline_calls=2 * baseline,
        step_A=step,
        site_tolerance_A=tol,
    )
