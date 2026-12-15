"""Endpoint-only periodic IDPP scaffold shared by training, inference and baselines."""

from itertools import product

import numpy as np
import torch
from ase.calculators.calculator import Calculator
from ase.geometry import minkowski_reduce
from ase.mep import NEB
from ase.optimize import MDMin
from scipy.spatial.distance import cdist

from .alignment import FIXED_ATOL_A, free_mask_from_atoms, minimum_image_displacement
from .datasets import clean_geometry


def _endpoints(first, last):
    """Retain the atom IDs supplied with the two structures, including in bulk."""
    a, b = clean_geometry(first), clean_geometry(last)
    if not np.array_equal(a.numbers, b.numbers):
        raise ValueError("Expected a common species order")
    free = free_mask_from_atoms(a).numpy()
    if not np.array_equal(free, free_mask_from_atoms(b).numpy()) or not free.any():
        raise ValueError("Inconsistent or empty free set")
    # A few external Ca paths carry cell changes. Generate in the reactant
    # lattice without using any intermediate cell or archived force/energy.
    if not np.array_equal(b.cell.array, a.cell.array):
        b.positions[:] = b.get_scaled_positions(wrap=False) @ a.cell.array
    b.cell = a.cell
    chord = minimum_image_displacement(
        torch.from_numpy(b.positions), torch.from_numpy(a.positions), torch.from_numpy(a.cell.array)
    ).numpy()
    if free.all():
        chord -= np.average(chord, weights=a.get_masses(), axis=0)
    elif np.linalg.norm(chord[~free], axis=1).max() > FIXED_ATOL_A:
        raise ValueError("Motion in fixed atoms")
    chord[~free] = 0.0
    b.positions[:] = a.positions + chord
    return a, b


class _PeriodicPairs:
    """Batched minimum images for IDPP in one fixed Minkowski-reduced cell."""

    def __init__(self, atoms):
        self.cell = np.asarray(minkowski_reduce(atoms.cell, pbc=atoms.pbc)[0])
        self.inverse = np.linalg.inv(self.cell)
        self.rows, self.cols = np.triu_indices(len(atoms), 1)
        ranges = [(-1, 0, 1) if p else (0,) for p in atoms.pbc]
        self.periodic = atoms.pbc.copy()
        self.neighbors = np.array(list(product(*ranges))) @ self.cell

    def __call__(self, atoms):
        diff = (atoms.positions[self.cols] - atoms.positions[self.rows]) @ self.inverse
        diff[:, self.periodic] %= 1
        cart = diff @ self.cell
        # Equivalent to find_mic on all pairs. Avoid repeating a lattice
        # reduction for each row of each IDPP image.
        d2 = cdist(-cart, self.neighbors, "sqeuclidean")
        indices = d2.argmin(axis=1)
        vec = cart + self.neighbors[indices]
        distance = np.linalg.norm(vec, axis=1)
        # A cell-face tie is common in slabs. Use the symmetric subgradient
        # so permuting a pair or changing the reduced basis cannot flip a force.
        tied = d2 <= distance[:, None] ** 2 + 1e-11
        ambiguous = tied.sum(1) > 1
        if ambiguous.any():
            mask = tied[ambiguous]
            vec[ambiguous] = cart[ambiguous] + (mask @ self.neighbors) / mask.sum(1)[:, None]
        return vec, distance


class _IDPP(Calculator):
    """ASE IDPP potential summed once per unordered pair."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, pairs, target):
        super().__init__()
        self.pairs, self.target = pairs, target

    def calculate(self, atoms, properties, system_changes):
        super().calculate(atoms, properties, system_changes)
        vector, d = self.pairs(atoms)
        if np.any(d < 1e-10):
            raise ValueError("IDPP is singular at an atom collision")
        diff = d - self.target
        force = (-2 * diff * (1 - 2 * diff / d) / d**5)[:, None] * vector
        f = np.zeros_like(atoms.positions)
        np.add.at(f, self.pairs.cols, force)
        np.add.at(f, self.pairs.rows, -force)
        self.results = {"energy": (diff**2 / d**4).sum(), "forces": f}


def _interpolate(first, last, steps, *, idpp, prealigned=False):
    """Use the supplied site correspondence. Preserve an already resolved winding."""
    if steps < 2:
        raise ValueError("Expected at least two intervals")
    if prealigned:
        a, b = clean_geometry(first), clean_geometry(last)
    else:
        a, b = _endpoints(first, last)
    images = [a] + [a.copy() for _ in range(steps - 1)] + [b]
    neb = NEB(images, method="improvedtangent", k=0.1)
    # The endpoint pair already has a unique MIC winding and common gauge.
    neb.interpolate(mic=False, apply_constraint=True)
    iterations = 0
    converged = None
    if idpp:
        pairs = _PeriodicPairs(a)
        d0, d1 = pairs(a)[1], pairs(b)[1]
        for index, im in enumerate(images):
            im.calc = _IDPP(pairs, d0 + (d1 - d0) * (index / steps))
        with MDMin(neb, logfile=None) as opt:
            converged = bool(opt.run(fmax=0.1, steps=100))
            iterations = opt.get_number_of_steps()
        for im in images:
            im.calc = None
    return images, {"idpp_steps": iterations, "idpp_converged": converged}
