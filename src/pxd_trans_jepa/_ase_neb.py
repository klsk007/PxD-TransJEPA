"""Counted ASE NEB reference and warm-start polishing on the frozen oracle."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.calculators.singlepoint import SinglePointCalculator
from ase.mep import NEB
from ase.optimize import BFGS
from pxd_epc.graph import minimum_image_displacement, validate_periodic_atoms

from .alignment import FIXED_ATOL_A, free_mask_from_atoms
from .datasets import clean_geometry
from .oracle import FrozenPxDOracle


@dataclass
class NEBResult:
    """Final raw oracle forces and maximum *NEB* force (including the climber)."""

    images: list[Atoms]
    energies_eV: list[float]
    forces: np.ndarray
    converged: bool
    n_steps: int
    n_oracle_calls: int
    wall_time_ms: float
    fmax_eV_A: float


class _ImageCalculator(Calculator):
    """A separate ASE cache per image, with a single shared frozen model."""

    implemented_properties = ["energy", "forces"]

    def __init__(self, oracle: FrozenPxDOracle):
        super().__init__()
        self.oracle = oracle
        self.calls = 0

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        state = self.oracle.extract_state(clean_geometry(self.atoms), compute_forces=True)
        self.calls += 1
        energy = float(state.energy)
        forces = state.forces.cpu().double().numpy()
        if not np.isfinite(energy) or not np.isfinite(forces).all():
            raise FloatingPointError("Nonfinite oracle energy or forces in NEB")
        self.results = {"energy": energy, "forces": forces}


def run_neb(
    oracle: FrozenPxDOracle,
    images: list[Atoms],
    *,
    fmax: float,
    steps: int,
    climb: bool = True,
    interpolation: str | None = None,
    spring: float = 0.1,
    alpha: float = 1.0,
    maxstep: float = 0.05,
) -> NEBResult:
    """Run fixed-cell ASE BFGS with improved tangents on copies of the band.

    Provide images in a consistent site order. None keeps every supplied
    position. Linear and IDPP interpolation both use periodic minimum images.
    The timer includes interpolation. Counts cover actual oracle evaluations
    including both endpoints, excluding IDPP's auxiliary pair potential.
    """
    start = perf_counter()
    if len(images) < 3:
        raise ValueError("NEB needs two endpoints and at least one interior image")
    if interpolation not in (None, "linear", "idpp"):
        raise ValueError("interpolation must be None, 'linear' or 'idpp'")
    if steps < 0 or min(fmax, spring, alpha, maxstep) <= 0:
        raise ValueError("Require nonnegative steps and positive fmax, spring, alpha and maxstep")
    free = free_mask_from_atoms(images[0]).numpy()
    if not free.any():
        raise ValueError("NEB requires at least one free atom")
    anchors = images[0].positions[~free]
    band = []
    for image in images:
        validate_periodic_atoms(image)
        if not np.array_equal(free_mask_from_atoms(image).numpy(), free):
            raise ValueError("FixAtoms sites must match throughout the NEB band")
        if not np.allclose(image.cell.array, images[0].cell.array, rtol=0, atol=1e-8):
            raise ValueError("ASE NEB requires a fixed periodic cell")
        if not np.array_equal(image.numbers, images[0].numbers):
            raise ValueError("NEB requires consistent atom ordering")
        frame = image.copy()
        if len(anchors):
            delta = minimum_image_displacement(frame.positions[~free], anchors, frame.cell.array)
            if (np.linalg.norm(delta, axis=1) > FIXED_ATOL_A).any():
                raise ValueError("Fixed coordinates differ between NEB images")
            frame.positions[~free] = anchors
        frame.calc = _ImageCalculator(oracle)
        band.append(frame)

    neb = NEB(band, k=spring, method="improvedtangent", climb=False)
    if interpolation is not None:
        # The optional IDPP minimization uses its own potential, without CI.
        neb.interpolate(method=interpolation, mic=True, apply_constraint=True)
    neb.climb = climb
    with BFGS(neb, logfile=None, alpha=alpha, maxstep=maxstep) as opt:
        converged = opt.run(fmax=fmax, steps=steps)
        n_steps = opt.get_number_of_steps()

    # ASE's neb.residuals omits the climber. Reassemble the effective forces
    # from cached single-point data to match the optimizer's convergence norm.
    calls = sum(frame.calc.calls for frame in band)
    actual_fmax = float(np.linalg.norm(neb.get_forces(), axis=-1).max())
    if not np.isfinite(actual_fmax):
        raise FloatingPointError("Undefined NEB forces. Check for coincident images")
    if calls != sum(frame.calc.calls for frame in band):
        raise RuntimeError("Final NEB forces were not cached by the optimizer")
    energies = [frame.calc.results["energy"] for frame in band]
    forces = np.stack([frame.calc.results["forces"] for frame in band])
    for frame, energy, force in zip(band, energies, forces):
        frame.calc = SinglePointCalculator(frame, energy=energy, forces=force)
    return NEBResult(
        images=band,
        energies_eV=energies,
        forces=forces,
        converged=bool(converged),
        n_steps=n_steps,
        n_oracle_calls=calls,
        wall_time_ms=(perf_counter() - start) * 1e3,
        fmax_eV_A=actual_fmax,
    )
