"""Common path generator and differentiable improved-tangent NEB geometry."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from .alignment import align_states
from .intent_operator import IsomorphicIntentOperator, TransitionOutput
from .oracle import ElectroAtomicState, FrozenPxDOracle


def neb_components(positions: Tensor, energies: Tensor, forces: Tensor) -> tuple[Tensor, Tensor]:
    """Return normal forces and signed parallel components, excluding endpoints.

    Use unwrapped Cartesian images in a common site order. The upwind choice
    is discrete, but both chords and energy weights retain their gradients.
    """
    if len(positions) < 3 or forces.shape != positions.shape or energies.shape != (len(positions),):
        raise ValueError("Expected matching (images, atoms, 3) arrays and one energy per image")
    steps = positions.diff(dim=0)
    e = energies.diff()
    before, after = e[:-1, None, None], e[1:, None, None]
    high = torch.maximum(before.abs(), after.abs())
    low = torch.minimum(before.abs(), after.abs())
    back, ahead = steps[:-1], steps[1:]
    blended = torch.where(before + after > 0, high * ahead + low * back, low * ahead + high * back)
    tangent = torch.where(
        (before > 0) & (after > 0),
        ahead,
        torch.where((before < 0) & (after < 0), back, blended),
    )

    # Exactly flat segments can occur e.g. when two endpoint basins
    # coincide in the discrete energy spectrum.
    def length(x):
        return torch.linalg.vector_norm(x, dim=(-2, -1), keepdim=True)

    tangent = torch.where(length(tangent) > 0, tangent, ahead + back)
    tangent = tangent / length(tangent).clamp_min(1e-20)
    parallel = (forces[1:-1] * tangent).sum(dim=(-2, -1))
    return forces[1:-1] - parallel[:, None, None] * tangent, parallel


@dataclass
class Chain:
    states: list[ElectroAtomicState]
    outputs: list[TransitionOutput]
    positions: Tensor
    energies: Tensor
    forces: Tensor
    final_permutation: Tensor


def generate_chain(
    model: IsomorphicIntentOperator,
    oracle: FrozenPxDOracle,
    a: ElectroAtomicState,
    b: ElectroAtomicState,
    steps: int,
    *,
    create_graph: bool,
    mode: str = "deterministic",
    flow_steps: int = 3,
    generator: torch.Generator | None = None,
    fixed_progress: bool = True,
) -> Chain:
    """Autoregress in an unwrapped endpoint gauge, pinning the last image.

    Fixed progress replaces only the scalar projection along the endpoint
    chord with equal advances. The entire transverse motion is learned.
    Both stages of path generation (fine tuning and deployment) use this
    same integrator. Affine cell motion is separated from site velocities.
    """
    if steps < 2:
        raise ValueError("A transition needs at least two steps")
    endpoints = align_states(a, b)
    if not torch.allclose(a.masses, endpoints.apply(b.masses)):
        raise ValueError("Endpoint isotope masses differ after assignment")
    chord = endpoints.displacement
    axis = chord / chord.norm().clamp_min(1e-12)
    final_pos = (a.pos + chord) @ torch.linalg.solve(a.cell, b.cell)
    changing_cell = not torch.equal(a.cell, b.cell)
    goal = model.projector(b)
    current, previous = a, None
    states, outputs = [a], []
    for i in range(steps):
        output = model(
            current,
            b,
            previous,
            z_target=goal,
            mode=mode,
            flow_steps=flow_steps,
            generator=generator,
        )
        outputs.append(output)
        if i == steps - 1:
            break
        step = output.displacement
        if fixed_progress:
            step = step + ((chord / steps - step) * axis).sum() * axis
        pos, cell = current.pos + step, current.cell
        if changing_cell:
            # Replace the longitudinal part of the predicted increment, as
            # for site motion. Adding the whole affine increment on top of
            # a trained strain prediction would count the stretch twice.
            increment = cell @ output.strain_rate
            if fixed_progress:
                change = b.cell - a.cell
                direction = change / change.norm().clamp_min(1e-12)
                increment = increment + ((change / steps - increment) * direction).sum() * direction
            cell = cell + increment
            if cell.det() * current.cell.det() <= 0:
                raise ValueError("Cell update changed handedness")
            pos = pos @ torch.linalg.solve(current.cell, cell)
        current = oracle.extract_state(current.graph_at(pos, cell), create_graph=create_graph)
        previous = step
        states.append(current)
    states.append(b)
    if any(s.forces is None for s in states):
        raise ValueError("Path generation requires states with forces")
    return Chain(
        states,
        outputs,
        torch.stack([s.pos for s in states[:-1]] + [final_pos]),
        torch.stack([s.energy for s in states]),
        torch.stack([s.forces for s in states[:-1]] + [endpoints.apply(b.forces)]),
        endpoints.permutation,
    )
