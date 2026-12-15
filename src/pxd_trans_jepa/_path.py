"""Common path generator and differentiable improved-tangent NEB geometry."""

from __future__ import annotations

from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
import torch
from ase import Atoms
from ase.constraints import FixAtoms
from torch import Tensor
from torch.utils.checkpoint import checkpoint

from ._idpp import _interpolate
from .alignment import align_states, minimum_image_displacement, unwrapped_alignment
from .intent_operator import ChordCondition, IsomorphicIntentOperator, TransitionOutput
from .oracle import ElectroAtomicState, FrozenPxDOracle


def neb_components(
    positions: Tensor, energies: Tensor, forces: Tensor, free_mask: Tensor | None = None
) -> tuple[Tensor, Tensor]:
    """Return normal forces and signed parallel components, excluding endpoints.

    Use unwrapped Cartesian images in a common site order. The upwind choice
    is discrete, but both chords and energy weights retain their gradients.
    With FixAtoms, both the tangent and force live in free-site space.
    """
    if len(positions) < 3 or forces.shape != positions.shape or energies.shape != (len(positions),):
        raise ValueError("Expected matching (images, atoms, 3) arrays and one energy per image")
    steps = positions.diff(dim=0)
    if free_mask is not None:
        if free_mask.dtype != torch.bool or free_mask.shape != (positions.shape[1],):
            raise ValueError("Expected a Boolean free_mask with one entry per atom")
        fixed = ~free_mask.to(positions.device)[:, None]
        steps = steps.masked_fill(fixed, 0)
        forces = forces.masked_fill(fixed, 0)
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
    proposal_finished: float | None = None
    calls_at_proposal: int | None = None


def _checkpointed_state(oracle: FrozenPxDOracle, graph) -> ElectroAtomicState:
    """Retain only one image's full SCF graph at a time during ordinary backward().

    Replay a *whole* frozen model call, including EqV3 hook installation and
    cleanup. Reentrant checkpoint runs the first pass under no_grad, but
    extract_state enables the internal gradients needed to calculate forces.
    During replay, request full implicit derivatives of the returned forces
    and features. The fixed cell and connectivity are constant.
    """
    channels = (
        "energy",
        "forces",
        "s_1",
        "h_1",
        "coeff",
        "delta_coeff_scf",
        "charges",
        "dipoles_cart",
        "phi",
        "field_cart",
        "k_tf",
        "edge_vec",
    )
    metadata = None

    def evaluate(pos):
        nonlocal metadata
        replay = torch.is_grad_enabled()
        state = oracle.extract_state(replace(graph, pos=pos), create_graph=replay)
        if not replay:
            metadata = state
        return tuple(getattr(state, key) for key in channels)

    outputs = checkpoint(evaluate, graph.pos, use_reentrant=True)
    return replace(metadata, pos=graph.pos, **dict(zip(channels, outputs)))


def _scaffold(a, final_pos, steps):
    """Fixed, detached prior for variational runs supplied with cached endpoints."""
    first = Atoms(
        numbers=a.z.cpu().numpy(),
        masses=a.masses.detach().cpu().numpy(),
        positions=a.pos.detach().cpu().double().numpy(),
        cell=a.cell.detach().cpu().double().numpy(),
        pbc=True,
    )
    if a.free_mask is not None:
        first.set_constraint(FixAtoms(mask=~a.free_mask.cpu().numpy()))
    last = first.copy()
    last.set_positions(final_pos.detach().cpu().double().numpy())
    images, _ = _interpolate(first, last, steps, idpp=True, prealigned=True)
    return a.pos.new_tensor(np.stack([im.positions for im in images]))


def _parallel_chain(model, oracle, a, b, scaffold, endpoints, create_graph, checkpoint_oracle):
    """One noniterative correction per scaffold image using its *own* frozen force.

    The two time directions share oracle evaluations. Scoring the corrected
    images incurs another K-1 calls, accounted for separately from proposal.
    """

    def states_at(positions, gradients):
        graphs = [a.graph_at(pos) for pos in positions]
        if not gradients and hasattr(oracle, "extract_graphs"):
            return oracle.extract_graphs(graphs)
        if gradients and checkpoint_oracle:
            return [_checkpointed_state(oracle, g) for g in graphs]
        return [oracle.extract_state(g, create_graph=gradients) for g in graphs]

    source = states_at(scaffold[1:-1], False)
    forward = minimum_image_displacement(scaffold[1:], scaffold[:-1], a.cell)
    reverse = minimum_image_displacement(scaffold[:-1], scaffold[1:], a.cell)
    z_a, z_b = model.projector(a), model.projector(b)
    outputs = [model(a, b, alignment=endpoints, z_current=z_a, z_target=z_b, guide=forward[0])]
    corrected = []
    identity = torch.arange(len(a.z), device=a.pos.device)
    for i, state in enumerate(source, 1):
        common = dict(z_current=model.projector(state), guide=torch.zeros_like(state.pos))
        to_b = replace(endpoints, displacement=scaffold[-1] - state.pos)
        to_a = replace(endpoints, displacement=a.pos - state.pos, permutation=identity)
        plus = model(state, b, forward[i - 1], alignment=to_b, z_target=z_b, **common)
        minus = model(state, a, reverse[i], alignment=to_a, z_target=z_a, **common)
        corrected.append(scaffold[i] + (plus.displacement + minus.displacement) / 2)
        outputs.append(plus)
    if a.pos.is_cuda:
        torch.cuda.synchronize(a.pos.device)
    finished, calls = perf_counter(), oracle.force_calls
    states = [a, *states_at(corrected, create_graph), b]
    return Chain(
        states,
        outputs,
        torch.stack([a.pos, *corrected, scaffold[-1]]),
        torch.stack([s.energy for s in states]),
        torch.stack([s.forces for s in states[:-1]] + [endpoints.apply(b.forces)]),
        endpoints.permutation,
        finished,
        calls,
    )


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
    prealigned: bool = False,
    checkpoint_oracle: bool = False,
    scaffold: Tensor | None = None,
) -> Chain:
    """Autoregress in an unwrapped endpoint gauge, pinning the last image.

    Fixed progress replaces only the scalar projection along the endpoint
    chord with equal advances. The IDPP prior always disables that projection.
    Both stages of path generation (fine tuning and deployment) use this
    same integrator. Affine cell motion is separated from site velocities.
    """
    if steps < 2:
        raise ValueError("A transition needs at least two steps")
    endpoints = unwrapped_alignment(a, b) if prealigned else align_states(a, b)
    if not torch.allclose(a.masses, endpoints.apply(b.masses)):
        raise ValueError("Endpoint isotope masses differ after assignment")
    chord = endpoints.displacement
    axis = chord / chord.norm().clamp_min(1e-12)
    changing_cell = not torch.equal(a.cell, b.cell)
    final_pos = a.pos + chord
    if changing_cell:
        final_pos = final_pos @ torch.linalg.solve(a.cell, b.cell)
    if a.free_mask is not None:
        final_pos = torch.where(a.free_mask[:, None], final_pos, a.pos)
    if model.prior == "idpp":
        if changing_cell:
            raise ValueError("IDPP requires a fixed cell")
        fixed_progress = False
        if scaffold is None:
            scaffold = _scaffold(a, final_pos, steps)
        if scaffold.shape != (steps + 1, *a.pos.shape):
            raise ValueError("Expected one IDPP position array per image")
        scaffold = scaffold.to(a.pos)
    elif scaffold is not None:
        raise ValueError("Only the IDPP prior accepts a scaffold")
    if checkpoint_oracle and (changing_cell or not create_graph or a.cell.requires_grad):
        raise ValueError("Oracle checkpointing needs a fixed cell and create_graph=True")
    if model.parallel_denoise:
        if mode != "deterministic":
            raise ValueError("Parallel denoising only supports deterministic rollout")
        return _parallel_chain(
            model, oracle, a, b, scaffold, endpoints, create_graph, checkpoint_oracle
        )
    probe = None
    if model.chord_conditioned:
        if changing_cell:
            raise ValueError("Midpoint conditioning requires a fixed cell")
        # The force at the arithmetic midpoint depends only on the frozen
        # endpoints. It has no operator gradient or band relaxation steps.
        midpoint = oracle.extract_state(a.graph_at(a.pos + chord / 2))
        probe = ChordCondition.from_midpoint(chord, midpoint.forces, steps, a.free_mask)
    goal = model.projector(b)
    current, previous = a, None
    states, outputs = [a], []
    for i in range(steps):
        alignment = None
        if prealigned or probe is not None or scaffold is not None:
            # Transport the endpoint assignment consistently through the
            # band, even at exact lattice face or species-assignment ties.
            alignment = replace(endpoints, displacement=final_pos - current.pos)
        guide = None
        if scaffold is not None:
            guide = minimum_image_displacement(scaffold[i + 1], current.pos, current.cell)
            if a.free_mask is not None:
                guide = guide.masked_fill(~a.free_mask[:, None], 0)
        output = model(
            current,
            b,
            previous,
            z_target=goal,
            mode=mode,
            flow_steps=flow_steps,
            generator=generator,
            alignment=alignment,
            condition=replace(probe, index=i) if probe is not None else None,
            guide=guide,
        )
        outputs.append(output)
        if i == steps - 1:
            break
        step = output.displacement
        if fixed_progress:
            step = step + ((chord / steps - step) * axis).sum() * axis
        pos, cell = current.pos + step, current.cell
        if guide is not None:
            # Absolute scaffold + residual avoids accumulating roundoff and
            # keeps the original unwrapped IDPP winding even at a MIC tie.
            pos = scaffold[i + 1] + (step - guide)
            if a.free_mask is not None:
                pos = torch.where(a.free_mask[:, None], pos, a.pos)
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
            if a.free_mask is not None:
                pos = torch.where(a.free_mask[:, None], pos, a.pos)
        graph = current.graph_at(pos, cell)
        if checkpoint_oracle:
            current = _checkpointed_state(oracle, graph)
        else:
            current = oracle.extract_state(graph, create_graph=create_graph)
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
