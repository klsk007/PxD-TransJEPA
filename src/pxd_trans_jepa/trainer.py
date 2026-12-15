"""Asymmetric flow matching and label-free neural climbing-image training."""

from __future__ import annotations

from collections.abc import Sequence

import torch
from ase import Atoms
from pxd_epc.sadl import sadl_excitation, sadl_supply_loss, sadl_transmission
from torch import Tensor, nn

from ._path import generate_chain, neb_components
from .alignment import align_states, remove_acoustic_translation, unwrapped_alignment
from .intent_operator import ChordCondition, IsomorphicIntentOperator
from .oracle import ElectroAtomicState, FrozenPxDOracle


def polar_rows(polar: Tensor) -> Tensor:
    """Keep all three Cartesian observations together, without centering."""
    return polar.transpose(1, 2).flatten(0, 1)


def _supply(h: Tensor, z: Tensor, center: bool, demand: float) -> Tensor:
    excitation = sadl_excitation(h, center=center)
    transmission = sadl_transmission(h, z, center=center)
    return sadl_supply_loss(excitation, transmission, h.new_tensor(demand))[0]


def variational_mep_loss(
    model: IsomorphicIntentOperator,
    oracle: FrozenPxDOracle,
    initial: Atoms | ElectroAtomicState,
    final: Atoms | ElectroAtomicState,
    *,
    steps: int = 6,
    spring_weight: float = 0.1,
    arrival_weight: float = 0.001,
    climb_weight: float = 1.0,
    fixed_progress: bool = True,
    prealigned: bool = False,
    checkpoint_oracle: bool = False,
) -> dict[str, Tensor]:
    """Train a path using only two fixed-cell endpoints and the frozen PES.

    Pass cached endpoint states to avoid reevaluating them. Intermediate
    image forces always have their full coordinate response. The energy
    argmax picks an interior image and is not itself differentiated.
    Use checkpoint_oracle to trade one extra oracle call per interior image
    for lower memory. This option requires backward() without explicit inputs.
    """

    def endpoint(x):
        return x if isinstance(x, ElectroAtomicState) else oracle.extract_state(x)

    a, b = endpoint(initial), endpoint(final)
    if not torch.equal(a.cell, b.cell):
        raise ValueError("Cartesian CI-NEB requires a common fixed cell")
    chain = generate_chain(
        model,
        oracle,
        a,
        b,
        steps,
        create_graph=True,
        fixed_progress=fixed_progress,
        prealigned=prealigned,
        checkpoint_oracle=checkpoint_oracle,
    )
    perp, parallel = neb_components(chain.positions, chain.energies, chain.forces)
    normal = perp.square().sum((-1, -2)).mean()
    peak = chain.energies[1:-1].detach().argmax()
    climb = parallel[peak].square()
    increments = chain.positions.diff(dim=0)
    spring = torch.linalg.vector_norm(increments, dim=(-1, -2)).var(unbiased=False)
    arrival = increments[-1].square().sum()
    total = normal + spring_weight * spring + arrival_weight * arrival + climb_weight * climb
    return dict(loss=total, normal=normal, climb=climb, spring=spring, arrival=arrival)


class TransJEPATrainer(nn.Module):
    """Optimizer-independent loss functions. Optimize only model.parameters()."""

    def __init__(
        self,
        model: IsomorphicIntentOperator,
        oracle: FrozenPxDOracle,
        *,
        quotient_weight: float = 0.5,
        sadl_weight: float = 1e-3,
        committor_weight: float = 0.1,
        barrier_weight: float = 0.1,
        demand: float = 0.75,
        barrier_scale_eV: float = 1.0,
    ):
        super().__init__()
        if not 0 < demand < 1:
            raise ValueError("SADL demand must be in (0, 1)")
        self.model, self.oracle = model, oracle
        self.quotient_weight, self.sadl_weight = quotient_weight, sadl_weight
        self.committor_weight, self.barrier_weight = committor_weight, barrier_weight
        self.demand = demand
        if barrier_scale_eV <= 0:
            raise ValueError("barrier_scale_eV must be positive")
        self.barrier_scale_eV = barrier_scale_eV

    def encode_trajectory(self, trajectory: Sequence[Atoms]) -> list[ElectroAtomicState]:
        """Cache detached frozen states, never learned projections."""
        return [self.oracle.extract_state(image) for image in trajectory]

    def stage1_loss(
        self,
        trajectory: Sequence[ElectroAtomicState],
        t: int = 0,
        goal_index: int | None = None,
        *,
        noise: Tensor | None = None,
        tau: Tensor | float | None = None,
        generator: torch.Generator | None = None,
        prealigned: bool = False,
        condition: ChordCondition | None = None,
    ) -> dict[str, Tensor]:
        """One local/goal pair. Default goal is the endpoint.

        The two predictions see the *same* interpolated action and time.
        Supply an explicit downstream goal_index to mix horizons. Given
        noise is a draw in Å (already scaled by model.noise_scale).
        """
        end = len(trajectory) - 1 if goal_index is None else goal_index
        if not 0 <= t <= end - 2 or end >= len(trajectory):
            raise ValueError("Need t, t + 1 and a downstream goal at least two steps away")
        now, near, goal = trajectory[t], trajectory[t + 1], trajectory[end]
        if now.forces is None or near.forces is None:
            raise ValueError("Stage 1 requires forces")
        match = unwrapped_alignment if prealigned else align_states
        pair = match(now, near)
        previous = -match(now, trajectory[t - 1]).displacement if t else None
        if condition is not None and (condition.index != t or condition.steps != end):
            raise ValueError("Midpoint condition must refer to this step and goal")
        truth = remove_acoustic_translation(
            pair.displacement - self.model.alpha0 * now.forces, now.masses
        ).detach()
        kwargs = dict(device=truth.device, dtype=truth.dtype)
        if noise is None:
            noise = self.model.noise_scale * torch.randn(truth.shape, generator=generator, **kwargs)
        if noise.shape != truth.shape:
            raise ValueError("Prior noise must be shaped (N, 3)")
        prior = remove_acoustic_translation(noise.to(truth), now.masses)
        time = (
            torch.rand((), generator=generator, **kwargs)
            if tau is None
            else torch.as_tensor(tau, **kwargs).reshape(())
        )
        if not 0 <= time <= 1:
            raise ValueError("Flow time must lie in [0, 1]")
        flow = torch.lerp(prior, truth, time)
        velocity = truth - prior

        z = self.model.projector(now)
        common = dict(previous=previous, flow_state=flow, tau=time)
        local = self.model(now, near, alignment=pair, z_current=z, **common)
        distant = self.model(
            now,
            goal,
            stop_grad=True,
            z_current=z.detach(),
            alignment=match(now, goal),
            condition=condition,
            **common,
        )
        local_loss = (local.drift - velocity).square().mean()
        goal_loss = (distant.drift - velocity).square().mean()
        quotient = (distant.drift - local.drift.detach()).square().mean()
        strain = (local.strain_rate - pair.strain).square().mean() + (
            distant.strain_rate - pair.strain
        ).square().mean()

        progress = t / end
        q_loss = (distant.committor - progress).square()
        peak = torch.stack([s.energy for s in trajectory[t : end + 1]]).max()
        # Retain sensitivity to meV barriers on heterogeneous landscapes.
        target = (peak - now.energy).detach()
        barrier_loss = (
            torch.log1p(distant.barrier / self.barrier_scale_eV)
            - torch.log1p(target / self.barrier_scale_eV)
        ).square()

        scalar_target = pair.apply(near.s_1) - now.s_1
        response = torch.stack(
            (
                pair.displacement,
                pair.apply(near.forces) - now.forces,
                pair.apply(near.dipoles_cart) - now.dipoles_cart,
                pair.apply(near.field_cart) - now.field_cart,
            ),
            dim=-1,
        ).flatten(0, 1)
        scalar_supply = _supply(local.scalar, scalar_target, True, self.demand)
        polar_supply = _supply(polar_rows(local.polar), response, False, self.demand)
        sadl = scalar_supply + polar_supply
        loss = (
            local_loss
            + goal_loss
            + strain
            + self.quotient_weight * quotient
            + self.sadl_weight * sadl
            + self.committor_weight * q_loss
            + self.barrier_weight * barrier_loss
        )
        return dict(
            loss=loss,
            local=local_loss,
            goal=goal_loss,
            quotient=quotient,
            strain=strain,
            committor=q_loss,
            barrier=barrier_loss,
            sadl=sadl,
            polar_sadl=polar_supply,
            scalar_sadl=scalar_supply,
        )

    def variational_mep_loss(self, initial, final, **kwargs) -> dict[str, Tensor]:
        return variational_mep_loss(self.model, self.oracle, initial, final, **kwargs)
