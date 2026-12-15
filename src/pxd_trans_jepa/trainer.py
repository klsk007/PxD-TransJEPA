"""Asymmetric flow matching and label-free neural climbing-image training."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import torch
from ase import Atoms
from pxd_epc.sadl import sadl_excitation, sadl_supply_loss, sadl_transmission
from torch import Tensor, nn

from ._path import generate_chain, neb_components
from .alignment import (
    Alignment,
    align_states,
    minimum_image_displacement,
    remove_acoustic_translation,
    unwrapped_alignment,
)
from .datasets import clean_geometry
from .intent_operator import ChordCondition, CrystalBatch, IsomorphicIntentOperator
from .oracle import ElectroAtomicState, FrozenPxDOracle


def polar_rows(polar: Tensor) -> Tensor:
    """Keep all three Cartesian observations together, without centering."""
    return polar.transpose(1, 2).flatten(0, 1)


def _supply(h: Tensor, z: Tensor, center: bool, demand: float) -> Tensor:
    excitation = sadl_excitation(h, center=center)
    transmission = sadl_transmission(h, z, center=center)
    return sadl_supply_loss(excitation, transmission, h.new_tensor(demand))[0]


def _labels(energies: Tensor, mask: Tensor | None, n: int) -> tuple[Tensor, Tensor]:
    energies = torch.as_tensor(energies).detach()
    if energies.shape != (n,):
        raise ValueError("Expected one DFT energy per image")
    if mask is None:
        mask = torch.ones_like(energies, dtype=torch.bool)
    else:
        mask = torch.as_tensor(mask, device=energies.device)
        if mask.shape != (n,) or mask.dtype != torch.bool:
            raise ValueError("Expected one Boolean energy_mask entry per image")
    if not torch.isfinite(energies[mask]).all():
        raise ValueError("Nonfinite unmasked DFT label")
    return energies, mask


@dataclass(frozen=True)
class CachedBand:
    """A fixed-site, fixed-cell band. Only the detached oracle states enter the operator.

    The near step and remaining endpoint chords each use their own minimum
    image. In particular the t=0 chord never sees any intermediate position.
    """

    states: Sequence[ElectroAtomicState]
    steps: Tensor
    chords: Tensor
    barriers: Tensor
    energies: Tensor | None = None

    @classmethod
    def from_states(
        cls,
        states: Sequence[ElectroAtomicState],
        dft_energies: Tensor,
        energy_mask: Tensor | None = None,
    ) -> CachedBand:
        if len(states) < 3:
            raise ValueError("A band needs two endpoints and at least one interior image")
        energies, valid = _labels(dft_energies, energy_mask, len(states))
        if not valid.all():
            raise ValueError("Batched training requires complete DFT energy labels")
        first = states[0]
        mask = first.free_mask
        for s in states:
            if not (
                torch.equal(s.z, first.z)
                and torch.equal(s.masses, first.masses)
                and torch.allclose(s.cell, first.cell, atol=1e-5, rtol=0)
            ):
                raise ValueError("Cached bands require fixed cells, masses and site order")
            if s.forces is None or s.cutoff != first.cutoff:
                raise ValueError("Cached bands need oracle forces and one graph cutoff")
            if (mask is None) != (s.free_mask is None) or (
                mask is not None and not torch.equal(s.free_mask, mask)
            ):
                raise ValueError("Changing free mask along a cached band")
        x = torch.stack([s.pos.detach() for s in states])
        delta = torch.cat((x.diff(dim=0), x[-1:] - x[:-1]))
        motion = minimum_image_displacement(delta, torch.zeros_like(delta), first.cell)
        if mask is not None and (motion[:, ~mask].abs() > 1e-5).any():
            raise ValueError("Fixed atoms moved along a cached band")
        motion = remove_acoustic_translation(motion, first.masses, mask)
        steps, chords = motion.chunk(2)
        # Subtract before casting to model precision. Total energies may be large.
        barriers = energies.flip(0).cummax(0).values.flip(0) - energies
        return cls(states, steps, chords, barriers.to(first.pos), energies)


@dataclass(frozen=True)
class GuidedBand:
    """Frozen reference and training-only IDPP states in the endpoint gauge.

    The first K+1 entries index the reference in forward order. Indices K+t
    refer to off-path states t=1,...,K-1. Validation needs no such states.
    """

    states: tuple[ElectroAtomicState, ...]
    pos: Tensor
    scaffold: Tensor
    barriers: Tensor
    guides: Tensor

    @classmethod
    def from_band(
        cls,
        reference: CachedBand,
        positions: Tensor,
        interior: Sequence[ElectroAtomicState] = (),
    ) -> GuidedBand:
        first = reference.states[0]
        scaffold = torch.as_tensor(positions).detach().to(first.pos)
        x = torch.stack([s.pos.detach() for s in reference.states])
        if scaffold.shape != x.shape or not torch.isfinite(scaffold).all():
            raise ValueError("Invalid IDPP scaffold")
        # Keep the endpoint winding picked before IDPP, including half-cell hops.
        # Align each label separately to the corresponding scaffold frame. This
        # handles independent wraps and arbitrary acoustic offsets in the labels.
        residual = minimum_image_displacement(x, scaffold, first.cell)
        residual = remove_acoustic_translation(residual, first.masses, first.free_mask)
        if residual[[0, -1]].abs().max() > 5e-5:
            raise ValueError("Mismatched IDPP endpoints")
        residual[[0, -1]] = 0
        if (
            first.free_mask is not None
            and (scaffold[:, ~first.free_mask] - x[0, ~first.free_mask]).abs().gt(5e-5).any()
        ):
            raise ValueError("IDPP moved a fixed site")
        if len(interior) not in (0, len(x) - 2):
            raise ValueError("Incomplete IDPP state cache")
        for k, state in enumerate(interior, 1):
            if (
                state.forces is None
                or state.cutoff != first.cutoff
                or not torch.equal(state.z, first.z)
                or not torch.equal(state.masses, first.masses)
                or not torch.allclose(state.cell, first.cell, atol=1e-5, rtol=0)
                or not torch.allclose(state.pos, scaffold[k], atol=5e-5, rtol=0)
                or (state.free_mask is None) != (first.free_mask is None)
                or (
                    first.free_mask is not None
                    and not torch.equal(state.free_mask, first.free_mask)
                )
            ):
                raise ValueError("Mismatched IDPP state cache")
        # The reverse target is max(E[g:t+1])-E[t], not a flipped forward label.
        energies = reference.energies
        if energies is None:
            raise ValueError("Multi-horizon training needs the full energy profile")
        barriers = energies.new_zeros(len(x), len(x))
        for t in range(len(x)):
            barriers[t, t:] = energies[t:].cummax(0).values - energies[t]
            barriers[t, : t + 1] = energies[: t + 1].flip(0).cummax(0).values.flip(0) - energies[t]
        # Apply the rollout's exact MIC rule to each local displacement.
        # Resolve the reverse direction independently at lattice face ties.
        path = scaffold + residual
        delta = torch.stack(
            (
                scaffold[1:] - path[:-1],
                scaffold[:-1] - path[1:],
                scaffold.diff(dim=0),
                -scaffold.diff(dim=0),
            )
        )
        guides = minimum_image_displacement(delta, torch.zeros_like(delta), first.cell)
        if first.free_mask is not None:
            guides[:, :, ~first.free_mask] = 0
        return cls(
            (*reference.states, *interior),
            path,
            scaffold,
            barriers.to(first.pos),
            guides,
        )

    @property
    def steps(self) -> int:
        return len(self.scaffold) - 1

    def examples(self, epoch: int | None, *, parallel_denoise: bool = False):
        """Yield (current, next, goal, off-path) indices in the forward frame.

        Use every directed step with its terminal goal. Add one cycling
        shorter goal whenever it exists. Validation (epoch=None) assesses
        forward endpoint tasks with teacher forcing. Optional same-index
        denoising adds each interior scaffold image with both orientations.
        """
        k = self.steps
        if epoch is not None and len(self.states) != 2 * k:
            raise ValueError("Training requires cached IDPP interior states")
        for step in range(k - 1):
            yield step, step + 1, k, False
            if epoch is None:
                continue
            yield k - step, k - step - 1, 0, False
            if step:
                yield step, step + 1, k, True
                yield k - step, k - step - 1, 0, True
            options = k - step - 2
            if options:
                g = step + 2 + epoch % options
                yield step, step + 1, g, False
                yield k - step, k - step - 1, k - g, False
        if epoch is not None and parallel_denoise:
            for t in range(1, k):
                yield t, t, k, True
                yield t, t, 0, True


def _pack(states: Sequence[ElectroAtomicState], device: torch.device) -> ElectroAtomicState:
    """Concatenate projector inputs, keeping every periodic neighborhood disjoint."""
    first = states[0]
    nodes = (
        "pos",
        "z",
        "masses",
        "forces",
        "s_1",
        "h_1",
        "coeff",
        "delta_coeff_scf",
        "charges",
        "dipoles_cart",
        "phi",
        "field_cart",
        "edge_vec",
    )
    data = {
        name: torch.cat([getattr(s, name) for s in states]).detach().to(device) for name in nodes
    }
    offset, edges = 0, []
    for state in states:
        if state.cutoff != first.cutoff:
            raise ValueError("All batched graphs need the same cutoff")
        edges.append(state.edge_index + offset)
        offset += len(state.z)
    return replace(
        first,
        **data,
        cell=torch.stack([s.cell for s in states]).to(device),
        energy=torch.stack([s.energy for s in states]).to(device),
        pbc=torch.stack([s.pbc for s in states]).to(device),
        edge_index=torch.cat(edges, dim=1).to(device),
        k_tf=torch.cat([s.k_tf.expand(len(s.z)) for s in states]).detach().to(device),
        free_mask=torch.cat(
            [
                torch.ones_like(s.z, dtype=torch.bool) if s.free_mask is None else s.free_mask
                for s in states
            ]
        ).to(device),
        stress=None,
        scf_iters=None,
        scf_residual_rms=None,
    )


@dataclass(frozen=True)
class GuidedBatch:
    """One disjoint projector graph per unique state, many action queries.

    Reuse projections *within* a forward pass. Nothing derived from learned
    parameters survives the update. Validation has no off-path states and
    evaluates only the distant branch.
    """

    graph: ElectroAtomicState
    now: ElectroAtomicState
    near: ElectroAtomicState | None
    goal: ElectroAtomicState
    node_index: dict[int, Tensor]
    batch: CrystalBatch
    truth: Tensor
    chord: Tensor
    previous: Tensor
    guide: Tensor
    guide_force: Tensor | None
    progress: Tensor
    barrier: Tensor
    endpoint: Tensor
    off_path: Tensor
    same_image: Tensor | None

    @classmethod
    def pack(
        cls,
        bands: Sequence[GuidedBand],
        device: torch.device,
        *,
        epoch: int | None = None,
        parallel_denoise: bool = False,
    ) -> GuidedBatch:
        states, indices, actions, labels = [], [], [], []
        for band in bands:
            k = band.steps
            path, guide = band.pos, band.scaffold
            for t, u, g, off in band.examples(epoch, parallel_denoise=parallel_denoise):
                current = guide if off else path
                forward = g > t
                steps = band.guides[2 * int(off) + int(not forward)]
                step = torch.zeros_like(guide[t]) if t == u else steps[min(t, u)]
                # As in rollout, add the residual to the *absolute* next
                # scaffold image, retaining its winding even at MIC ties.
                truth = step + (path[u] - guide[u])
                prev = torch.zeros_like(step)
                if 0 < t < k:
                    prev = steps[t - int(forward)] + (current[t] - guide[t])
                # The guide refers only to the two original endpoints, also
                # for auxiliary subgoals g. Never use a DFT step as the guide.
                actions.append(torch.stack((truth, path[g] - current[t], prev, step)))
                indices.append(
                    (
                        t + k * off + len(states),
                        u + len(states),
                        g + len(states),
                        k + u + len(states),
                    )
                )
                progress = t / g if forward else (k - t) / (k - g)
                labels.append(
                    (progress, float(band.barriers[t, g]), t in (0, k) and g in (0, k), off, t == u)
                )
            states.extend(band.states)
        graph = _pack(states, device)
        sizes = [len(s.z) for s in states]
        starts = [0]
        for size in sizes:
            starts.append(starts[-1] + size)
        nodes = torch.arange(starts[-1]).split(sizes)
        idx = torch.tensor(indices, device=device).T
        columns = list(zip(*indices))
        # Gather the training-only near targets and IDPP forces only where
        # available. Their indices are never dereferenced for validation.
        roles = (0, 1, 2, 3) if epoch is not None else (0, 2)
        by_node = {role: torch.cat([nodes[i] for i in columns[role]]).to(device) for role in roles}

        def view(role):
            # No neighborhood copies. Coupling consumes preprojected states.
            at = by_node[role]
            site_fields = (
                "pos",
                "z",
                "masses",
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
                "free_mask",
            )
            return replace(
                graph,
                **{name: getattr(graph, name)[at] for name in site_fields},
                cell=graph.cell[idx[role]],
                pbc=graph.pbc[idx[role]],
                energy=graph.energy[idx[role]],
                edge_index=graph.edge_index[:, :0],
                edge_vec=graph.edge_vec[:0],
            )

        now = view(0)
        layout = CrystalBatch.from_sizes([sizes[i] for i in columns[0]], now.masses, now.free_mask)
        progress, barrier, endpoint, off_path, denoise = graph.pos.new_tensor(labels).T
        return cls(
            graph,
            now,
            view(1) if epoch is not None else None,
            view(2),
            by_node,
            layout,
            *torch.cat(actions, 1).to(device),
            graph.forces[by_node[3]] if epoch is not None else None,
            progress,
            barrier,
            endpoint.bool(),
            off_path.bool(),
            denoise.bool() if parallel_denoise and epoch is not None else None,
        )

    def predict(self, model: IsomorphicIntentOperator):
        """Share the current projection. Only the local call trains the projector."""
        z = model.projector(self.graph)
        strain = z.new_zeros(3, 3)
        ids = torch.arange(len(self.now.z), device=z.device)
        current = z[self.node_index[0]]
        common = dict(previous=self.previous, guide=self.guide, batch=self.batch)
        local = None
        if self.near is not None:
            local = model(
                self.now,
                self.near,
                z_current=current,
                z_target=z[self.node_index[1]],
                alignment=Alignment(self.truth, strain, ids),
                **common,
            )
        goal = model(
            self.now,
            self.goal,
            stop_grad=True,
            z_current=current.detach(),
            z_target=z.detach()[self.node_index[2]],
            alignment=Alignment(self.chord, strain, ids),
            **common,
        )
        return local, goal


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
        return x if isinstance(x, ElectroAtomicState) else oracle.extract_state(clean_geometry(x))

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
    perp, parallel = neb_components(chain.positions, chain.energies, chain.forces, a.free_mask)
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
        oracle: FrozenPxDOracle | None = None,
        *,
        quotient_weight: float = 0.5,
        sadl_weight: float = 1e-3,
        committor_weight: float = 0.1,
        barrier_weight: float = 0.1,
        demand: float = 0.75,
        barrier_scale_eV: float = 1.0,
        clash_weight: float = 0.1,
        denoise_weight: float = 3.0,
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
        self.clash_weight = clash_weight
        self.denoise_weight = denoise_weight

    def encode_trajectory(self, trajectory: Sequence[Atoms]) -> list[ElectroAtomicState]:
        """Cache detached frozen states, never learned projections."""
        if self.oracle is None:
            raise ValueError("An oracle is required to encode a trajectory")
        return [self.oracle.extract_state(clean_geometry(image)) for image in trajectory]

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
        dft_energies: Tensor | None = None,
        energy_mask: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """One local/goal pair. Default goal is the endpoint.

        The two predictions see the *same* interpolated action and time.
        Supply an explicit downstream goal_index to mix horizons. Given
        noise is a draw in Å (already scaled by model.noise_scale).
        With DFT labels the target is max(E[t:g+1]) - E[t]. If even one
        energy in that interval is masked, omit its barrier loss. Without
        any DFT labels the original frozen-oracle target is retained.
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
        if dft_energies is None:
            if energy_mask is not None:
                raise ValueError("energy_mask requires dft_energies")
            peak = torch.stack([s.energy for s in trajectory[t : end + 1]]).max()
            target = (peak - now.energy).detach()
        else:
            energies, valid = _labels(dft_energies, energy_mask, len(trajectory))
            target = None
            if valid[t : end + 1].all():
                target = (energies[t : end + 1].max() - energies[t]).to(now.pos)
        return self._paired_loss(
            now,
            near,
            goal,
            pair,
            match(now, goal),
            previous,
            t / end,
            target,
            noise=noise,
            tau=tau,
            generator=generator,
            condition=condition,
        )

    def stage1_batch_loss(
        self,
        samples: Sequence[tuple[CachedBand, int]],
        *,
        noise: Tensor | None = None,
        tau: Tensor | float | None = None,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        """One dual call for a ragged batch, sharing flow time and SADL statistics.

        Samples are (band, t) pairs. Each band has its own downstream endpoint,
        progress, DFT barrier-to-go and translation gauge. SADL uses all rows of
        the local branch with each Cartesian triple intact and uncentered.
        """
        if not samples or any(not 0 <= t < len(b.steps) - 1 for b, t in samples):
            raise ValueError("Expected at least one valid local/goal sample")
        device = next(self.model.parameters()).device
        current = [b.states[t] for b, t in samples]
        now = _pack(current, device)
        near = _pack([b.states[t + 1] for b, t in samples], device)
        goal = _pack([b.states[-1] for b, t in samples], device)
        batch = CrystalBatch.from_sizes([len(s.z) for s in current], now.masses, now.free_mask)
        strain, order = now.pos.new_zeros(3, 3), torch.arange(len(now.z), device=device)
        pair = Alignment(torch.cat([b.steps[t] for b, t in samples]).to(device), strain, order)
        end = Alignment(torch.cat([b.chords[t] for b, t in samples]).to(device), strain, order)
        previous = torch.cat(
            [b.steps[t - 1] if t else torch.zeros_like(b.steps[0]) for b, t in samples]
        ).to(device)
        progress = now.pos.new_tensor([t / len(b.steps) for b, t in samples])
        target = torch.stack([b.barriers[t] for b, t in samples]).to(device)
        return self._paired_loss(
            now,
            near,
            goal,
            pair,
            end,
            previous,
            progress,
            target,
            noise=noise,
            tau=tau,
            generator=generator,
            batch=batch,
        )

    def idpp_batch_loss(self, queries: GuidedBatch) -> dict[str, Tensor]:
        """Supervise the zero-noise Doob action used in deterministic rollout.

        Subtracting the guide from the model and label gives precisely the
        residual target, with the learned force mobility in the prediction.
        Off-path states have geometric targets only. In particular they do
        not inherit a DFT barrier label from the on-path frame at that index.
        """
        if queries.near is None or queries.guide_force is None:
            raise ValueError("IDPP pull-back requires training states")
        local, goal = queries.predict(self.model)
        batch = queries.batch
        now, near = queries.now, queries.near

        def norm2(x):
            return batch.sum(x.square().sum(-1))

        # A floor avoids overweighting nearly coincident DFT frames. Robustify
        # the normalized squared error for bands whose winding differs from
        # the shortest endpoint scaffold. Validation uses the raw MSE ratio.
        scale = 0.1 + norm2(queries.truth)

        def cost(error):
            return (norm2(error) / scale).log1p()

        def average(values):
            if queries.same_image is None:
                return values.mean()
            weights = 1 + (self.denoise_weight - 1) * queries.same_image
            return (values * weights).sum() / weights.sum()

        local_loss = average(cost(local.displacement - queries.truth))
        goal_errors = cost(goal.displacement - queries.truth)
        goal_loss = average(goal_errors)
        quotient = average(cost(goal.displacement - local.displacement.detach()))
        # Local conservative energy model around the target IDPP image, in eV. For a
        # residual r its change is -F.r + k|r|²/2, minimized at F/k. Weight
        # by 2/k and remove the constant. The positive diagonal curvature
        # bounds the preferred correction by 0.2 Å even in a severe clash.
        # This is an energy surrogate, never a second oracle evaluation.
        force = queries.guide_force
        curvature = 24.0 + force.norm(dim=-1, keepdim=True) / 0.2
        relaxed = batch.project(force / curvature)
        clash_errors = cost(goal.displacement - queries.guide - relaxed)
        clash = average(clash_errors)
        strain = local.strain_rate.square().mean() + goal.strain_rate.square().mean()
        q_loss = (goal.committor - queries.progress).square().mean()
        weights = (1 + 3 * queries.endpoint.float()) * (~queries.off_path)
        errors = torch.log1p(goal.barrier / self.barrier_scale_eV) - torch.log1p(
            queries.barrier / self.barrier_scale_eV
        )
        barrier = (weights * errors.square()).sum() / weights.sum()
        response = torch.stack(
            (
                queries.truth,
                near.forces - now.forces,
                near.dipoles_cart - now.dipoles_cart,
                near.field_cart - now.field_cart,
            ),
            dim=-1,
        ).flatten(0, 1)
        scalar_supply = _supply(local.scalar, near.s_1 - now.s_1, True, self.demand)
        polar_supply = _supply(polar_rows(local.polar), response, False, self.demand)
        sadl = scalar_supply + polar_supply
        loss = (
            local_loss
            + goal_loss
            + strain
            + self.quotient_weight * quotient
            + self.sadl_weight * sadl
            + self.committor_weight * q_loss
            + self.barrier_weight * barrier
            + self.clash_weight * clash
        )

        def masked_mean(mask, values=goal_errors):
            return (values * mask).sum() / mask.sum().clamp_min(1)

        off = queries.off_path
        extra = {}
        if queries.same_image is not None:
            denoise = queries.same_image
            off = off & ~denoise
            extra = dict(
                goal_same_image=masked_mean(denoise),
                clash_same_image=masked_mean(denoise, clash_errors),
                idpp_same_image=masked_mean(denoise, cost(queries.truth)),
            )

        return dict(
            loss=loss,
            local=local_loss,
            goal=goal_loss,
            goal_on=masked_mean(~queries.off_path),
            goal_off=masked_mean(off),
            quotient=quotient,
            strain=strain,
            committor=q_loss,
            barrier=barrier,
            clash=clash,
            sadl=sadl,
            polar_sadl=polar_supply,
            scalar_sadl=scalar_supply,
            **extra,
        )

    def _paired_loss(
        self,
        now,
        near,
        goal,
        pair,
        end,
        previous,
        progress,
        target,
        *,
        noise,
        tau,
        generator,
        condition=None,
        batch=None,
    ) -> dict[str, Tensor]:
        def project(x):
            if batch is None:
                return remove_acoustic_translation(x, now.masses, now.free_mask)
            return batch.project(x)

        def motion_mse(error):
            if batch is None:
                if now.free_mask is not None and not now.free_mask.all():
                    return error.square().sum() / (3 * now.free_mask.sum().clamp_min(1))
                return error.square().mean()
            count = batch.sum(batch.free.long()).clamp_min(1)
            return (batch.sum(error.square().mean(1)) / count).mean()

        truth = project(pair.displacement - self.model.alpha0 * now.forces).detach()
        kwargs = dict(device=truth.device, dtype=truth.dtype)
        if noise is None:
            noise = self.model.noise_scale * torch.randn(truth.shape, generator=generator, **kwargs)
        if noise.shape != truth.shape:
            raise ValueError("Prior noise must be shaped (N, 3)")
        prior = project(noise.to(truth))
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
        if batch is not None:
            common["batch"] = batch
        local = self.model(now, near, alignment=pair, z_current=z, **common)
        distant = self.model(
            now,
            goal,
            stop_grad=True,
            z_current=z.detach(),
            alignment=end,
            condition=condition,
            **common,
        )
        local_loss = motion_mse(local.drift - velocity)
        goal_loss = motion_mse(distant.drift - velocity)
        quotient = motion_mse(distant.drift - local.drift.detach())
        strain = (local.strain_rate - pair.strain).square().mean() + (
            distant.strain_rate - pair.strain
        ).square().mean()

        q_loss = (distant.committor - progress).square().mean()
        # Retain sensitivity to meV barriers on heterogeneous landscapes.
        if target is None:
            barrier_loss = distant.barrier.sum() * 0
        else:
            barrier_loss = (
                (
                    torch.log1p(distant.barrier / self.barrier_scale_eV)
                    - torch.log1p(target / self.barrier_scale_eV)
                )
                .square()
                .mean()
            )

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
        if self.oracle is None:
            raise ValueError("An oracle is required for variational training")
        return variational_mep_loss(self.model, self.oracle, initial, final, **kwargs)
