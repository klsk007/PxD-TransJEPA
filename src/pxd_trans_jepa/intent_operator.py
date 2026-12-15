"""Electro-atomic projection and conditional O(3) transition dynamics.

All irreps *inside* this module use e3nn's direct Cartesian basis. Only the
boundary to PxD-World needs a change of axes. Packed latent columns are
C x 0e, C x 1o, C x 2e, with the magnetic index varying fastest.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from pxd_epc.flow_epc import GROUPS, NATURAL_GROUP_FOR_ELL, angular_slice, project_channels
from e3nn import o3

from .alignment import (
    Alignment,
    align_states,
    irreps_to_strain,
    remove_acoustic_translation,
    strain_to_irreps,
)
from .oracle import ElectroAtomicState


def _pack(s: Tensor, v: Tensor, q: Tensor) -> Tensor:
    return torch.cat((s, v.flatten(1), q.flatten(1)), dim=1)


def _unpack(z: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    n, c = len(z), z.shape[1] // 9
    s, v, q = z.split((c, 3 * c, 5 * c), dim=1)
    return s, v.reshape(n, c, 3), q.reshape(n, c, 5)


def _quadrupole(unit: Tensor) -> Tensor:
    # Y_2 with normalization='norm', including a regular zero-vector limit.
    return math.sqrt(1.5) * strain_to_irreps(unit[..., :, None] * unit[..., None, :])[..., 1:]


def _cartesian_l2(cyclic: Tensor) -> Tensor:
    q = irreps_to_strain(F.pad(cyclic, (1, 0)))
    return strain_to_irreps(q[..., [2, 0, 1], :][..., [2, 0, 1]])[..., 1:]


def _norm(x: Tensor, eps: float = 1e-8) -> Tensor:
    return (x.square().sum(-1, keepdim=True) + eps**2).sqrt()


def _unit_scale(x: Tensor, floor: float) -> Tensor:
    return x * (x.square().mean(-1, keepdim=True) + floor**2).rsqrt()


def _natural(state: ElectroAtomicState, ell: int) -> Tensor:
    channels, _, _, sl = GROUPS[NATURAL_GROUP_FOR_ELL[ell]]
    return state.h_1[:, sl].reshape(len(state.z), channels, 2 * ell + 1)


def _forces(state: ElectroAtomicState) -> Tensor:
    return state.forces if state.forces is not None else torch.zeros_like(state.pos)


class TransitionProjector(nn.Module):
    """Trainable one-hop electro-atomic encoder on the oracle neighbor graph."""

    def __init__(self, channels: int = 32):
        super().__init__()
        c = self.channels = channels
        self.irreps = o3.Irreps(f"{c}x0e + {c}x1o + {c}x2e")
        self.embedding = nn.Embedding(100, 16)
        self.scalar = nn.Sequential(nn.Linear(64 + 42 + 3 + 16, c), nn.SiLU(), nn.Linear(c, c))
        self.polar = nn.Linear(20 + 6 + 3, c, bias=False)
        self.shear = nn.Linear(16 + 6, c, bias=False)
        self.radial = nn.Sequential(nn.Linear(8, c), nn.SiLU(), nn.Linear(c, 3 * c))
        self.gates = nn.Sequential(nn.Linear(4 * c, c), nn.SiLU(), nn.Linear(c, 3 * c))
        self.register_buffer("centers", torch.linspace(0, 1, 8))

    def forward(self, state: ElectroAtomicState) -> Tensor:
        n, c = len(state.z), self.channels
        rho = torch.cat((state.coeff, state.delta_coeff_scf), dim=1)
        power = torch.cat(
            [_norm(rho[:, :, angular_slice(ell)]).squeeze(-1) for ell in range(7)], dim=1
        )
        potential = torch.stack((state.charges, state.phi, state.k_tf.expand(n)), dim=1)
        s = self.scalar(
            torch.cat(
                (
                    state.s_1,
                    power.asinh(),
                    potential.asinh(),
                    self.embedding(state.z),
                ),
                dim=1,
            )
        )
        # PxD's rho and h_1 were formed from (y,z,x). Dipoles, fields,
        # Cartesian F and neighbor edges have already been converted by PxD.
        harmonic = torch.cat((_natural(state, 1), rho[:, :, 1:4]), dim=1)[..., [2, 0, 1]]
        vectors = torch.stack((state.dipoles_cart, state.field_cart, 0.1 * _forces(state)), dim=1)
        v = project_channels(self.polar, torch.cat((harmonic, vectors), dim=1))
        q = project_channels(
            self.shear,
            _cartesian_l2(
                torch.cat(
                    (_natural(state, 2), rho[:, :, 4:9]),
                    dim=1,
                )
            ),
        )

        # Scalar x Y_l messages, plus transport of neighbor polar and
        # quadrupolar features. The edge weight is C2 at the cutoff.
        i, j = state.edge_index
        r = _norm(state.edge_vec)
        direction = state.edge_vec / r
        t = (r / state.cutoff).clamp(max=1)
        weight = (1 - t).pow(3) * (1 + 3 * t + 6 * t.square())
        degree = s.new_ones(n, 1).index_add(0, i, weight)
        rbf = (-32 * (t - self.centers).square()).exp()
        w0, w1, w2 = (self.radial(rbf) * weight / degree[i]).chunk(3, dim=1)

        def aggregate(x: Tensor) -> Tensor:
            return x.new_zeros(n, c, x.shape[-1]).index_add(0, i, x)

        ms = s.new_zeros(n, c).index_add(0, i, w0 * s[j])
        mv = aggregate(w1[..., None] * (v[j] + s[j, :, None] * direction[:, None]))
        mq = aggregate(w2[..., None] * (q[j] + s[j, :, None] * _quadrupole(direction)[:, None]))
        ds, gv, gq = self.gates(
            torch.cat(
                (
                    s,
                    ms,
                    (v * mv).sum(-1),
                    (q * mq).sum(-1),
                ),
                dim=1,
            )
        ).chunk(3, dim=1)
        return _pack(
            s + ms + ds, v + gv.sigmoid()[..., None] * mv, q + gq.sigmoid()[..., None] * mq
        )


class IntentBuilder(nn.Module):
    """Embed aligned transport using nearly scale-free latent and geometric directions."""

    def __init__(self, channels: int):
        super().__init__()
        c = channels
        self.register_buffer("centers", torch.linspace(0, 2, 8))
        self.s = nn.Linear(c + 10, c, bias=False)
        self.v = nn.Linear(c + 1, c, bias=False)
        self.q = nn.Linear(c + 2, c, bias=False)

    def forward(self, z: Tensor, target_z: Tensor, alignment: Alignment) -> Tensor:
        d = alignment.displacement
        # A shared scale preserves collective relative amplitudes. The smooth
        # guards avoid singular derivatives at stationary / symmetry-fixed sites.
        scale = (d.square().sum(1).mean() + 1e-8).sqrt()
        ds, dv, dq = _unpack(_unit_scale(alignment.apply(target_z) - z, 1e-4))
        r = _norm(d, 1e-5)
        unit = d / (r.square() + (0.05 * scale).square()).sqrt()
        log_r = (r / scale).log1p()
        rbf = (-8 * (log_r - self.centers).square()).exp()
        strain = alignment.strain_irreps.expand(len(d), -1)
        s = self.s(torch.cat((ds, rbf, r.log1p(), strain[:, :1]), dim=1))
        v = project_channels(self.v, torch.cat((dv, unit[:, None]), dim=1))
        q = project_channels(
            self.q, torch.cat((dq, _quadrupole(unit)[:, None], strain[:, None, 1:]), dim=1)
        )
        return _pack(s, v, q)


def _cg_table() -> Tensor:
    """Fuse the 13 retained Wigner couplings into one small matrix."""
    paths = []
    for ell, parity in [(0, 1), (1, -1), (1, 1), (2, 1)]:
        for a in range(3):
            for b in range(3):
                if abs(a - b) <= ell <= a + b and (-1) ** (a + b) == parity:
                    block = torch.zeros(9, 9, 2 * ell + 1, dtype=torch.float64)
                    wigner = o3.wigner_3j(a, b, ell, dtype=torch.float64)
                    block[angular_slice(a), angular_slice(b)] = wigner * math.sqrt(2 * ell + 1)
                    paths.append(block)
    return torch.cat(paths, dim=2).flatten(0, 1)


class INTACTCoupler(nn.Module):
    """Factorized CG product of learned channels and gated four-slot mixing.

    All angular paths into 0e + 1o + 1e + 2e are retained. The axial 1e
    product enters through its squared norm so it cannot leak into a polar
    displacement, even under improper rotations.
    """

    def __init__(self, channels: int):
        super().__init__()
        c = self.channels = channels
        self.register_buffer("cg", _cg_table(), persistent=False)
        self.gates = nn.Sequential(nn.Linear(7 * c + 1, 2 * c), nn.SiLU(), nn.Linear(2 * c, 3 * c))
        self.vector = nn.Linear(6 * c + 1, c, bias=False)
        self.shear = nn.Linear(6 * c, c, bias=False)

    def _apply(self, fn, recurse: bool = True):
        # Recover angular accuracy after a float() -> double() round trip.
        old_dtype = self.cg.dtype
        super()._apply(fn, recurse=recurse)
        if old_dtype != self.cg.dtype and self.cg.dtype == torch.float64:
            self.cg = _cg_table().to(device=self.cg.device)
        return self

    def forward(self, z: Tensor, m: Tensor, history: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        s, v, q = _unpack(z)
        ms, mv, mq = _unpack(m)
        left = torch.cat((s[..., None], v, q), dim=2)
        right = torch.cat((ms[..., None], mv, mq), dim=2)
        product = (left.unsqueeze(-1) * right.unsqueeze(-2)).flatten(2) @ self.cg.to(z)
        n, c = len(z), self.channels
        ps, pv, pa, pq = product.split((3, 12, 6, 20), dim=-1)
        axial_power = pa.reshape(n, 2 * c, 3).square().sum(-1)
        features = torch.cat((s, ms, ps.flatten(1), axial_power, _norm(history) - 1e-8), dim=1)
        h, gv, gq = self.gates(features).chunk(3, dim=1)
        vec = torch.cat((v, mv, pv.reshape(n, 4 * c, 3), history[:, None]), dim=1)
        shear = torch.cat((q, mq, pq.reshape(n, 4 * c, 5)), dim=1)
        return (
            h,
            project_channels(self.vector, vec) * gv.sigmoid()[..., None],
            project_channels(self.shear, shear) * gq.sigmoid()[..., None],
        )


@dataclass(frozen=True)
class ChordCondition:
    """Global progress and a fixed, unoptimized midpoint force in the initial gauge."""

    chord: Tensor
    normal_force: Tensor
    index: int
    steps: int

    @classmethod
    def from_midpoint(cls, chord: Tensor, forces: Tensor, steps: int) -> ChordCondition:
        if steps < 2 or forces.shape != chord.shape:
            raise ValueError("Need at least two steps and one midpoint force per atom")
        axis = chord / chord.norm().clamp_min(1e-12)
        normal = forces - (forces * axis).sum() * axis
        return cls(chord, normal, 0, steps)


@dataclass(frozen=True)
class TransitionOutput:
    """A conditional velocity during CFM, or a sampled proposal at inference."""

    drift: Tensor
    displacement: Tensor
    strain_rate: Tensor
    committor: Tensor
    barrier: Tensor
    scalar: Tensor
    polar: Tensor
    alpha_force: Tensor


class IsomorphicIntentOperator(nn.Module):
    """Shared local/goal action model with deterministic and rectified-flow heads.

    Steps, trust radius and Gaussian standard deviation are in Å. The
    mobility alpha0 is in Å²/eV. Use the oracle dtype and device for this
    module, e.g. model.to(device=oracle.device, dtype=oracle.dtype).
    """

    def __init__(
        self,
        channels: int = 32,
        step_size: float = 0.15,
        max_step: float = 0.30,
        alpha0: float = 0.01,
        noise_scale: float = 0.10,
        chord_conditioned: bool = False,
    ):
        super().__init__()
        if not isinstance(channels, int) or channels <= 0:
            raise ValueError("channels must be a positive integer")
        if not all(0 < x < math.inf for x in (step_size, max_step, noise_scale)):
            raise ValueError("step_size, max_step and noise_scale must be finite and positive")
        if not 0 <= alpha0 < math.inf:
            raise ValueError("alpha0 must be finite and nonnegative")
        self.config = dict(
            channels=channels,
            step_size=step_size,
            max_step=max_step,
            alpha0=alpha0,
            noise_scale=noise_scale,
            chord_conditioned=chord_conditioned,
        )
        c = self.channels = channels
        self.step_size, self.max_step = step_size, max_step
        self.alpha0, self.noise_scale = alpha0, noise_scale
        self.projector = TransitionProjector(c)
        self.intent = IntentBuilder(c)
        self.coupler = INTACTCoupler(c)
        self.step_head = nn.Linear(c, 2)
        self.residual = nn.Linear(c, 1, bias=False)
        self.flow_shape = nn.Linear(c, 1, bias=False)
        self.flow_gate = nn.Sequential(nn.Linear(c + 4, c), nn.SiLU(), nn.Linear(c, 2))
        self.volume_head = nn.Linear(c, 1)
        self.shear_head = nn.Linear(c, 1, bias=False)
        self.landscape = nn.Sequential(nn.Linear(c + 1, c), nn.SiLU(), nn.Linear(c, 2))
        self.chord_conditioned = chord_conditioned
        if chord_conditioned:
            # Predict a positive site compliance from invariant features.
            self.compliance = nn.Sequential(nn.Linear(c + 3, c), nn.SiLU(), nn.Linear(c, 1))
            nn.init.zeros_(self.compliance[-1].weight)
            nn.init.constant_(self.compliance[-1].bias, -math.log(3))
        # Start from a bounded step along the reaction coordinate. Learned
        # transverse residuals and anisotropic flow can bend this starting path.
        nn.init.zeros_(self.step_head.weight)
        nn.init.zeros_(self.step_head.bias)

    def _chord_drift(
        self, d: Tensor, h: Tensor, residual: Tensor, condition: ChordCondition
    ) -> Tensor:
        """Advance one interval with a learned transverse response.

        For a fixed response b and no residual, d / remaining plus the
        correction below traces A + s(B-A) + sin²(πs)b. Both the response
        and the polar residual can change at each new electro-atomic state.
        """
        i, steps = condition.index, condition.steps
        left = steps - i
        chord, force = condition.chord, condition.normal_force
        scale = chord.norm().clamp_min(1e-8)
        inputs = torch.cat(
            (h, _norm(chord) / scale, _norm(force).asinh(), scale.expand(len(d), 1)), dim=1
        )
        bend = 0.16 * self.compliance(inputs).sigmoid() * force
        # Global clipping preserves the direction of the collective response.
        bend = bend / (1 + (bend.norm() / (0.28 * scale)).square()).sqrt()
        wave = math.sin(math.pi * (i + 1) / steps) ** 2
        wave -= (1 - 1 / left) * math.sin(math.pi * i / steps) ** 2
        residual = residual / (1 + residual.square().sum(dim=1, keepdim=True)).sqrt()
        return d / left + wave * bend + 0.3 * (scale / steps) * residual

    def _velocity(
        self,
        x: Tensor,
        tau: Tensor,
        mean: Tensor,
        h: Tensor,
        shape: Tensor,
        masses: Tensor,
    ) -> Tensor:
        # Analytic affine flow from a Gaussian to a narrower Gaussian plus
        # learned scalar and traceless tensor corrections. Q x permits a
        # transverse response even if all polar conditioning is collinear.
        r = (x - tau * mean) / self.noise_scale
        qr = (shape @ r[..., None]).squeeze(-1)
        invariants = torch.cat(
            (h, tau.expand(len(h), 1), _norm(r), _norm(qr), (r * qr).sum(-1, keepdim=True)), dim=1
        )
        a, b = self.flow_gate(invariants).chunk(2, dim=1)
        shrink = (0.25 * tau - (1 - tau)) / ((1 - tau).square() + 0.25 * tau.square())
        correction = (shrink + a) * r + b * qr
        return mean + self.noise_scale * remove_acoustic_translation(correction, masses)

    def forward(
        self,
        current: ElectroAtomicState,
        target: ElectroAtomicState,
        previous: Tensor | None = None,
        *,
        mode: str = "deterministic",
        flow_steps: int = 3,
        noise: Tensor | None = None,
        generator: torch.Generator | None = None,
        stop_grad: bool = False,
        alignment: Alignment | None = None,
        z_current: Tensor | None = None,
        z_target: Tensor | None = None,
        flow_state: Tensor | None = None,
        tau: Tensor | float | None = None,
        condition: ChordCondition | None = None,
    ) -> TransitionOutput:
        """Evaluate a crystal pair. Optional noise is an actual prior draw in Å.

        Passing flow_state and scalar tau returns the velocity at that
        interpolation point for CFM. Otherwise sample with Heun's method or
        take the one-step velocity from the zero prior. Cached projector
        outputs may be reused across branches or across a fixed-goal path.
        """
        if mode not in ("deterministic", "flow"):
            raise ValueError("mode must be deterministic or flow")
        if (flow_state is None) != (tau is None):
            raise ValueError("flow_state and tau must be supplied together")
        if mode == "flow" and (not isinstance(flow_steps, int) or flow_steps < 1):
            raise ValueError("flow_steps must be a positive integer")
        for name, frame in (("previous", previous), ("noise", noise), ("flow_state", flow_state)):
            if frame is not None and frame.shape != current.pos.shape:
                raise ValueError(f"{name} must be shaped (N, 3) in current site order")
        if tau is not None and not 0 <= tau <= 1:
            raise ValueError("tau must be a scalar in [0, 1]")
        if alignment is None:
            alignment = align_states(current, target)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not stop_grad):
            z = self.projector(current) if z_current is None else z_current
            goal = self.projector(target) if z_target is None else z_target
        if stop_grad:
            z, goal = z.detach(), goal.detach()
        d = alignment.displacement
        masses = current.masses
        m = self.intent(z, goal, alignment)
        history = torch.zeros_like(d) if previous is None else previous / self.step_size
        h, polar, shear = self.coupler(z, m, history)
        length, mobility = self.step_head(h).chunk(2, dim=-1)
        alpha = self.alpha0 * (2 * mobility.sigmoid())
        # Smooth L8 upper bound on the largest site norm. Scalar clipping
        # commutes with COM projection, unlike independent site clipping.
        distance2 = d.square().sum(dim=-1)
        direction = d / (distance2.pow(4).sum() + self.step_size**8).pow(1 / 8)
        residual = project_channels(self.residual, polar).squeeze(1)
        if condition is not None:
            if not self.chord_conditioned:
                raise ValueError("Midpoint conditioning was not enabled for this operator")
            mean = self._chord_drift(d, h, residual, condition)
        else:
            mean = self.step_size * (2 * length.sigmoid() * direction + residual)
        mean = remove_acoustic_translation(mean, masses)

        if flow_state is None and mode == "deterministic":
            drift = mean  # v(x=0, tau=0)
        else:
            shape = irreps_to_strain(
                F.pad(project_channels(self.flow_shape, shear).squeeze(1), (1, 0))
            )

            def velocity(x: Tensor, time: float | Tensor) -> Tensor:
                t = torch.as_tensor(time, dtype=d.dtype, device=d.device).reshape(())
                return self._velocity(x, t, mean, h, shape, masses)

            if flow_state is not None:
                drift = velocity(flow_state, tau)
            else:
                if noise is None:
                    noise = torch.randn(
                        d.shape, dtype=d.dtype, device=d.device, generator=generator
                    )
                    noise = noise * self.noise_scale
                drift = remove_acoustic_translation(noise, masses)
                dt = 1 / flow_steps
                for k in range(flow_steps):
                    v0 = velocity(drift, k * dt)
                    v1 = velocity(drift + dt * v0, (k + 1) * dt)
                    drift = drift + (dt / 2) * (v0 + v1)

        raw = remove_acoustic_translation(drift + alpha * _forces(current), masses)
        ratio2 = raw.square().sum(-1) / self.max_step**2
        step = raw / (1 + ratio2.pow(4).sum()).pow(1 / 8)
        rate = torch.cat(
            (self.volume_head(h).mean(0), project_channels(self.shear_head, shear).mean((0, 1)))
        )
        strain_rate = 0.01 * irreps_to_strain(rate)
        # Arrival at the aligned endpoint enforces q -> 1 and barrier -> 0.
        d2 = distance2.sum() + alignment.strain.square().sum()
        committor, barrier = self.read_landscape(h.mean(0), d2)
        return TransitionOutput(drift, step, strain_rate, committor, barrier, h, polar, alpha)

    def read_landscape(self, pooled: Tensor, d2: Tensor) -> tuple[Tensor, Tensor]:
        """Apply just the scalar heads to one or more pooled site representations."""
        features = torch.cat((pooled, d2.log1p().unsqueeze(-1)), dim=-1)
        log_scale, log_barrier = self.landscape(features).unbind(-1)
        committor = torch.sigmoid(log_scale - ((d2 + 1e-12) / 0.25).log())
        barrier = F.softplus(log_barrier) * d2 / (d2 + self.step_size**2)
        return committor, barrier
