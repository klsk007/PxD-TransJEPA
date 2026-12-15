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


@dataclass(frozen=True)
class CrystalBatch:
    """Reduction layout for concatenated, disconnected fixed-cell graphs.

    Each crystal has its own translation gauge, step bound and scalar heads.
    The mass fractions vanish on anchored crystals so only their mask acts.
    """

    index: Tensor
    counts: Tensor
    free: Tensor
    fractions: Tensor

    @classmethod
    def from_sizes(cls, sizes: list[int], masses: Tensor, free: Tensor) -> CrystalBatch:
        counts = torch.tensor(sizes, device=masses.device)
        index = torch.arange(len(sizes), device=masses.device).repeat_interleave(
            counts, output_size=len(masses)
        )
        total = masses.new_zeros(len(sizes)).index_add_(0, index, masses)
        fixed = counts.new_zeros(len(sizes)).index_add_(0, index, (~free).long())
        fractions = masses / total[index] * (fixed[index] == 0)
        return cls(index, counts, free, fractions)

    def sum(self, x: Tensor) -> Tensor:
        return x.new_zeros(len(self.counts), *x.shape[1:]).index_add_(0, self.index, x)

    def mean(self, x: Tensor) -> Tensor:
        return self.sum(x) / self.counts.reshape(-1, *([1] * (x.ndim - 1)))

    def project(self, x: Tensor) -> Tensor:
        com = self.sum(x * self.fractions[:, None])
        return (x - com[self.index]).masked_fill(~self.free[:, None], 0)


class _EquivariantHop(nn.Module):
    """A gated residual update of 0e, 1o and 2e on one neighbor shell.

    Only reduced channels travel along each periodic edge. Channel mixing
    and the wider nonlinear gate are evaluated once per site.
    """

    def __init__(self, channels: int):
        super().__init__()
        c, r = channels, max(8, channels // 4)
        self.sender = nn.Linear(c, r, bias=False)
        self.radial = nn.Sequential(nn.Linear(8, r), nn.SiLU(), nn.Linear(r, 3 * r))
        self.expand = nn.Linear(r, c, bias=False)
        self.mix_v = nn.Linear(c, c, bias=False)
        self.mix_q = nn.Linear(c, c, bias=False)
        self.gates = nn.Sequential(
            nn.LayerNorm(4 * c), nn.Linear(4 * c, 5 * c), nn.SiLU(), nn.Linear(5 * c, 3 * c)
        )

    def forward(self, s, v, q, i, j, kernel, rbf, direction, quad):
        w0, w1, w2 = (self.radial(rbf) * kernel).chunk(3, dim=1)
        # Channel-only linear maps commute with each irrep. The scalar
        # sender supplies the amplitudes for Y1 and Y2 on this edge.
        sent = project_channels(self.sender, torch.cat((s[..., None], v, q), dim=-1))
        s_j = sent[j, :, :1]
        msg = torch.cat(
            (
                w0[..., None] * s_j,
                w1[..., None] * (sent[j, :, 1:4] + s_j * direction[:, None]),
                w2[..., None] * (sent[j, :, 4:] + s_j * quad[:, None]),
            ),
            dim=-1,
        )
        received = sent.new_zeros(sent.shape).index_add_(0, i, msg)
        ms, mv, mq = project_channels(self.expand, received).split((1, 3, 5), dim=-1)
        ms = ms.squeeze(-1)
        mv = mv + project_channels(self.mix_v, v)
        mq = mq + project_channels(self.mix_q, q)
        invariants = torch.cat((s, ms, (v * mv).sum(-1), (q * mq).sum(-1)), dim=1)
        ds, gv, gq = self.gates(invariants).chunk(3, dim=1)
        return s + ms + ds, v + gv.sigmoid()[..., None] * mv, q + gq.sigmoid()[..., None] * mq


class TransitionProjector(nn.Module):
    """Trainable electro-atomic encoder on the frozen oracle neighbor graph."""

    def __init__(self, channels: int = 32, num_layers: int = 1):
        super().__init__()
        if not isinstance(num_layers, int) or num_layers < 1:
            raise ValueError("num_layers must be a positive integer")
        self.num_layers = num_layers
        c = self.channels = channels
        self.irreps = o3.Irreps(f"{c}x0e + {c}x1o + {c}x2e")
        self.embedding = nn.Embedding(100, 16)
        self.scalar = nn.Sequential(nn.Linear(64 + 42 + 3 + 16, c), nn.SiLU(), nn.Linear(c, c))
        self.polar = nn.Linear(20 + 6 + 3, c, bias=False)
        self.shear = nn.Linear(16 + 6, c, bias=False)
        if num_layers == 1:
            # Preserve legacy checkpoint keys, shapes and initialization order.
            self.radial = nn.Sequential(nn.Linear(8, c), nn.SiLU(), nn.Linear(c, 3 * c))
            self.gates = nn.Sequential(nn.Linear(4 * c, c), nn.SiLU(), nn.Linear(c, 3 * c))
        else:
            self.layers = nn.ModuleList(_EquivariantHop(c) for _ in range(num_layers))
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
        if self.num_layers > 1:
            # Bound large off-MEP field/force outliers without selecting axes.
            s = _unit_scale(s, 1.0)
            v = _unit_scale(v.flatten(1), 1.0).reshape_as(v)
            q = _unit_scale(q.flatten(1), 1.0).reshape_as(q)
            kernel = weight / degree[i].sqrt()
            quad = _quadrupole(direction)
            for layer in self.layers:
                s, v, q = layer(s, v, q, i, j, kernel, rbf, direction, quad)
            return _pack(s, v, q)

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

    def forward(
        self, z: Tensor, target_z: Tensor, alignment: Alignment, batch: CrystalBatch | None = None
    ) -> Tensor:
        d = alignment.displacement
        # A shared scale preserves collective relative amplitudes. The smooth
        # guards avoid singular derivatives at stationary / symmetry-fixed sites.
        d2 = d.square().sum(1)
        rms2 = d2.mean() if batch is None else batch.mean(d2)[batch.index, None]
        scale = (rms2 + 1e-8).sqrt()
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


class _GuideIntent(nn.Module):
    """Inject local IDPP direction, curvature and force into the shared intent."""

    def __init__(self, channels: int):
        super().__init__()
        self.scalar = nn.Sequential(
            nn.Linear(8, channels), nn.SiLU(), nn.Linear(channels, channels)
        )
        self.polar = nn.Linear(3, channels, bias=False)
        self.shear = nn.Linear(1, channels, bias=False)

    def forward(self, guide: Tensor, history: Tensor, force: Tensor, d: Tensor) -> Tensor:
        # Inputs are dimensionless. The smooth norms make the term continuous
        # at the initial image (no history) and on stationary sites.
        g, p, f, a = (x / _norm(x, 1.0) for x in (guide, history, force, d))
        lengths = torch.cat([_norm(x) for x in (guide, history, force, d)], dim=-1).log1p()
        dots = torch.stack([(g * x).sum(-1) for x in (p, f, a)] + [(p * f).sum(-1)], dim=-1)
        return _pack(
            self.scalar(torch.cat((lengths, dots), dim=-1)),
            project_channels(self.polar, torch.stack((g, p, f), dim=1)),
            project_channels(self.shear, _quadrupole(g)[:, None]),
        )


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
    def from_midpoint(
        cls, chord: Tensor, forces: Tensor, steps: int, free_mask: Tensor | None = None
    ) -> ChordCondition:
        if steps < 2 or forces.shape != chord.shape:
            raise ValueError("Need at least two steps and one midpoint force per atom")
        if free_mask is not None:
            fixed = ~free_mask[:, None]
            chord = chord.masked_fill(fixed, 0)
            forces = forces.masked_fill(fixed, 0)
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
        num_layers: int = 1,
        prior: str = "chord",
        parallel_denoise: bool = False,
    ):
        super().__init__()
        if not isinstance(channels, int) or channels <= 0:
            raise ValueError("channels must be a positive integer")
        if not all(0 < x < math.inf for x in (step_size, max_step, noise_scale)):
            raise ValueError("step_size, max_step and noise_scale must be finite and positive")
        if not 0 <= alpha0 < math.inf:
            raise ValueError("alpha0 must be finite and nonnegative")
        if prior not in ("chord", "idpp"):
            raise ValueError("prior must be 'chord' or 'idpp'")
        if prior == "idpp":
            if chord_conditioned:
                raise ValueError("IDPP is incompatible with a midpoint probe")
            max_step = max(1.5, max_step)
        if parallel_denoise and prior != "idpp":
            raise ValueError("Parallel denoising requires the IDPP prior")
        self.parallel_denoise = parallel_denoise
        self.prior = prior
        self.config = dict(
            channels=channels,
            step_size=step_size,
            max_step=max_step,
            alpha0=alpha0,
            noise_scale=noise_scale,
            chord_conditioned=chord_conditioned,
            num_layers=num_layers,
            prior=prior,
            parallel_denoise=parallel_denoise,
        )
        c = self.channels = channels
        self.step_size, self.max_step = step_size, max_step
        self.alpha0, self.noise_scale = alpha0, noise_scale
        self.projector = TransitionProjector(c, num_layers=num_layers)
        self.intent = IntentBuilder(c)
        self.coupler = INTACTCoupler(c)
        self.step_head = nn.Linear(c, 3 if prior == "idpp" else 2)
        self.residual = nn.Linear(c, 1, bias=False)
        self.flow_shape = nn.Linear(c, 1, bias=False)
        self.flow_gate = nn.Sequential(nn.Linear(c + 4, c), nn.SiLU(), nn.Linear(c, 2))
        self.volume_head = nn.Linear(c, 1)
        self.shear_head = nn.Linear(c, 1, bias=False)
        self.landscape = nn.Sequential(
            nn.Linear(c + (2 if prior == "idpp" else 1), c), nn.SiLU(), nn.Linear(c, 2)
        )
        if prior == "idpp":
            self.guide_intent = _GuideIntent(c)
            nn.init.zeros_(self.residual.weight)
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
        free_mask: Tensor | None = None,
        batch: CrystalBatch | None = None,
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
        correction = (
            remove_acoustic_translation(correction, masses, free_mask)
            if batch is None
            else batch.project(correction)
        )
        return mean + self.noise_scale * correction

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
        batch: CrystalBatch | None = None,
        guide: Tensor | None = None,
    ) -> TransitionOutput:
        """Evaluate a crystal pair. Optional noise is an actual prior draw in Å.

        Passing flow_state and scalar tau returns the velocity at that
        interpolation point for CFM. Otherwise sample with Heun's method or
        take the one-step velocity from the zero prior. Cached projector
        outputs may be reused across branches or across a fixed-goal path.

        With prior="idpp", guide is the MIC displacement from the current
        image to the next scaffold image in current site order. The deterministic
        displacement adds a learned correction, including the force term,
        to this guide. The force-free drift includes the guide as well.
        """
        if mode not in ("deterministic", "flow"):
            raise ValueError("mode must be deterministic or flow")
        if (flow_state is None) != (tau is None):
            raise ValueError("flow_state and tau must be supplied together")
        if mode == "flow" and (not isinstance(flow_steps, int) or flow_steps < 1):
            raise ValueError("flow_steps must be a positive integer")
        if (self.prior == "idpp") != (guide is not None):
            raise ValueError("Supply a guide exactly when prior='idpp'")
        for name, frame in (
            ("previous", previous),
            ("noise", noise),
            ("flow_state", flow_state),
            ("guide", guide),
        ):
            if frame is not None and frame.shape != current.pos.shape:
                raise ValueError(f"{name} must be shaped (N, 3) in current site order")
        if tau is not None and not 0 <= tau <= 1:
            raise ValueError("tau must be a scalar in [0, 1]")
        if batch is not None and (alignment is None or condition is not None):
            raise ValueError("Batches require prealigned fixed cells and no midpoint probe")
        if alignment is None:
            alignment = align_states(current, target)
        with torch.set_grad_enabled(torch.is_grad_enabled() and not stop_grad):
            z = self.projector(current) if z_current is None else z_current
            goal = self.projector(target) if z_target is None else z_target
        if stop_grad:
            z, goal = z.detach(), goal.detach()
        d = alignment.displacement
        masses = current.masses
        free_mask = current.free_mask
        m = self.intent(z, goal, alignment, batch)

        def project(x):
            if batch is None:
                return remove_acoustic_translation(x, masses, free_mask)
            return batch.project(x)

        def collective(x):
            return x.sum() if batch is None else batch.sum(x)[batch.index, None]

        history = torch.zeros_like(d) if previous is None else previous / self.step_size
        if free_mask is not None:
            # Frozen sites still contribute electronic and structural context.
            # Only the action variables are restricted to the free subspace.
            history = history.masked_fill(~free_mask[:, None], 0)
            if flow_state is not None:
                flow_state = flow_state.masked_fill(~free_mask[:, None], 0)
        force = _forces(current)
        if guide is not None:
            if free_mask is not None:
                guide = guide.masked_fill(~free_mask[:, None], 0)
                force = force.masked_fill(~free_mask[:, None], 0)
            m = m + self.guide_intent(guide / self.step_size, history, force, d / self.step_size)
        h, polar, shear = self.coupler(z, m, history)
        # Smooth L8 upper bound on the largest site norm. Scalar clipping
        # commutes with COM projection, unlike independent site clipping.
        distance2 = d.square().sum(dim=-1)
        residual = project_channels(self.residual, polar).squeeze(1)
        if guide is not None:
            # All three coefficients and the polar residual start exactly
            # at zero. Bound the mobility for very large off-MEP forces.
            length, memory, mobility = self.step_head(h).chunk(3, dim=-1)
            alpha = 4 * self.alpha0 * mobility.tanh() / _norm(force / 12, 1.0)
            along = guide / _norm(guide, self.step_size)
            incoming = history / _norm(history, 1.0)
            mean = self.step_size * (residual + length * along + memory * incoming)
        else:
            length, mobility = self.step_head(h).chunk(2, dim=-1)
            alpha = self.alpha0 * (2 * mobility.sigmoid())
            if condition is not None:
                if not self.chord_conditioned:
                    raise ValueError("Midpoint conditioning was not enabled for this operator")
                mean = self._chord_drift(d, h, residual, condition)
            else:
                direction = d / (collective(distance2.pow(4)) + self.step_size**8).pow(1 / 8)
                mean = self.step_size * (2 * length.sigmoid() * direction + residual)
        mean = project(mean)

        if flow_state is None and mode == "deterministic":
            drift = mean  # v(x=0, tau=0)
        else:
            shape = irreps_to_strain(
                F.pad(project_channels(self.flow_shape, shear).squeeze(1), (1, 0))
            )

            def velocity(x: Tensor, time: float | Tensor) -> Tensor:
                t = torch.as_tensor(time, dtype=d.dtype, device=d.device).reshape(())
                return self._velocity(x, t, mean, h, shape, masses, free_mask, batch)

            if flow_state is not None:
                drift = velocity(flow_state, tau)
            else:
                if noise is None:
                    noise = torch.randn(
                        d.shape, dtype=d.dtype, device=d.device, generator=generator
                    )
                    noise = noise * self.noise_scale
                drift = project(noise)
                dt = 1 / flow_steps
                for k in range(flow_steps):
                    v0 = velocity(drift, k * dt)
                    v1 = velocity(drift + dt * v0, (k + 1) * dt)
                    drift = drift + (dt / 2) * (v0 + v1)

        raw = project(drift + alpha * force)
        radius2 = self.max_step**2
        if guide is not None:
            # Scale only the correction. Clipping or COM-projecting the guide
            # would destroy exact identity for a long or translating scaffold.
            scale8 = collective(guide.square().sum(-1).pow(4)).squeeze(-1)
            radius2 = (2.5**8 * scale8).clamp_min(self.max_step**8).pow(0.25)
        ratio2 = raw.square().sum(-1) / radius2
        step = raw / (1 + collective(ratio2.pow(4))).pow(1 / 8)
        if guide is not None:
            drift, step = guide + drift, guide + step
        volume = self.volume_head(h)
        deviator = project_channels(self.shear_head, shear)
        if batch is None:
            rate = torch.cat((volume.mean(0), deviator.mean((0, 1))))
            pooled, distance = h.mean(0), distance2.sum()
        else:
            rate = batch.mean(torch.cat((volume, deviator.squeeze(1)), dim=1))
            pooled, distance = batch.mean(h), batch.sum(distance2)
        strain_rate = 0.01 * irreps_to_strain(rate)
        # Arrival at the aligned endpoint enforces q -> 1 and barrier -> 0.
        d2 = distance + alignment.strain.square().sum()
        delta_energy = None
        if guide is not None:
            # Focus the pooled representation on moving sites. Fixed slab
            # layers still influence the latent state through the graph.
            weights = distance2 + 1e-4
            if free_mask is not None:
                weights = weights.masked_fill(~free_mask, 0)
            total = weights.sum() if batch is None else batch.sum(weights)
            features = h * weights[:, None]
            numerator = features.sum(0) if batch is None else batch.sum(features)
            pooled = numerator / total.clamp_min(1e-8).unsqueeze(-1)
            delta_energy = target.energy - current.energy
        committor, barrier = self.read_landscape(pooled, d2, delta_energy)
        return TransitionOutput(drift, step, strain_rate, committor, barrier, h, polar, alpha)

    def read_landscape(
        self, pooled: Tensor, d2: Tensor, delta_energy: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        """Apply just the scalar heads to one or more pooled site representations."""
        features = torch.cat((pooled, d2.log1p().unsqueeze(-1)), dim=-1)
        if self.prior == "idpp":
            if delta_energy is None:
                raise ValueError("IDPP scalar readout requires an oracle energy difference")
            features = torch.cat((features, delta_energy.asinh().unsqueeze(-1)), dim=-1)
        log_scale, log_barrier = self.landscape(features).unbind(-1)
        committor = torch.sigmoid(log_scale - ((d2 + 1e-12) / 0.25).log())
        barrier = F.softplus(log_barrier) * d2 / (d2 + self.step_size**2)
        return committor, barrier
