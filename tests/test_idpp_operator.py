"""High-capacity IDPP action, symmetry, locality and checkpoint contracts."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.constraints import FixAtoms
from scipy.spatial.transform import Rotation

from pxd_trans_jepa import (
    Alignment,
    FrozenPxDOracle,
    IsomorphicIntentOperator,
    TransitionProjector,
    align_states,
)
from pxd_trans_jepa._idpp import _interpolate
from pxd_trans_jepa.alignment import irreps_to_strain, minimum_image_displacement
from pxd_trans_jepa.intent_operator import CrystalBatch, _unpack
from pxd_trans_jepa.trainer import _pack


@pytest.fixture(scope="module")
def slab():
    first = Atoms(
        "Li3H",
        positions=[[0.2, 0.12, 0.3], [1.74, 0.33, 0.36], [0.43, 0.62, 1.82], [1, 0.83, 3]],
        cell=[[5.4, 0.4, 0], [0, 5.6, 0.1], [0, 0, 7.7]],
        pbc=True,
        constraint=FixAtoms(indices=[0]),
    )
    last = first.copy()
    last.positions[1:] += [[0.04, -0.06, 0], [-0.13, 0.02, 0.17], [-1.73, 0.2, -0.6]]
    oracle = FrozenPxDOracle.standalone(cutoff=3.3, g_cutoff=3.0, flow_steps=1, flow_solver="euler")
    return oracle, first, last


def _model():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(311)
        return IsomorphicIntentOperator(channels=96, num_layers=2, prior="idpp").double()


def test_two_hop_receptive_field_and_old_checkpoint(slab):
    oracle, first, _ = slab
    # Restrict to 0 <- 1 <- 2. Site 0 cannot see a change in site 2
    # through the electronic-state input alone.
    now = replace(
        oracle(first),
        edge_index=torch.tensor([[0, 1], [1, 2]]),
        edge_vec=torch.tensor(np.diff(first.positions[:3], axis=0)),
    )
    modified = now.s_1.clone()
    modified[2] += 1
    other = replace(now, s_1=modified)
    model = _model()
    assert 1_000_000 < sum(p.numel() for p in model.parameters()) < 2_000_000
    path = Path(__file__).resolve().parents[1] / "checkpoints" / "PxD-TransJEPA-HydOOD-v0.2.0.pt"
    saved = torch.load(path, map_location="cpu", weights_only=True)
    old = IsomorphicIntentOperator(**saved["config"]).double()
    old.load_state_dict(saved["state_dict"], strict=True)
    assert old.prior == "chord" and old.projector.num_layers == 1
    assert torch.equal(old.projector(now)[0], old.projector(other)[0])
    assert (model.projector(now)[0] - model.projector(other)[0]).norm() > 1e-8
    with pytest.raises(ValueError, match="num_layers"):
        TransitionProjector(num_layers=0)
    with pytest.raises(ValueError, match="prior"):
        IsomorphicIntentOperator(prior="linear")
    with pytest.raises(ValueError, match="guide"):
        model(now, other)


def test_zero_init_exact_even_for_long_steps_and_learnable_force(slab):
    oracle, a, b = slab
    now, end = oracle(a), oracle(b)
    model = _model()
    assert model.max_step >= 1.5
    guide = torch.zeros_like(now.pos)
    guide[-1, 0] = 2.45
    guide[0, 1] = 123.0  # never allowed to move the substrate
    expected = guide.clone()
    expected[0] = 0
    out = model(now, end, guide=guide)
    assert torch.equal(out.drift, expected)
    assert torch.equal(out.displacement, expected)
    assert not out.alpha_force.any()
    # One real gradient step along a small, known force-dependent correction.
    target = expected + now.forces.masked_fill(~now.free_mask[:, None], 0) * 0.01
    loss = (out.displacement - target).square().sum()
    loss.backward()
    assert model.step_head.bias.grad[-1].abs() > 0 and model.residual.weight.grad.norm() > 0
    torch.optim.SGD(model.parameters(), lr=0.01).step()
    after = model(now, end, guide=guide)
    assert not after.displacement[0].any()
    assert (after.displacement - target).square().sum() < loss
    assert after.alpha_force.abs().max() > 0


def test_packed_radius_and_action_match_separate_crystals(slab):
    oracle, a, b = slab
    pairs = [(oracle(a), oracle(b)), (oracle(a[1:]), oracle(b[1:]))]
    model = _model()
    # Force the residual into the trust-radius regime for two disparate
    # guides. The first graph is anchored, the second is all-free.
    with torch.no_grad():
        model.step_head.bias.copy_(torch.tensor([35.0, 0.0, 0.8]))
    d = [align_states(x, y).displacement for x, y in pairs]
    guides = [2 * d[0], 0.12 * d[1]]
    single = [model(x, y, guide=g) for (x, y), g in zip(pairs, guides)]
    left, right = (_pack(s, torch.device("cpu")) for s in zip(*pairs))
    layout = CrystalBatch.from_sizes([len(a), len(a) - 1], left.masses, left.free_mask)
    align = Alignment(torch.cat(d), left.pos.new_zeros(3, 3), torch.arange(len(left.pos)))
    joint = model(left, right, guide=torch.cat(guides), batch=layout, alignment=align)
    for name in ("displacement", "drift", "alpha_force", "polar", "scalar"):
        expected = torch.cat([getattr(pred, name) for pred in single])
        torch.testing.assert_close(getattr(joint, name), expected, rtol=0, atol=1e-10)
    for name in ("barrier", "committor", "strain_rate"):
        expected = torch.stack([getattr(pred, name) for pred in single])
        torch.testing.assert_close(getattr(joint, name), expected, rtol=0, atol=1e-10)
    assert (single[0].displacement - guides[0]).norm(dim=1).max() > model.max_step
    assert (single[1].displacement - guides[1]).norm(dim=1).max() <= model.max_step


def test_extreme_off_path_force_stays_finite_in_float32(slab):
    oracle, a, b = slab
    model = _model().float()

    def cast(state):
        return replace(
            state,
            **{
                k: x.float()
                for k, x in vars(state).items()
                if isinstance(x, torch.Tensor) and x.is_floating_point()
            },
        )

    now, end = cast(oracle(a)), cast(oracle(b))
    force = now.forces.clone()
    force[-1] = force.new_tensor([1e7, -1e7, 0])
    now = replace(now, forces=force, energy=now.energy + 1e6)
    with torch.no_grad():
        model.step_head.bias[-1] = 1
        model.residual.weight.fill_(0.01)
    guide = (end.pos - now.pos) / 4
    out = model(now, end, guide=guide)
    assert all(torch.isfinite(x).all() for x in vars(out).values())
    assert (out.alpha_force * force).norm(dim=1).max() <= 48 * model.alpha0
    (out.displacement.square().mean() + out.barrier).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize("sign", [1.0, -1.0])
@torch.no_grad()
def test_nonzero_idpp_action_and_both_hops_under_o3_permutation_and_wraps(slab, sign):
    oracle, first, last = slab
    model = _model()
    # Exercise both learned terms. A zero residual would trivially transform.
    rng = torch.Generator().manual_seed(319)
    model.step_head.weight.normal_(std=0.03, generator=rng)
    model.residual.weight.normal_(std=0.05, generator=rng)
    model.step_head.bias[-1] = 0.1
    rotation = sign * Rotation.from_rotvec([0.32, -0.61, 0.73]).as_matrix()
    r = torch.as_tensor(rotation)
    order, goal_order = [2, 3, 0, 1], [1, 2, 0, 3]

    def transform(a, indices, direction):
        other = a[indices]
        shifts = np.array([[1, 0, 0], [0, -1, 0], [-1, 0, 1], [1, 1, 0]])
        other.positions[:] = (other.positions + direction * shifts @ a.cell.array) @ rotation.T
        other.cell = a.cell.array @ rotation.T
        return other

    def features(state):
        s, v, q = _unpack(model.projector(state))
        return s, v, irreps_to_strain(torch.nn.functional.pad(q, (1, 0)))

    def check(actual, expected):
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-10)

    scaffold, _ = _interpolate(first, last, 4, idpp=True)
    x, y = scaffold[1:3]
    a, b = oracle(x), oracle(last)
    left = oracle(transform(x, order, 1))
    right = oracle(transform(last, goal_order, -1))
    s, v, q = features(a)
    ss, vv, qq = features(left)
    check(ss, s[order])
    check(vv, v[order] @ r.T)
    check(qq, r @ q[order] @ r.T)
    guide = torch.from_numpy(y.positions - x.positions)
    prev = torch.from_numpy(x.positions - first.positions)
    shifted = torch.from_numpy(transform(y, order, -1).positions)
    other_guide = minimum_image_displacement(shifted, left.pos, left.cell)
    check(other_guide, guide[order] @ r.T)
    out = model(a, b, prev, guide=guide)
    other = model(left, right, prev[order] @ r.T, guide=other_guide)
    assert (out.displacement - guide).norm() > 1e-6
    assert (out.displacement - out.drift).norm() > 1e-8
    assert not out.displacement[0].any() and not other.displacement[2].any()
    for field in ("displacement", "drift", "polar"):
        check(getattr(other, field), getattr(out, field)[order] @ r.T)
    check(other.scalar, out.scalar[order])
    check(other.alpha_force, out.alpha_force[order])
    check(other.strain_rate, r @ out.strain_rate @ r.T)
    check(other.committor, out.committor)
    check(other.barrier, out.barrier)
