"""End-to-end representation laws and gradient routes on a true SCF crystal."""

import hashlib
from dataclasses import replace

import numpy as np
import pytest
import torch
from ase import Atoms
from pxd_world import VariationalSCFConfig
from scipy.spatial.transform import Rotation

from pxd_trans_jepa.alignment import align_states, irreps_to_strain, remove_acoustic_translation
from pxd_trans_jepa.intent_operator import IsomorphicIntentOperator
from pxd_trans_jepa.oracle import FrozenPxDOracle
from pxd_trans_jepa.rollout import rollout_transition_path
from pxd_trans_jepa.trainer import TransJEPATrainer


def _crystal_pair():
    a = Atoms(
        "LiH2",
        cell=[[4.5, 0.3, 0.1], [0, 4.7, 0.15], [0, 0, 4.8]],
        pbc=True,
        positions=[[0, 0, 0], [1.4, 0.3, 0], [0.2, -1.3, 0.8]],
    )
    b = a.copy()
    b.positions += [[-0.02, 0.03, 0.01], [0.18, -0.31, 0.26], [0.04, 0.21, -0.13]]
    return a, b


def _models(dtype):
    oracle = FrozenPxDOracle.standalone(
        dtype=dtype,
        flow_steps=1,
        flow_solver="euler",
        cutoff=3.3,
        g_cutoff=3.0,
        scf_config=VariationalSCFConfig(drive_init_scale=0.1),
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(71)
        model = IsomorphicIntentOperator(channels=8)
    return oracle, model.double() if dtype == torch.float64 else model.float()


def _transform(atoms, rotation, order, sign):
    other = atoms[order]
    shifts = np.array([[1, -1, 0], [0, 1, -1], [-1, 0, 1]])
    other.positions[:] = (other.positions + sign * shifts @ atoms.cell.array) @ rotation.T
    other.set_cell(atoms.cell.array @ rotation.T)
    return other


@pytest.mark.parametrize("dtype,atol", [(torch.float64, 1e-10), (torch.float32, 1e-5)])
@torch.no_grad()
def test_periodic_oracle_projector_and_both_heads(dtype, atol):
    oracle, model = _models(dtype)
    a, b = _crystal_pair()
    b.set_cell(b.cell.array @ [[1.02, 0.02, 0], [0.02, 1, 0.03], [0, 0.03, 0.98]], scale_atoms=True)
    now, goal = oracle(a), oracle(b)
    prev = now.pos.new_tensor([[0.02, 0, 0], [-0.03, 0.01, -0.01], [0.04, -0.02, 0]])
    generator = torch.Generator().manual_seed(911)
    noise = torch.randn(now.pos.shape, generator=generator, dtype=dtype) * model.noise_scale

    def check(actual, expected):
        torch.testing.assert_close(actual, expected, atol=atol, rtol=0)

    def features(state):
        # Use the Cartesian tensor law instead of Euler angles for a strict
        # double-precision check of e3nn's five magnetic components.
        c = model.channels
        scalar, vector, shear = model.projector(state).split((c, 3 * c, 5 * c), dim=1)
        tensor = irreps_to_strain(torch.nn.functional.pad(shear.reshape(-1, c, 5), (1, 0)))
        return scalar, vector.reshape(-1, c, 3), tensor

    assert now.delta_coeff_scf.norm() > 1e-5
    assert now.forces.norm() > 1e-4
    s, v, q = features(now)
    arrived = model(now, now)
    assert 1 - 1e-9 < float(arrived.committor) <= 1
    assert 0 <= float(arrived.barrier) < atol
    order, destination_order = [2, 0, 1], [1, 2, 0]
    for rotation in (Rotation.from_rotvec([0.42, -0.31, 1.73]).as_matrix(), -np.eye(3)):
        left = oracle(_transform(a, rotation, order, 1))
        right = oracle(_transform(b, rotation, destination_order, -1))
        r = torch.tensor(rotation, dtype=dtype)
        check(left.energy, now.energy)
        check(left.forces, now.forces[order] @ r.T)
        check(left.dipoles_cart, now.dipoles_cart[order] @ r.T)
        for key in ("coeff", "delta_coeff_scf"):
            cyclic = getattr(now, key)[order, :, 1:4]
            check(getattr(left, key)[:, :, [3, 1, 2]], cyclic[..., [2, 0, 1]] @ r.T)
        ss, vv, qq = features(left)
        check(ss, s[order])
        check(vv, v[order] @ r.T)
        check(qq, r @ q[order] @ r.T)

        for mode in ("deterministic", "flow"):
            out = model(now, goal, prev, mode=mode, noise=noise)
            other = model(left, right, prev[order] @ r.T, mode=mode, noise=noise[order] @ r.T)
            assert out.drift.norm() > 1e-4 and out.strain_rate.norm() > 1e-7
            assert out.displacement.norm(dim=1).max() <= model.max_step
            assert 0 < out.committor < 1 and out.barrier > 0
            check(other.drift, out.drift[order] @ r.T)
            check(other.displacement, out.displacement[order] @ r.T)
            check(other.scalar, out.scalar[order])
            check(other.polar, out.polar[order] @ r.T)
            check(other.strain_rate, r @ out.strain_rate @ r.T)
            check(other.strain_rate, other.strain_rate.T)
            check(other.committor, out.committor)
            check(other.barrier, out.barrier)
            for motion in (other.drift, other.displacement):
                check(left.masses @ motion, motion.new_zeros(3))


def _fingerprint(oracle):
    """Include parameters and persistent buffers, including any running stats."""
    digest = hashlib.sha256()
    for name, value in oracle.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    assert all(not p.requires_grad and p.grad is None for p in oracle.parameters())
    assert not any(m.training for m in oracle.modules())
    return digest.digest()


@torch.no_grad()
def test_variable_cell_rollout_preserves_site_identity_for_precursors():
    oracle, model = _models(torch.float64)
    a, b = _crystal_pair()
    b.set_cell(b.cell.array @ np.diag([1.03, 0.96, 1.02]), scale_atoms=True)
    b.positions[1] += b.cell[2]
    b = b[[2, 0, 1]]
    result = rollout_transition_path(model, oracle, a, b, max_steps=3)
    assert result.n_oracle_calls == 4
    assert len(result.images) == len(result.multipole_changes) == 4
    assert np.array_equal(result.images[-1].numbers, a.numbers)
    np.testing.assert_allclose(result.images[-1].cell, b.cell, atol=1e-13)
    assert align_states(result.images[-1], b).displacement.norm() < 1e-12
    change = b.cell.array - a.cell.array
    for i, frame in enumerate(result.images):
        projected = ((frame.cell.array - a.cell.array) * change).sum() / (change**2).sum()
        assert projected == pytest.approx(i / 3, abs=1e-12)
    # Independent SCF in original site order tests the final permutation.
    coeff = torch.stack([oracle(im).coeff for im in result.images])
    torch.testing.assert_close(
        coeff.diff(dim=0).flatten(1).norm(dim=1),
        coeff.new_tensor(result.multipole_changes[1:]),
        rtol=0,
        atol=1e-11,
    )


def _has_gradient(module):
    return any(p.grad is not None and p.grad.abs().max() > 0 for p in module.parameters())


@torch.no_grad()
def test_collinear_intent_scale_quotient():
    # Probe a ray in the joint latent and displacement space. The scalar
    # log-distance is allowed to distinguish the two horizons.
    oracle, model = _models(torch.float64)
    a, b = _crystal_pair()
    a, b = oracle(a), oracle(b)
    z, target = model.projector(a), model.projector(b)
    alignment = align_states(a, b)
    assert torch.equal(alignment.permutation, torch.arange(len(a.z)))
    distant = model.intent(z, target, alignment)
    local = model.intent(
        z, z + (target - z) / 25, replace(alignment, displacement=alignment.displacement / 25)
    )
    n, c = len(z), model.channels
    for offset, width in ((c, 3), (4 * c, 5)):
        x = local[:, offset : offset + width * c].reshape(n, -1)
        y = distant[:, offset : offset + width * c].reshape(n, -1)
        assert torch.nn.functional.cosine_similarity(x, y).min() > 0.999


def test_asymmetric_flow_pair_and_frozen_implicit_mep_step():
    oracle, model = _models(torch.float64)
    trainer = TransJEPATrainer(model, oracle)
    frozen = _fingerprint(oracle)
    trainer.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    a, b = _crystal_pair()
    mid = a.copy()
    mid.positions[:] += 0.1 * (b.positions - a.positions)
    states = trainer.encode_trajectory([a, mid, b])
    now, near, goal = states
    noise = now.pos.new_tensor([[0.02, 0, -0.1], [-0.06, 0.03, 0], [0, 0.13, 0.02]])
    calls, projections = [], {}

    def capture(_module, _args, kwargs, output):
        calls.append((kwargs, output))

    def capture_projection(_module, args, output):
        projections[id(args[0])] = output

    handle = model.register_forward_hook(capture, with_kwargs=True)
    projector_handle = model.projector.register_forward_hook(capture_projection)
    try:
        losses = trainer.stage1_loss(states, noise=noise, tau=0.36)
    finally:
        handle.remove()
        projector_handle.remove()
    (local, teacher), (distant, student) = calls
    assert local["z_current"].requires_grad
    assert distant["stop_grad"] and not distant["z_current"].requires_grad
    local_grads = torch.autograd.grad(
        losses["local"], (projections[id(now)], projections[id(near)]), retain_graph=True
    )
    assert all(g.norm() > 0 for g in local_grads)
    prior = remove_acoustic_translation(noise, now.masses)
    truth = remove_acoustic_translation(
        align_states(now, near).displacement - model.alpha0 * now.forces, now.masses
    )
    for branch in (local, distant):
        assert branch["tau"].item() == 0.36
        torch.testing.assert_close(
            branch["flow_state"], torch.lerp(prior, truth, 0.36), rtol=0, atol=1e-14
        )
    for name, prediction in (("local", teacher), ("goal", student)):
        expected = (prediction.drift - (truth - prior)).square().mean()
        torch.testing.assert_close(losses[name], expected, rtol=0, atol=1e-14)
    torch.testing.assert_close(losses["quotient"], (teacher.drift - student.drift).square().mean())
    for name in ("local", "goal", "quotient"):
        optimizer.zero_grad(set_to_none=True)
        losses[name].backward(retain_graph=True)
        assert _has_gradient(model.projector) == (name == "local")
        assert _has_gradient(model.coupler) and _has_gradient(model.flow_gate)
    optimizer.zero_grad(set_to_none=True)
    losses["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    optimizer.step()
    assert _fingerprint(oracle) == frozen

    # One interior image makes normal² + parallel² exactly ||F||². With
    # springs and arrival disabled *all* sensitivity must come through the
    # relaxed force Jacobian. Compare it with re-solving displaced SCF roots.
    def objective():
        return trainer.variational_mep_loss(
            now, goal, steps=2, spring_weight=0, arrival_weight=0, climb_weight=1
        )

    optimizer.zero_grad(set_to_none=True)
    physical = objective()
    assert physical["normal"] > 0 and physical["climb"] > 0
    physical["loss"].backward()
    assert _has_gradient(model.projector) and _has_gradient(model.coupler)
    weight = model.residual.weight
    gradient = weight.grad.clone()
    assert gradient.norm() > 1e-7
    direction = gradient / gradient.norm()
    original, eps = weight.detach().clone(), 1e-4
    values = []
    for sign in (-1, 1):
        with torch.no_grad():
            weight.copy_(original + sign * eps * direction)
        values.append(objective()["loss"].detach())
    with torch.no_grad():
        weight.copy_(original)
    fd = (values[1] - values[0]) / (2 * eps)
    torch.testing.assert_close(fd, gradient.norm(), rtol=1e-5, atol=1e-10)
    optimizer.step()
    assert not torch.equal(weight, original)
    assert _fingerprint(oracle) == frozen
