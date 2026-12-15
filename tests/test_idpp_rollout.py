"""Exercise the two-hop prior and endpoint-only generator together."""

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.constraints import FixAtoms
from scipy.spatial.transform import Rotation

from pxd_trans_jepa import FrozenPxDOracle, IsomorphicIntentOperator, rollout_transition_path
from pxd_trans_jepa._idpp import _interpolate
from pxd_trans_jepa.alignment import free_mask_from_atoms
from pxd_trans_jepa.trainer import variational_mep_loss


def pair():
    first = Atoms(
        "LiOH",
        positions=[[0.3, 0.2, 0.3], [2.1, 1.3, 0.5], [0.8, 2.2, 0.6]],
        cell=[[8, 0, 0], [1.2, 7.7, 0], [-0.6, 0.2, 8.2]],
        pbc=True,
        constraint=FixAtoms(indices=[0, 1]),
    )
    last = first.copy()
    last.positions[2] += [2.7, 0.12, 0]
    return first, last


@pytest.fixture(scope="module")
def oracle():
    return FrozenPxDOracle.standalone(cutoff=3.3, g_cutoff=3.0, flow_steps=1, flow_solver="euler")


def operator():
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(33)
        return IsomorphicIntentOperator(channels=96, num_layers=2, prior="idpp").double()


def test_exact_curved_idpp_and_calls(oracle):
    model = operator()
    a, b = pair()
    before = oracle.force_calls
    baseline, meta = _interpolate(a, b, 4, idpp=True)
    assert meta["idpp_steps"] > 0 and oracle.force_calls == before
    path = rollout_transition_path(model, oracle, a, b, max_steps=4, prealigned=True)
    assert path.n_oracle_calls == oracle.force_calls - before == 5
    for im, ref in zip(path.images, baseline, strict=True):
        np.testing.assert_array_equal(im.positions, ref.positions)
        np.testing.assert_array_equal(im.positions[:2], a.positions[:2])
    assert np.linalg.norm(path.images[2].positions - (a.positions + b.positions) / 2) > 0.1


@pytest.mark.parametrize("sign", [1, -1])
def test_nonzero_idpp_rollout_commutes_with_orthogonal_maps_wraps_and_reordering(oracle, sign):
    a, b = pair()
    model = operator()
    with torch.no_grad():
        model.step_head.bias.copy_(torch.tensor([0.03, -0.02, 0.12]))
        model.residual.weight.fill_(0.002)
    base = rollout_transition_path(model, oracle, a, b, max_steps=4)
    q = sign * Rotation.from_rotvec([0.32, 1.23, -0.51]).as_matrix()
    order = [2, 0, 1]
    wrap = np.array([[0, 0, 1], [-1, 0, 0], [1, -1, 0]]) @ a.cell.array

    def transform(im, offset):
        im = im.copy()
        im.positions[:] = (im.positions + offset) @ q
        im.cell = im.cell.array @ q
        return im[order]

    actual = rollout_transition_path(model, oracle, transform(a, wrap), transform(b, -wrap), 4)
    for left, right in zip(base.images, actual.images, strict=True):
        np.testing.assert_allclose(
            right.positions, transform(left, wrap).positions, atol=1e-10, rtol=0
        )
        assert free_mask_from_atoms(right).tolist() == [True, False, False]
    np.testing.assert_allclose(actual.energies_eV, base.energies_eV, atol=1e-10, rtol=0)
    assert actual.predicted_barrier_eV == pytest.approx(base.predicted_barrier_eV, abs=1e-10)


def test_idpp_operator_retains_stage_two_gradients(oracle):
    model = operator()
    a, b = pair()
    loss = variational_mep_loss(model, oracle, a, b, steps=3, prealigned=True)["loss"]
    loss.backward()
    grad = model.residual.weight.grad
    assert torch.isfinite(grad).all() and grad.norm() > 0
    b.cell[0, 0] += 0.25
    with pytest.raises(ValueError, match="fixed cell"):
        rollout_transition_path(model, oracle, a, b, max_steps=4)


def test_parallel_idpp_proposal_and_independent_scoring(oracle):
    a, b = pair()
    model = IsomorphicIntentOperator(
        channels=96, num_layers=2, prior="idpp", parallel_denoise=True
    ).double()
    seed, _ = _interpolate(a, b, 4, idpp=True)
    before = oracle.force_calls
    path = rollout_transition_path(model, oracle, a, b, max_steps=4, prealigned=True)
    assert path.proposal_calls == 5
    assert 0 < path.proposal_ms < path.wall_time_ms
    assert path.n_oracle_calls == oracle.force_calls - before == 8
    for im, ref in zip(path.images, seed, strict=True):
        np.testing.assert_array_equal(im.positions, ref.positions)
    with torch.no_grad():
        model.step_head.bias[2] = 0.12
    bent = rollout_transition_path(model, oracle, a, b, max_steps=4, prealigned=True)
    assert np.linalg.norm(bent.images[2].positions - seed[2].positions) > 1e-8
    for im in bent.images:
        np.testing.assert_array_equal(im.positions[:2], a.positions[:2])
    assert abs(float(oracle(bent.images[2]).energy) - bent.energies_eV[2]) < 1e-12
