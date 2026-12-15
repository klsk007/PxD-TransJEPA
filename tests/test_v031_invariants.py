"""Nonzero parallel IDPP inference must match training in either orientation."""

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.constraints import FixAtoms
from scipy.spatial.transform import Rotation

from benchmarks.public_neb_zero_dft.pipeline import RolloutOracle
from pxd_trans_jepa import FrozenPxDOracle, IsomorphicIntentOperator, rollout_transition_path
from pxd_trans_jepa._idpp import _interpolate
from pxd_trans_jepa.trainer import CachedBand, GuidedBand, GuidedBatch


@pytest.fixture(scope="module")
def slab():
    a = Atoms(
        "LiOH2",
        positions=[[0.3, 0.2, 0.3], [2.1, 1.3, 0.5], [0.8, 2.2, 0.6], [4.8, 2.7, 1.5]],
        cell=[[8, 0, 0], [1.2, 7.7, 0], [-0.6, 0.2, 8.2]],
        pbc=True,
        constraint=FixAtoms(indices=[0, 1]),
    )
    b = a.copy()
    b.positions[2:] += [[2.7, 0.12, 0], [0.15, 0.2, -0.1]]
    oracle = RolloutOracle(
        FrozenPxDOracle.standalone(width=8, flow_channels=4, flow_steps=1, cutoff=3.4, g_cutoff=3.0)
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(533)
        model = IsomorphicIntentOperator(
            channels=96, num_layers=2, prior="idpp", parallel_denoise=True
        ).double()
        model.step_head.weight.normal_(std=0.03)
        model.residual.weight.normal_(std=0.04)
        model.step_head.bias[2] = 0.2
        path = rollout_transition_path(model, oracle, a, b, 4, prealigned=True)
    return a, b, oracle, model, path


@torch.no_grad()
def test_packed_bidirectional_denoising_matches_deployed_operator(slab):
    a, b, oracle, model, path = slab
    # Use separate geometries for the supervised reference and the prior, so
    # a mistaken gather of the reference's latent features becomes observable.
    reference, _ = _interpolate(a, b, 4, idpp=False)
    seed, _ = _interpolate(a, b, 4, idpp=True)
    scaffold = torch.from_numpy(np.stack([im.positions for im in seed]))
    cached = CachedBand.from_states(oracle.extract_graphs(reference), torch.arange(5.0))
    band = GuidedBand.from_band(cached, scaffold, oracle.extract_graphs(seed[1:-1]))
    packed = GuidedBatch.pack([band], torch.device("cpu"), epoch=0, parallel_denoise=True)
    _, prediction = packed.predict(model)
    assert float(prediction.barrier[0]) == pytest.approx(path.predicted_barrier_eV, abs=1e-12)
    residual = prediction.displacement[packed.same_image[packed.batch.index]]
    forward, reverse = residual.reshape(3, 2, len(a), 3).unbind(dim=1)
    assert (forward - reverse).norm() > 1e-6
    expected = scaffold[1:-1] + (forward + reverse) / 2
    actual = torch.from_numpy(np.stack([im.positions for im in path.images[1:-1]]))
    assert (actual - scaffold[1:-1]).norm() > 1e-6
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-11)


@pytest.mark.parametrize("sign", [1, -1])
def test_parallel_rollout_equivariance_with_distinct_endpoint_permutations(slab, sign):
    a, b, oracle, model, path = slab
    rotation = sign * Rotation.from_rotvec([0.3, -0.7, 0.42]).as_matrix()
    offset = np.array([[0, -1, 1], [1, 0, 0], [1, 0, -1], [0, -1, 0]]) @ a.cell.array
    order = [2, 0, 3, 1]

    def transform(im, permutation, shift):
        result = im.copy()
        result.positions[:] = (im.positions + shift) @ rotation.T
        result.cell = im.cell.array @ rotation.T
        return result[permutation]

    left = transform(a, order, offset)
    right = transform(b, [3, 0, 2, 1], -offset)
    result = rollout_transition_path(model, oracle, left, right, 4)
    for ref, im in zip(path.images, result.images, strict=True):
        expected = transform(ref, order, offset)
        np.testing.assert_allclose(im.positions, expected.positions, atol=1e-10, rtol=0)
        np.testing.assert_array_equal(im.positions[[1, 3]], left.positions[[1, 3]])
    np.testing.assert_allclose(result.energies_eV, path.energies_eV, atol=1e-10, rtol=0)
    np.testing.assert_allclose(result.committors, path.committors, atol=1e-10, rtol=0)
    np.testing.assert_allclose(result.predicted_barrier_eV, path.predicted_barrier_eV, atol=1e-10)
