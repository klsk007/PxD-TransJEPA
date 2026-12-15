"""Exercise chord conditioning and the split guard without production data or CUDA."""

import json

import numpy as np
import pytest
import torch
from ase import Atoms
from scipy.spatial.transform import Rotation

from benchmarks.hyd81_ood_vasp.shared import BOUNDARY, _check_pairs, _fit, infer_shared
from pxd_trans_jepa import (
    FrozenPxDOracle,
    IsomorphicIntentOperator,
    aligned_atoms,
    rollout_transition_path,
    variational_mep_loss,
)


def _pair():
    a = Atoms(
        "LiH2",
        positions=[[0, 0, 0], [1.4, 0.4, 0], [0.1, -1.3, 0.6]],
        cell=[[4.5, 0.3, 0.1], [0, 4.7, 0.15], [0, 0, 4.8]],
        pbc=True,
    )
    b = a.copy()
    b.positions[1] += [0.24, -0.38, 0.26]
    return a, aligned_atoms(a, b)


def _oracle(dtype):
    return FrozenPxDOracle.standalone(
        dtype=dtype,
        flow_steps=1,
        flow_solver="euler",
        width=8,
        flow_channels=4,
        cutoff=3.0,
        g_cutoff=2.5,
    )


def test_shared_guard_rejects_held_out_names_and_larger_cells():
    pairs = {}
    for name, formula in zip(BOUNDARY, ["S2H5"] * 2 + ["Ca2H11"] * 2 + ["LaH9"] * 2):
        x = Atoms(formula, cell=[4] * 3, pbc=True)
        pairs[name] = x, x.copy()
    _check_pairs(pairs)
    with pytest.raises(ValueError, match="boundary"):
        _check_pairs(dict(pairs, H3S_175GPa=pairs["H3S_140GPa"]))
    pairs["H3S_140GPa"] = tuple(x.repeat((2, 1, 1)) for x in pairs["H3S_140GPa"])
    with pytest.raises(ValueError, match="unit vacancy"):
        _check_pairs(pairs)


@torch.random.fork_rng(devices=[])
def test_chord_conditioned_rollout_symmetry_and_winding():
    torch.random.default_generator.manual_seed(14)
    oracle = _oracle(torch.float64)
    model = IsomorphicIntentOperator(channels=8, chord_conditioned=True).double()
    a, b = _pair()
    base = infer_shared(model, oracle, a, b, steps=4)
    assert base.n_oracle_calls == 6
    rotation = -Rotation.from_rotvec([0.42, -0.31, 1.73]).as_matrix()
    order = [2, 0, 1]

    def transform(atoms, indices, sign):
        x = atoms[indices]
        x.positions[:] = (x.positions + sign * np.eye(3) @ x.cell.array) @ rotation
        x.set_cell(x.cell.array @ rotation)
        return x

    other = rollout_transition_path(
        model,
        oracle,
        transform(a, order, 1),
        transform(b, [1, 2, 0], -1),
        max_steps=4,
    )
    np.testing.assert_allclose(other.committors, base.committors, atol=1e-10, rtol=0)
    for x, y in zip(base.images, other.images):
        expected = (x.positions[order] + np.eye(3) @ a.cell.array) @ rotation
        np.testing.assert_allclose(y.positions, expected, atol=1e-10, rtol=0)
    # A supplied winding deliberately differs from the minimum-image one.
    b.positions[1] += b.cell[1]
    disp = b.positions - a.positions
    disp -= np.average(disp, axis=0, weights=a.get_masses())
    path = infer_shared(model, oracle, a, b, steps=4)
    np.testing.assert_allclose(path.images[-1].positions, a.positions + disp, atol=1e-12)


@torch.random.fork_rng(devices=[])
def test_shared_fp32_two_stage_training_with_different_site_counts(tmp_path):
    torch.random.default_generator.manual_seed(8120)
    oracle = _oracle(torch.float32)
    a, b = _pair()
    c = a.copy()
    c += Atoms("H", positions=[[0.2, 1.0, 1.4]])
    d = c.copy()
    d.positions[1] += [0.18, -0.21, 0.14]
    pairs = [(a, b), (c, aligned_atoms(c, d))]
    states = {str(i): (oracle(x), oracle(y)) for i, (x, y) in enumerate(pairs)}
    model, history = _fit(oracle, states, 4, 8120, epochs=1, iterations=1, calibration=2)
    json.dumps(history, allow_nan=False)
    assert history["stage1_updates"] == 6
    assert history["stage2_updates"] == 2
    assert history["stage2_force_calls"] == 14
    assert any(torch.count_nonzero(p.grad) for p in model.compliance.parameters())
    assert all(p.grad is None for p in oracle.parameters())
    weights = tmp_path / "shared.pt"
    torch.save(dict(state_dict=model.state_dict(), config=model.config), weights)
    assert weights.stat().st_size < 1_000_000
    for x, y in pairs:
        result = infer_shared(model, oracle, x, y, steps=4)
        assert result.polar_effective_rank > 0
        assert len(result.multipole_changes) == 5
        assert result.n_oracle_calls == 6


@torch.random.fork_rng(devices=[])
def test_replayed_implicit_gradients_match_live_scf_path():
    torch.random.default_generator.manual_seed(18)
    oracle = _oracle(torch.float64)
    model = IsomorphicIntentOperator(channels=8, chord_conditioned=True).double()
    a, b = map(oracle.extract_state, _pair())

    def gradients(replay):
        model.zero_grad(set_to_none=True)
        result = variational_mep_loss(
            model,
            oracle,
            a,
            b,
            steps=4,
            prealigned=True,
            checkpoint_oracle=replay,
        )
        result["loss"].backward()
        return torch.cat([p.grad.flatten() for p in model.parameters() if p.grad is not None])

    expected = gradients(False)
    assert expected.norm() > 1e-7
    torch.testing.assert_close(gradients(True), expected, rtol=1e-9, atol=1e-12)
