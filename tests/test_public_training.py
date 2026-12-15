"""Directional labels, packed INTACT dual calls and cached validation."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms

from benchmarks.public_neb_zero_dft.train_public import _fit, _load, _validate
from pxd_trans_jepa import FrozenPxDOracle, IsomorphicIntentOperator, TransJEPATrainer
from pxd_trans_jepa.trainer import CachedBand, GuidedBand, GuidedBatch


@pytest.fixture(scope="module")
def examples():
    oracle = FrozenPxDOracle.standalone(
        width=8, flow_channels=4, flow_steps=1, cutoff=3.4, g_cutoff=3.0
    )
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(23)
        model = IsomorphicIntentOperator(channels=6).double()
    trainer = TransJEPATrainer(model, oracle)
    atoms = Atoms(
        "Li2H2",
        cell=[7, 7, 8],
        pbc=True,
        positions=[[0, 0, 0], [1.8, 0, 0], [0, 1.7, 0], [0, 0.4, 1.4]],
    )
    slab, bulk = [], []
    for i in range(5):
        a = atoms.copy()
        a.positions[-1] += [0.12 * i, 0.04 * i, 0.1 * np.sin(i)]
        a.set_constraint(FixAtoms(indices=[0, 1]))
        slab.append(oracle(a))
        b = atoms[:3]
        b.positions[-1] += [0.07 * i, -0.09 * i, 0.06 * i]
        bulk.append(oracle(b))
    return trainer, slab, bulk


def test_directional_barrier_to_goal_and_masks(examples):
    trainer, slab, _ = examples
    labels = torch.tensor([10, 1.25, -3, 2.0, 7.5], dtype=torch.float64, requires_grad=True)
    outputs = []
    handle = trainer.model.register_forward_hook(lambda _, args, out: outputs.append(out))
    valid = torch.tensor([False, True, True, True, False])
    try:
        terms = trainer.stage1_loss(
            slab,
            t=1,
            goal_index=3,
            dft_energies=labels,
            energy_mask=valid,
            prealigned=True,
            tau=0.1,
            noise=slab[0].pos / 100,
        )
    finally:
        handle.remove()
    assert len(outputs) == 2
    # [1.25, -3, 2.0] has B_forward = 0.75, B_backward = 0, range = 5.
    prediction = outputs[-1].barrier
    expected = (prediction.log1p() - np.log1p(0.75)).square()
    torch.testing.assert_close(terms["barrier"], expected)
    terms["barrier"].backward()
    assert labels.grad is None
    assert all(p.grad is None for p in trainer.model.projector.parameters())
    trainer.model.zero_grad(set_to_none=True)
    masked = labels.detach().clone()
    masked[2] = torch.nan
    valid[2] = False
    terms = trainer.stage1_loss(slab, t=1, goal_index=3, dft_energies=masked, energy_mask=valid)
    assert terms["barrier"] == 0 and torch.isfinite(terms["loss"])
    with pytest.raises(ValueError, match="Nonfinite"):
        trainer.stage1_loss(slab, dft_energies=masked)
    with pytest.raises(ValueError, match="energy_mask"):
        trainer.stage1_loss(slab, energy_mask=valid)
    with pytest.raises(ValueError, match="per image"):
        trainer.stage1_loss(slab, dft_energies=labels[:-1])
    with pytest.raises(ValueError, match="complete"):
        CachedBand.from_states(slab, masked, valid)
    band = CachedBand.from_states(slab, labels)
    assert band.barriers.tolist() == [0, 6.25, 10.5, 5.5, 0]


def test_ragged_batch_matches_individual_dual_calls(examples):
    trainer, slab, bulk = examples
    calls_before = trainer.oracle.force_calls
    labels = torch.tensor([1.2, 1.4, 1.19, 3.2, -7.1], dtype=torch.float64)
    a, b = CachedBand.from_states(slab, labels), CachedBand.from_states(bulk, labels)
    noise = torch.arange(21, dtype=labels.dtype).view(-1, 3) / 32
    noise[:2] = 1.0e5
    outputs = []

    def capture(module, args, kwargs, prediction):
        outputs.append((kwargs, prediction))

    hook = trainer.model.register_forward_hook(capture, with_kwargs=True)
    try:
        batch = trainer.stage1_batch_loss([(a, 1), (b, 0)], noise=noise, tau=0.27)
        single = [
            trainer.stage1_loss(
                states, t=t, tau=0.27, noise=prior, prealigned=True, dft_energies=labels
            )
            for states, t, prior in [(slab, 1, noise[:4]), (bulk, 0, noise[4:])]
        ]
    finally:
        hook.remove()
    assert trainer.oracle.force_calls == calls_before
    assert outputs[1][0]["stop_grad"]
    assert outputs[0][0]["flow_state"] is outputs[1][0]["flow_state"]
    assert not outputs[0][0]["flow_state"][:2].any()
    for i, (_, output) in enumerate(outputs[:2]):
        for name in ("barrier", "committor", "strain_rate"):
            separate = torch.stack([getattr(outputs[j][1], name) for j in (i + 2, i + 4)])
            torch.testing.assert_close(getattr(output, name), separate, atol=1e-12, rtol=1e-12)
        for name in ("drift", "displacement", "scalar", "polar"):
            separate = torch.cat([getattr(outputs[j][1], name) for j in (i + 2, i + 4)])
            torch.testing.assert_close(getattr(output, name), separate, atol=1e-12, rtol=1e-12)
        assert not output.displacement[:2].any()
        assert (bulk[0].masses @ output.displacement[4:]).norm() < 1e-12
    # Batch SADL uses a larger covariance sample. All other terms are band means.
    for key in ("local", "goal", "quotient", "strain", "committor", "barrier"):
        torch.testing.assert_close(batch[key], sum(x[key] for x in single) / 2)
    trainer.model.zero_grad(set_to_none=True)
    batch["loss"].backward()
    assert all(
        torch.isfinite(p.grad).all() for p in trainer.model.parameters() if p.grad is not None
    )
    trainer.model.zero_grad(set_to_none=True)


def test_endpoint_cache_is_independent_of_intermediates(examples):
    trainer, slab, _ = examples
    energies = torch.arange(5, dtype=torch.float64)
    original = CachedBand.from_states(slab, energies)
    changed = list(slab)
    pos = changed[1].pos.clone()
    pos[-1] += changed[1].cell[0] + 0.1
    changed[1] = replace(changed[1], pos=pos, s_1=changed[1].s_1 + 100)
    modified = CachedBand.from_states(changed, energies)
    assert torch.equal(original.chords[0], modified.chords[0])
    assert not torch.allclose(original.steps[0], modified.steps[0])
    scaffold = torch.stack([x.pos for x in slab])
    model = IsomorphicIntentOperator(channels=8, num_layers=2, prior="idpp").double()
    one = _validate(model, [GuidedBand.from_band(original, scaffold)], 1)
    two = _validate(model, [GuidedBand.from_band(modified, scaffold)], 1)
    assert one["val_barrier_mae_meV"] == two["val_barrier_mae_meV"]
    assert two["val_normalized_drift_mse"] > one["val_normalized_drift_mse"]
    pos[0] += 0.2
    with pytest.raises(ValueError, match="Fixed atoms"):
        CachedBand.from_states(changed, energies)


def test_training_encodes_clean_geometries(examples, monkeypatch):
    trainer, slab, _ = examples
    a = Atoms("H", positions=[[0, 0, 0]], pbc=True, cell=[4] * 3)
    a.info["dft_energy"] = 12.0
    a.new_array("dft_force", np.zeros((1, 3)))
    a.calc = SinglePointCalculator(a, energy=12.0)

    def inspect(x):
        assert x.calc is None and not x.info and "dft_force" not in x.arrays
        return slab[0]

    monkeypatch.setattr(trainer.oracle, "extract_state", inspect)
    assert trainer.encode_trajectory([a])[0] is slab[0]
    assert a.calc is not None and a.info["dft_energy"] == 12.0


@pytest.mark.parametrize("parallel_denoise", [False, True])
@torch.random.fork_rng(devices=[])
def test_checkpoint_selects_validation_epoch_and_reloads(examples, tmp_path, parallel_denoise):
    _, slab, bulk = examples
    energies = torch.tensor(
        [-1.0e5, -1.0e5 + 0.1, -1.0e5 + 0.3, -1.0e5 + 0.21, -1.0e5 + 0.15], dtype=torch.float64
    )
    (tmp_path / "cache").mkdir()
    (tmp_path / "idpp").mkdir()
    loaded = []
    for key, split, states in (("oc0000", "train", slab), ("oc0001", "val", bulk)):
        cast = [
            replace(
                state,
                **{
                    k: v.float()
                    for k, v in vars(state).items()
                    if isinstance(v, torch.Tensor) and v.is_floating_point()
                },
            )
            for state in states
        ]
        torch.save(
            dict(states=cast, energy_eV=energies, energy_mask=torch.ones(5, dtype=torch.bool)),
            tmp_path / "cache" / f"{key}.pt",
        )
        positions = torch.stack([s.pos for s in cast])
        if split == "val":
            positions[1:-1, -1, 2] += 0.07
        torch.save(
            dict(
                positions=positions,
                states=cast[1:-1] if split == "train" else [],
                key=key,
                split=split,
            ),
            tmp_path / "idpp" / f"{key}.pt",
        )
        row = dict(key=key, frames=5, split=split, dataset="oc")
        loaded.extend(_load(tmp_path / "cache", [row]))
    a, b = loaded
    with pytest.raises(ValueError, match="train or validation"):
        _load(tmp_path / "cache", [dict(row, split="ood", key="oc9999")])
    assert abs(a.barriers[0, -1].item() - 0.3) < 1e-7
    assert abs(a.barriers[-1, 0].item() - 0.15) < 1e-7
    checkpoint, summary = _fit(
        "B",
        [a],
        [b],
        device="cpu",
        epochs=3,
        batch_size=2,
        seed=73,
        parallel_denoise=parallel_denoise,
    )
    path = tmp_path / "model.pt"
    torch.save(checkpoint, path)
    assert 4_000_000 < path.stat().st_size < 25_000_000
    saved = torch.load(path, weights_only=True)
    model = IsomorphicIntentOperator(**saved["config"])
    model.load_state_dict(saved["state_dict"])
    assert summary["initial"]["val_max_abs_correction_A"] == 0
    assert 1_000_000 <= summary["trainable_parameters"] <= 2_000_000
    best = min(summary["history"], key=lambda row: row["val_joint_score"])
    assert saved["best_epoch"] == best["epoch"]
    assert best["on_mep_actions"] == 10
    assert best["off_mep_actions"] == 4
    assert saved["config"]["parallel_denoise"] is parallel_denoise
    assert best.get("same_image_actions", 0) == (6 if parallel_denoise else 0)
    assert ("goal_same_image" in best["train"]) is parallel_denoise
    for key, value in _validate(model, [b], 1).items():
        assert best[key] == value


def test_all_directed_goals_off_path_and_asymmetric_gradients(examples):
    original, slab, _ = examples
    # Use distinct reference and off-path geometries with valid frozen states.
    scaffold = torch.stack([s.pos for s in slab])
    scaffold[1:-1, -1, 2] += 0.15
    interior = [original.oracle(s.graph_at(p)) for s, p in zip(slab[1:-1], scaffold[1:-1])]
    energies = torch.tensor([0.2, 1.5, 0.7, 0.1, 0.4], dtype=torch.float64)
    reference = CachedBand.from_states(slab, energies)
    band = GuidedBand.from_band(reference, scaffold, interior)
    samples = list(band.examples(0))
    assert {i for i in samples if i[3]} == {
        (1, 2, 4, True),
        (2, 3, 4, True),
        (3, 2, 0, True),
        (2, 1, 0, True),
    }
    goals = {(t, g) for epoch in range(2) for t, _, g, off in band.examples(epoch) if not off}
    assert goals == {(t, g) for t in range(5) for g in range(5) if abs(t - g) >= 2}
    q = GuidedBatch.pack([band], torch.device("cpu"), epoch=0)
    assert q.off_path.sum() == 4 and q.endpoint.sum() == 2
    for i, (t, u, g, off) in enumerate(samples):
        sites = q.batch.index == i
        now = scaffold[t] if off else slab[t].pos
        torch.testing.assert_close(q.now.pos[sites], now)
        torch.testing.assert_close(q.truth[sites], slab[u].pos - now)
        torch.testing.assert_close(q.guide[sites], scaffold[u] - now)
        torch.testing.assert_close(q.guide_force[sites], interior[u - 1].forces)
        torch.testing.assert_close(q.chord[sites], slab[g].pos - now)
        torch.testing.assert_close(
            q.barrier[i], energies[min(t, g) : max(t, g) + 1].max() - energies[t]
        )

    model = IsomorphicIntentOperator(channels=8, num_layers=2, prior="idpp").double()
    with torch.no_grad():
        model.residual.weight.fill_(0.1)
    trainer = TransJEPATrainer(model)
    count = original.oracle.force_calls
    terms = trainer.idpp_batch_loss(q)
    assert terms["goal_off"] > 0 and terms["clash"] > 0
    terms["goal"].backward(retain_graph=True)
    assert all(p.grad is None for p in model.projector.parameters())
    terms["local"].backward(retain_graph=True)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.projector.parameters())
    terms["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert original.oracle.force_calls == count
    with pytest.raises(ValueError, match="Training requires"):
        list(GuidedBand.from_band(reference, scaffold).examples(0))
    with pytest.raises(ValueError, match="Mismatched IDPP state"):
        GuidedBand.from_band(reference, scaffold, slab[1:-1])
    with pytest.raises(ValueError, match="Incomplete"):
        GuidedBand.from_band(reference, scaffold, interior[1:])


def test_parallel_denoise_queries_and_force_supervision(examples):
    original, slab, _ = examples
    scaffold = torch.stack([s.pos for s in slab])
    scaffold[1:-1, -1, 1] += 0.08
    interior = [original.oracle(s.graph_at(p)) for s, p in zip(slab[1:-1], scaffold[1:-1])]
    band = GuidedBand.from_band(CachedBand.from_states(slab, torch.arange(5.0)), scaffold, interior)
    base = list(band.examples(0))
    examples = list(band.examples(0, parallel_denoise=True))
    assert examples[: len(base)] == base
    assert {e for e in examples[len(base) :]} == {
        (t, t, g, True) for t in range(1, 4) for g in (0, 4)
    }
    q = GuidedBatch.pack([band], torch.device("cpu"), epoch=0, parallel_denoise=True)
    assert q.same_image.sum() == 6 and not q.same_image[: len(base)].any()
    for i in range(len(base), len(examples)):
        t, _, g, _ = examples[i]
        sites = q.batch.index == i
        assert not q.guide[sites].any()
        previous = t - 1 if g == 4 else t + 1
        torch.testing.assert_close(q.previous[sites], scaffold[t] - scaffold[previous])
        torch.testing.assert_close(q.now.pos[sites], scaffold[t])
        torch.testing.assert_close(q.goal.pos[sites], slab[g].pos)
        torch.testing.assert_close(q.truth[sites], slab[t].pos - scaffold[t])
        torch.testing.assert_close(q.guide_force[sites], interior[t - 1].forces)
    model = IsomorphicIntentOperator(
        channels=8, num_layers=2, prior="idpp", parallel_denoise=True
    ).double()
    count = original.oracle.force_calls
    terms = TransJEPATrainer(model).idpp_batch_loss(q)
    torch.testing.assert_close(terms["goal_same_image"], terms["idpp_same_image"])
    assert terms["goal_same_image"] > 0
    terms["goal_same_image"].backward()
    assert model.residual.weight.grad.norm() > 0
    assert all(p.grad is None for p in model.projector.parameters())
    assert original.oracle.force_calls == count
