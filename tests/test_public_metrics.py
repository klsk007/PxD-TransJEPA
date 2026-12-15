"""Zero-DFT public metrics and counted ASE trajectories on synthetic bands."""

import json
import pickle
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms
from ase.mep.neb import IDPP

from benchmarks.public_neb_zero_dft import evaluate_public as bench
from benchmarks.public_neb_zero_dft import pipeline, report, tables
from pxd_trans_jepa import FrozenPxDOracle, IsomorphicIntentOperator
from pxd_trans_jepa._idpp import _IDPP, _PeriodicPairs
from pxd_trans_jepa.metrics_public import (
    active_atoms,
    dft_barriers,
    oracle_path_metrics,
    path_rmsd,
)


def test_directional_labels_masks_and_peak_classification():
    labels = dft_barriers([4, 5, 2])
    assert labels["dft_forward_eV"] == 1
    assert labels["dft_backward_eV"] == 3
    assert labels["internal_peak"] and labels["dft_peak_index"] == 1
    downhill = dft_barriers([3, 2, 1])
    assert not downhill["internal_peak"] and downhill["monotonic"]
    assert downhill["dft_forward_eV"] == 0
    assert not dft_barriers([3, 1, 3, 4])["monotonic"]
    assert not dft_barriers([1, 3, 3])["internal_peak"]
    with pytest.raises(ValueError, match="Incomplete"):
        dft_barriers([1, 3, 2], [True, False, True])
    with pytest.raises(ValueError, match="finite"):
        dft_barriers([1, np.nan, 2])


def _pair(fixed=True):
    first = Atoms("SH", cell=[8] * 3, pbc=True, positions=[[0, 0, 0], [-1, 1.5, 0]], tags=[0, 2])
    if fixed:
        first.set_constraint(FixAtoms(indices=[0]))
    last = first.copy()
    last.positions[1, 0] = 1
    return first, last


def test_same_index_unwrapped_rmsd_uses_correct_free_and_active_sets():
    first, last = _pair()
    active = active_atoms(first, last)
    assert active.tolist() == [False, True]
    ref = [first, first.copy(), last.copy(), last]
    predicted = [im.copy() for im in ref]
    predicted[1].positions[1] += [8.4, 0, 0]
    predicted[2].positions[1] += [8.0, 0, 0]
    result = path_rmsd(predicted, ref, active, 1)
    assert result["free_rmsd_A"] == pytest.approx(0.4 / np.sqrt(2))
    assert result["active_rmsd_A"] == result["free_rmsd_A"]
    assert result["saddle_rmsd_A"] == pytest.approx(0.4)
    assert path_rmsd(predicted, ref, active, 2)["saddle_rmsd_A"] == pytest.approx(0)
    assert path_rmsd(predicted, ref, active, None)["saddle_rmsd_A"] is None
    with pytest.raises(ValueError, match="interior saddle"):
        path_rmsd(predicted, ref, active, 0)
    with pytest.raises(ValueError, match="subset"):
        path_rmsd(predicted, ref, ~active, 1)


def test_bulk_mass_gauge_and_largest_displacement_within_species():
    first = Atoms("Li2O", positions=[[0, 0, 0], [0, 2, 0], [3, 2, 0]], cell=[10] * 3, pbc=True)
    last = first.copy()
    last.positions[:, 0] += [9.9, 1, 2]
    active = active_atoms(first, last, "Li")
    assert active.tolist() == [False, True, False]
    middle = first.copy()
    middle.positions[:, 0] += [1, 2, 1]
    result = path_rmsd([first, middle, last], [first, first, last], active, 1)
    fraction = first.get_masses()[1] / first.get_masses().sum()
    assert result["active_rmsd_A"] == pytest.approx(1 - fraction)
    assert result["free_rmsd_A"] == pytest.approx(
        np.sqrt((2 * fraction**2 + (1 - fraction) ** 2) / 3)
    )
    with pytest.raises(ValueError, match="No matching"):
        active_atoms(first, last, "Ca")


def test_ca_variable_cell_pullback_preserves_fractional_motion_and_original_data():
    first = Atoms(
        "Ca2O",
        pbc=True,
        cell=[8, 9, 10],
        scaled_positions=[[0.2, 0.1, 0.3], [0.9, 0.8, 0.1], [0.3, 0.4, 0.4]],
    )
    last = first.copy()
    last.positions[0, 0] += 0.2
    baseline, _ = bench._interpolate(first, last, 3, idpp=False)
    reference = [im.copy() for im in baseline]
    reference[-1] = last
    for index, im in enumerate(reference):
        im.set_cell(
            first.cell.array + index * np.array([[0.12, 0.08, 0], [0, 0, 0], [0, 0, 0]]),
            scale_atoms=True,
        )
    cell = last.cell.array.copy()
    coords = last.positions.copy()
    active = active_atoms(first, last, "Ca")
    assert active.tolist() == [True, False, False]
    images, _ = bench._interpolate(first, last, 3, idpp=False)
    assert path_rmsd(images, reference, active, 1)["free_rmsd_A"] < 1e-12
    for im, expected in zip(images, baseline):
        np.testing.assert_allclose(im.positions, expected.positions, atol=1e-12)
        np.testing.assert_array_equal(im.cell.array, first.cell.array)
    np.testing.assert_array_equal(last.cell.array, cell)
    np.testing.assert_array_equal(last.positions, coords)
    with pytest.raises(ValueError, match="fixed-cell"):
        bench.run_ci(_Well(), first, last, 3)


def test_orthogonal_residual_ignores_anchors_and_endpoint_forces():
    pos = np.zeros((3, 2, 3))
    pos[:, 1, 0] = [0, 1, 2]
    forces = np.full_like(pos, 100)
    forces[1, 1] = [23, 3, 4]
    score = oracle_path_metrics(pos, [-5, -4, -4.5], forces, [False, True], 1.2)
    assert score["oracle_barrier_eV"] == 1
    assert score["oracle_error_meV"] == pytest.approx(200)
    assert score["max_perp_eV_A"] == pytest.approx(5)


def test_vectorized_idpp_matches_ase_in_triclinic_cell():
    rng = np.random.default_rng(42)
    a = Atoms(
        "Li12",
        pbc=True,
        cell=[[5, 0, 0], [-2, 4.5, 0], [1.8, -0.3, 7]],
        scaled_positions=rng.uniform(-1, 2, (12, 3)),
    )
    target = a.get_all_distances(mic=True)
    a.positions += rng.normal(0, 0.2, a.positions.shape)
    a.calc = IDPP(target=target, mic=True)
    e, f = a.get_potential_energy(), a.get_forces()
    pairs = _PeriodicPairs(a)
    a.calc = _IDPP(pairs, target[pairs.rows, pairs.cols])
    np.testing.assert_allclose(a.get_forces(), f, atol=1e-11, rtol=1e-11)
    assert a.get_potential_energy() == pytest.approx(e, rel=1e-11)


class _Well:
    """Explicit bent double well. Record any label contamination and every force call."""

    force_calls = 0

    def energy_forces_batch(self, images):
        self.force_calls += len(images)
        values = []
        for im in images:
            assert im.calc is None and "label" not in im.info and "F_DFT" not in im.arrays
            x, y, z = im.positions[1] - im.positions[0]
            bend = y - 1.5 - 0.2 * (1 - x * x)
            energy = (x * x - 1) ** 2 + 3 * bend**2 + z * z
            gradient = np.array([4 * x * (x * x - 1) + 2.4 * x * bend, 6 * bend, 2 * z])
            values.append((energy, np.array([gradient, -gradient])))
        return values


@pytest.mark.parametrize("fixed", [False, True])
def test_counted_ase_ci_with_continuation(fixed):
    oracle = _Well()
    first, last = _pair(fixed)
    first.calc = SinglePointCalculator(first, energy=123, forces=first.positions.copy())
    last.info["label"] = 77
    last.new_array("F_DFT", last.positions.copy())
    prior = bench.run_ci(oracle, first, last, 6, steps=1)
    assert prior["n_oracle_calls"] == oracle.force_calls and not prior["converged"]
    result = bench.run_ci(oracle, first, last, 6, prior=prior)
    assert result["converged"] and result["climb"]
    assert [s["optimizer"] for s in result["segments"]] == ["BFGS", "FIRE"]
    for field in ("wall_time_ms", "n_oracle_calls", "neb_steps"):
        assert result[field] == sum(s[field] for s in result["segments"])
    assert result["n_oracle_calls"] == oracle.force_calls > prior["n_oracle_calls"]
    assert result["wall_time_ms"] > prior["wall_time_ms"] > 0
    assert result["neb_fmax_eV_A"] < result["tolerance_eV_A"]
    assert result["oracle_barrier_eV"] == pytest.approx(1, abs=0.01)
    assert first.calc is not None and last.info["label"] == 77
    json.dumps(result, allow_nan=False)


def test_endpoint_only_generation_cached_reference_and_resumable_shards(monkeypatch, tmp_path):
    first, last = _pair()
    oracle = _Well()
    (tmp_path / "bands").mkdir()
    cache = tmp_path / "cache"
    cache.mkdir()
    dest = tmp_path / "results"
    middle = first.copy()
    middle.positions[1, :2] = [0, 1.7]
    row = {"route": "B", "split": "ood", "key": "oc1", "path_id": "fake", "ci": False}
    record = {"geometry": [first, middle, last], "energy_eV": [1, 1.8, 0], "energy_mask": [1, 1, 1]}
    with (tmp_path / "bands" / "oc1.pkl").open("wb") as f:
        pickle.dump(record, f)
    states = [SimpleNamespace(energy=e) for e in [1, 2, 1]]

    def rollout(model, oracle, a, b, max_steps, prealigned):
        assert prealigned and max_steps == 2
        assert not (cache / "oc1.pt").exists()
        torch.save(dict(states=states), cache / "oc1.pt")
        images, _ = bench._interpolate(a, b, max_steps, idpp=False)
        bench._refresh(oracle, images)
        return SimpleNamespace(
            images=images,
            predicted_barrier_eV=1.2,
            committors=[0, 0.5, 1],
            committor_monotonicity=1,
            multipole_changes=[0, 0.2, 0.4],
            adsorbate_multipole_changes=[0, 0.1, 0.2],
            polar_effective_rank=3,
        )

    monkeypatch.setattr(bench, "rollout_transition_path", rollout)
    manifest = [dict(row, split="train", key="train"), dict(row, key="oc0"), row]
    for _ in range(2):
        bench.evaluate_route("B", None, oracle, manifest, cache, dest, shard=1, shards=2)
    assert oracle.force_calls == 9
    result = json.loads((dest / "eval" / "oc1.json").read_text())
    assert result["oracle_ref_eV"] == 1
    methods = result["methods"]
    assert methods["search_free"]["head_error_meV"] == pytest.approx(400)
    assert methods["search_free"]["adsorbate_delta_coeff_peak"] == 0.1
    assert methods["linear"]["active_rmsd_A"] == pytest.approx(0.2)
    for name, metrics in methods.items():
        assert metrics["generation_oracle_calls"] == (3 if name == "search_free" else 0)
        assert metrics["n_oracle_calls"] == 3 and metrics["neb_steps"] == 0


def test_full_history_inverse_bfgs_matches_dense_updates():
    rng = np.random.default_rng(23)
    force = rng.normal(size=8)
    eye = np.eye(8)
    h = 0.04 * eye
    history = []
    for _ in range(32):
        dx = rng.normal(size=8)
        dy = dx + 0.01 * rng.normal(size=8)
        rho = 1 / (dx @ dy)
        history.append((dx, dy, rho))
        transform = eye - rho * np.outer(dx, dy)
        h = transform @ h @ transform.T + rho * np.outer(dx, dx)
    np.testing.assert_allclose(bench._inverse_bfgs(force, history, 0.04), h @ force, atol=1e-13)


def _synthetic_case(key, *, tied=False):
    methods = {}
    for name, value in (("search_free", 2.0 if tied else 1.0), ("idpp", 2.0), ("linear", 3.0)):
        methods[name] = dict(
            free_rmsd_A=value,
            active_rmsd_A=value,
            saddle_rmsd_A=value,
            free_rmsd_by_image_A=[value],
            active_rmsd_by_image_A=[value],
            oracle_barrier_eV=value,
            energies_eV=[0.0, value, 0.0],
            oracle_error_meV=1000 * (value - 1.0),
            oracle_dft_error_meV=1000 * (value - 1.0),
            max_perp_eV_A=value,
            n_oracle_calls=3,
            neb_steps=0,
            generation_oracle_calls=3 if name == "search_free" else 0,
            generation_ms=0.5,
            wall_time_ms=1.0,
        )
    methods["search_free"].update(
        head_eV=1.0, head_error_meV=0.0, committors=[0.0, 0.5, 1.0], q_monotonicity=1.0
    )
    return dict(
        key=key,
        checkpoint_sha256="current",
        manifest_sha256="manifest",
        dft_energies_eV=[0.0, 1.0, 0.0],
        dft_peak_index=1,
        internal_peak=True,
        dft_forward_eV=1.0,
        dft_backward_eV=1.0,
        methods=methods,
        oracle_ref_eV=1.0,
        oracle_ref_energies_eV=[0.0, 1.0, 0.0],
    )


def test_gate_uses_prespecified_validation_keys_and_blocks_test_on_tie(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    rows = [dict(route="A", key=f"li{i}", split="val", frames=3, ci=False) for i in range(41)]
    rows += [dict(route="A", key="held", split="test"), dict(route="B", key="other", split="val")]
    chosen = report.validation_rows(rows, "A")
    assert len(chosen) == 25 and chosen == report.validation_rows(rows[::-1], "A")
    assert all(r["split"] == "val" and r["route"] == "A" for r in chosen)
    with pytest.raises(ValueError, match="duplicate validation"):
        report.validation_rows([*rows, rows[0]], "A")
    (tmp_path / "manifest.json").write_text(json.dumps(rows))
    folder = tmp_path / "measurements" / "validate" / "current"
    folder.mkdir(parents=True)
    history = dict(checkpoint_sha256="current", manifest_sha256="manifest")
    monkeypatch.setattr(pipeline, "training_history", lambda *_: history)
    monkeypatch.setattr(pipeline, "universal", lambda: pytest.fail("Touched the oracle"))
    for row in chosen:
        path = folder / (row["key"] + ".json")
        path.write_text(json.dumps(_synthetic_case(row["key"], tied=True)))
    for mode in ("gate", "eval"):
        with pytest.raises(ValueError, match="Full evaluation blocked"):
            pipeline.run("A", mode, 0, 1)
    validation = report.read(tmp_path / "measurements" / "gate_A.json")
    assert not validation["passed"]
    metrics = validation["comparisons"]
    assert metrics["free_rmsd_A"]["idpp_paired"]["ties"] == 25
    assert metrics["head_error_meV"]["beats_both"]
    assert metrics["head_error_meV"]["idpp"] == 1000
    assert metrics["head_error_meV"]["baseline_metric"] == "oracle_dft_error_meV"
    assert not (tmp_path / "measurements" / "eval").exists()
    assert any("No" in line for line in tables.validation_table(validation))
    changed = _synthetic_case(row["key"])
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="stale"):
        pipeline.run("A", "eval", 0, 1)
    pipeline.run("A", "gate", 0, 1)
    assert report.read(tmp_path / "measurements" / "gate_A.json")["passed"]
    path.write_text(json.dumps(dict(changed, checkpoint_sha256="legacy")))
    with pytest.raises(ValueError, match="provenance mismatch"):
        pipeline.run("A", "gate", 0, 1)


def test_saddle_comparisons_exclude_only_bands_without_internal_peaks():
    cases = [_synthetic_case("a"), _synthetic_case("b", tied=True)]
    cases[1]["internal_peak"] = False
    for values in cases[1]["methods"].values():
        values["saddle_rmsd_A"] = None
    metrics = report.compare_methods(cases)
    assert metrics["free_rmsd_A"]["n"] == 2
    assert metrics["saddle_rmsd_A"]["n"] == 1
    assert metrics["saddle_rmsd_A"]["search_free"] == 1.0
    assert metrics["saddle_rmsd_A"]["beats_both"]
    cases[0]["methods"]["linear"]["free_rmsd_A"] = float("nan")
    with pytest.raises(ValueError, match="Nonfinite"):
        report.compare_methods(cases)


@torch.random.fork_rng(devices=[])
def test_parallel_denoising_separates_proposal_from_corrected_scoring():
    first, last = _pair()
    oracle = pipeline.RolloutOracle(
        FrozenPxDOracle.standalone(width=8, flow_channels=4, flow_steps=1, cutoff=3.4, g_cutoff=3.0)
    )
    model = (
        IsomorphicIntentOperator(channels=6, num_layers=2, prior="idpp", parallel_denoise=True)
        .double()
        .eval()
    )
    generated = bench._generate(model, oracle, first, last, 4)
    images, measured = generated["search_free"]
    assert measured["parallel_denoise"]
    assert measured["generation_oracle_calls"] == 5
    assert measured["n_oracle_calls"] == 8
    assert measured["neb_steps"] == 0 and oracle.force_calls == 18
    assert 0 < measured["generation_ms"] < measured["wall_time_ms"]
    for actual, seed in zip(images, generated["idpp"][0], strict=True):
        np.testing.assert_allclose(actual.positions, seed.positions, atol=1e-12)
        np.testing.assert_array_equal(actual.positions[0], first.positions[0])
    case = dict(_synthetic_case("a"), frames=3, ci=False)
    case["methods"]["search_free"].update(parallel_denoise=True, n_oracle_calls=4)
    report._check_case(case, parallel_denoise=True)
    with pytest.raises(ValueError, match="differs from checkpoint"):
        report._check_case(case, parallel_denoise=False)


def test_preflight_rejects_missing_actions_and_non_joint_selection(tmp_path):
    rows = [
        dict(route="A", key="training", split="train", frames=5),
        dict(route="A", key="validation", split="val", frames=5),
    ]
    weights = tmp_path / "synthetic.pt"
    weights.write_bytes(b"synthetic")
    record = dict(
        epoch=1,
        t0_bands=2,
        on_mep_actions=10,
        off_mep_actions=4,
        subgoal_actions=4,
        unique_states=8,
        same_image_actions=6,
        val_joint_score=0.5,
        val_normalized_drift_mse=1,
        idpp_normalized_drift_mse=4,
        val_barrier_mae_meV=250,
    )
    history = dict(
        route="A",
        version="0.3.1",
        checkpoint_sha256=report.digest(weights),
        checkpoint_bytes=weights.stat().st_size,
        train_keys=["training"],
        val_keys=["validation"],
        model_config=dict(
            prior="idpp", parallel_denoise=True, num_layers=2, channels=96, max_step=1.5
        ),
        trainable_parameters=1_081_608,
        initial=dict(val_max_abs_correction_A=0),
        polar_sadl_center=False,
        losses=dict(clash_weight=0.25, barrier_scale_eV=0.25),
        history=[
            record,
            dict(
                record,
                epoch=2,
                val_joint_score=0.6,
                val_normalized_drift_mse=2,
                val_barrier_mae_meV=100,
            ),
        ],
        epochs=2,
        best_epoch=1,
        best_val_joint_score=0.5,
        best_val_normalized_drift_mse=1,
        best_val_barrier_mae_meV=250,
    )
    report.verify_training("A", rows, history, weights)
    with pytest.raises(ValueError, match="selection"):
        report.verify_training("A", rows, dict(history, best_epoch=2), weights)
    record["same_image_actions"] -= 1
    with pytest.raises(ValueError, match="sampling"):
        report.verify_training("A", rows, history, weights)


def test_feature_and_scaffold_audits_exclude_val_and_test_features():
    rows = [dict(route="B", split=split, frames=10) for split in ("train", "val", "ood")]
    audit = report.read(report.HERE / "cache_audit.json")
    scaffold = dict(train=1, val=1, new_training_frames=8, converged=2, min_train_idpp_pair_A=0.9)
    report.verify_cache_audits("B", rows, audit["manifest_sha256"], audit, scaffold)
    with pytest.raises(ValueError, match="scaffold audit"):
        report.verify_cache_audits(
            "B", rows, audit["manifest_sha256"], audit, dict(scaffold, new_training_frames=16)
        )
    with pytest.raises(ValueError, match="cache audit"):
        report.verify_cache_audits("B", rows, "wrong", audit, scaffold)
