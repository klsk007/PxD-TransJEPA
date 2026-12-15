"""The v0.3.1 test cap and CI preference must hold independently of model quality."""

import json
from collections import Counter

import pytest

from benchmarks.public_neb_zero_dft.subsets import is_converged, select_route, select_subsets


def _manifest():
    rows = []

    def add(dataset, split, count, **attrs):
        route = "B" if dataset == "oc" else "A"
        for _ in range(count):
            key = f"{dataset}{len(rows):04}"
            rows.append(dict(route=route, dataset=dataset, key=key, split=split, **attrs))

    add("li", "train", 10)
    add("li", "val", 30)
    add("li", "test", 50, frames=5)
    add("li", "test", 20, frames=7)
    add("fp", "external", 30, ion="Li", overlap=False)
    add("fp", "external", 30, ion="Na", overlap=False)
    add("fp", "external", 10, ion="Li", overlap=True)
    add("ca", "external", 19)
    add("oc", "val", 30)
    add("oc", "ood", 5, reaction="desorption")
    add("oc", "ood", 30, reaction="dissociation")
    add("oc", "ood", 30, reaction="transfer")
    return rows


def test_fixed_strata_and_saved_ci_priority(tmp_path):
    rows = _manifest()
    by_key = {r["key"]: r for r in rows}
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(rows))
    ci = tmp_path / "measurements" / "ci"
    ci.mkdir(parents=True)
    sampled = select_subsets(tmp_path)
    manifest.write_text(json.dumps(rows[::-1]))
    assert select_subsets(tmp_path) == sampled
    assert {k: len(v) for k, v in sampled.items()} == dict(
        li=50, fp=50, ca=19, oc=50, li_val=25, oc_val=25
    )
    assert len(set().union(*sampled.values())) == 219
    assert Counter(by_key[k]["frames"] for k in sampled["li"]) == {5: 36, 7: 14}
    assert Counter(by_key[k]["ion"] for k in sampled["fp"]) == {"Li": 25, "Na": 25}
    assert Counter(by_key[k]["reaction"] for k in sampled["oc"]) == {
        "desorption": 5,
        "dissociation": 23,
        "transfer": 22,
    }
    for dataset in ("li", "oc"):
        assert all(by_key[k]["split"] == "val" for k in sampled[dataset + "_val"])

    excluded = [r for r in rows if r["dataset"] == "fp" and r["key"] not in sampled["fp"]]
    eligible = next(r["key"] for r in excluded if not r["overlap"])
    overlapping = next(r["key"] for r in excluded if r["overlap"])
    reference = dict(converged=True, climb=True, neb_fmax_eV_A=0.05)
    assert is_converged(reference)
    assert not is_converged(dict(reference, converged=False))
    assert not is_converged(dict(reference, climb=False))
    assert not is_converged(dict(reference, neb_fmax_eV_A=0.05001))
    for key in (eligible, overlapping):
        (ci / f"{key}.json").write_text(json.dumps(dict(reference, key=key)))
    chosen = select_subsets(tmp_path)
    assert set(chosen["fp"]) - set(sampled["fp"]) == {eligible}
    assert len(chosen["fp"]) == 50 and all(not by_key[k]["overlap"] for k in chosen["fp"])
    assert all(chosen[k] == sampled[k] for k in sampled if k != "fp")


def test_missing_or_duplicate_records_do_not_lead_to_resampling():
    rows = _manifest()
    with pytest.raises(ValueError, match="Duplicate"):
        select_route(rows + [rows[-1]], set(), "B")
    with pytest.raises(ValueError, match="Insufficient"):
        select_route([r for r in rows if r.get("ion") != "Na"], set(), "A")


def test_campaign_measures_only_prespecified_keys_and_never_runs_ci(monkeypatch, tmp_path):
    from benchmarks.public_neb_zero_dft import evaluate_public, pipeline

    monkeypatch.chdir(tmp_path)
    rows = _manifest()
    (tmp_path / "manifest.json").write_text(json.dumps(rows))
    selection = select_subsets(tmp_path)
    with pytest.raises(ValueError, match="Maximum 50"):
        evaluate_public.evaluate_route("B", None, None, rows, tmp_path, tmp_path, shards=4)
    with pytest.raises(ValueError, match="Invalid"):
        pipeline.run("AB", "ci", 0, 1)
    with pytest.raises(ValueError, match="Invalid"):
        evaluate_public.evaluate_route("A", None, None, [], tmp_path, tmp_path, mode="ci")

    phases = []

    def record(stage, keys):
        phases.append((stage, keys))

    def gate(route, rows, history, *, save):
        assert save
        record("gate", route)
        return {"passed": False}

    def fake_measure(route, model, oracle, bands, cache, dest, *, mode, **kwargs):
        (row,) = bands
        record(mode, row["key"])

    class FakeOracle:
        device = "cpu"

        def energy_forces_batch(self, images):
            pass

    monkeypatch.setattr(pipeline, "universal", FakeOracle)
    monkeypatch.setattr(pipeline, "clean_geometry", lambda x: x)
    monkeypatch.setattr(pipeline, "load_model", lambda *args: object())
    monkeypatch.setattr(pipeline, "training_history", lambda *args: dict(checkpoint_sha256="test"))
    monkeypatch.setattr(pipeline, "verify_gate", gate)
    monkeypatch.setattr(pipeline, "evaluate_route", fake_measure)
    (tmp_path / "bands").mkdir()
    monkeypatch.setattr(pipeline.pickle, "load", lambda _: {"geometry": [None]})
    (tmp_path / "bands/li0000.pkl").touch()
    pipeline.run("AB", "campaign", 0, 1)
    assert len(phases) == 50 + 2 + 169
    assert phases[50:52] == [("gate", "A"), ("gate", "B")]
    assert {k for stage, k in phases if stage == "eval"} == set().union(
        *(selection[k] for k in ("li", "fp", "ca", "oc"))
    )
    assert [k for stage, k in phases if stage == "validate"] == selection["li_val"] + selection[
        "oc_val"
    ]
