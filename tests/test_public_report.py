"""Coverage, provenance and honest speedups for the capped public study."""

import json

import pytest

from benchmarks.public_neb_zero_dft import report


def _legacy(key, *, converged=True):
    return dict(
        key=key,
        energies_eV=[-3, -2, -3],
        converged=converged,
        climb=True,
        neb_fmax_eV_A=0.04 if converged else 0.2,
        tolerance_eV_A=0.05,
        neb_steps=42,
        n_oracle_calls=44,
        wall_time_ms=200,
        runs=[dict(host="node1", job_id="42")],
    )


def test_ci_selection_and_total_cost_use_only_converged_paired_bands(tmp_path):
    rows = [
        dict(key=k, frames=3, dataset="li", reaction=None, ion="Li", ci=True)
        for k in ("a", "b", "c")
    ]
    a = _legacy("a")
    b = _legacy("b")
    b["segments"] = [
        dict(optimizer="multisecant", wall_time_ms=150, n_oracle_calls=30, neb_steps=28),
        dict(optimizer="FIRE", wall_time_ms=50, n_oracle_calls=14, neb_steps=14),
    ]
    b["runs"].append(dict(host="node2", job_id="43"))
    c = _legacy("c", converged=False)
    for item in (a, b, c):
        (tmp_path / (item["key"] + ".json")).write_text(json.dumps(item))
    index, matched = report._read_ci_archive(rows, tmp_path)
    assert set(matched) == {"a", "b"}
    assert not index["c"]["converged"]
    assert index["a"]["sha256"] == report.digest(tmp_path / "a.json")
    for row, ms in zip(rows, (5, 15, 9999), strict=True):
        pred = dict(n_oracle_calls=4, wall_time_ms=ms)
        row["methods"] = dict(search_free=pred)
        if row["key"] in matched:
            row["ci_neb"] = report._paired_ci(matched[row["key"]], pred)
    costs = report.ci_summary(rows)
    assert costs["bands"] == costs["converged"] == 2
    assert costs["continued"] == 1
    assert costs["n_oracle_calls"]["speedup"] == 88 / 8
    assert costs["wall_time_ms"]["speedup"] == 400 / 20
    assert costs["optimizer_totals"]["unsegmented"]["wall_time_ms"] == 200
    assert costs["optimizer_totals"]["FIRE"]["n_oracle_calls"] == 14
    assert "segments" not in a and "segments" not in rows[0]["ci_neb"]
    with pytest.raises(ValueError, match="converged"):
        report._paired_ci(c, pred)
    (tmp_path / "a.json").write_text(json.dumps(b))
    with pytest.raises(ValueError, match="does not match"):
        report._read_ci_archive(rows, tmp_path)


def test_replay_checks_strata_hashes_and_duplicate_measurements():
    def slab(i, split, kind):
        return dict(route="B", key=f"oc{i}", dataset="oc", reaction=kind, split=split, ci=i == 1)

    rows = [slab(i, "val", "transfer") for i in range(100, 125)]
    rows.extend(slab(i, "ood", "desorption") for i in range(5))
    rows.extend(slab(i, "ood", "dissociation") for i in range(5, 35))
    rows.extend(slab(i, "ood", "transfer") for i in range(35, 65))
    selected = report.select_route(rows, {"oc1"}, "B")
    raw = _legacy("oc1")
    index = {
        "oc1": dict(sha256=report.sha256(json.dumps(raw).encode()).hexdigest(), converged=True)
    }
    cases = [r.copy() for r in rows if r["key"] in selected["oc"]]
    pred = dict(n_oracle_calls=4, wall_time_ms=50)
    cases[1].update(methods=dict(search_free=pred), ci_neb=report._paired_ci(raw, pred))
    data = dict(
        route="B",
        manifest=rows,
        cases=cases,
        sampling=dict(seed=report.SEED, ci_archive=index, keys=selected),
    )
    report._check_sampling(data)
    with pytest.raises(AssertionError):
        report._check_sampling(dict(data, cases=cases + cases[:1]))
    cases[1]["ci_neb"]["wall_time_ms"] += 1
    with pytest.raises(AssertionError):
        report._check_sampling(data)
