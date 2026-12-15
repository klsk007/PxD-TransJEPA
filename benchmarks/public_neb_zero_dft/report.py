"""Assemble and independently verify per-band, split and cost measurements."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from hashlib import sha256
import json

import numpy as np

from .subsets import SEED, VALIDATION_PREFIX, is_converged, select_route, validation_rows

HERE = Path(__file__).resolve().parent
NAMES = {"A": "routeA_bulk_ion_results.json", "B": "routeB_oc20neb_results.json"}
WEIGHTS = {"A": "PxD-TransJEPA-BulkIon-v0.3.1.pt", "B": "PxD-TransJEPA-OC20Slab-v0.3.1.pt"}
METHODS = ("search_free", "linear", "idpp")
PATH_METRICS = (
    "free_rmsd_A",
    "active_rmsd_A",
    "saddle_rmsd_A",
    "oracle_barrier_eV",
    "max_perp_eV_A",
)
PRIMARY = {
    "A": ("LiTraj test", "FP-DeErr disjoint", "FP-DeErr Li", "FP-DeErr Na", "Ca all"),
    "B": ("OOD",),
}
ARCHIVES = {
    "li": "nebDFT2k.zip",
    "fp": "other/deposit.gz",
    "ca": "ca_outcars_cache.tgz",
    "oc": "oc20neb_dft_trajectories_04_23_24.tar.gz",
}


def digest(path):
    s = sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(2**20), b""):
            s.update(b)
    return s.hexdigest()


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def statistics(rows, key):
    values = [i[key] for i in rows if i.get(key) is not None]
    if not values:
        return None
    return dict(
        n=len(values),
        mean=float(np.mean(values)),
        median=float(np.median(values)),
        p90=float(np.percentile(values, 90)),
        maximum=float(max(values)),
    )


def splits(route, cases):
    if route == "A":
        li = [r for r in cases if r["dataset"] == "li"]
        fp = [r for r in cases if r["dataset"] == "fp"]
        ca = [r for r in cases if r["dataset"] == "ca"]
        groups = {
            "LiTraj test": li,
            "LiTraj internal": [r for r in li if r["internal_peak"]],
            "LiTraj endpoint": [r for r in li if not r["internal_peak"]],
            "LiTraj monotonic": [r for r in li if r["monotonic"]],
            "FP-DeErr disjoint": [r for r in fp if not r["overlap"]],
            "FP-DeErr Li": [r for r in fp if r["ion"] == "Li"],
            "FP-DeErr Na": [r for r in fp if r["ion"] == "Na"],
            "Ca all": ca,
            "Ca internal": [r for r in ca if r["internal_peak"]],
            "Ca endpoint": [r for r in ca if not r["internal_peak"]],
            "Ca fixed cell": [r for r in ca if r["max_cell_delta_A"] <= 1e-5],
            "Ca variable cell": [r for r in ca if r["max_cell_delta_A"] > 1e-5],
        }
        return {k: v for k, v in groups.items() if v}
    return {
        ("OOD " + kind).strip(): [
            r for r in cases if r["split"] == "ood" and (not kind or r["reaction"] == kind)
        ]
        for kind in ("", "desorption", "dissociation", "transfer")
    }


def aggregate(rows):
    if not rows:
        raise ValueError("Empty evaluation slice")
    summary = dict(
        bands=len(rows),
        internal=sum(r["internal_peak"] for r in rows),
        monotonic=sum(r["monotonic"] for r in rows),
        dft_forward_eV=statistics(rows, "dft_forward_eV"),
        dft_backward_eV=statistics(rows, "dft_backward_eV"),
    )
    for name in METHODS:
        vals = [r["methods"][name] for r in rows]
        metrics = (
            "free_rmsd_A",
            "active_rmsd_A",
            "saddle_rmsd_A",
            "oracle_barrier_eV",
            "oracle_error_meV",
            "oracle_dft_error_meV",
            "max_perp_eV_A",
            "wall_time_ms",
            "generation_ms",
            "n_oracle_calls",
            "generation_oracle_calls",
            "idpp_steps",
        )
        if name == "search_free":
            metrics += (
                "head_eV",
                "head_error_meV",
                "q_monotonicity",
                "polar_effective_rank",
                "delta_coeff_peak",
                "adsorbate_delta_coeff_peak",
                "adsorbate_precursor",
            )
        summary[name] = {key: statistics(vals, key) for key in metrics}
        if name == "search_free":
            summary[name]["fully_monotonic"] = sum(i["q_monotonicity"] == 1 for i in vals)
            summary[name]["internal_head_error_meV"] = statistics(
                [r["methods"][name] for r in rows if r["internal_peak"]], "head_error_meV"
            )
        if name == "idpp":
            summary[name]["idpp_converged"] = sum(v["idpp_converged"] for v in vals)
    return summary


def verify_cache_audits(route, rows, manifest_hash, cache_audit, scaffold_audit):
    """Bind the read-only CRC and endpoint interpolation audits to the training split."""
    if (
        cache_audit["manifest_sha256"] != manifest_hash
        or cache_audit["counts"] != dict(li=1681, fp=154, ca=19, oc=635)
        or cache_audit["bands"] != 2489
        or not cache_audit["all_member_crc32_verified"]
    ):
        raise ValueError("Feature cache audit mismatch")
    train = [r for r in rows if r["route"] == route and r["split"] == "train"]
    val = [r for r in rows if r["route"] == route and r["split"] == "val"]
    if (
        scaffold_audit["train"] != len(train)
        or scaffold_audit["val"] != len(val)
        or scaffold_audit["new_training_frames"] != sum(r["frames"] - 2 for r in train)
        or scaffold_audit["converged"] != len(train) + len(val)
        or scaffold_audit["min_train_idpp_pair_A"] <= 0
    ):
        raise ValueError("IDPP scaffold audit mismatch")


def verify_training(route, rows, history, weights):
    """Audit split isolation, sampling and joint selection before accepting rollouts."""
    if (
        history["route"] != route
        or history["version"] != "0.3.1"
        or history["checkpoint_sha256"] != digest(weights)
        or not history["checkpoint_bytes"] == weights.stat().st_size < 25_000_000
    ):
        raise ValueError("Checkpoint provenance mismatch")
    for split in ("train", "val"):
        keys = [r["key"] for r in rows if r["route"] == route and r["split"] == split]
        if history[split + "_keys"] != keys or len(keys) != len(set(keys)):
            raise ValueError(f"{split} split mismatch")
    if set(history["train_keys"]) & set(history["val_keys"]):
        raise ValueError("Training and validation overlap")
    config = history["model_config"]
    if (
        config["prior"] != "idpp"
        or config["num_layers"] not in (2, 3)
        or config["channels"] not in (96, 128)
        or config["max_step"] < 1.5
        or not 1_000_000 <= history["trainable_parameters"] <= 2_000_000
        or history["initial"]["val_max_abs_correction_A"] != 0
        or history["polar_sadl_center"]
        or history["losses"]["clash_weight"] <= 0
    ):
        raise ValueError("Unexpected v0.3.1 training configuration or initial residual")
    steps = [r["frames"] - 1 for r in rows if r["route"] == route and r["split"] == "train"]
    expected = dict(
        t0_bands=2 * len(steps),
        on_mep_actions=sum(4 * k - 6 for k in steps),
        off_mep_actions=sum(2 * (k - 2) for k in steps),
        subgoal_actions=sum(2 * (k - 2) for k in steps),
        unique_states=2 * sum(steps),
    )
    if config.get("parallel_denoise", False):
        expected["same_image_actions"] = sum(2 * (k - 1) for k in steps)
    epochs = history["history"]
    if not epochs or len(epochs) != history["epochs"]:
        raise ValueError("Incomplete training history")
    for epoch, entry in enumerate(epochs, 1):
        if entry["epoch"] != epoch or any(entry[k] != n for k, n in expected.items()):
            raise ValueError(f"Incomplete sampling at epoch {epoch}")
        score = entry["val_normalized_drift_mse"] / max(entry["idpp_normalized_drift_mse"], 1e-8)
        score += (
            0.25 * entry["val_barrier_mae_meV"] / (1000 * history["losses"]["barrier_scale_eV"])
        )
        if not np.isfinite(score) or not np.isclose(score, entry["val_joint_score"], rtol=1e-12):
            raise ValueError(f"Incorrect joint score at epoch {epoch}")
    best = min(epochs, key=lambda h: h["val_joint_score"])
    for k in ("epoch", "val_joint_score", "val_barrier_mae_meV", "val_normalized_drift_mse"):
        if history["best_" + k] != best[k]:
            raise ValueError("Joint validation selection mismatch")


def compare_methods(rows):
    """Strict comparison of paired means. Missing saddles never count as zero error."""
    result = {}
    for metric in (*PATH_METRICS, "head_error_meV"):
        baseline_metric = "oracle_dft_error_meV" if metric == "head_error_meV" else metric
        values = []
        for row in rows:
            if metric == "saddle_rmsd_A" and not row["internal_peak"]:
                continue
            m = row["methods"]
            values.append(
                (m["search_free"][metric], m["linear"][baseline_metric], m["idpp"][baseline_metric])
            )
        if not values:
            raise ValueError(f"No eligible pairs for {metric}")
        array = np.asarray(values, dtype=float)
        if not np.isfinite(array).all():
            raise ValueError(f"Nonfinite comparison for {metric}")
        learned, linear, idpp = array.mean(axis=0).tolist()
        record = dict(
            n=len(values),
            baseline_metric=baseline_metric,
            search_free=learned,
            linear=linear,
            idpp=idpp,
            beats_both=learned < min(linear, idpp),
        )
        for i, name in enumerate(METHODS[1:], 1):
            delta = array[:, 0] - array[:, i]
            record[name + "_paired"] = dict(
                mean_delta=float(delta.mean()),
                wins=int((delta < 0).sum()),
                ties=int((delta == 0).sum()),
                losses=int((delta > 0).sum()),
            )
        result[metric] = record
    return result


def validation_gate(
    route,
    rows,
    checkpoint_hash,
    manifest_hash,
    folder=Path("measurements"),
    *,
    parallel_denoise=False,
):
    """Read only the 25 prespecified validation records bound to these exact weights."""
    cases = []
    for row in validation_rows(rows, route):
        item = read(folder / "validate" / checkpoint_hash / (row["key"] + ".json"))
        if (
            item["key"] != row["key"]
            or item["checkpoint_sha256"] != checkpoint_hash
            or item["manifest_sha256"] != manifest_hash
        ):
            raise ValueError("Validation measurement provenance mismatch")
        cases.append({**row, **item})
    for case in cases:
        _check_case(case, parallel_denoise)
    comparison = compare_methods(cases)
    return dict(
        route=route,
        parallel_denoise=parallel_denoise,
        checkpoint_sha256=checkpoint_hash,
        manifest_sha256=manifest_hash,
        selection=f"First 25 val keys sorted by SHA256('{VALIDATION_PREFIX}' + key)",
        cases=cases,
        comparisons=comparison,
        passed=all(m["beats_both"] for m in comparison.values()),
    )


def acceptance(route, cases, cost):
    groups = splits(route, cases)
    comparisons = {name: compare_methods(groups[name]) for name in PRIMARY[route]}
    path = all(c[m]["beats_both"] for c in comparisons.values() for m in PATH_METRICS)
    targets = {}
    if route == "B":
        for metric, target in (("oracle_barrier_eV", 4.97), ("max_perp_eV_A", 18.26)):
            targets[metric] = comparisons["OOD"][metric]["search_free"] < target
        targets["wall_speedup_gt_10"] = cost["wall_time_ms"]["speedup"] > 10
    return dict(comparisons=comparisons, targets=targets, passed=path and all(targets.values()))


def _read_ci_archive(rows, folder):
    """Index the historical sample, keeping only converged runs for cost comparisons."""
    index, matched = {}, {}
    for row in rows:
        if not row["ci"]:
            continue
        key = row["key"]
        path = folder / (key + ".json")
        record = read(path)
        if record["key"] != key or len(record["energies_eV"]) != row["frames"]:
            raise ValueError(f"Saved CI-NEB record does not match {key}")
        passed = is_converged(record)
        index[key] = dict(sha256=digest(path), converged=passed)
        if passed:
            matched[key] = record
    return index, matched


def _paired_ci(record, prediction):
    """Use cumulative costs as saved, including any continuation."""
    if not is_converged(record):
        raise ValueError("CI-NEB speedups require a converged climbing-image reference")
    profile = record["energies_eV"]
    result = dict(record, internal_oracle_peak=max(profile) > max(profile[0], profile[-1]))
    for k in ("n_oracle_calls", "wall_time_ms"):
        result[k + "_speedup"] = record[k] / prediction[k]
    return result


def _segments(record):
    # Most v0.3.0 references only stored totals. Do not infer an optimizer
    # or distribute costs between jobs when the phase breakdown is missing.
    if "segments" in record:
        return record["segments"]
    return [dict(record, optimizer="unsegmented", blocks=len(record["runs"]))]


def ci_summary(rows):
    sample = [r for r in rows if "ci_neb" in r]
    if not sample or not all(r["ci"] and is_converged(r["ci_neb"]) for r in sample):
        raise ValueError("Expected matched, converged CI-NEB records")
    ci = [r["ci_neb"] for r in sample]
    learned = [r["methods"]["search_free"] for r in sample]

    def total(records, key):
        return sum(r[key] for r in records)

    out = dict(
        bands=len(ci),
        converged=sum(i["converged"] for i in ci),
        continued=sum(len(i["runs"]) > 1 for i in ci),
        internal_oracle_peak=sum(i["internal_oracle_peak"] for i in ci),
        strata=dict(Counter(r["reaction"] or r["dataset"] + " " + r["ion"] for r in sample)),
        worst_residual_eV_A=max(r["neb_fmax_eV_A"] for r in ci),
    )
    for k in ("n_oracle_calls", "wall_time_ms"):
        a, b = total(ci, k), total(learned, k)
        out[k] = dict(
            ci_total=a,
            search_free_total=b,
            speedup=a / b,
            per_band_speedup=statistics(ci, k + "_speedup"),
        )
    out["optimizer_totals"] = {}
    segments = [seg for band in ci for seg in _segments(band)]
    for name in sorted({seg["optimizer"] for seg in segments}):
        group = [seg for seg in segments if seg["optimizer"] == name]
        out["optimizer_totals"][name] = {
            k: total(group, k) for k in ("n_oracle_calls", "wall_time_ms", "neb_steps")
        }
    out["by_stratum"] = {}
    for name in sorted(out["strata"]):
        group = [r for r in sample if (r["reaction"] or r["dataset"] + " " + r["ion"]) == name]
        reference = [r["ci_neb"] for r in group]
        predicted = [r["methods"]["search_free"] for r in group]
        detail = dict(
            bands=len(group),
            converged=sum(i["converged"] for i in reference),
            worst_residual_eV_A=max(i["neb_fmax_eV_A"] for i in reference),
        )
        for k in ("n_oracle_calls", "wall_time_ms"):
            a, b = total(reference, k), total(predicted, k)
            detail[k] = dict(ci_total=a, search_free_total=b, speedup=a / b)
        out["by_stratum"][name] = detail
    return out


def _check_case(case, parallel_denoise=False):
    n = case["frames"]
    if case["methods"]["search_free"].get("parallel_denoise", False) != parallel_denoise:
        raise ValueError("Rollout mode differs from checkpoint")
    e = case["dft_energies_eV"]
    assert len(e) == n == len(case["oracle_ref_energies_eV"])
    assert int(np.argmax(e)) == case["dft_peak_index"]
    assert case["internal_peak"] == (max(e) > max(e[0], e[-1]))
    assert case["dft_forward_eV"] == max(e) - e[0]
    assert case["dft_backward_eV"] == max(e) - e[-1]
    ref = case["oracle_ref_energies_eV"]
    assert case["oracle_ref_eV"] == max(ref) - ref[0]
    for method in METHODS:
        m = case["methods"][method]
        parallel = method == "search_free" and parallel_denoise
        assert m["n_oracle_calls"] == (2 * n - 2 if parallel else n)
        assert m["neb_steps"] == 0 and 0 < m["generation_ms"] <= m["wall_time_ms"]
        assert m["generation_oracle_calls"] == (n if method == "search_free" else 0)
        assert len(m["energies_eV"]) == n
        assert m["oracle_barrier_eV"] == max(m["energies_eV"]) - m["energies_eV"][0]
        assert m["oracle_error_meV"] == abs(case["oracle_ref_eV"] - m["oracle_barrier_eV"]) * 1000
        assert (
            m["oracle_dft_error_meV"] == abs(case["dft_forward_eV"] - m["oracle_barrier_eV"]) * 1000
        )
        assert (m["saddle_rmsd_A"] is not None) == case["internal_peak"]
        if case["internal_peak"]:
            assert m["saddle_rmsd_A"] == m["free_rmsd_by_image_A"][case["dft_peak_index"] - 1]
        for metric in ("free", "active"):
            by_image = m[metric + "_rmsd_by_image_A"]
            assert len(by_image) == n - 2
            assert np.isclose(np.sqrt(np.mean(np.square(by_image))), m[metric + "_rmsd_A"])
    p = case["methods"]["search_free"]
    assert p["head_error_meV"] == 1000 * abs(p["head_eV"] - case["dft_forward_eV"])
    assert p["q_monotonicity"] == float(np.mean(np.diff(p["committors"]) >= 0))
    if "ci_neb" in case:
        c = case["ci_neb"]
        assert case["ci"] and c["key"] == case["key"]
        assert is_converged(c) and c["tolerance_eV_A"] == 0.05
        assert c["runs"] and all(r["host"] and r["job_id"] for r in c["runs"])
        segments = _segments(c)
        assert segments[-1]["neb_fmax_eV_A"] == c["neb_fmax_eV_A"]
        assert len(c["energies_eV"]) == n
        assert max(c["energies_eV"]) - c["energies_eV"][0] == c["oracle_barrier_eV"]
        # Compare against the independently rescored IDPP endpoints in the
        # same cell and gauge. Batching can change float32 summation order.
        assert np.allclose(
            c["energies_eV"][:: n - 1],
            case["methods"]["idpp"]["energies_eV"][:: n - 1],
            atol=0.005,
            rtol=0,
        ), f"CI-NEB endpoint energy mismatch for {case['key']}"
        for k in ("n_oracle_calls", "wall_time_ms"):
            assert c[k + "_speedup"] == c[k] / p[k] > 0
            assert c[k] == sum(s[k] for s in segments)
        assert c["neb_steps"] == sum(s["neb_steps"] for s in segments)
        assert len(c["runs"]) == sum(s.get("blocks", 1) for s in segments)


def _check_sampling(data):
    """Replay the capped selection and verify every legacy cost against its source hash."""
    rows, route = data["manifest"], data["route"]
    sampling = data["sampling"]
    index = sampling["ci_archive"]
    assert set(index) == {r["key"] for r in rows if r["ci"]}
    converged = {k for k, item in index.items() if item["converged"]}
    selected = select_route(rows, converged, route)
    assert sampling["seed"] == SEED and selected == sampling["keys"]
    assert {r["key"] for r in data["cases"] if "ci_neb" in r} == converged
    counts = Counter(r["dataset"] for r in data["cases"])
    assert counts == (dict(li=50, fp=50, ca=19) if route == "A" else dict(oc=50))
    for name in counts:
        assert {r["key"] for r in data["cases"] if r["dataset"] == name} == set(selected[name])
    for case in data["cases"]:
        if "ci_neb" in case:
            # v0.3.0 used json.dumps with default separators and preserved key order.
            derived = {"internal_oracle_peak", "n_oracle_calls_speedup", "wall_time_ms_speedup"}
            raw = {k: v for k, v in case["ci_neb"].items() if k not in derived}
            assert sha256(json.dumps(raw).encode()).hexdigest() == index[case["key"]]["sha256"]
            assert case["ci_neb"] == _paired_ci(raw, case["methods"]["search_free"])


def check(data, weights):
    """Check exact coverage and reconstruct all directional barrier and cost errors."""
    route = data["route"]
    rows = data["manifest"]
    cases = data["cases"]
    train = data["training"]
    counts = Counter((r["dataset"], r["split"]) for r in rows)
    expected = (
        {
            ("li", "train"): 1220,
            ("li", "val"): 241,
            ("li", "test"): 220,
            ("fp", "external"): 154,
            ("ca", "external"): 19,
        }
        if route == "A"
        else {("oc", "train"): 260, ("oc", "val"): 63, ("oc", "ood"): 312}
    )
    assert counts == expected
    assert sum(i["frames"] for i in rows) == (10472 if route == "A" else 6350)
    assert len({i["key"] for i in rows}) == len(rows)
    _check_sampling(data)
    assert data["version"] == "0.3.1" and data["new_dft_calls"] == 0
    assert data["new_ci_neb_runs"] == 0
    verify_training(route, rows, train, weights)
    verify_cache_audits(
        route, rows, train["manifest_sha256"], data["cache_audit"], data["scaffold_audit"]
    )
    if route == "A":
        assert sum(bool(r["overlap"]) for r in rows) == 13
        assert not any(r["overlap"] for r in cases)
        assert Counter(r["ion"] for r in cases if r["dataset"] == "fp") == dict(Li=25, Na=25)
    else:
        ids = [
            {i["group"] for i in rows if i["split"] == split} for split in ("train", "val", "ood")
        ]
        assert len(set.union(*ids)) == sum(map(len, ids))
        assert all(i["internal_peak"] for i in cases)
        assert {i["catalyst"] for i in rows if i["split"] == "ood"}.isdisjoint(
            i["catalyst"] for i in rows if i["split"] != "ood"
        )
    gate = data["validation"]
    assert gate["route"] == route
    parallel = train["model_config"].get("parallel_denoise", False)
    assert gate["parallel_denoise"] == parallel
    assert gate["checkpoint_sha256"] == train["checkpoint_sha256"]
    assert gate["manifest_sha256"] == train["manifest_sha256"]
    assert [r["key"] for r in gate["cases"]] == [r["key"] for r in validation_rows(rows, route)]
    assert gate["passed"] == all(m["beats_both"] for m in compare_methods(gate["cases"]).values())
    by_key = {r["key"]: r for r in rows}
    for case in cases + gate["cases"]:
        assert case["checkpoint_sha256"] == train["checkpoint_sha256"]
        assert case["manifest_sha256"] == train["manifest_sha256"]
        assert all(case[k] == value for k, value in by_key[case["key"]].items())
        _check_case(case, parallel)
    assert data["ci"]["strata"] == (
        {"li Li": 8, "fp Li": 6, "fp Na": 6, "ca Ca": 5}
        if route == "A"
        else {"desorption": 3, "dissociation": 4, "transfer": 2}
    )
    assert data["ci"]["converged"] == (25 if route == "A" else 9)

    # Linux and Windows may use different NumPy reductions.
    def compare(x, y):
        if isinstance(x, dict):
            assert x.keys() == y.keys()
            for key in x:
                compare(x[key], y[key])
        elif isinstance(x, float):
            assert np.isclose(x, y, rtol=1e-12, atol=1e-12)
        else:
            assert x == y

    compare(gate["comparisons"], compare_methods(gate["cases"]))
    compare(data["ci"], ci_summary(cases))
    compare(data["acceptance"], acceptance(route, cases, data["ci"]))
    compare(data["summary"], {k: aggregate(v) for k, v in splits(route, cases).items()})


def assemble(route):
    weights = Path("checkpoints") / WEIGHTS[route]
    training = read(weights.with_suffix(".training.json"))
    rows = [r for r in read(Path("manifest.json")) if r["route"] == route]
    verify_training(route, rows, training, weights)
    if training["manifest_sha256"] != digest(Path("manifest.json")):
        raise ValueError("Inconsistent manifests")
    checkpoint_hash = digest(weights)
    parallel = training["model_config"].get("parallel_denoise", False)
    gate = validation_gate(
        route, rows, checkpoint_hash, training["manifest_sha256"], parallel_denoise=parallel
    )
    if read(Path(f"measurements/gate_{route}.json")) != gate:
        raise ValueError("Validation record is stale for these weights or data")
    index, matched = _read_ci_archive(rows, Path("measurements/ci"))
    selected = select_route(rows, set(matched), route)
    test_keys = {k for name, keys in selected.items() if not name.endswith("_val") for k in keys}
    cases = []
    for r in rows:
        key = r["key"]
        if not Path(f"cache/{key}.pt").is_file():
            raise ValueError(f"Incomplete cache {key}")
        if key not in test_keys:
            continue
        item = read(Path("measurements/eval") / checkpoint_hash / f"{key}.json")
        assert item["key"] == key
        p = item["methods"]["search_free"]
        ads = p.get("adsorbate_multipole_changes")
        peak = item["dft_peak_index"]
        p["adsorbate_precursor"] = max(ads[1:peak], default=None) if ads else None
        if key in matched:
            item["ci_neb"] = _paired_ci(matched[key], p)
        cases.append({**r, **item})
    root = Path("../PxD_TransJEPA_datasets")
    sources = [ARCHIVES[key] for key in ("li", "fp", "ca")] if route == "A" else [ARCHIVES["oc"]]
    sources += ["read_bands.py", "audit_bulk.py"]
    sources += ["fp_audit.csv", "overlap.json"] if route == "A" else ["oc_manifest.csv"]
    oracle = [
        "eqv3_nep_v1/omat24_gradient.pt",
        "Gemini_xbridge/runs/flow_gemini_dft1616_k2_heun/best.pt",
        "PxD_EPC/repo_plan_b_scf_20261214/eden-readout.yaml",
    ]
    costs = ci_summary(cases)
    report = dict(
        version="0.3.1",
        route=route,
        new_dft_calls=0,
        new_ci_neb_runs=0,
        sampling=dict(
            seed=SEED,
            keys=selected,
            ci_archive=index,
            order=f"Within each stratum, converged CI first, then ascending SHA256 of "
            f"pxd-v031/test/{SEED}/ followed by the key.",
            strata=(
                "LiTraj 36 five-image and 14 seven-image bands. FP-DeErr 25 Li and 25 Na "
                "with formulas disjoint from LiTraj. All 19 Ca."
                if route == "A"
                else "All 5 OOD desorptions, 23 dissociations and 22 transfers."
            ),
        ),
        cache_audit=read(HERE / "cache_audit.json"),
        scaffold_audit=read(HERE / "scaffold_audit.json")[route],
        archive_sha256={k: digest(root / k) for k in sources},
        oracle_sha256={k: digest(Path("..") / k) for k in oracle},
        oracle="Frozen EqV3 OMat24 gradient + DFT-1616, step-zero PxDEPC, float32",
        protocol=dict(
            inputs="initial, final and image count only. Stripped calculators, preserved site IDs",
            rollout=(
                "One-pass parallel denoising. N proposal calls plus N-2 independent scoring calls."
                if parallel
                else "Autoregressive IDPP. N calls including scoring."
            ),
            validation="Strict means below Linear and IDPP on 25 paired validation rollouts. Compare the direct head with baseline oracle barriers against DFT. Report failures and retain the same test subsets regardless of outcome.",
            acceptance="Strict means below Linear and IDPP on each primary set for free, active, saddle, barrier and perpendicular force. Route B also has thresholds on barrier, force and wall speedup.",
            geometry="interiors at matching k, sitewise MIC, mass-centered if all free. Variable Ca cell pulled back fractionally",
            active="largest endpoint MIC of named ion, or all free tag-2 adsorbates",
            head="absolute error against max(E_DFT) - E_DFT[0], meV",
            oracle="error vs frozen forward barrier on archived geometries. Perpendicular forces use improved tangents",
            precursor="largest tag-2 coefficient step strictly before DFT peak, null when peak=1",
            wall_time="ms, synchronized GPU, includes generation and scoring, excludes oracle initialization",
            ci="Reused v0.3.0 measurements/ci only. The manifest ci flag denotes original eligibility. Only converged climbing-image runs at 0.05 eV/A enter matched ratios. Legacy files lack manifest hashes. Match by key, frame count and both IDPP endpoint energies within 0.005 eV. Preserve source file hashes, job records and all continuation costs. Unsegmented totals have no optimizer breakdown.",
            costs="Force evaluations count individual geometries. Speedups divide totals over identical matched bands only. Historical and current wall times come from separate runs.",
        ),
        manifest=rows,
        training=training,
        cases=cases,
        summary={name: aggregate(group) for name, group in splits(route, cases).items()},
        ci=costs,
        validation=gate,
        acceptance=acceptance(route, cases, costs),
    )
    check(report, weights)
    path = HERE / NAMES[route]
    path.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(path, report["ci"], "acceptance passed", report["acceptance"]["passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("routes", choices=("A", "B", "AB"), default="AB", nargs="?")
    for route in parser.parse_args().routes:
        assemble(route)
