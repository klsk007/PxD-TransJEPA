"""Render measured README tables from checked JSON and the matching weights."""

from pathlib import Path

from .report import HERE, METHODS, NAMES, PATH_METRICS, WEIGHTS, check, read

START = "<!-- public-neb-results -->"
END = "<!-- /public-neb-results -->"


def value(record, metric, digits=3, summary="mean"):
    stat = record[metric]
    return "—" if stat is None else f"{stat[summary]:.{digits}f}"


def _metric_names():
    return {
        "free_rmsd_A": "Free RMSD (Å)",
        "active_rmsd_A": "Active RMSD (Å)",
        "saddle_rmsd_A": "Saddle RMSD (Å)",
        "oracle_barrier_eV": "Oracle barrier (eV)",
        "max_perp_eV_A": "Max F⊥ (eV/Å)",
        "head_error_meV": "DFT barrier MAE (meV)",
    }


def validation_table(gate):
    rows = [
        "#### Validation rollouts",
        "",
        "Each route uses the first 25 validation keys sorted by SHA-256 of "
        "`pxd-v031/validation/` followed by the key. Saddle errors use internal peaks. "
        "The last row compares the direct head to oracle-scored interpolation barriers "
        "against the same archived DFT labels.",
        "",
        "| Mean | Bands | TransJEPA | Linear | IDPP | Below both |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for k, label in _metric_names().items():
        v = gate["comparisons"][k]
        rows.append(
            f"| {label} | {v['n']} | {v['search_free']:.5f} | {v['linear']:.5f} | "
            f"{v['idpp']:.5f} | {'Yes' if v['beats_both'] else 'No'} |"
        )
    return rows


def target_table(report):
    outcome = report["acceptance"]
    rows = [
        "#### Held-out comparisons",
        "",
        "Each cell records whether the TransJEPA mean was strictly below both baselines "
        "on the same eligible bands. Per-band wins, ties and losses are in the JSON.",
        "",
        "| Set | Free | Active | Saddle | Oracle barrier | Max F⊥ |",
        "|---|---|---|---|---|---|",
    ]
    for label, comparison in outcome["comparisons"].items():
        indicators = ["Yes" if comparison[m]["beats_both"] else "No" for m in PATH_METRICS]
        rows.append(f"| {label} | " + " | ".join(indicators) + " |")
    if report["route"] == "B":
        metrics = outcome["comparisons"]["OOD"]
        speedup = report["ci"]["wall_time_ms"]["speedup"]
        rows.extend(
            [
                "",
                f"The OOD target thresholds were <4.97 eV and <18.26 eV/Å. "
                f"The respective means were {metrics['oracle_barrier_eV']['search_free']:.4f} eV "
                f"and {metrics['max_perp_eV_A']['search_free']:.4f} eV/Å. "
                f"The time ratio on {report['ci']['bands']} matched bands was "
                f"{speedup:.2f}× against a target of >10×.",
            ]
        )
    return rows


def tables(data):
    rows = [
        "### v0.3.1 held-out results",
        "",
        "Every method takes zero NEB steps. Means use the same bands within each set. "
        "Only bands with an internal DFT peak contribute to saddle RMSD. "
        "The last column compares each generated path’s oracle barrier with the DFT barrier.",
        "",
        "| Set | Bands / saddles | Method | Free Å | Active Å | Saddle Å | "
        "Oracle barrier eV | Max F⊥ eV/Å | Barrier MAE meV |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|",
    ]
    names = dict(search_free="TransJEPA", linear="MIC Linear", idpp="IDPP")
    for route, label in [
        ("A", "LiTraj test"),
        ("A", "FP-DeErr disjoint"),
        ("A", "Ca all"),
        ("B", "OOD"),
    ]:
        v = data[route]["summary"][label]
        for method in ("linear", "idpp", "search_free"):
            m = v[method]
            values = " | ".join(value(m, k, 4) for k in PATH_METRICS)
            title = "OC20NEB OOD" if label == "OOD" else label
            rows.append(
                f"| {title} | {v['bands']} / {v['internal']} | {names[method]} | "
                f"{values} | {value(m, 'oracle_dft_error_meV', 2)} |"
            )
    rows.append("")
    for route, title in (("A", "Route A · bulk ion migration"), ("B", "Route B · catalytic slabs")):
        d = data[route]
        h = d["training"]
        rows.extend(
            [
                f"### {title}",
                "",
                f"[{WEIGHTS[route]}](checkpoints/{WEIGHTS[route]}) "
                f"contains {h['trainable_parameters']:,} trainable parameters in "
                f"{h['checkpoint_bytes']:,} bytes. Validation selected epoch {h['best_epoch']} "
                f"of {h['epochs']} at joint score {h['best_val_joint_score']:.5f}, "
                f"normalized drift MSE {h['best_val_normalized_drift_mse']:.5f} "
                f"and forward MAE {h['best_val_barrier_mae_meV']:.2f} meV. "
                f"[Full Route {route} report](benchmarks/public_neb_zero_dft/{NAMES[route]})",
                "",
                d["protocol"]["rollout"] + " N counts both endpoints and all interior images.",
                "",
                *validation_table(d["validation"]),
                "",
                *target_table(d),
                "",
                "<details>",
                "<summary>Subgroups, direct head error, oracle diagnostics and costs</summary>",
                "",
                "Subgroups overlap. The Oracle MAE column uses the frozen barrier on "
                "the archived reference path as its target. Head MAE uses DFT labels.",
                "",
                "| Set | Bands | Internal | Monotonic | DFT forward mean (eV) | Head MAE (meV) | Internal head MAE (meV) |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for label, v in d["summary"].items():
            p = v["search_free"]
            rows.append(
                f"| {label} | {v['bands']} | {v['internal']} | {v['monotonic']} | "
                f"{value(v, 'dft_forward_eV')} | {value(p, 'head_error_meV', 2)} | "
                f"{value(p, 'internal_head_error_meV', 2)} |"
            )
        rows.extend(
            [
                "",
                "| Set | Method | Free Å | Active Å | Active P90 Å | Saddle Å | Oracle barrier eV | Oracle MAE meV | Max F⊥ eV/Å | Proposal calls | Total calls | Proposal ms | Total ms |",
                "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for label, v in d["summary"].items():
            for method in METHODS:
                m = v[method]
                rows.append(
                    f"| {label} | {names[method]} | {value(m, 'free_rmsd_A', 4)} | "
                    f"{value(m, 'active_rmsd_A', 4)} | {value(m, 'active_rmsd_A', 4, 'p90')} | "
                    f"{value(m, 'saddle_rmsd_A', 4)} | {value(m, 'oracle_barrier_eV', 4)} | "
                    f"{value(m, 'oracle_error_meV', 2)} | "
                    f"{value(m, 'max_perp_eV_A')} | {value(m, 'generation_oracle_calls', 2)} | "
                    f"{value(m, 'n_oracle_calls', 2)} | {value(m, 'generation_ms', 1)} | "
                    f"{value(m, 'wall_time_ms', 1)} |"
                )
        rows.append("")
        if route == "B":
            rows.extend(
                [
                    "| Surface set | Mean nondecreasing fraction | Fully monotonic | All Δc at peak | Adsorbate Δc at peak | Adsorbate precursor | Eligible |",
                    "|---|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for label, v in d["summary"].items():
                p = v["search_free"]
                rows.append(
                    f"| {label} | {value(p, 'q_monotonicity', 4)} | {p['fully_monotonic']}/{v['bands']} | "
                    f"{value(p, 'delta_coeff_peak', 4)} | {value(p, 'adsorbate_delta_coeff_peak', 4)} | "
                    f"{value(p, 'adsorbate_precursor', 4)} | {(p['adsorbate_precursor'] or {}).get('n', 0)} |"
                )
            rows.append("")
        rows.extend(["</details>", ""])
    rows.extend(
        [
            "### CI-NEB costs on the matched subsets",
            "",
            "These are historical CI totals divided by current totals on the same keys. "
            "All scoring calls and recorded continuation costs are included. "
            "The jobs ran at different times. Only one matched record breaks down "
            "cost by optimizer. The others appear as unsegmented.",
            "",
            "| Route and stratum | Converged | Worst residual eV/Å | CI calls | TransJEPA calls | Call ratio | CI seconds | TransJEPA seconds | Time ratio |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    strata = {
        "li Li": "LiTraj",
        "fp Li": "FP-DeErr Li",
        "fp Na": "FP-DeErr Na",
        "ca Ca": "Ca",
    }
    for route, d in data.items():
        c = d["ci"]
        for name, group in [("all", c), *c["by_stratum"].items()]:
            n, t = group["n_oracle_calls"], group["wall_time_ms"]
            label = strata.get(name, name.capitalize())
            rows.append(
                f"| {route} · {label} | {group['converged']}/{group['bands']} | {group['worst_residual_eV_A']:.6f} | "
                f"{n['ci_total']:,} | {n['search_free_total']:,} | {n['speedup']:.2f}× | "
                f"{t['ci_total'] / 1000:.2f} | {t['search_free_total'] / 1000:.2f} | {t['speedup']:.2f}× |"
            )
    rows.extend(
        [
            "",
            "| Route | Optimizer | Steps | Calls | Seconds |",
            "|---|---|---:|---:|---:|",
        ]
    )
    for route, d in data.items():
        for name, totals in d["ci"]["optimizer_totals"].items():
            rows.append(
                f"| {route} | {name} | {totals['neb_steps']:,} | "
                f"{totals['n_oracle_calls']:,} | {totals['wall_time_ms'] / 1000:.2f} |"
            )
    for route, d in data.items():
        c = d["ci"]
        rows.append("")
        rows.append(
            f"Route {route} continued {c['continued']} "
            f"{'band' if c['continued'] == 1 else 'bands'} across jobs. "
            f"The frozen CI profile had an internal maximum on "
            f"{c['internal_oracle_peak']} of {c['bands']} bands."
        )
    return "\n".join(rows).rstrip()


def render():
    root = HERE.parents[1]
    reports = {k: read(HERE / name) for k, name in NAMES.items()}
    for k, v in reports.items():
        check(v, root / "checkpoints" / WEIGHTS[k])
    path = Path(root / "README.md")
    before, rest = path.read_text(encoding="utf-8").split(START)
    _, after = rest.split(END)
    path.write_text(
        before + START + "\n\n" + tables(reports) + "\n\n" + END + after, encoding="utf-8"
    )


if __name__ == "__main__":
    render()
