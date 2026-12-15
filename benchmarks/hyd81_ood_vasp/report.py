"""Verify downloaded artifacts and render measured README sections, without CUDA."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.mep import NEB

from pxd_trans_jepa import IsomorphicIntentOperator

from .metrics import markdown, score, summarize
from .run_hyd81_ood_gpu_bench import ALL, CHECKPOINT, LARGE, SCF_HASH, TRAIN, UNIT, sha
from .run_vasp_saddle_audit import EXPECTED, FRAMES, PAWS

HERE = Path(__file__).parent
BEGIN = "<!-- hyd81-results -->"
END = "<!-- /hyd81-results -->"


def digest(record):
    return hashlib.sha256((json.dumps(record, indent=2) + "\n").encode()).hexdigest()


def check_reference(run):
    """Reconstruct ASE residuals from the archived Cartesian data on CPU."""
    pair = run["endpoints"]
    ref = run["reference"]
    band = []
    for x, energy, forces in zip(
        ref["positions_A"], ref["energies_eV"], ref["forces_eV_A"], strict=True
    ):
        im = Atoms(pair["numbers"], positions=x, cell=pair["cell"], pbc=True)
        im.calc = SinglePointCalculator(im, energy=energy, forces=np.asarray(forces))
        band.append(im)
    assert len(band) == 7
    for im, key in zip((band[0], band[-1]), "AB"):
        delta = im.positions - np.asarray(pair[key])
        np.testing.assert_allclose(delta - delta.mean(0), 0, atol=1e-10)
        assert np.linalg.norm(im.get_forces(), axis=1).max() < 0.001
    neb = NEB(band, k=ref.get("spring_eV_A2", 3.0), method="improvedtangent", climb=True)
    force = np.linalg.norm(neb.get_forces(), axis=1).max()
    np.testing.assert_allclose(force, ref["neb_fmax_eV_A"], atol=1e-9)
    assert force < 0.005 and 0 < ref["peak_index"] < 6
    assert np.argmax(neb.energies) == ref["peak_index"]
    np.testing.assert_allclose(1000 * (max(neb.energies) - neb.energies[0]), ref["barrier_meV"])


def check(report, audit):
    meta = report["training"]
    weights = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    # Validate against the release that produced the archived measurements.
    assert report["version"] == "0.2.0"
    assert meta["checkpoint_sha256"] == sha(CHECKPOINT)
    assert CHECKPOINT.stat().st_size == meta["checkpoint_bytes"] < 1_000_000
    assert tuple(weights["cases"]) == tuple(meta["cases"]) == TRAIN
    assert weights["oracle"]["sha256"] == SCF_HASH == meta["oracle_sha256"]
    assert meta["reference_labels"] == 0 and report["images"] == 7
    assert weights["dtype"] == "float32" and weights["config"] == meta["config"]
    model = IsomorphicIntentOperator(**weights["config"])
    model.load_state_dict(weights["state_dict"], strict=True)
    assert all(torch.isfinite(p).all() and p.dtype == torch.float32 for p in model.parameters())
    assert set(report["cases"]) == set(UNIT + LARGE)
    assert set(report["preflight"]) == set(ALL)
    assert set(audit["cases"]) == set(UNIT)
    for path, expected in EXPECTED.items():
        assert audit["provenance"]["model_sha256"][path.as_posix()] == expected
    assert meta["total_force_calls"] == (
        meta["endpoint_force_calls"]
        + meta["stage1_force_calls"]
        + meta["stage2_force_calls"]
        + meta["calibration"]["force_calls"]
    )
    assert summarize(report["cases"]) == report["means"]
    for case in ALL:
        run = report["preflight"][case]
        check_reference(run)
        endpoint_hash = digest(run["endpoints"])
        assert endpoint_hash == run["stability"]["endpoint_hash"]
        ref = run["reference"]
        assert run["valid"] and run["setup"]["checkpoint_sha256"] == SCF_HASH
        assert ref["neb_fmax_eV_A"] < 0.005 and ref["barrier_meV"] >= 50
        assert ref["max_bend_A"] > 0.01 and run["initial"]["max_perp_eV_A"] > 0.05
        assert max(run["endpoints"]["fmax"]) < 0.001
        for key in ("A", "B"):
            eig = run["stability"][key]
            assert eig["fmax"] < 0.001 and min(eig["eigenvalues"]) > 0
            assert len(eig["eigenvalues"]) == 3 * len(run["endpoints"]["numbers"]) - 3
        if case in TRAIN:
            assert meta["endpoint_hashes"][case] == endpoint_hash
            continue
        item = report["cases"][case]
        assert (
            item["endpoint_hash"] == endpoint_hash
            and item["setup"]["checkpoint_sha256"] == SCF_HASH
        )
        assert item["split"] == (1 if case in UNIT else 2)
        assert item["checkpoint_sha256"] == meta["checkpoint_sha256"]
        rows = item["methods"]
        pred = rows["zero_shot"]
        assert pred["q_peak"] == pred["committors"][pred["peak_index"]]
        assert pred["q_monotonicity"] == (np.diff(pred["committors"]) >= 0).mean()
        assert pred["delta_coeff_peak"] == pred["multipole_changes"][pred["peak_index"]]
        assert rows["reference"]["positions_A"] == ref["positions_A"]
        assert rows["zero_shot"]["n_oracle_calls"] == 8
        assert rows["polished"]["neb_steps"] == 3
        peak = ref["positions_A"][ref["peak_index"]]
        for name, row in rows.items():
            assert len(row["energies_eV"]) == 7 and row["wall_time_ms"] > 0
            if name in ("zero_shot", "linear", "idpp"):
                assert row["neb_steps"] == 0
            test = score(row["positions_A"], row["energies_eV"], row["forces_eV_A"], peak)
            for k, v in test.items():
                np.testing.assert_allclose(row[k], v, atol=1e-9)
            np.testing.assert_allclose(
                abs(row["barrier_meV"] - ref["barrier_meV"]), row["barrier_error_meV"]
            )
        if case not in UNIT:
            continue
        record = audit["cases"][case]
        assert record["paw"] == [PAWS[case], "H_h"]
        assert item["frames"] == record["geometry"]
        assert digest(item["frames"]) == record["frames_sha256"]
        frames = record["frames"]
        assert set(frames) == set(FRAMES)
        reactant = frames["R_A"]
        for label, row in frames.items():
            assert row["converged"] and row["grid"] == reactant["grid"]
            assert row["k_mesh"] == reactant["k_mesh"]
            assert row["max_header_fractional_difference"] <= 5e-7 + 1e-12
            np.testing.assert_allclose(row["force_norm_eV_A"], np.linalg.norm(row["forces_eV_A"]))
            np.testing.assert_allclose(
                row["fmax_eV_A"], np.linalg.norm(row["forces_eV_A"], axis=1).max()
            )
            assert abs(row["integrated_valence_vasp_e"] - row["nelect"]) < 0.001
            assert row["E_rho_pct"] >= 0
            for key in ("TOTEN", "sigma0"):
                np.testing.assert_allclose(
                    row["barrier_" + key + "_meV"],
                    1000 * (row[key + "_eV"] - reactant[key + "_eV"]),
                )
            if label != "R_A":
                for field, scale in (
                    ("E_delta_Ne_pct", "nelect"),
                    ("E_delta_rel_pct", "delta_vasp_l1_e"),
                    ("E_delta_rel_total_valence_pct", "delta_total_vasp_l1_e"),
                ):
                    np.testing.assert_allclose(
                        row[field], 100 * row["delta_error_l1_e"] / row[scale]
                    )
            method, i = {
                "R_A": ("linear", 0),
                "R_linear_mid": ("linear", 3),
                "R_TransJEPA_saddle": ("zero_shot", rows["zero_shot"]["peak_index"]),
                "R_CINEB_saddle": ("reference", ref["peak_index"]),
            }[label]
            diff = np.array(item["frames"]["frames"][label]) - np.array(
                rows[method]["positions_A"][i]
            )
            np.testing.assert_allclose(diff - diff.mean(axis=0), 0, atol=1e-6)


def preflight(report):
    lines = [
        "### Vacancy hops and endpoint stability",
        "",
        "The last two columns give the largest displacement from the endpoint chord and "
        "the final ASE force maximum, including the climbing image. The minimum curvature "
        "is the lowest internal Cartesian Hessian eigenvalue across both endpoints in eV/Å².",
        "",
        "| Case | Atoms | Max endpoint force (eV/Å) | Min curvature | Linear (meV) | "
        "CI-NEB (meV) | Bend (Å) | CI force (eV/Å) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for case in TRAIN + UNIT + LARGE:
        x = report["preflight"][case]
        ref = x["reference"]
        val = min(x["stability"][k]["lambda_min"] for k in "AB")
        lines.append(
            f"| {case} | {len(x['endpoints']['numbers'])} | "
            f"{max(x['endpoints']['fmax']):.3g} | {val:.4f} | "
            f"{x['initial']['barrier_meV']:.2f} | {ref['barrier_meV']:.2f} | "
            f"{ref['max_bend_A']:.4f} | {ref['neb_fmax_eV_A']:.5f} |"
        )
    return "\n".join(lines)


def vasp_tables(audit):
    energy = [
        "### VASP 6.3.2 single points",
        "",
        "Energies are frame minus reactant at fixed lattice. The force norm is over all "
        "3N Cartesian components. The last column is the largest individual atomic norm.",
        "",
        "| Case | Frame | ΔTOTEN (meV) | ΔE(σ→0) (meV) | ‖F‖ (eV/Å) | Max F (eV/Å) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    density = [
        "### Full-grid CHGCAR comparison",
        "",
        "| Case | Frame | Grid | Nₑ | Eρ (%) | EΔ,Nₑ (%) | EΔ,rel (%) | EΔ,rel total (%) |",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for name, case in audit["cases"].items():
        for label, frame in zip(("A", "Linear midpoint", "TransJEPA", "CI-NEB"), FRAMES):
            row = case["frames"][frame]
            energy.append(
                f"| {name} | {label} | {row['barrier_TOTEN_meV']:.2f} | "
                f"{row['barrier_sigma0_meV']:.2f} | {row['force_norm_eV_A']:.4f} | "
                f"{row['fmax_eV_A']:.4f} |"
            )
            grid = "×".join(map(str, row["grid"]))
            delta = " | ".join(
                f"{row[key]:.3f}" if key in row else "—"
                for key in ("E_delta_Ne_pct", "E_delta_rel_pct", "E_delta_rel_total_valence_pct")
            )
            density.append(
                f"| {name} | {label} | {grid} | {row['nelect']:g} | "
                f"{row['E_rho_pct']:.3f} | {delta} |"
            )
    return "\n".join(energy + [""] + density)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-readme", action="store_true")
    args = parser.parse_args()
    report, audit = (
        json.loads((HERE / name).read_text(encoding="utf-8"))
        for name in ("hyd81_ood_results.json", "vasp_saddle_chgcar_audit.json")
    )
    check(report, audit)
    tables = "\n\n".join([preflight(report), markdown(report).strip(), vasp_tables(audit)])
    if args.update_readme:
        readme = Path("README.md")
        old = readme.read_text(encoding="utf-8")
        if old.count(BEGIN) != 1 or old.count(END) != 1:
            raise ValueError("Need one pair of Hyd81 table markers")
        first, rest = old.split(BEGIN)
        readme.write_text(
            first + BEGIN + "\n" + tables + "\n" + END + rest.split(END)[1],
            encoding="utf-8",
            newline="\n",
        )
    else:
        print(tables)


if __name__ == "__main__":
    main()
