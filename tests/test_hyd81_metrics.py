"""The archive can be audited without a production checkpoint or a cluster login."""

import json

import numpy as np
import pytest

from benchmarks.hyd81_ood_vasp.metrics import markdown, score, summarize


def test_band_measures_per_atom_normal_forces_and_relative_energy():
    pos = np.zeros((7, 2, 3))
    pos[:, :, 0] = np.square(np.linspace(0, 1, 7))[:, None] * [1, -1]
    forces = np.zeros_like(pos)
    forces[:, :, 0] = [12, -12]  # Entirely tangent, even with nonuniform image spacing.
    forces[[0, -1], :, 1] = 100  # Endpoint forces must be excluded.
    forces[3, 0, 1:] = [3, 4]
    e = np.array([-15.0, -14.9, -14.8, -14.7, -14.8, -14.9, -15.0])
    metrics = score(pos, e, forces, pos[3] + [1, 2, 3])
    assert metrics["peak_index"] == 3
    assert metrics["barrier_meV"] == pytest.approx(300)
    assert metrics["max_perp_eV_A"] == pytest.approx(5)
    assert metrics["rms_perp_eV_A"] == pytest.approx(5 / np.sqrt(10))
    assert metrics["saddle_rmsd_A"] == pytest.approx(0)
    assert metrics["max_bend_A"] == pytest.approx(0)
    json.dumps(metrics, allow_nan=False)
    reverse = score(pos[::-1], e[::-1], forces[::-1], pos[3])
    assert reverse == pytest.approx(metrics)


def test_bend_and_peak_rmsd_discard_only_translation():
    pos = np.zeros((3, 3, 3))
    pos[:, 0, 0] = [0, 1, 2]
    reference = pos[1].copy()
    pos[1, :, 1] = [0, 0.2, -0.2]
    pos[1] += [1, 2, -1]
    energies = [0, 1, 0]
    forces = np.zeros_like(pos)
    metrics = score(pos, energies, forces, reference)
    assert metrics["max_bend_A"] == pytest.approx(0.2)
    assert metrics["saddle_rmsd_A"] == pytest.approx(0.2 * np.sqrt(2 / 3))
    assert score(pos, energies, forces)["saddle_rmsd_A"] is None
    with pytest.raises(ValueError, match="Nonfinite"):
        score(pos, [0, np.nan, 0], forces)
    with pytest.raises(ValueError, match="reference"):
        score(pos, energies, forces, reference[0])


def test_archive_means_and_markdown_keep_splits_and_cost_ratios_separate():
    def case(split, barrier, speedup):
        methods = {}
        for name in ("linear", "idpp", "zero_shot", "polished", "reference"):
            methods[name] = dict(
                barrier_meV=barrier,
                barrier_error_meV=0,
                saddle_rmsd_A=0,
                max_perp_eV_A=0.005,
                rms_perp_eV_A=0.001,
                max_bend_A=0.1,
                n_oracle_calls=7,
                wall_time_ms=100.0,
                force_call_speedup=3.0,
                wall_speedup=speedup,
                neb_steps=0,
                energies_eV=[0, barrier / 1000, 0],
            )
        methods["zero_shot"].update(
            head_meV=barrier + 5,
            q_monotonicity=1,
            q_peak=0.45,
            pol_erank=4.5,
            delta_coeff_peak=1.2,
        )
        return {"split": split, "methods": methods}

    cases = {"A": case(1, 123, 1), "B": case(1, 250, 4), "C": case(2, 300, 3)}
    means = summarize(cases)
    assert means["1"]["zero_shot"]["head_meV"] == 191.5
    assert means["1"]["idpp"]["wall_speedup"] == 2.5
    assert means["2"]["linear"]["barrier_meV"] == 300
    assert "head_meV" not in means["2"]["linear"]
    assert "energies_eV" not in means["1"]["polished"]
    report = json.loads(json.dumps({"cases": cases, "means": means}, allow_nan=False))
    tables = markdown(report)
    assert "| **Split 1 mean** | TransJEPA | 186.50 |" in tables
    assert "| C | 305.00 | 1.0000 | 0.4500 |" in tables
