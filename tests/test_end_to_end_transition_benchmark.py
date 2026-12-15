"""No reference files are read. Each test run refits and re-solves the band."""

import json

import numpy as np
import torch

from benchmarks.run_hydride_proton_hop_bench import run_benchmark
from pxd_trans_jepa._path import neb_components


def test_neural_ci_neb_on_periodic_interstitial_proton_hop():
    report = run_benchmark()
    json.dumps(report, allow_nan=False)
    pure, linear = report["search_free"], report["linear"]
    ref, warm = report["reference"], report["polished"]
    fit = report["training"]
    assert fit["endpoint_fmax_eV_A"] < 1e-7
    assert fit["endpoint_scf_iterations"] > 0
    assert fit["endpoint_delta_coeff_norm"] > 1e-3
    assert fit["endpoint_scf_residual_rms"] < 1e-11
    assert fit["stage1_updates"] > 0 and fit["stage2_force_calls"] > 0
    losses = fit["stage2_closure_losses"]
    assert losses[-1] < 0.25 * losses[0]

    # Three acoustic modes in both spectra, one negative direction only at TS.
    minimum = np.array(report["validation"]["endpoint_hessian_eV_A2"])
    saddle = np.array(report["validation"]["saddle_hessian_eV_A2"])
    assert np.max(np.abs(minimum[:3])) < 1e-10 and minimum[3] > 1e-3
    assert saddle[0] < -1e-2 and np.max(np.abs(saddle[1:4])) < 1e-10
    assert saddle[4] > 1e-3
    assert ref["climb"] and ref["converged"] and ref["neb_fmax_eV_A"] < 1e-5
    assert ref["evaluated_barrier_eV"] > 0.004
    assert pure["saddle_index"] == ref["saddle_index"] == 2
    energy = np.asarray(pure["energies_eV"])
    assert np.all(np.diff(energy[:3]) > 0) and np.all(np.diff(energy[2:]) < 0)
    assert abs(energy[0] - energy[-1]) < 1e-12
    q = np.asarray(pure["committors"])
    assert 0 < q[0] < 0.1 and 1 - 1e-8 < q[-1] <= 1
    assert np.all(np.diff(q) > 0) and pure["committor_monotonicity"] == 1
    assert abs(q[2] - 0.5) < 0.06
    assert pure["polar_effective_rank"] > 2.0
    assert pure["multipole_changes"][0] == 0
    assert min(pure["multipole_changes"][1:]) > 1e-4
    assert pure["barrier_error_meV"] < min(0.1, 0.1 * linear["barrier_error_meV"])
    assert abs(pure["predicted_barrier_eV"] - ref["evaluated_barrier_eV"]) < 0.0005
    assert pure["max_perp_force_eV_A"] < 0.5 * linear["max_perp_force_eV_A"]
    assert pure["saddle_rmsd_A"] < 0.02
    assert pure["neb_steps"] == 0 and pure["n_oracle_calls"] == len(energy) == 5
    assert ref["n_oracle_calls"] > 10 * pure["n_oracle_calls"]
    assert warm["neb_steps"] == 3 and warm["n_oracle_calls"] > pure["n_oracle_calls"]
    assert warm["max_perp_force_eV_A"] < pure["max_perp_force_eV_A"]
    assert all(row["wall_time_ms"] > 0 for row in (pure, warm, ref, linear))


def test_upwind_tangent_weights_and_energy_gradients():
    pos = torch.tensor(
        [[[0.0, 0.0, 0.0]], [[1.0, 0.0, 0.0]], [[1.0, 1.0, 0.0]]], dtype=torch.float64
    )
    forces = torch.zeros_like(pos)
    forces[1, 0, 0] = 1
    for values, tangent in (
        ([0, 1, 2], [0, 1, 0]),
        ([2, 1, 0], [1, 0, 0]),
        ([0, 3, 2], [1, 3, 0]),
        ([2, 3, 0], [3, 1, 0]),
        ([1, 1, 1], [1, 1, 0]),
    ):
        e = pos.new_tensor(values, requires_grad=True)
        normal, along = neb_components(pos, e, forces)
        unit = pos.new_tensor(tangent)
        unit = unit / unit.norm()
        torch.testing.assert_close(along[0], unit[0], rtol=0, atol=1e-14)
        torch.testing.assert_close(normal[0, 0], forces[1, 0] - unit[0] * unit, rtol=0, atol=1e-14)
        if values[1] == 3:
            assert torch.autograd.grad(along.sum(), e)[0].norm() > 1e-3
