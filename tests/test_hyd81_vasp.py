"""Offline tests for the Hyd81 hard-PAW audit, using synthetic arrays and text."""

import io
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.io import read, write

from benchmarks.hyd81_ood_vasp import run_vasp_saddle_audit as audit


def test_six_decimal_header_and_full_precision_sad(tmp_path, monkeypatch):
    from pxd_epc import vasp_io

    poscar = Atoms("H", cell=np.eye(3), scaled_positions=[[0.99999951, 0, 0]], pbc=True)
    write(tmp_path / "POSCAR", poscar, format="vasp", direct=True)
    header = poscar.copy()
    header.positions[:] = 0
    grid = np.ones((2, 2, 2))
    monkeypatch.setattr(vasp_io, "read_chgcar", lambda _: (header, grid))

    def sad(atoms, shape, path):
        np.testing.assert_allclose(atoms.positions, poscar.positions, atol=1e-14, rtol=0)
        return grid, 1

    monkeypatch.setattr(vasp_io, "compute_sad_from_potcar", sad)
    state = SimpleNamespace(coeff=None, scf_iters=1, scf_residual_rms=0)
    model = SimpleNamespace(predict_grid_density=lambda *args, **kwargs: grid * 0)
    oracle = SimpleNamespace(extract_state=lambda *args, **kwargs: state, model=model)
    record = dict(grid=list(grid.shape), nelect=1)
    audit.audit_grid(oracle, tmp_path, record, None)
    assert record["max_header_fractional_difference"] == pytest.approx(4.9e-7)
    header.positions[0, 0] = 0.000001
    with pytest.raises(ValueError, match="coordinates"):
        audit.audit_grid(oracle, tmp_path, record, None)


def test_vasp_converged_final_energy_forces_and_density_grid():
    out = """vasp.6.3.2
generate k-points for: 11 11 11
NKPTS = 444 NBANDS= 18
dimension x,y,z NGXF= 56 NGYF= 56 NGZF= 56
support grid NGXF= 112 NGYF= 112 NGZF= 112
NELECT = 17.0000
free energy TOTEN = -4.000000 eV
aborting loop because EDIFF is reached
POSITION                  TOTAL-FORCE (eV/Angst)
-------------------------------------------------
0 0 0  3.0 0.0 0.0
1 1 1  0.0 0.0 -4.0
-------------------------------------------------
free  energy   TOTEN  = -5.12 eV
energy  without entropy= -5.32 energy(sigma->0) = -5.22
General timing and accounting
Elapsed time (sec): 60.2
"""
    result = audit.parse_outcar(out, 2)
    assert result["grid"] == [56] * 3
    assert result["k_mesh"] == [11] * 3
    assert result["TOTEN_eV"] == -5.12
    assert result["sigma0_eV"] == -5.22
    assert result["force_norm_eV_A"] == 5
    assert result["fmax_eV_A"] == 4
    with pytest.raises(ValueError, match="convergence"):
        audit.parse_outcar(out.replace("EDIFF is reached", "NELM reached"), 2)


def test_vasp_deformation_and_total_grid_denominators_differ():
    sad = np.ones((1, 1, 2))
    offset = np.array([[[0.1, -0.1]]])
    first, reactant = audit.density_errors(sad, sad, offset, 10, 10)
    assert first["E_rho_pct"] == pytest.approx(10)
    assert "E_delta_rel_pct" not in first
    shifted = sad + 2 * offset
    dft = shifted + 4 * offset
    row, _ = audit.density_errors(dft, shifted, 3 * offset, 10, 10, reactant)
    assert row["integrated_valence_vasp_e"] == pytest.approx(10)
    assert row["E_rho_pct"] == pytest.approx(10)
    assert row["E_delta_Ne_pct"] == pytest.approx(20)
    assert row["E_delta_rel_pct"] == pytest.approx(50)
    assert row["E_delta_rel_total_valence_pct"] == pytest.approx(100 / 3)
    with pytest.raises(ValueError, match="grids"):
        audit.density_errors(sad.T, sad.T, offset.T, 10, 10, reactant)


def test_vasp_preserves_reference_kspacing_and_locks_reactant_fft(tmp_path):
    atoms = Atoms("SH2", cell=[3, 3, 3], pbc=True)
    write(tmp_path / "POSCAR", atoms, format="vasp")
    (tmp_path / "POTCAR").write_text("TITEL = PAW_PBE S_h\nTITEL = PAW_PBE H_h\n")
    (tmp_path / "INCAR").write_text(
        "PREC = Accurate\nENCUT = 650.0\nEDIFF = 1E-7\nISMEAR = 1\nSIGMA = 0.20\n"
        "ISPIN = 1\nNSW = 0\nIBRION = -1\nLWAVE = .FALSE.\nLCHARG = .TRUE.\n"
        "KSPACING = 0.200\nKGAMMA = .TRUE.\n"
    )
    data = {
        "numbers": [1, 16],
        "cell": atoms.cell.array,
        "frames": {"R_A": [[-1.5, 0, 0], [0, 0, 0]]},
    }
    files, order = audit.inputs(tmp_path, "H3S_175GPa", data, "R_A", [56, 60, 64])
    assert order == [1, 0]
    assert "KPOINTS" not in files
    assert b"KSPACING = 0.200\nKGAMMA = .TRUE.\nNGXF = 56\nNGYF = 60\nNGZF = 64" in files["INCAR"]
    restored = read(io.StringIO(files["POSCAR"].decode()), format="vasp")
    assert restored.numbers.tolist() == [16, 1]
    assert restored.positions[1, 0] == pytest.approx(1.5)
    data["numbers"] = [1, 1]
    with pytest.raises(ValueError, match="vacancy"):
        audit.inputs(tmp_path, "H3S_175GPa", data, "R_A", None)


def test_vasp_launch_requires_compute_host_and_job(monkeypatch):
    monkeypatch.setenv("JH_JOBID", "1")
    monkeypatch.setattr(audit.socket, "gethostname", lambda: "login01")
    with pytest.raises(RuntimeError, match="jsub"):
        audit.job_id()
    monkeypatch.setattr(audit.socket, "gethostname", lambda: "node13")
    assert audit.job_id() == "1"
    monkeypatch.delenv("JH_JOBID")
    with pytest.raises(RuntimeError, match="jsub"):
        audit.job_id()
