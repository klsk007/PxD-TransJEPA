"""VASP single points and independent full-grid PxD-World density checks.

Run through vasp_job.sh in jsub allocations. Each case's frames.json contains
numbers, cell and a frames mapping of unwrapped Cartesian coordinates in Å.
Only the requested coordinates need to be present for an incremental SCF run.
An audit requires all four frames. No licensed PAW datasets are exported.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import socket
import subprocess

import numpy as np
from ase import Atoms
from ase.io import read, write

HOME = Path("/path/to/hpc_home/running")
GROUPS = HOME / "PxD_EPC/hydride_vasp_v1/groups"
SCF = HOME / "PxD_EPC/runs/plan_b_scf_20261214/pxd_scf_sadl_fast/best_joint.pt"
EQV3 = HOME / "eqv3_nep_v1/omat24_gradient.pt"
EDEN = HOME / "PxD_EPC/repo_plan_b_scf_20261214/eden-readout.yaml"
EXPECTED = {
    SCF: "a98074e952805be27508881b45f423751ecfef27e103699831dfddf9e0eb42f2",
    EQV3: "1c4b9139c1a14094ed724c3addd584ce07afaf0032e1ec77490d2c60ed8b8a2b",
}
PAWS = {"H3S_175GPa": "S_h", "CaH6_185GPa": "Ca_sv", "LaH10_195GPa": "La"}
FRAMES = ("R_A", "R_linear_mid", "R_TransJEPA_saddle", "R_CINEB_saddle")
AUDIT = Path(__file__).with_name("vasp_saddle_chgcar_audit.json")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def save(path, record):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def job_id():
    host = socket.gethostname().split(".")[0]
    jid = os.environ.get("JH_JOBID")
    if not re.fullmatch(r"node\d+", host) or not jid:
        raise RuntimeError("Submit through jsub -q gpu on hpc-cluster")
    return jid


def parse_outcar(text, natoms):
    """Use final converged ionic energy block and electron-density grid, not ADDGRID."""
    if not all(
        mark in text
        for mark in (
            "vasp.6.3.2",
            "aborting loop because EDIFF is reached",
            "General timing and accounting",
        )
    ):
        raise ValueError("Missing VASP 6.3.2 SCF convergence or completion marker")

    def match(pattern):
        result = re.search(pattern, text)
        if not result:
            raise ValueError(f"Missing OUTCAR field {pattern}")
        return result

    grid = match(r"dimension x,y,z\s+NGXF=\s*(\d+)\s+NGYF=\s*(\d+)\s+NGZF=\s*(\d+)")
    mesh = match(r"generate k-points for:\s+(\d+)\s+(\d+)\s+(\d+)")
    if text.count("TOTAL-FORCE (eV/Angst)") != 1:
        raise ValueError("Expected one force block for NSW=0")
    final = text.split("TOTAL-FORCE (eV/Angst)")[1]
    lines = final.splitlines()[2 : 2 + natoms]
    forces = np.array([list(map(float, line.split()[3:])) for line in lines])
    if forces.shape != (natoms, 3) or not np.isfinite(forces).all():
        raise ValueError("Invalid VASP forces")
    return {
        "version": text.splitlines()[0].strip(),
        "converged": True,
        "grid": list(map(int, grid.groups())),
        "k_mesh": list(map(int, mesh.groups())),
        "nkpts": int(match(r"NKPTS\s*=\s*(\d+)")[1]),
        "nbands": int(match(r"NBANDS\s*=\s*(\d+)")[1]),
        "nelect": float(match(r"NELECT\s*=\s*([0-9.]+)")[1]),
        "elapsed_s": float(match(r"Elapsed time \(sec\):\s*(\S+)")[1]),
        "TOTEN_eV": float(re.findall(r"free\s+energy\s+TOTEN\s*=\s*(\S+)", final)[-1]),
        "sigma0_eV": float(re.findall(r"energy\(sigma->0\)\s*=\s*(\S+)", final)[-1]),
        "forces_eV_A": forces.tolist(),
        "force_norm_eV_A": float(np.linalg.norm(forces)),
        "fmax_eV_A": float(np.linalg.norm(forces, axis=1).max()),
    }


def inputs(ref, case, data, frame, grid):
    pristine = read(ref / "POSCAR", format="vasp")
    numbers = data["numbers"]
    if sorted(numbers + [1]) != sorted(pristine.numbers):
        raise ValueError("Expected exactly one H vacancy in the reference lattice")
    if not np.allclose(pristine.cell.array, data["cell"], rtol=0, atol=5e-7):
        raise ValueError("VASP audit must use the pristine reference lattice")
    # Restore original hard-PAW block order if trajectory atoms were permuted.
    atoms = Atoms(numbers, positions=data["frames"][frame], cell=pristine.cell, pbc=True)
    if not np.isfinite(atoms.positions).all():
        raise ValueError("Nonfinite coordinates")
    order = np.argsort(atoms.numbers == 1, kind="stable")
    atoms = atoms[order]
    atoms.wrap()
    buf = io.StringIO()
    write(buf, atoms, format="vasp", direct=True)
    paw = (ref / "POTCAR").read_bytes()
    names = re.findall(r"TITEL\s*=\s*PAW_PBE\s+(\S+)", paw.decode("latin1"))
    if names != [PAWS[case], "H_h"]:
        raise ValueError(f"Unexpected hard-PAW datasets {names}")
    incar = (ref / "INCAR").read_text()
    params = dict(re.findall(r"(?m)^(\w+)\s*=\s*(\S+)", incar))
    expected = {
        "PREC": "Accurate",
        "ENCUT": "650.0",
        "EDIFF": "1E-7",
        "ISMEAR": "1",
        "SIGMA": "0.20",
        "ISPIN": "1",
        "NSW": "0",
        "IBRION": "-1",
        "LWAVE": ".FALSE.",
        "LCHARG": ".TRUE.",
    }
    files = {"POSCAR": buf.getvalue().encode(), "POTCAR": paw}
    # Hyd81 uses automatic k-point generation. Do not reuse pristine IBZKPT
    # weights after removing an H and breaking space-group symmetry.
    if (ref / "KPOINTS").exists():
        files["KPOINTS"] = (ref / "KPOINTS").read_bytes()
    else:
        expected.update(KSPACING="0.200", KGAMMA=".TRUE.")
    if not expected.items() <= params.items():
        raise ValueError(f"Incompatible reference INCAR in {ref}")
    if grid is not None:
        incar = incar.rstrip() + "\n"
        incar += "".join(f"NG{axis}F = {n}\n" for axis, n in zip("XYZ", grid))
    files["INCAR"] = incar.encode()
    return files, order.tolist()


def single_point(args, case, data, frame, grid, mesh):
    job_id()
    ref = GROUPS / case / "ref"
    files, order = inputs(ref, case, data, frame, grid)
    hashes = {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}
    key = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    folder = args.work / case / "vasp" / frame / key
    marker = folder / "result.json"
    if marker.exists():
        record = json.loads(marker.read_text())
        if (
            record["inputs_sha256"] != hashes
            or any(sha(folder / k) != v for k, v in {**hashes, **record["outputs_sha256"]}.items())
            or (folder / "KPOINTS").exists() != ("KPOINTS" in files)
        ):
            raise ValueError(f"Changed files in previously completed {folder}")
    else:
        if args.action != "vasp" or frame not in args.frames:
            raise FileNotFoundError(f"Missing verified {case} {frame} in {folder}")
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "KPOINTS").exists() and "KPOINTS" not in files:
            raise ValueError(f"Stale mesh file in {folder}")
        for name, content in files.items():
            (folder / name).write_bytes(content)
        print(f"Starting {case} {frame} in {folder}", flush=True)
        with (folder / "vasp.log").open("w") as log:
            subprocess.run(
                ["mpirun", "-np", str(args.ranks), "vasp_std"],
                cwd=folder,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
            )
        record = parse_outcar((folder / "OUTCAR").read_text(encoding="latin1"), len(order))
        if not (folder / "CHGCAR").stat().st_size:
            raise ValueError(f"Empty CHGCAR in {folder}")
        record.update(
            host=socket.gethostname(),
            job_id=job_id(),
            ranks=args.ranks,
            inputs_sha256=hashes,
            outputs_sha256={k: sha(folder / k) for k in ("OUTCAR", "CHGCAR")},
            incar=files["INCAR"].decode(),
            directory=str(folder.resolve()),
        )
    if (grid and record["grid"] != grid) or record["k_mesh"] != mesh:
        raise ValueError(f"Inconsistent density grid or k mesh in {folder}")
    if not marker.exists():
        save(marker, record)
    print(case, frame, record["TOTEN_eV"], record["sigma0_eV"], record["grid"], flush=True)
    return folder, dict(record, poscar_to_input_indices=order)


def density_errors(total, sad, pred, volume, nelect, reactant=None):
    """Integrate in electron units. The primary Δρ is the change in deformation."""
    if total.shape != sad.shape or total.shape != pred.shape:
        raise ValueError("Full-grid shapes differ")
    dft = total - sad

    def l1(rho):
        return float(volume * np.mean(np.abs(rho), dtype=np.float64))

    values = {
        "E_rho_pct": 100 * l1(pred - dft) / nelect,
        "integrated_valence_vasp_e": float(volume * total.mean(dtype=np.float64)),
        "integrated_valence_pred_e": float(volume * (sad + pred).mean(dtype=np.float64)),
        "integrated_sad_e": float(volume * sad.mean(dtype=np.float64)),
    }
    if reactant is not None:
        total0, dft0, pred0 = reactant
        if total0.shape != total.shape:
            raise ValueError("Mismatch between reactant and saddle grids")
        change = dft - dft0
        err = l1((pred - pred0) - change)
        denom = l1(change)
        full = l1(total - total0)
        values.update(
            delta_error_l1_e=err,
            delta_vasp_l1_e=denom,
            delta_total_vasp_l1_e=full,
            E_delta_Ne_pct=100 * err / nelect,
            E_delta_rel_pct=100 * err / denom if denom else None,
            E_delta_rel_total_valence_pct=100 * err / full if full else None,
        )
    return values, (total, dft, pred)


def audit_grid(oracle, folder, record, reactant):
    from pxd_epc.vasp_io import compute_sad_from_potcar, read_chgcar

    atoms, total = read_chgcar(folder / "CHGCAR")
    poscar = read(folder / "POSCAR", format="vasp")
    if list(total.shape) != record["grid"] or not np.array_equal(atoms.numbers, poscar.numbers):
        raise ValueError("CHGCAR dimensions or species do not match")
    diff = atoms.get_scaled_positions() - poscar.get_scaled_positions()
    # VASP 6.3.2 writes six decimals in the Direct section of these CHGCARs.
    # Verify rounding at that precision, then use the actual SCF input coordinates.
    record["max_header_fractional_difference"] = float(np.max(np.abs(diff - np.rint(diff))))
    if (
        not np.allclose(atoms.cell, poscar.cell, atol=1e-8, rtol=0)
        or record["max_header_fractional_difference"] > 5e-7 + 1e-12
    ):
        raise ValueError("CHGCAR and POSCAR coordinates do not match")
    atoms = poscar
    sad, ne = compute_sad_from_potcar(atoms, total.shape, folder / "POTCAR")
    if (
        abs(ne - record["nelect"]) > 1e-5
        or abs(total.mean(dtype=np.float64) * atoms.get_volume() - ne) > 1e-3
    ):
        raise ValueError("CHGCAR, POTCAR and OUTCAR valence counts disagree")
    state = oracle.extract_state(atoms, compute_forces=False)
    predicted = oracle.model.predict_grid_density(
        atoms, grid_shape=total.shape, coeff=state.coeff, chunk_size=2048
    )
    metrics, fields = density_errors(total, sad, predicted, atoms.get_volume(), ne, reactant)
    record.update(
        metrics, pxd_scf_iters=state.scf_iters, pxd_scf_residual=float(state.scf_residual_rms)
    )
    print(folder.parent.name, metrics, flush=True)
    return fields


def load_oracle():
    job_id()
    import torch
    from pxd_trans_jepa.oracle import FrozenPxDOracle

    hashes = {str(p): sha(p) for p in (SCF, EQV3, EDEN)}
    for path, digest in EXPECTED.items():
        if hashes[str(path)] != digest:
            raise ValueError(f"Unexpected SHA-256 for {path}")
    torch.manual_seed(8120)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    oracle = FrozenPxDOracle.from_checkpoint(
        SCF,
        eqv3_checkpoint=EQV3,
        eden_yaml_path=EDEN,
        device="cuda",
        dtype=torch.float32,
        strict_eqv3_sha256=True,
    )
    if oracle.dtype != torch.float32 or any(p.requires_grad for p in oracle.parameters()):
        raise ValueError("Expected frozen FP32 oracle")
    return oracle, dict(
        model_sha256=hashes,
        device=torch.cuda.get_device_name(),
        dtype=str(oracle.dtype),
        torch_version=str(torch.__version__),
        host=socket.gethostname(),
        job_id=job_id(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("vasp", "density"))
    parser.add_argument("--work", type=Path, default=Path("../work"))
    parser.add_argument("--cases", choices=PAWS, nargs="+", default=list(PAWS))
    parser.add_argument("--frames", choices=FRAMES, nargs="+", default=FRAMES)
    parser.add_argument("--ranks", type=int, choices=(8, 16), default=16)
    parser.add_argument("--out", type=Path, default=AUDIT)
    args = parser.parse_args()
    print(args.action, job_id(), socket.gethostname(), flush=True)
    scoring = args.action == "density"
    if scoring:
        if set(args.frames) != set(FRAMES):
            parser.error("Density reporting requires all four frames")
        if set(args.cases) != set(PAWS) and args.out == AUDIT:
            parser.error("Specify a separate --out path for a partial density audit")
        oracle, metadata = load_oracle()
        report = {
            "provenance": metadata,
            "energy_reference": "VASP single point minus R_A at fixed lattice; no VASP NEB",
            "density": "CHGCAR FFT grid minus PAW SAD; relative denominator is L1 of "
            "frame minus R_A DFT deformation. Total-valence denominator also recorded.",
            "cases": {},
        }
    for case in args.cases:
        ref = GROUPS / case / "ref"
        source = args.work / case / "frames.json"
        data = json.loads(source.read_text())
        pristine = read(ref / "POSCAR", format="vasp")
        mesh = parse_outcar((ref / "OUTCAR").read_text(encoding="latin1"), len(pristine))["k_mesh"]
        records = {}
        grid = reactant = None
        for frame in FRAMES:
            if frame != "R_A" and frame not in args.frames:
                continue
            folder, row = single_point(args, case, data, frame, grid, mesh)
            records[frame] = row
            grid = row["grid"]
            if scoring:
                fields = audit_grid(oracle, folder, row, reactant)
                if frame == "R_A":
                    reactant = fields
                for key in ("TOTEN", "sigma0"):
                    row[f"barrier_{key}_meV"] = 1000 * (
                        row[f"{key}_eV"] - records["R_A"][f"{key}_eV"]
                    )
        if scoring:
            report["cases"][case] = {
                "reference": str(ref),
                "paw": [PAWS[case], "H_h"],
                "kpoints_source": "KPOINTS"
                if (ref / "KPOINTS").exists()
                else "INCAR KSPACING/KGAMMA",
                "frames_sha256": sha(source),
                "geometry": data,
                "frames": records,
            }
    if scoring:
        save(args.out, report)
        print("Verified audit", args.out, sha(args.out))


if __name__ == "__main__":
    main()
