"""Run in a jsub GPU allocation using gpu_job.sh from a staged checkout."""

import argparse
import hashlib
import json
import os
import socket
import time
import traceback
from pathlib import Path

import ase
import numpy as np
import pxd_world
import torch
from ase import Atoms
from ase.io import read
from ase.optimize import BFGS
from ase.mep import NEB
from .metrics import score, summarize
from ase.mep.neb import idpp_interpolate

from pxd_trans_jepa import FrozenPxDOracle, aligned_atoms
from pxd_trans_jepa._ase_neb import _ImageCalculator, run_neb

BASE = Path("/path/to/hpc_home/running")
EPC = BASE / "PxD_EPC"
SCF = EPC / "runs/plan_b_scf_20261214/pxd_scf_sadl_fast/best_joint.pt"
EQ = BASE / "eqv3_nep_v1/omat24_gradient.pt"
EDEN = EPC / "repo_plan_b_scf_20261214/eden-readout.yaml"
SCF_HASH = "a98074e952805be27508881b45f423751ecfef27e103699831dfddf9e0eb42f2"
EQ_HASH = "1c4b9139c1a14094ed724c3addd584ce07afaf0032e1ec77490d2c60ed8b8a2b"
TRAIN = ("H3S_140GPa", "H3S_210GPa", "CaH6_150GPa", "CaH6_215GPa", "LaH10_165GPa", "LaH10_225GPa")
UNIT = ("H3S_175GPa", "CaH6_185GPa", "LaH10_195GPa")
LARGE = tuple(case + "_sc2x1x1" for case in UNIT) + ("CaH6_185GPa_sheared",)
ALL = UNIT + TRAIN + LARGE
WORK = Path("../work")
HOPS = {"H3S": (2, 6), "CaH6": (2, 9), "LaH10": (3, 4)}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def save(file, data):
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    tmp.replace(file)


def load(file):
    return json.loads(file.read_text(encoding="utf-8"))


def setup():
    if not (
        os.getenv("JH_JOBID")
        and socket.gethostname().startswith("node")
        and torch.cuda.is_available()
    ):
        raise RuntimeError("Requires a scheduled GPU compute node")
    torch.manual_seed(8120)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    info = dict(
        host=socket.gethostname(),
        gpu=torch.cuda.get_device_name(),
        job=os.getenv("JH_JOBID", os.getenv("LSB_JOBID")),
        ase=ase.__version__,
        torch=str(torch.__version__),
        pxd_world=pxd_world.__version__,
        checkpoint=str(SCF),
        checkpoint_sha256=sha(SCF),
        eqv3_sha256=sha(EQ),
        eden_sha256=sha(EDEN),
    )
    print(info)
    if info["checkpoint_sha256"] != SCF_HASH or info["eqv3_sha256"] != EQ_HASH:
        raise RuntimeError("Incorrect production weights")
    oracle = FrozenPxDOracle.from_checkpoint(
        SCF,
        eqv3_checkpoint=EQ,
        eden_yaml_path=EDEN,
        device="cuda",
        dtype=torch.float32,
        strict_eqv3_sha256=True,
    )
    print(oracle.model.config, oracle.model.scf_layer.config)
    if oracle.dtype != torch.float32 or any(p.requires_grad for p in oracle.parameters()):
        raise ValueError("Expected frozen FP32 oracle")
    return oracle, info


def pristine(case):
    group = "_".join(case.split("_")[:2])
    path = EPC / "hydride_vasp_v1/groups" / group / "ref/POSCAR"
    atoms = read(path, format="vasp")
    if case.endswith("sc2x1x1"):
        atoms = atoms.repeat((2, 1, 1))
    if case.endswith("sheared"):
        strain = np.array([[1, 0.02, 0.01], [0, 1, -0.01], [0, 0, 1]])
        atoms.set_cell(atoms.cell.array @ strain, scale_atoms=True)
    return atoms, sha(path)


def relax(oracle, bulk, vacancy):
    x = bulk.copy()
    del x[vacancy]
    x.calc = _ImageCalculator(oracle)
    with BFGS(x, alpha=25, maxstep=0.07, logfile=None) as opt:
        for _ in opt.irun(fmax=0.0008, steps=180):
            force = float(np.linalg.norm(x.get_forces(), axis=1).max())
            if opt.nsteps % 10 == 0:
                print(vacancy, opt.nsteps, x.get_potential_energy(), force, time.ctime())
    if force >= 1e-3:
        raise RuntimeError(f"Endpoint {vacancy} failed {force=}")
    return x, force


def endpoints(oracle, case):
    bulk, digest = pristine(case)
    i, j = HOPS[case.split("_")[0]]
    print("relax", case, i, j)
    a, fa = relax(oracle, bulk, i)
    b, fb = relax(oracle, bulk, j)
    b = aligned_atoms(a, b)
    b.calc = _ImageCalculator(oracle)
    fb = float(np.linalg.norm(b.get_forces(), axis=1).max())
    chord = float(np.linalg.norm(a.positions - b.positions))
    mid = a.copy()
    mid.positions[:] = (a.positions + b.positions) / 2
    state = oracle(mid)
    print(
        "pair",
        case,
        fa,
        fb,
        chord,
        a.get_potential_energy(),
        b.get_potential_energy(),
        float(state.energy),
        float(state.forces.norm(dim=1).max()),
    )
    data = dict(
        numbers=a.numbers.tolist(),
        cell=a.cell.array.tolist(),
        poscar_sha256=digest,
        vacancy_indices=[i, j],
        fmax=[fa, fb],
        chord_A=chord,
        A=a.positions.tolist(),
        B=b.positions.tolist(),
        energies=[a.get_potential_energy(), b.get_potential_energy()],
        mid_energy=float(state.energy),
    )
    if case.startswith("CaH6") and case in TRAIN + UNIT:
        data = square_pair(data, bulk)
    save(WORK / case / "endpoints.json", canonical_pair(data))


def square_pair(data, bulk):
    """Replace the low-barrier Ca cage edge by the H4 square diagonal.

    Inversion through the square center maps one relaxed vacancy to the
    opposite vacancy, even under a homogeneous shear. Keep spectators on
    their own sites so a relay cannot replace the requested hop.
    """
    i, j = 2, 4
    inversion_sum = bulk.positions[i] + bulk.positions[j]
    a = np.asarray(data["A"])
    cell = bulk.cell.array
    parent = np.delete(bulk.positions, i, axis=0)
    target = parent.copy()
    target[j - 1] = bulk.positions[i]
    shifts = (inversion_sum - parent[None, :, :] - target[:, None, :]) @ np.linalg.inv(cell)
    lookup = np.linalg.norm(shifts - np.rint(shifts), axis=-1) < 1e-6
    if not ((lookup.sum(0) == 1).all() and (lookup.sum(1) == 1).all()):
        raise ValueError("Broken inversion symmetry of the pristine cage")
    b = target - (a - parent)[lookup.argmax(axis=1)]
    b -= np.average(b - a, axis=0, weights=atoms(data, "A").get_masses())
    return dict(
        numbers=data["numbers"],
        cell=data["cell"],
        A=data["A"],
        B=b.tolist(),
        poscar_sha256=data["poscar_sha256"],
        vacancy_indices=[i, j],
        chord_A=float(np.linalg.norm(b - a)),
        fmax=[data["fmax"][0]] * 2,
        energies=[data["energies"][0]] * 2,
        construction="square_center_inversion",
        edge_candidate=data,
    )


def atoms(data, key):
    return Atoms(numbers=data["numbers"], cell=data["cell"], pbc=True, positions=data[key])


def canonical_pair(data):
    """Resolve an arbitrary rigid drift before choosing a lattice winding.

    Long BFGS runs can translate a vacancy cell by multiple bond lengths.
    Re-anchor on the host if the first assignment includes long spectator
    displacements. Subsequent stability and CI jobs recheck both endpoints.
    """
    if data["chord_A"] <= 2 or len(data["numbers"]) > 14:
        return data
    a, b = atoms(data, "A"), atoms(data, "B")
    anchor = np.flatnonzero(a.numbers != 1)[0]
    b.positions += a.positions[anchor] - b.positions[anchor]
    b = aligned_atoms(a, b)
    chord = float(np.linalg.norm(b.positions - a.positions))
    if chord > 2 or chord < 0.3:
        raise ValueError("Cannot resolve a local hop after host registration")
    record = dict(data, B=b.positions.tolist(), chord_A=chord)
    record.pop("mid_energy", None)
    record["before_host_registration"] = data
    return record


def evaluate_band(band, **cost):
    x = np.stack([im.positions for im in band])
    e = [float(im.get_potential_energy()) for im in band]
    f = np.stack([im.get_forces() for im in band])
    return dict(
        **score(x, e, f), **cost, positions_A=x.tolist(), energies_eV=e, forces_eV_A=f.tolist()
    )


def center(image, a):
    """Use the Euclidean translation quotient for Cartesian NEB tangents."""
    image.positions[:] -= (image.positions - a.positions).mean(axis=0)
    return image


def mass_frame(x, a):
    """Return the same structure in the reactant's COM frame for density differences."""
    x = np.asarray(x)
    return (x - np.average(x - a.positions, axis=0, weights=a.get_masses())).tolist()


def reference(oracle, case, info, *, staged=False, adaptive=False, resume=False, folder=None):
    if folder is None:
        folder = WORK / case
    data = load(folder / "endpoints.json")
    a, b = atoms(data, "A"), atoms(data, "B")
    center(b, a)
    print("reference", case, data["fmax"], data["chord_A"])
    if max(data["fmax"]) >= 0.001 or data["chord_A"] < 0.3:
        raise ValueError("Unrelaxed or collapsed endpoints")
    # Warm the frozen model before timing. Preserves the requested winding.
    for image in (a, b):
        state = oracle(image)
        if state.forces.norm(dim=1).max().item() >= 0.001:
            raise ValueError("Nonstationary endpoint")
    print(
        "oracle",
        [(k, str(v.dtype)) for k, v in vars(state).items() if torch.is_tensor(v)],
        time.ctime(),
    )
    previous = None
    if resume:
        prior = load(folder / "reference.json")
        previous = prior["reference"]
        if prior["endpoints"] != data or prior["valid"] or previous["neb_fmax_eV_A"] < 0.005:
            raise ValueError("Only an unconverged band on this endpoint pair can be resumed")
        save(folder / "before_continuation.json", prior)
    torch.cuda.synchronize()
    before = oracle.force_calls
    start = time.perf_counter()
    band = [a.copy() for _ in range(6)] + [b.copy()]
    for image in band:
        image.calc = _ImageCalculator(oracle)
    neb = NEB(band, method="improvedtangent", k=3.0, climb=True)
    neb.interpolate(mic=False)
    if staged:
        from .band_optimizer import solve

        if previous:
            linear = prior["initial"]
            for im, xyz in zip(band[1:-1], previous["positions_A"][1:-1], strict=True):
                im.positions[:] = xyz
            neb.k = previous.get("spring_eV_A2", neb.k)
        else:
            neb.get_forces()
            linear = evaluate_band(band)
        iterations, fmax = solve(neb, case, adaptive=adaptive, resume=resume)
    else:
        last = np.inf
        with BFGS(neb, alpha=12, maxstep=0.05, logfile=None) as opt:
            for _ in opt.irun(fmax=0.005, steps=180):
                fmax = float(np.linalg.norm(neb.get_forces(), axis=1).max())
                if opt.nsteps == 0:
                    linear = evaluate_band(band)
                # NEB tangents depend on neighboring images. Reinitialize the
                # quasi-Newton approximation if a secant update becomes unstable.
                if opt.nsteps and (fmax > 2.0 * last or opt.nsteps % 20 == 0):
                    opt.initialize()
                last = fmax
                if opt.nsteps % 5 == 0:
                    print(
                        case,
                        opt.nsteps,
                        fmax,
                        (max(neb.energies) - neb.energies[0]) * 1000,
                        time.ctime(),
                    )
                if not np.isfinite(fmax):
                    raise ValueError("Invalid NEB forces")
        iterations = opt.nsteps
    torch.cuda.synchronize()
    ms = (time.perf_counter() - start) * 1000
    ref = evaluate_band(
        band,
        neb_steps=iterations,
        optimizer="Anderson" if staged else "BFGS",
        spring_eV_A2=list(neb.k),
        adaptive_springs=adaptive,
        neb_fmax_eV_A=fmax,
        n_oracle_calls=oracle.force_calls - before,
        wall_time_ms=ms,
    )
    if previous:
        ref["continued_from"] = prior["setup"]
        for key in ("neb_steps", "n_oracle_calls", "wall_time_ms"):
            ref[key] += previous[key]
        # The first BFGS runs predate the optimizer metadata field.
        ref["optimizer"] = previous.get("optimizer", "BFGS") + " then Anderson"
    ref["saddle_rmsd_A"] = 0.0
    print(
        "result",
        case,
        ref["neb_steps"],
        fmax,
        ref["barrier_meV"],
        ref["max_bend_A"],
        linear["barrier_meV"],
        linear["max_perp_eV_A"],
        time.ctime(),
    )
    valid = (
        fmax < 0.005
        and ref["barrier_meV"] >= 50
        and 0 < ref["peak_index"] < 6
        and ref["max_bend_A"] > 0.01
        and linear["max_perp_eV_A"] > 0.05
    )
    save(
        folder / "reference.json",
        dict(setup=info, endpoints=data, valid=valid, initial=linear, reference=ref),
    )
    if not valid:
        raise ValueError("Invalid preflight")
    frames = dict(
        R_A=data["A"],
        R_linear_mid=mass_frame(linear["positions_A"][3], a),
        R_CINEB_saddle=mass_frame(ref["positions_A"][ref["peak_index"]], a),
    )
    save(folder / "frames.json", dict(numbers=data["numbers"], cell=data["cell"], frames=frames))


CHECKPOINT = Path("checkpoints/PxD-TransJEPA-HydOOD-v0.2.0.pt")
OUTPUT = Path(__file__).resolve().parent


def restore():
    """Extract the accepted pairs and their spectra in a new workspace.

    This is a separate preparation process. Do not extract the CI bands,
    measured peaks, VASP frames or operator outputs.
    """
    source = load(OUTPUT / "hyd81_ood_results.json")["preflight"]
    if any((WORK / case).exists() for case in ALL):
        raise FileExistsError("Restore requires a fresh work directory")
    for case in ALL:
        run = source[case]
        data = run["endpoints"]
        fingerprint = hashlib.sha256((json.dumps(data, indent=2) + "\n").encode()).hexdigest()
        if not run["valid"] or fingerprint != run["stability"]["endpoint_hash"]:
            raise ValueError(f"Invalid endpoint archive for {case}")
    for case in ALL:
        for key in ("endpoints", "stability"):
            save(WORK / case / (key + ".json"), source[case][key])


def validate(oracle, case, info):
    from .stability import stability

    directory = WORK / case
    data = load(directory / "endpoints.json")
    result = stability(oracle, atoms(data, "A"), atoms(data, "B"))
    result.update(setup=info, endpoint_hash=sha(directory / "endpoints.json"))
    save(directory / "stability.json", result)
    print(
        "curvature",
        case,
        result["A"]["lambda_min"],
        result["B"]["lambda_min"],
        "calls",
        result["calls"],
        time.ctime(),
    )
    if min(result[k]["lambda_min"] for k in "AB") <= 0:
        raise ValueError("Endpoint is unstable")


def relax_displaced(oracle, initial, mode, seed):
    """Descend along a negative-curvature direction with a small symmetry break."""
    x = initial.copy()
    vector = np.asarray(mode)
    # Orient the largest component toward the negative Cartesian direction.
    sign = np.sign(vector.flat[np.abs(vector).argmax()])
    x.positions[:] += -sign * 0.16 * vector + np.random.default_rng(seed).normal(
        scale=0.003, size=vector.shape
    )
    x.calc = _ImageCalculator(oracle)
    with BFGS(x, alpha=14, maxstep=0.05, logfile=None) as opt:
        for _ in opt.irun(fmax=0.00065, steps=180):
            fmax = float(np.linalg.norm(x.get_forces(), axis=1).max())
            if opt.nsteps % 15 == 0:
                print("descend", opt.nsteps, x.get_potential_energy(), fmax, time.ctime())
    if not fmax < 0.001:
        raise ValueError("Failed soft-mode relaxation")
    return x


def point_group_product(case, a):
    """Transform the distorted reactant to a nearest H-vacancy endpoint."""
    b = a.copy()
    b.positions[:] = a.positions[:, [1, 0, 2]]
    if case.startswith("H3S_"):
        b.positions[:] += np.sum(a.cell.array, axis=0) / 2
    return aligned_atoms(a, b)


def refine_product(oracle, a, b):
    """Explicitly re-relax after registering a symmetry-generated endpoint."""
    for _ in range(3):
        b.calc = _ImageCalculator(oracle)
        if np.linalg.norm(b.get_forces(), axis=1).max() < 0.0009:
            return b
        with BFGS(b, alpha=20, maxstep=0.02, logfile=None) as opt:
            for _ in opt.irun(fmax=0.00045, steps=50):
                if opt.nsteps and opt.nsteps % 10 == 0:
                    opt.initialize()
        b = aligned_atoms(a, b)
    return b


def stabilize(oracle, case, info):
    from .stability import stability

    folder = WORK / case
    original = load(folder / "endpoints.json")
    h = load(folder / "stability.json")
    if h["endpoint_hash"] != sha(folder / "endpoints.json"):
        raise ValueError("Different initial pair")
    a, b = atoms(original, "A"), atoms(original, "B")
    trial = []
    for iteration in range(4):
        if min(h[k]["lambda_min"] for k in "AB") > 0:
            break
        print("unstable", case, h["A"]["lambda_min"], h["B"]["lambda_min"])
        trial.append(dict(A=a.positions.tolist(), B=b.positions.tolist(), stability=h))
        if h["A"]["lambda_min"] <= 0:
            a = relax_displaced(oracle, a, h["A"]["softest"], 8120 + iteration)
        if case in TRAIN + UNIT and case.startswith(("H3S", "CaH6")) and h["A"]["lambda_min"] <= 0:
            b = point_group_product(case, a)
        else:
            if h["B"]["lambda_min"] <= 0:
                b = relax_displaced(oracle, b, h["B"]["softest"], 8120 + iteration)
            b = aligned_atoms(a, b)
        b = refine_product(oracle, a, b)
        # Use a wider stencil to check sensitivity to FP32 noise at exact
        # neighbor-shell degeneracies. Do not replace a negative mode by zero.
        step = 0.006 if case.startswith("H3S") else 0.0015
        h = stability(oracle, a, b, step=step, tol=1e-6)
        print(
            "recheck",
            case,
            iteration,
            h["A"]["lambda_min"],
            h["B"]["lambda_min"],
            h["A"]["fmax"],
            h["B"]["fmax"],
            h["calls"],
            time.ctime(),
        )
    if not trial:
        return
    if min(h[k]["lambda_min"] for k in "AB") <= 0:
        raise ValueError("Persistent instability after mode descent")
    a.calc = _ImageCalculator(oracle)
    b.calc = _ImageCalculator(oracle)
    mid = a.copy()
    mid.positions[:] = (a.positions + b.positions) / 2
    data = dict(
        original,
        A=a.positions.tolist(),
        B=b.positions.tolist(),
        chord_A=float(np.linalg.norm(a.positions - b.positions)),
        energies=[a.get_potential_energy(), b.get_potential_energy()],
        fmax=[h[k]["fmax"] for k in "AB"],
        mid_energy=float(oracle(mid).energy),
        construction="soft-mode descent",
        attempts=trial,
    )
    if case in UNIT + TRAIN and case.startswith("CaH6"):
        data["vacancy_indices"] = [2, 9]
        data["construction"] = "soft-mode descent, x/y exchange"
    if case in UNIT + TRAIN and case.startswith("H3S"):
        data["construction"] = "soft-mode descent, x/y exchange and bcc centering"
    print("stable", case, data["chord_A"], data["fmax"], data["energies"], data["mid_energy"])
    if max(data["fmax"]) >= 0.001 or data["chord_A"] < 0.3:
        raise ValueError("No distinct stable endpoints")
    for name in ("endpoints", "reference", "frames", "stability"):
        old = folder / (name + ".json")
        if old.exists():
            save(folder / ("initial_" + name + ".json"), load(old))
    save(folder / "endpoints.json", data)
    h.update(setup=info, endpoint_hash=sha(folder / "endpoints.json"))
    save(folder / "stability.json", h)


def clathrate(oracle, case, info):
    """Test a 4d-to-cage transition when the cage-edge band fails preflight."""
    from .stability import stability

    if not case.startswith("LaH10"):
        raise ValueError("Only LaH10 has this sublattice")
    folder = WORK / case
    bulk, digest = pristine(case)
    old = load(folder / "endpoints.json")
    if old["vacancy_indices"] != [3, 4]:
        raise ValueError("Expected the original cage edge")
    # The second endpoint is already relaxed at site 3.
    a, _ = relax(oracle, bulk, 1)
    b = atoms(old, "A")
    for iteration in range(4):
        a.calc = _ImageCalculator(oracle)
        b = aligned_atoms(a, b)
        b.calc = _ImageCalculator(oracle)
        h = stability(oracle, a, b)
        print(
            "tetrahedral",
            case,
            a.get_potential_energy(),
            b.get_potential_energy(),
            h["A"]["lambda_min"],
            h["B"]["lambda_min"],
            time.ctime(),
        )
        if min(h[k]["lambda_min"] for k in "AB") > 0:
            break
        if h["A"]["lambda_min"] <= 0:
            a = relax_displaced(oracle, a, h["A"]["softest"], 8120 + iteration)
        if h["B"]["lambda_min"] <= 0:
            b = relax_displaced(oracle, b, h["B"]["softest"], 8120 + iteration)
    else:
        raise ValueError("Unstable alternative endpoints")
    i, j = 1, 3
    if a.get_potential_energy() > b.get_potential_energy():
        a, b = b, a
        i, j = j, i
        h["A"], h["B"] = h["B"], h["A"]
    mid = a.copy()
    mid.positions[:] = (a.positions + b.positions) / 2
    data = dict(
        numbers=a.numbers.tolist(),
        cell=a.cell.array.tolist(),
        poscar_sha256=digest,
        vacancy_indices=[i, j],
        fmax=[h[k]["fmax"] for k in "AB"],
        chord_A=float(np.linalg.norm(a.positions - b.positions)),
        A=a.positions.tolist(),
        B=b.positions.tolist(),
        energies=[a.get_potential_energy(), b.get_potential_energy()],
        mid_energy=float(oracle(mid).energy),
        construction="4d to H cage, lower energy first",
    )
    print("4d", case, data["chord_A"], data["energies"], data["mid_energy"], time.ctime())
    if max(data["fmax"]) >= 0.001 or data["chord_A"] < 0.3:
        raise ValueError("No distinct stable minima")
    for name in ("endpoints", "reference", "frames", "stability"):
        source = folder / (name + ".json")
        if source.exists():
            save(folder / ("edge_" + name + ".json"), load(source))
    save(folder / "endpoints.json", data)
    h.update(setup=info, endpoint_hash=sha(folder / "endpoints.json"))
    save(folder / "stability.json", h)
    reference(oracle, case, info)


def lower_first(oracle, case, info):
    """Independently solve the uphill hop without changing the downhill trial."""
    folder = WORK / case
    data = load(folder / "endpoints.json")
    h = load(folder / "stability.json")
    if (
        case != "CaH6_185GPa_sc2x1x1"
        or h["endpoint_hash"] != sha(folder / "endpoints.json")
        or data["energies"][0] <= data["energies"][1]
        or h["B"]["reused_from"] is not None
    ):
        raise ValueError("Need an asymmetric supercell hop with independent spectra")
    folder = folder / "uphill"
    data["A"], data["B"] = data["B"], data["A"]
    for key in ("vacancy_indices", "fmax", "energies"):
        data[key].reverse()
    data["construction"] = data.get("construction", "relaxed vacancy") + ", lower energy first"
    h["A"], h["B"] = h["B"], h["A"]
    save(folder / "endpoints.json", data)
    h["endpoint_hash"] = sha(folder / "endpoints.json")
    save(folder / "stability.json", h)
    reference(oracle, case, info, staged=True, adaptive=True, folder=folder)


def accepted_folder(case):
    base = WORK / case
    if case == "CaH6_185GPa_sc2x1x1":
        # Choose only by physical preflight, before evaluating any OOD predictions.
        for trial in ("uphill", "transverse"):
            path = base / trial / "reference.json"
            if path.exists() and load(path)["valid"]:
                return path.parent
    return base


def transverse_pair(oracle, case, info):
    """Test another nearest H pair related by a symmetry of the doubled cell."""
    from .stability import stability

    folder = WORK / case
    old = load(folder / "endpoints.json")
    mapping = {"H3S_175GPa_sc2x1x1": (6, 4), "CaH6_185GPa_sc2x1x1": (9, 10)}
    i, j = mapping[case]
    if old["vacancy_indices"][1] != i:
        raise ValueError("Need the original supercell product")
    bulk, digest = pristine(case)
    if digest != old["poscar_sha256"]:
        raise ValueError("Pristine POSCAR has changed")
    a = atoms(old, "B")
    b = a.copy()
    shift = bulk.positions[j] - bulk.positions[i, [0, 2, 1]]
    b.positions[:] = a.positions[:, [0, 2, 1]] + shift
    b = refine_product(oracle, a, aligned_atoms(a, b))
    h = stability(oracle, a, b, step=0.006 if case.startswith("H3S") else 0.0015, tol=1e-6)
    if min(h[k]["lambda_min"] for k in "AB") <= 0 or max(h[k]["fmax"] for k in "AB") >= 0.001:
        raise ValueError("Unstable alternative pair")
    mid = a.copy()
    mid.positions[:] = (a.positions + b.positions) / 2
    data = dict(
        numbers=a.numbers.tolist(),
        cell=a.cell.array.tolist(),
        poscar_sha256=digest,
        vacancy_indices=[i, j],
        fmax=[h[k]["fmax"] for k in "AB"],
        chord_A=float(np.linalg.norm(b.positions - a.positions)),
        A=a.positions.tolist(),
        B=b.positions.tolist(),
        energies=[float(oracle(x).energy) for x in (a, b)],
        mid_energy=float(oracle(mid).energy),
        construction="y/z exchange of the relaxed supercell product with lattice translation",
    )
    print("transverse", case, data["chord_A"], data["energies"], data["mid_energy"])
    if case == "CaH6_185GPa_sc2x1x1":
        folder = folder / "transverse"
    for name in ("endpoints", "reference", "stability"):
        source = folder / (name + ".json")
        if source.exists():
            save(folder / ("axial_" + name + ".json"), load(source))
    save(folder / "endpoints.json", data)
    h.update(setup=info, endpoint_hash=sha(folder / "endpoints.json"))
    save(folder / "stability.json", h)
    reference(oracle, case, info, staged=True, folder=folder)


def reverse_shear(oracle, case, info):
    """Test reversed xy shear on the independently relaxed unit-cell pair."""
    folder = WORK / case
    original = load(WORK / "CaH6_185GPa" / "endpoints.json")
    strain = np.array([[1, -0.02, 0.01], [0, 1, -0.01], [0, 0, 1]])
    relaxed = []
    for key in "AB":
        x = atoms(original, key)
        x.set_cell(x.cell.array @ strain, scale_atoms=True)
        x.calc = _ImageCalculator(oracle)
        with BFGS(x, alpha=15, maxstep=0.05, logfile=None) as opt:
            for _ in opt.irun(fmax=0.0007, steps=180):
                if opt.nsteps % 10 == 0:
                    print(
                        "shear",
                        key,
                        opt.nsteps,
                        x.get_potential_energy(),
                        np.linalg.norm(x.get_forces(), axis=1).max(),
                        time.ctime(),
                    )
        relaxed.append(x)
    a, b = relaxed
    b = refine_product(oracle, a, aligned_atoms(a, b))
    b.calc = _ImageCalculator(oracle)
    mid = a.copy()
    mid.positions[:] = (a.positions + b.positions) / 2
    data = dict(
        numbers=a.numbers.tolist(),
        cell=a.cell.array.tolist(),
        poscar_sha256=original["poscar_sha256"],
        vacancy_indices=[2, 9],
        fmax=[float(np.linalg.norm(x.get_forces(), axis=1).max()) for x in (a, b)],
        chord_A=float(np.linalg.norm(a.positions - b.positions)),
        A=a.positions.tolist(),
        B=b.positions.tolist(),
        energies=[a.get_potential_energy(), b.get_potential_energy()],
        mid_energy=float(oracle(mid).energy),
        construction="relax deformed unit pair",
        deformation=strain.tolist(),
    )
    if max(data["fmax"]) >= 0.001 or data["chord_A"] < 0.3:
        raise ValueError("Failed to relax reversed shear")
    for name in ("endpoints", "reference", "stability"):
        source = folder / (name + ".json")
        if source.exists() and not (folder / ("positive_xy_" + name + ".json")).exists():
            save(folder / ("positive_xy_" + name + ".json"), load(source))
    save(folder / "endpoints.json", data)
    validate(oracle, case, info)
    reference(oracle, case, info, staged=True)


def train(oracle, info):
    from .shared import train_shared

    # The training process does not read any reference bands or held-out cases.
    pairs = {}
    hashes = {}
    for case in TRAIN:
        file = WORK / case / "endpoints.json"
        data = load(file)
        hashes[case] = sha(file)
        bulk, digest = pristine(case)
        if (
            digest != data["poscar_sha256"]
            or len(bulk) != len(data["numbers"]) + 1
            or not np.array_equal(bulk.cell.array, data["cell"])
        ):
            raise ValueError(f"Wrong training cell in {case}")
        pairs[case] = atoms(data, "A"), atoms(data, "B")
    _, summary = train_shared(oracle, pairs, CHECKPOINT)
    summary.update(setup=info, endpoint_hashes=hashes)
    save(OUTPUT / "training.json", summary)
    print("trained", summary["checkpoint_sha256"])


def baseline(oracle, a, b, idpp):
    torch.cuda.synchronize()
    start, count = time.perf_counter(), oracle.force_calls
    band = [a.copy() for _ in range(6)] + [center(b.copy(), a)]
    neb = NEB(band, method="improvedtangent", climb=False)
    neb.interpolate(mic=False)
    if idpp:
        idpp_interpolate(neb, mic=True, traj=None, log=None, fmax=0.1, steps=100)
    for image in band:
        center(image, a)
        image.calc = _ImageCalculator(oracle)
        image.get_forces()
    torch.cuda.synchronize()
    ms = 1000 * (time.perf_counter() - start)
    return evaluate_band(
        band, wall_time_ms=ms, neb_steps=0, n_oracle_calls=oracle.force_calls - count
    )


def evaluate(oracle, model, case, info):
    from .shared import infer_shared

    if case not in UNIT + LARGE:
        raise ValueError("Evaluation expects a held-out case")
    directory = accepted_folder(case)
    data = load(directory / "endpoints.json")
    a, b = atoms(data, "A"), atoms(data, "B")
    for image in (a, b):
        state = oracle(image)
        if state.forces.norm(dim=1).max().item() >= 0.001:
            raise ValueError("Nonstationary endpoint")
    print("predict", case, time.ctime())
    result = infer_shared(model, oracle, a, b)
    # Save the raw mass-centered prediction and use a common Cartesian frame
    # with no rigid displacement in every path comparison and ASE optimizer.
    raw = np.stack([im.positions for im in result.images])
    x = raw - np.mean(raw - a.positions, axis=1, keepdims=True)
    f = np.stack([im.get_forces() for im in result.images])
    row = score(x, result.energies_eV, f)
    peak = row["peak_index"]
    if not 0 < peak < 6:
        raise ValueError("No interior predicted saddle")
    row.update(
        energies_eV=result.energies_eV,
        positions_A=x.tolist(),
        forces_eV_A=f.tolist(),
        raw_positions_A=raw.tolist(),
        wall_time_ms=result.wall_time_ms,
        neb_steps=0,
        n_oracle_calls=result.n_oracle_calls,
        head_meV=1000 * result.predicted_barrier_eV,
        q_monotonicity=result.committor_monotonicity,
        q_peak=result.committors[peak],
        pol_erank=result.polar_effective_rank,
        delta_coeff_peak=result.multipole_changes[peak],
        multipole_changes=result.multipole_changes,
        multipole_from_initial=result.multipole_from_initial,
        committors=result.committors,
    )
    print("rollout", case, row["barrier_meV"], row["max_perp_eV_A"])
    frames = dict(
        R_A=data["A"],
        R_linear_mid=((a.positions + b.positions) / 2).tolist(),
        R_TransJEPA_saddle=mass_frame(raw[peak], a),
    )
    if (directory / "reference.json").exists():
        ref = load(directory / "reference.json")
        if data != ref["endpoints"] or not ref["valid"]:
            raise ValueError("Stale or invalid reference")
        frames = load(directory / "frames.json")["frames"] | {
            "R_TransJEPA_saddle": frames["R_TransJEPA_saddle"]
        }
    save(directory / "frames.json", dict(numbers=data["numbers"], cell=data["cell"], frames=frames))
    rows = {"zero_shot": row}
    for name in ("linear", "idpp"):
        rows[name] = baseline(oracle, a, b, name == "idpp")
    start = time.perf_counter()
    band = [center(im.copy(), a) for im in result.images]
    polished = run_neb(oracle, band, fmax=0.005, steps=3, alpha=12, maxstep=0.05, spring=3.0)
    torch.cuda.synchronize()
    cost = (time.perf_counter() - start) * 1000 + row["wall_time_ms"]
    rows["polished"] = evaluate_band(
        polished.images,
        neb_steps=polished.n_steps,
        neb_fmax_eV_A=polished.fmax_eV_A,
        n_oracle_calls=polished.n_oracle_calls + result.n_oracle_calls,
        wall_time_ms=cost,
    )
    print("evaluated", case, rows["polished"]["barrier_meV"], time.ctime())
    save(
        directory / "evaluation.json",
        dict(
            methods=rows,
            setup=info,
            checkpoint_sha256=sha(CHECKPOINT),
            endpoint_hash=sha(directory / "endpoints.json"),
            split=1 if case in UNIT else 2,
        ),
    )


def archive():
    training = load(OUTPUT / "training.json")
    if training["checkpoint_sha256"] != sha(CHECKPOINT) or tuple(training["cases"]) != TRAIN:
        raise ValueError("Operator provenance changed")
    preflight, cases = {}, {}
    for case in ALL:
        folder = accepted_folder(case)
        ref = load(folder / "reference.json")
        stable = load(folder / "stability.json")
        digest = sha(folder / "endpoints.json")
        if (
            not ref["valid"]
            or ref["endpoints"] != load(folder / "endpoints.json")
            or stable["endpoint_hash"] != digest
            or min(stable[k]["lambda_min"] for k in "AB") <= 0
        ):
            raise ValueError(f"Inconsistent preflight {case}")
        # BFGS was the only reference solver before the optimizer field
        # was introduced. Early jobs all used six equal ASE springs.
        ref["reference"].setdefault("optimizer", "BFGS")
        ref["reference"].setdefault("spring_eV_A2", [3.0] * 6)
        ref["reference"].setdefault("adaptive_springs", False)
        preflight[case] = dict(**ref, stability=stable)
        if case in TRAIN:
            if training["endpoint_hashes"][case] != digest:
                raise ValueError(f"Changed training pair {case}")
            continue
        result = load(folder / "evaluation.json")
        if (
            result["checkpoint_sha256"] != training["checkpoint_sha256"]
            or result["endpoint_hash"] != digest
        ):
            raise ValueError(f"Stale evaluation {case}")
        rows = result["methods"]
        reference = rows["reference"] = ref["reference"].copy()
        saddle = reference["positions_A"][reference["peak_index"]]
        for row in rows.values():
            row.update(score(row["positions_A"], row["energies_eV"], row["forces_eV_A"], saddle))
            row.update(
                barrier_error_meV=abs(row["barrier_meV"] - reference["barrier_meV"]),
                force_call_speedup=reference["n_oracle_calls"] / row["n_oracle_calls"],
                wall_speedup=reference["wall_time_ms"] / row["wall_time_ms"],
            )
        result["frames"] = load(folder / "frames.json")
        cases[case] = result
    report = dict(
        version="0.2.0",
        images=7,
        training=training,
        preflight=preflight,
        cases=cases,
        means=summarize(cases),
    )
    rejected = {}
    for case in ALL:
        if accepted_folder(case) != WORK / case:
            rejected[case] = {
                "downhill_reference": load(WORK / case / "reference.json"),
                "downhill_stability": load(WORK / case / "stability.json"),
            }
            for name in ("uphill", "transverse"):
                path = WORK / case / name
                if path != accepted_folder(case) and (path / "reference.json").exists():
                    rejected[case][name + "_reference"] = load(path / "reference.json")
                    rejected[case][name + "_stability"] = load(path / "stability.json")
        for name in (
            "initial_reference",
            "initial_endpoints",
            "edge_endpoints",
            "unregistered",
            "rejected_edge",
            "rejected_bfgs",
            "before_continuation",
            "axial_reference",
            "axial_stability",
            "edge_reference",
            "positive_xy_reference",
            "positive_xy_stability",
            "initial_stability",
            "edge_stability",
        ):
            path = WORK / case / (name + ".json")
            if path.exists():
                rejected.setdefault(case, {})[name] = load(path)
    save(OUTPUT / "screening.json", dict(excluded=rejected))
    save(OUTPUT / "hyd81_ood_results.json", report)
    print("complete", list(cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=[
            "endpoints",
            "reference",
            "stability",
            "stabilize",
            "clathrate",
            "preflight",
            "staged",
            "adaptive",
            "continue",
            "transverse",
            "lower-first",
            "restore",
            "supercells",
            "train",
            "evaluate",
            "archive",
        ],
    )
    parser.add_argument("cases", nargs="*")
    args = parser.parse_args()
    if args.stage == "restore":
        if args.cases:
            parser.error("Restore uses the entire fixed case set")
        return restore()
    if args.stage == "archive":
        return archive()
    oracle, info = setup()
    if args.stage == "train":
        if args.cases:
            parser.error("Training cases are fixed")
        return train(oracle, info)
    selected = ALL
    if args.stage == "supercells":
        selected = LARGE
    if args.stage == "evaluate":
        from .shared import load_shared

        model = load_shared(CHECKPOINT, oracle)
        selected = UNIT + LARGE
    failures = []
    for case in args.cases or selected:
        if case not in selected:
            raise ValueError(f"Unexpected case {case}")
        try:
            if args.stage == "endpoints":
                endpoints(oracle, case)
            elif args.stage == "stability":
                validate(oracle, case, info)
            elif args.stage == "supercells" and case.endswith("sheared"):
                reverse_shear(oracle, case, info)
            elif args.stage == "clathrate":
                clathrate(oracle, case, info)
            elif args.stage == "continue":
                reference(oracle, case, info, staged=True, adaptive=True, resume=True)
            elif args.stage == "transverse":
                transverse_pair(oracle, case, info)
            elif args.stage == "lower-first":
                lower_first(oracle, case, info)
            elif args.stage in ("stabilize", "preflight", "staged", "supercells", "adaptive"):
                stabilize(oracle, case, info)
                if args.stage != "stabilize":
                    reference(
                        oracle,
                        case,
                        info,
                        staged=args.stage != "preflight",
                        adaptive=args.stage == "adaptive",
                    )
            elif args.stage == "evaluate":
                evaluate(oracle, model, case, info)
            else:
                reference(oracle, case, info)
        except Exception:
            traceback.print_exc()
            failures.append(case)
    if failures:
        raise RuntimeError(f"Failed {failures}")


if __name__ == "__main__":
    main()
