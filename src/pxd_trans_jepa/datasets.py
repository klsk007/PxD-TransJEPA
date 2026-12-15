"""Offline, label-isolated adapters for the audited public NEB release.

The archive directory must contain the trusted read_bands.py and audit_bulk.py.
No change of working directory, downloads or calculators that evaluate energies.
"""

from __future__ import annotations

import bz2
import csv
import hashlib
import importlib.util
import json
import re
import sys
import tarfile
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(2**20), b""):
            digest.update(block)
    return digest.hexdigest()


def _check(path, expected):
    # The release reader uses hashlib.file_digest, unavailable on Python 3.10.
    if sha256(path) != expected:
        raise ValueError(f"Archive checksum mismatch: {path}")


def _reader(root):
    def load(name):
        spec = importlib.util.spec_from_file_location(name, root / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    bulk = load("audit_bulk")
    bulk.check = _check
    previous = sys.modules.get("audit_bulk")
    try:
        sys.modules["audit_bulk"] = bulk
        return load("read_bands")
    finally:
        if previous is None:
            sys.modules.pop("audit_bulk", None)
        else:
            sys.modules["audit_bulk"] = previous


def clean_geometry(atoms):
    """Copy only structural arrays. Preserve constraints, masses and ASE tags."""
    a = atoms.copy()
    a.calc = None
    a.info.clear()
    for name in set(a.arrays) - {"positions", "numbers", "masses", "tags"}:
        del a.arrays[name]
    return a


def _validated(record):
    record["geometry"] = [clean_geometry(a) for a in record["geometry"]]
    free = record["free_mask"]
    if not free.any() or not np.all(free == free[0]):
        raise ValueError(f"Inconsistent free sites: {record['path_id']}")
    if not record["energy_mask"].all() or not record["force_mask"][1:-1, free[0]].all():
        raise ValueError(f"Incomplete reference: {record['path_id']}")
    return record


def _bulk(root, source):
    root = Path(root)
    reader = _reader(root)
    if source == "li":
        stream = reader.litraj(root / "nebDFT2k.zip")
    else:
        stream = reader.fpdeerr(root / "other/deposit.gz")
        overlap = json.loads((root / "overlap.json").read_text())["li_reduced_vs_fp"]
        excluded = set().union(*overlap.values())
        with (root / "fp_audit.csv").open(encoding="utf-8-sig") as stream_csv:
            ions = {
                r["id"]: r["largest_end_displacement_species"] for r in csv.DictReader(stream_csv)
            }
    for key, group, split, band, em in stream:
        yield _validated(
            reader.record(
                key,
                split,
                band,
                group=str(group),
                em_archive=em,
                ion="Li" if source == "li" else ions[key],
                overlap=source == "fp" and key in excluded,
            )
        )


def litraj(root):
    return _bulk(root, "li")


def fpdeerr(root):
    return _bulk(root, "fp")


def _last_ca_image(data):
    """Read the last physical TOTAL-FORCE block and corresponding sigma→0 energy."""
    if data.startswith(b"BZh"):
        data = bz2.decompress(data)
    header = data[:500000].decode("latin1")
    counts = list(map(int, re.search(r"ions per type\s*=(.*)", header)[1].split()))
    elements = re.findall(r"POTCAR:\s+\S+\s+([A-Z][a-z]?)", header)[: len(counts)]
    symbols = np.repeat(elements, counts).tolist()
    geom, separator, last = data.rpartition(b"TOTAL-FORCE (eV/Angst)")
    if not separator or b"FREE ENERGIE OF THE ION-ELECTRON SYSTEM" not in last:
        raise ValueError("Missing final physical force/energy pair")
    lines = geom.rsplit(b"direct lattice vectors", 1)[1][:512].splitlines()[1:4]
    cell = np.array([line.split()[:3] for line in lines], float)
    pf = np.array([line.split() for line in last.splitlines()[2 : 2 + len(symbols)]], float)
    energy = float(re.findall(rb"energy\(sigma->0\)\s*=\s*([-+.0-9Ee]+)", last)[-1])
    atoms = Atoms(symbols, positions=pf[:, :3], cell=cell, pbc=True)
    atoms.calc = SinglePointCalculator(atoms, energy=energy, forces=pf[:, 3:])
    return atoms


def ca_cathodes(root):
    root = Path(root)
    reader = _reader(root)
    with tarfile.open(root / "ca_outcars_cache.tgz", "r:gz") as archive:
        overview = json.load(archive.extractfile("ca_overview.json"))
        sizes = json.load(archive.extractfile("tmp/high-throughput-ca-cathodes"))["tree"]
        sizes = {r["path"]: r.get("size") for r in sizes}
        for key, stats in sorted(overview.items()):
            if not (
                stats.get("matched")
                and stats["n"] == 7
                and stats["converged_labels"] == stats["finished_labels"] == 5
            ):
                continue
            band = []
            for i in range(7):
                name = f"{key}/{i:02}/OUTCAR.bz2"
                if name not in sizes:
                    name = name.removesuffix(".bz2")
                data = archive.extractfile("tmp/" + name.replace("/", "__")).read()
                if len(data) != sizes[name]:
                    raise ValueError(name)
                band.append(_last_ca_image(data))
            delta = max(abs(a.cell.array - band[0].cell.array).max() for a in band)
            # record() expects a fixed cell. Use a common cell only during
            # label extraction, then restore the actual archived geometry.
            original = [clean_geometry(a) for a in band]
            for a in band:
                a.cell = band[0].cell
            r = reader.record(
                key, "external", band, group=key.split("/")[1], ion="Ca", cell_delta=float(delta)
            )
            r["geometry"] = original
            yield _validated(r)


def oc20neb(root):
    root = Path(root)
    reader = _reader(root)
    for record in reader.oc(
        root / "oc20neb_dft_trajectories_04_23_24.tar.gz", root / "oc_manifest.csv"
    ):
        if record["subset"] != "matched_ts":
            continue
        record["reaction"] = record["path_id"].split("_")[0]
        yield _validated(record)
