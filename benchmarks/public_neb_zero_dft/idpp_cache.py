"""Compute endpoint IDPP paths on CPU. Only training interiors get new oracle features."""

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import pickle
from time import perf_counter

import numpy as np
import torch

from pxd_trans_jepa._idpp import _interpolate
from pxd_trans_jepa.datasets import clean_geometry, sha256

from .encode import cpu_state, universal

MANIFEST_SHA = "414508751544514790fdfb308c2ac02eee790a190b6bd773297d877b3e762ddf"


def inputs(root):
    manifest = root / "manifest.json"
    if sha256(manifest) != MANIFEST_SHA:
        raise ValueError("Expected the frozen public split manifest")
    rows = json.loads(manifest.read_text())
    eligible = [r for r in rows if r["split"] in ("train", "val")]
    if Counter((r["dataset"], r["split"]) for r in eligible) != {
        ("li", "train"): 1220,
        ("li", "val"): 241,
        ("oc", "train"): 260,
        ("oc", "val"): 63,
    }:
        raise ValueError("Invalid split counts")
    return eligible


def geometry(root, row):
    key = row["key"]
    if row["dataset"] not in ("li", "oc") or row["split"] not in ("train", "val"):
        raise ValueError("Ineligible IDPP cache key")
    with (root / "bands" / (key + ".pkl")).open("rb") as stream:
        images = pickle.load(stream)["geometry"]
    if len(images) != row["frames"]:
        raise ValueError(key)
    return clean_geometry(images[0]), clean_geometry(images[-1])


def scaffold(task):
    root, row = task
    path = root / "scaffolds" / (row["key"] + ".npz")
    if path.exists():
        return
    images, diagnostic = _interpolate(*geometry(root, row), row["frames"] - 1, idpp=True)
    positions = np.stack([im.positions for im in images])
    if not np.isfinite(positions).all():
        raise ValueError(row["key"])
    temp = path.with_suffix(".tmp.npz")
    np.savez_compressed(temp, positions=positions, **diagnostic)
    temp.replace(path)
    return diagnostic["idpp_converged"]


def save_features(oracle, root, row, dest):
    key = row["key"]
    first, _ = geometry(root, row)
    with np.load(root / "scaffolds" / (key + ".npz"), allow_pickle=False) as payload:
        positions = payload["positions"]
        steps = int(payload["idpp_steps"])
        converged = bool(payload["idpp_converged"])
    if positions.shape != (row["frames"], len(first), 3) or not np.isfinite(positions).all():
        raise ValueError(key)
    if not np.array_equal(positions[0], first.positions):
        raise ValueError("Wrong origin")
    states = []
    if row["split"] == "train":
        images = []
        for pos in positions[1:-1]:
            image = first.copy()
            image.set_positions(pos)
            if not np.array_equal(image.positions, pos):
                raise ValueError("Fixed-site drift")
            images.append(image)
        before = oracle.force_calls
        states = [cpu_state(s) for s in oracle.extract_states(images)]
        if oracle.force_calls - before != len(images) or len(states) != len(images):
            raise ValueError("Wrong oracle call count")
    temp = dest.with_suffix(f".{os.getpid()}.tmp")
    torch.save(
        dict(
            key=key,
            split=row["split"],
            positions=torch.from_numpy(positions),
            states=states,
            idpp_steps=steps,
            idpp_converged=converged,
            job_id=os.getenv("JH_JOBID"),
        ),
        temp,
    )
    temp.replace(dest)
    return len(states)


def assist_bulk(root):
    """Share unencoded LiTraj train frames between two paired allocations.

    The primary worker scans in manifest order and skips files on disk.
    The helper works from the other end and stops short of the primary's
    current band. Both write complete files by atomic rename.
    """
    rows = [r for r in inputs(root) if r["route"] == "A" and r["split"] == "train"]

    def target(row):
        return root / "idpp" / (row["key"] + ".pt")

    oracle = None
    total = 0
    for i in range(len(rows) - 1, 7, -1):
        row = rows[i]
        if target(row).exists():
            continue
        if target(rows[i - 8]).exists():
            break
        if oracle is None:
            oracle = universal()
        if target(rows[i - 8]).exists() or target(row).exists():
            break
        total += save_features(oracle, root, row, target(row))
        print("Shared training cache", row["key"], total, flush=True)
    return total


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["geometry", "features", "assist-bulk"])
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, choices=(1, 2, 3, 4), default=1)
    parser.add_argument("--route", choices=("A", "B"))
    args = parser.parse_args()
    root = args.root
    if args.mode == "assist-bulk":
        assist_bulk(root)
        return
    rows = inputs(root)
    if args.route:
        rows = [r for r in rows if r["route"] == args.route]
    start = perf_counter()
    if args.mode == "geometry":
        (root / "scaffolds").mkdir(exist_ok=True)
        with ProcessPoolExecutor(args.workers) as pool:
            for i, result in enumerate(pool.map(scaffold, [(root, r) for r in rows]), 1):
                if result is False or i % 50 == 0:
                    print(
                        i, rows[i - 1]["key"], result, round(perf_counter() - start, 2), flush=True
                    )
        return
    if not 0 <= args.shard < args.shards:
        raise ValueError("Invalid shard")
    (root / "idpp").mkdir(exist_ok=True)
    count = 0
    oracle = None
    for row in sorted(rows, key=lambda r: r["route"], reverse=True)[args.shard :: args.shards]:
        dest = root / "idpp" / (row["key"] + ".pt")
        if dest.exists():
            continue
        if row["split"] == "train" and oracle is None:
            oracle = universal()
        count += save_features(oracle, root, row, dest)
        print(row["key"], count, round(perf_counter() - start, 2), flush=True)


if __name__ == "__main__":
    main()
