"""Resumable public benchmark. Multiple independent jsub workers can share a root."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import pickle

import torch
from ase import Atoms
from ase.constraints import FixAtoms

from pxd_trans_jepa import IsomorphicIntentOperator
from pxd_trans_jepa.datasets import clean_geometry, sha256

from .encode import universal
from .evaluate_public import evaluate_route
from .report import WEIGHTS, read, validation_gate, validation_rows, verify_training
from .subsets import select_subsets
from .train_public import train

CACHE = Path("cache")
RESULT = Path("measurements")


def checkpoint(route):
    return Path("checkpoints") / WEIGHTS[route]


def training_history(route, rows):
    path = checkpoint(route)
    history = read(path.with_suffix(".training.json"))
    if history["manifest_sha256"] != sha256("manifest.json"):
        raise ValueError("Training manifest mismatch")
    verify_training(route, rows, history, path)
    return history


def load_model(route, device, history):
    path = checkpoint(route)
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if (
        sha256(path) != history["checkpoint_sha256"]
        or payload["route"] != route
        or payload["version"] != "0.3.1"
        or payload["config"] != history["model_config"]
        or payload["best_epoch"] != history["best_epoch"]
    ):
        raise ValueError("Wrong transition checkpoint")
    model = IsomorphicIntentOperator(**payload["config"])
    model.load_state_dict(payload["state_dict"], strict=True)
    if (
        sum(p.numel() for p in model.parameters() if p.requires_grad)
        != history["trainable_parameters"]
    ):
        raise ValueError("Parameter count mismatch")
    return model.to(device).eval()


class RolloutOracle:
    """Apply the same detached step-zero kernels to endpoints and generated frames."""

    def __init__(self, oracle):
        self.oracle = oracle
        self.device = oracle.device

    @property
    def force_calls(self):
        return self.oracle.force_calls

    def energy_forces_batch(self, images):
        return self.oracle.energy_forces_batch(images)

    def extract_state(self, x, *, create_graph=False):
        if create_graph:
            raise ValueError("This benchmark adapter is only for detached evaluation")
        return self.extract_graphs([x])[0]

    def extract_graphs(self, graphs):
        images = []
        for x in graphs:
            if isinstance(x, Atoms):
                images.append(clean_geometry(x))
                continue
            image = Atoms(
                numbers=x.z.detach().cpu().numpy(),
                positions=x.pos.detach().cpu().numpy(),
                cell=x.cell.detach().cpu().numpy(),
                pbc=True,
                masses=x.masses.detach().cpu().numpy(),
            )
            if x.free_mask is not None:
                image.set_constraint(FixAtoms(mask=~x.free_mask.cpu().numpy()))
            images.append(image)
        return self.oracle.extract_states(images)


@contextmanager
def claim(name):
    """Claim a band atomically across nodes, including on local-flock GPFS."""
    folder = Path("locks")
    folder.mkdir(exist_ok=True)
    path = folder / (name + ".claim")
    try:
        stream = path.open("x")
    except FileExistsError:
        yield False
        return
    try:
        with stream:
            stream.write(os.getenv("JH_JOBID", str(os.getpid())))
        yield True
    finally:
        path.unlink()


def verify_gate(route, rows, history, *, save=False):
    gate = validation_gate(
        route,
        rows,
        history["checkpoint_sha256"],
        history["manifest_sha256"],
        RESULT,
        parallel_denoise=history.get("model_config", {}).get("parallel_denoise", False),
    )
    dest = RESULT / f"gate_{route}.json"
    if save:
        temp = dest.with_suffix(".tmp")
        temp.write_text(json.dumps(gate, allow_nan=False, indent=2) + "\n")
        temp.replace(dest)
    elif read(dest) != gate:
        raise ValueError(f"Route {route} validation record missing or stale")
    print(
        "Validation", route, json.dumps(gate["comparisons"]), "passed", gate["passed"], flush=True
    )
    return gate


def test_rows(rows):
    """Resolve the frozen test plan before starting any held-out oracle calls."""
    subsets = select_subsets(Path("."))
    selected = []
    for dataset, count in (("li", 50), ("fp", 50), ("ca", 19), ("oc", 50)):
        keys = set(subsets[dataset])
        if len(keys) != count or len(subsets[dataset]) != count:
            raise ValueError(f"Incorrect rollout count for {dataset}")
        eligible = [r for r in rows if r["dataset"] == dataset]
        if not eligible:
            continue
        matches = [r for r in eligible if r["key"] in keys]
        if len(matches) != count or any(
            r["split"] not in ("test", "external", "ood") for r in matches
        ):
            raise ValueError(f"Invalid held-out rows for {dataset}")
        selected.extend(matches)
    return selected


def run(routes, mode, shard, shards):
    if not 0 <= shard < shards or mode not in ("train", "validate", "gate", "eval", "campaign"):
        raise ValueError("Invalid shard or mode")
    if mode == "campaign" and shards != 1:
        raise ValueError("Campaign runs validation then the frozen test plan on one worker")
    manifest = Path("manifest.json")
    rows = [r for r in read(manifest) if r["route"] in routes]
    manifest_hash = sha256(manifest)
    oracle = None
    models = {}

    def get_oracle():
        nonlocal oracle
        if oracle is None:
            oracle = universal()
            # Warm kernels outside timers without regenerating cached features.
            key = next(r["key"] for r in rows if r["split"] == "train")
            with open(f"bands/{key}.pkl", "rb") as stream:
                a = clean_geometry(pickle.load(stream)["geometry"][0])
            oracle.energy_forces_batch([a])
        return oracle

    if mode == "train":
        for route in routes[shard::shards]:
            output = checkpoint(route)
            with claim("train" + route) as owned:
                if owned and not output.with_suffix(".training.json").exists():
                    train(route, CACHE, output, parallel_denoise=True)
                    torch.cuda.empty_cache()
        return
    histories = {route: training_history(route, rows) for route in routes}
    if mode in ("gate", "eval"):
        gates = {
            route: verify_gate(route, rows, histories[route], save=mode == "gate")
            for route in routes
        }
        failures = [r for r in routes if not gates[r]["passed"]]
        if failures:
            raise ValueError(f"Validation failed on {failures}. Full evaluation blocked.")
        if mode == "gate":
            return

    def measure(stage, selected):
        for row in selected[shard::shards]:
            route, key = row["route"], row["key"]
            history = histories[route]
            fingerprint = history["checkpoint_sha256"]
            if (RESULT / stage / fingerprint / f"{key}.json").exists():
                continue
            with claim(stage + fingerprint + key) as owned:
                if owned:
                    if route not in models:
                        models[route] = load_model(route, get_oracle().device, history)
                    evaluate_route(
                        route,
                        models[route],
                        RolloutOracle(get_oracle()),
                        [row],
                        CACHE,
                        RESULT,
                        mode=stage,
                        checkpoint_sha256=fingerprint,
                        manifest_sha256=manifest_hash,
                    )

    if mode in ("validate", "campaign"):
        measure("validate", [r for route in routes for r in validation_rows(rows, route)])
        if mode == "validate":
            return
        # Record all comparisons, including misses. The fixed, capped study
        # reports results for both operators without retuning on test data.
        for route in routes:
            gate = verify_gate(route, rows, histories[route], save=True)
            if not gate["passed"]:
                print("Validation targets missed. Reporting the prespecified subset.", flush=True)
    measure("eval", test_rows(rows))
    # A paired allocation can share work when the other route has already
    # completed validation. Claims and checkpoint-keyed files prevent repeat
    # scoring. Never wait on an allocated GPU for an unfinished fit.
    job = os.getenv("JH_JOBID")
    partner = Path(f"measurements/assist-bulk.{job}")
    if (
        mode == "campaign"
        and routes == "B"
        and job
        and partner.is_file()
        and (RESULT / "gate_A.json").exists()
    ):
        bulk = [r for r in read(manifest) if r["route"] == "A"]
        history = training_history("A", bulk)
        if history["job_id"] == partner.read_text().strip():
            verify_gate("A", bulk, history)
            histories["A"] = history
            measure("eval", test_rows(bulk)[::-1])


def main(routes="AB"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("train", "validate", "gate", "eval", "campaign"))
    parser.add_argument("--route", choices=tuple(routes))
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    run(args.route or routes, args.mode, args.shard, args.shards)


if __name__ == "__main__":
    main()
