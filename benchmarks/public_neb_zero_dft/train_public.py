"""Train a two-hop IDPP residual operator on frozen public train/val states."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import socket
import subprocess
import sys
from pathlib import Path
from time import perf_counter

import torch

from pxd_trans_jepa import IsomorphicIntentOperator, TransJEPATrainer, __version__
from pxd_trans_jepa.datasets import sha256
from pxd_trans_jepa.trainer import CachedBand, GuidedBand, GuidedBatch

from .idpp_cache import inputs


def _load(cache, entries):
    """Read a single split only, rejecting test records before opening any file."""
    splits = {row.get("split") for row in entries}
    if splits not in ({"train"}, {"val"}) or any(
        row["dataset"] not in ("li", "oc") or not row["key"].startswith(row["dataset"])
        for row in entries
    ):
        raise ValueError("Only a single train or validation split can be loaded")
    result = []
    for row in entries:
        name = row["key"] + ".pt"
        payload = torch.load(cache / name, weights_only=False, map_location="cpu")
        band = CachedBand.from_states(
            payload["states"], payload["energy_eV"], payload["energy_mask"]
        )
        prior = torch.load(cache.parent / "idpp" / name, weights_only=False, map_location="cpu")
        n = row["frames"]
        if (
            len(band.states) != n
            or prior["key"] != row["key"]
            or prior["split"] != row["split"]
            or len(prior["states"]) != (n - 2 if row["split"] == "train" else 0)
        ):
            raise ValueError(f"Incomplete or mismatched training cache for {name}")
        result.append(GuidedBand.from_band(band, prior["positions"], prior["states"]))
        if len(result) % 200 == 0:
            print("cached", len(result), "of", len(entries), flush=True)
    return result


def _groups(bands, batch_size, *, validation=False, parallel_denoise=False):
    """Pack whole bands up to the requested action count, without dropping tails."""
    group = []
    count = edges = 0
    for band in bands:
        n = band.steps - 1 if validation else 6 * band.steps - 10
        if parallel_denoise and not validation:
            n += 2 * (band.steps - 1)
        e = sum(len(s.edge_vec) for s in band.states)
        if group and (count + n > batch_size or edges + e > 600_000):
            yield group
            group = []
            count = edges = 0
        group.append(band)
        edges += e
        count += n
    if group:
        yield group


@torch.no_grad()
def _validate(model, bands, batch_size, *, barrier_scale_eV=0.5):
    """Equal band weights for forward, full-horizon drift error and endpoint MAE.

    Teacher forcing on reference frames measures conditional drift. Actual
    autoregressive validation rollouts are a distinct pre-test check.
    """
    model.eval()
    device = next(model.parameters()).device
    errors, ratios, correction = [], [], []
    for group in _groups(bands, batch_size, validation=True):
        q = GuidedBatch.pack(group, device)
        _, prediction = q.predict(model)
        starts = [0]
        for band in group:
            starts.append(starts[-1] + band.steps - 1)
        labels = torch.as_tensor(starts[:-1], device=device)
        errors.append((prediction.barrier - q.barrier)[labels].abs())
        correction.append((prediction.displacement - q.guide).abs().max())
        index = torch.arange(len(group), device=device).repeat_interleave(
            torch.diff(torch.tensor(starts, device=device)), output_size=len(q.barrier)
        )

        def norm2(x):
            squared = q.batch.sum(x.square().sum(-1))
            return squared.new_zeros(len(group)).index_add_(0, index, squared)

        base = norm2(q.truth).clamp_min(1e-8)
        ratios.append(
            torch.stack(
                (
                    norm2(prediction.displacement - q.truth) / base,
                    norm2(q.guide - q.truth) / base,
                ),
                1,
            )
        )
    mae = float(1000 * torch.cat(errors).double().mean())
    drift, baseline = torch.cat(ratios).double().mean(0).tolist()
    score = drift / max(baseline, 1e-8) + 0.25 * mae / (1000 * barrier_scale_eV)
    if not math.isfinite(score):
        raise FloatingPointError("Nonfinite joint validation score")
    return dict(
        val_barrier_mae_meV=mae,
        val_normalized_drift_mse=drift,
        idpp_normalized_drift_mse=baseline,
        val_joint_score=score,
        val_max_abs_correction_A=float(torch.stack(correction).amax()),
    )


def _fit(
    route, train_bands, val_bands, *, device, epochs, batch_size, seed, parallel_denoise=False
):
    if min(batch_size, epochs, len(train_bands), len(val_bands)) <= 0:
        raise ValueError("Positive batch size, epochs and nonempty train and val are required")
    device = torch.device(device)
    rng = random.Random(seed)
    torch.manual_seed(seed)
    model = IsomorphicIntentOperator(
        channels=96,
        num_layers=2,
        prior="idpp",
        parallel_denoise=parallel_denoise,
        step_size=0.15,
        max_step=1.5,
        alpha0=0.02,
        noise_scale=0.06,
    ).to(device=device, dtype=train_bands[0].pos.dtype)
    nparams = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if not 1_000_000 <= nparams <= 2_000_000:
        raise ValueError(f"Unexpected two-hop capacity ({nparams})")
    settings = dict(
        quotient_weight=0.25,
        sadl_weight=1e-3,
        committor_weight=0.025,
        barrier_weight=0.4,
        barrier_scale_eV=0.25 if route == "A" else 0.5,
        clash_weight=0.25 if parallel_denoise else 0.1,
        demand=0.75,
    )
    if parallel_denoise:
        settings["denoise_weight"] = 3.0
    trainer = TransJEPATrainer(model, **settings)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0006, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00005)
    order = list(train_bands)
    history = []
    best = math.inf
    validation = dict(barrier_scale_eV=settings["barrier_scale_eV"])
    initial = _validate(model, val_bands, batch_size, **validation)
    if initial["val_max_abs_correction_A"] != 0:
        raise RuntimeError("Operator does not reproduce the IDPP guide at initialization")
    print(json.dumps(dict(parameters=nparams, initial=initial)), flush=True)
    counts = dict(
        t0_bands=2 * len(order),
        on_mep_actions=sum(4 * b.steps - 6 for b in order),
        off_mep_actions=sum(2 * (b.steps - 2) for b in order),
        subgoal_actions=sum(2 * (b.steps - 2) for b in order),
        unique_states=sum(len(b.states) for b in order),
    )
    if parallel_denoise:
        counts["same_image_actions"] = sum(2 * (b.steps - 1) for b in order)
    expected = (
        counts["on_mep_actions"] + counts["off_mep_actions"] + counts.get("same_image_actions", 0)
    )
    for epoch in range(epochs):
        start_time = perf_counter()
        model.train()
        rng.shuffle(order)
        total, actions, updates = {}, 0, 0
        for group in _groups(order, batch_size, parallel_denoise=parallel_denoise):
            q = GuidedBatch.pack(group, device, epoch=epoch, parallel_denoise=parallel_denoise)
            n = len(q.barrier)
            optimizer.zero_grad(set_to_none=True)
            terms = trainer.idpp_batch_loss(q)
            terms["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            for key, value in terms.items():
                total[key] = total.get(key, 0) + n * value.detach()
            actions += n
            updates += 1
        if actions != expected:
            raise RuntimeError("Incomplete training epoch")
        metrics = _validate(model, val_bands, batch_size, **validation)
        record = dict(
            epoch=epoch + 1,
            **metrics,
            **counts,
            updates=updates,
            lr=scheduler.get_last_lr()[0],
            train={k: float(v) / actions for k, v in total.items()},
            wall_time_s=perf_counter() - start_time,
        )
        history.append(record)
        print(json.dumps(record, allow_nan=False), flush=True)
        if metrics["val_joint_score"] < best:
            best = metrics["val_joint_score"]
            best_metrics = metrics
            checkpoint = dict(
                version=__version__,
                route=route,
                config=model.config,
                best_epoch=epoch + 1,
                state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
            )
        scheduler.step()
    summary = dict(
        route=route,
        version=__version__,
        train_bands=len(train_bands),
        val_bands=len(val_bands),
        model_config=model.config,
        trainable_parameters=nparams,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        losses=settings,
        polar_sadl_center=False,
        optimizer="AdamW, cosine 0.0006 to 0.00005, weight decay 0.0001, grad norm clip 1",
        sampling="All t=0..K-2 both directions, terminal + cycling shorter goals, "
        "plus all noninitial IDPP pull-backs to the next reference image. "
        "Whole-band batches sized by directed actions.",
        supervision="Deterministic dual call, robust normalized action error, harmonic "
        "energy surrogate at IDPP using cached forces, max(E_DFT[t:g+1])-E_DFT[t] "
        "on reference states only with 4x endpoint weight",
        selection="Minimum validation normalized drift MSE / IDPP normalized drift MSE "
        "+ 0.25 * endpoint MAE (eV) / barrier_scale_eV, earliest tie",
        initial=initial,
        best_epoch=checkpoint["best_epoch"],
        best_val_barrier_mae_meV=best_metrics["val_barrier_mae_meV"],
        best_val_normalized_drift_mse=best_metrics["val_normalized_drift_mse"],
        best_val_joint_score=best,
        history=history,
    )
    if parallel_denoise:
        summary["sampling"] += (
            " Additional same-image IDPP denoising at all interiors, both directions."
        )
        summary["supervision"] += (
            ". Same-image guide zero, incoming IDPP step as history, target DFT(i) - IDPP(i). "
            "3x weight on local, goal, quotient and energy losses for these queries."
        )
    return checkpoint, summary


def train(
    route: str,
    cache: Path,
    output: Path,
    *,
    device="cuda",
    epochs=20,
    batch_size=96,
    seed=173,
    parallel_denoise=False,
) -> dict:
    """Fit one operator and save its best weights and audit history atomically."""
    started = perf_counter()
    if torch.device(device).type == "cuda" and (
        not os.getenv("JH_JOBID") or not socket.gethostname().startswith("node")
    ):
        raise RuntimeError("Run GPU training through the cluster's jsub GPU queue")
    dataset, counts = {"A": ("li", (1220, 241)), "B": ("oc", (260, 63))}[route]
    manifest = cache.parent / "manifest.json"
    source = [r for r in inputs(cache.parent) if r["route"] == route and r["dataset"] == dataset]
    train_rows, val_rows = (
        [r for r in source if r["split"] == split] for split in ("train", "val")
    )
    if (len(train_rows), len(val_rows)) != counts or len({r["key"] for r in source}) != len(source):
        raise ValueError("Incomplete or duplicate public dataset split")
    if route == "B" and {r["group"] for r in train_rows} & {r["group"] for r in val_rows}:
        raise ValueError("Overlapping ID train and validation catalyst bulk IDs")
    print("Loading", dataset, counts, flush=True)
    train_bands, val_bands = _load(cache, train_rows), _load(cache, val_rows)
    loaded = perf_counter()
    checkpoint, summary = _fit(
        route,
        train_bands,
        val_bands,
        device=device,
        epochs=epochs,
        batch_size=batch_size,
        seed=seed,
        parallel_denoise=parallel_denoise,
    )
    output.parent.mkdir(exist_ok=True, parents=True)
    temp = output.with_suffix(".pt.tmp")
    torch.save(checkpoint, temp)
    if temp.stat().st_size >= 25_000_000:
        raise ValueError("Oversized transition checkpoint")
    temp.replace(output)
    summary.update(
        train_keys=[r["key"] for r in train_rows],
        val_keys=[r["key"] for r in val_rows],
        checkpoint_sha256=sha256(output),
        checkpoint_bytes=output.stat().st_size,
        manifest_sha256=sha256(manifest),
        job_id=os.getenv("JH_JOBID"),
        host=socket.gethostname(),
        device=torch.cuda.get_device_name(device)
        if torch.device(device).type == "cuda"
        else str(device),
        torch=str(torch.__version__),
        load_s=loaded - started,
        total_s=perf_counter() - started,
    )
    temp = output.with_suffix(".json.tmp")
    temp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(output.with_suffix(".training.json"))
    print("Saved", output, summary["checkpoint_sha256"], flush=True)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("route", choices=("A", "B"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--seed", type=int, default=173)
    parser.add_argument(
        "--parallel-denoise",
        action="store_true",
        help="Also supervise same-image corrections on every interior IDPP frame",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    # Opt in per scheduler allocation. A separate process releases the entire
    # frozen oracle before the slab trainer starts. No labels are shared.
    job = os.getenv("JH_JOBID")
    if args.route == "B" and job and Path(f"idpp/assist-bulk.{job}").is_file():
        subprocess.run(
            [sys.executable, "-u", "-m", f"{__package__}.idpp_cache", "assist-bulk"], check=True
        )
    label = "BulkIon" if args.route == "A" else "OC20Slab"
    output = args.output or Path(f"checkpoints/PxD-TransJEPA-{label}-v{__version__}.pt")
    train(
        args.route,
        Path("cache"),
        output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        seed=args.seed,
        parallel_denoise=args.parallel_denoise,
    )
