"""Train a transition operator, generate ASE images and run counted NEB comparisons."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from ase.io import read, write

from .intent_operator import IsomorphicIntentOperator
from .oracle import FrozenPxDOracle
from .rollout import compare_with_ase_neb, rollout_transition_path
from .trainer import TransJEPATrainer

_FORMAT = "pxd_trans_jepa.v1"
_DTYPES = {"float32": torch.float32, "float64": torch.float64}
_CONFIG_KEYS = ("channels", "step_size", "max_step", "alpha0", "noise_scale")


def _parser(command: str, description: str, output: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=f"pxd-trans-{command}",
        description=description,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    train = command == "train"
    p.add_argument("--initial", type=Path, required=not train, help="First frame of ASE file")
    p.add_argument("--final", type=Path, required=not train, help="Last frame of ASE file")
    p.add_argument("--weights", type=Path, required=not train, help="Transition operator weights")
    p.add_argument("-o", "--output", type=Path, default=Path(output), help="Destination file")
    p.add_argument("--steps", type=int, default=6 if train else 16, help="Path intervals")
    p.add_argument(
        "--fixed-progress",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use equal progress along the endpoint chord",
    )
    p.add_argument("--seed", type=int, default=0, help="Training or sampling seed")
    p.add_argument("--threads", type=int, default=1, help="PyTorch CPU threads")
    p.add_argument("--device", default="cpu", help="PyTorch device, e.g. cuda:0")
    p.add_argument("--dtype", choices=_DTYPES, help="Defaults to saved precision or float64")
    oracle = p.add_argument_group("frozen PxD-World")
    source = oracle.add_mutually_exclusive_group()
    source.add_argument(
        "--standalone-seed", type=int, help="Untrained test oracle seed (default 0)"
    )
    source.add_argument("--oracle-checkpoint", type=Path, help="PxD-World checkpoint")
    oracle.add_argument(
        "--oracle-kind", choices=("scf", "epc"), help="Checkpoint kind (default scf)"
    )
    oracle.add_argument("--eqv3-checkpoint", type=Path, help="Pretrained EqV3 backbone")
    oracle.add_argument("--eden-yaml-path", type=Path, help="Eden decoder configuration")
    return p


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _initialize(p, args):
    if args.steps < 2 or args.threads < 1:
        p.error("Require --steps >= 2 and --threads >= 1")
    inputs = [
        args.initial,
        args.final,
        args.weights,
        args.oracle_checkpoint,
        args.eqv3_checkpoint,
        args.eden_yaml_path,
        *getattr(args, "trajectory", []),
    ]
    if any(path and args.output.resolve() == path.resolve() for path in inputs):
        p.error("Choose an output path distinct from the inputs")
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    config = {k: getattr(args, k) for k in _CONFIG_KEYS if getattr(args, k, None) is not None}
    saved = None
    expected = {}
    if args.weights:
        saved = torch.load(args.weights, map_location="cpu", weights_only=True)
        if not isinstance(saved, dict) or saved.get("format") != _FORMAT:
            p.error("--weights must be a PxD-TransJEPA transition checkpoint")
        if any(saved["config"].get(k) != value for k, value in config.items()):
            p.error("Model configuration conflicts with --weights")
        config = saved["config"]
        expected = saved["oracle"]
    precision = args.dtype or (saved["dtype"] if saved else "float64")
    dtype = _DTYPES[precision]
    if args.oracle_checkpoint:
        kind = args.oracle_kind or expected.get("kind", "scf")
        provenance = dict(kind=kind, sha256=_sha256(args.oracle_checkpoint))
    else:
        if args.eqv3_checkpoint or args.eden_yaml_path or args.oracle_kind or "sha256" in expected:
            p.error("Supply --oracle-checkpoint for the pretrained oracle")
        seed = args.standalone_seed if args.standalone_seed is not None else expected.get("seed", 0)
        provenance = dict(seed=seed)
    if expected and provenance != expected:
        p.error("Frozen oracle differs from the one used to train --weights")
    if args.oracle_checkpoint:
        oracle = FrozenPxDOracle.from_checkpoint(
            args.oracle_checkpoint,
            kind=provenance["kind"],
            dtype=dtype,
            device=args.device,
            eqv3_checkpoint=args.eqv3_checkpoint,
            eden_yaml_path=args.eden_yaml_path,
        )
    else:
        oracle = FrozenPxDOracle.standalone(
            seed=provenance["seed"], dtype=dtype, device=args.device
        )
        print(f"Using untrained standalone PxD-World (seed {provenance['seed']})", file=sys.stderr)
    model = IsomorphicIntentOperator(**config).to(device=oracle.device, dtype=oracle.dtype)
    if saved:
        model.load_state_dict(saved["state_dict"], strict=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    return (
        model,
        oracle,
        dict(format=_FORMAT, config=model.config, dtype=precision, oracle=provenance),
    )


def _save(path: Path, payload: dict) -> None:
    """Write only transition weights and primitive metadata, replacing atomically."""
    with NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        temporary = Path(temp.name)
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _endpoints(args):
    return read(args.initial, index=0), read(args.final, index=-1)


def _fit(model, oracle, args):
    trainer = TransJEPATrainer(model, oracle)
    rng = random.Random(args.seed)
    generator = torch.Generator(device=oracle.device).manual_seed(args.seed)
    examples, endpoints = [], []
    for path in args.trajectory:
        if args.epochs:
            frames = read(path, index=":")
            if len(frames) < 3:
                raise ValueError(f"{path} needs at least three frames for dual-call training")
            states = trainer.encode_trajectory(frames)
            peak = int(torch.stack([s.energy for s in states]).argmax())
            examples.extend((states, t, peak) for t in range(len(states) - 2))
            endpoints.append((states[0], states[-1]))
        else:
            endpoints.append(trainer.encode_trajectory([read(path, index=0), read(path, index=-1)]))
    if args.initial:
        endpoints.append(trainer.encode_trajectory(_endpoints(args)))

    def stage1(example):
        states, t, peak = example
        end = len(states) - 1
        goal = rng.randint(max(t + 2, min(peak + 1, end)), end)
        return trainer.stage1_loss(states, t=t, goal_index=goal, generator=generator)

    def stage2(pair):
        return trainer.variational_mep_loss(
            *pair, steps=args.steps, fixed_progress=args.fixed_progress
        )

    summary = {}
    for name, losses, samples, epochs, lr in (
        ("stage1", stage1, examples, args.epochs, args.lr),
        ("stage2", stage2, endpoints, args.stage2_epochs, args.stage2_lr),
    ):
        if not epochs:
            continue
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        for epoch in range(epochs):
            rng.shuffle(samples)
            total = 0.0
            for sample in samples:
                optimizer.zero_grad(set_to_none=True)
                loss = losses(sample)["loss"]
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite {name} loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0, error_if_nonfinite=True)
                optimizer.step()
                total += float(loss.detach())
            mean = total / len(samples)
            print(f"{name} epoch {epoch + 1}/{epochs} mean loss {mean:.8g}", file=sys.stderr)
        summary[name] = dict(updates=epochs * len(samples), final_epoch_loss=mean)
    return summary


def train_main(argv=None) -> None:
    """Fit from trajectories, endpoint pairs or both."""
    p = _parser(
        "train", "Train on ASE trajectories and/or fixed-cell endpoint pairs.", "transition.pt"
    )
    p.add_argument(
        "--trajectory",
        type=Path,
        nargs="+",
        action="extend",
        default=[],
        help="One or more ASE trajectories, one crossing per file",
    )
    p.add_argument("--epochs", type=int, help="Stage 1 epochs (one if trajectories supplied)")
    p.add_argument("--stage2-epochs", type=int, default=0, help="Endpoint-only MEP epochs")
    p.add_argument("--lr", type=float, default=1e-3, help="Stage 1 learning rate")
    p.add_argument("--stage2-lr", type=float, default=1e-4, help="Stage 2 learning rate")
    p.add_argument("--channels", type=int, help="Latent channels per irrep (32)")
    p.add_argument("--step-size", type=float, help="Characteristic displacement in Å (0.15)")
    p.add_argument("--max-step", type=float, help="Trust radius in Å (0.30)")
    p.add_argument("--alpha0", type=float, help="Force mobility in Å²/eV (0.01)")
    p.add_argument("--noise-scale", type=float, help="Flow prior standard deviation in Å (0.10)")
    args = p.parse_args(argv)
    if args.epochs is None:
        args.epochs = int(bool(args.trajectory))
    if (args.initial is None) != (args.final is None):
        p.error("--initial and --final must be provided together")
    if args.initial and not args.stage2_epochs:
        p.error("Endpoint pairs require --stage2-epochs > 0")
    if args.epochs and not args.trajectory:
        p.error("Stage 1 requires --trajectory")
    if not args.trajectory and not args.initial:
        p.error("Provide --trajectory or --initial and --final")
    if min(args.epochs, args.stage2_epochs) < 0 or not args.epochs + args.stage2_epochs:
        p.error("Use nonnegative epoch counts and at least one training epoch")
    if not all(0 < lr < float("inf") for lr in (args.lr, args.stage2_lr)):
        p.error("Learning rates must be finite and positive")
    model, oracle, payload = _initialize(p, args)
    summary = _fit(model, oracle, args)
    _save(args.output, dict(payload, state_dict=model.state_dict()))
    print(json.dumps(dict(weights=str(args.output), **summary), allow_nan=False))


def _predict(argv, *, bench: bool) -> None:
    if bench:
        p = _parser("bench", "Compare a generated path to ASE NEB.", "benchmark.json")
        p.add_argument("--fmax", type=float, default=1e-3, help="NEB force threshold in eV/Å")
        p.add_argument(
            "--neb-steps", type=int, default=200, help="Maximum reference optimizer steps"
        )
        p.add_argument(
            "--polish-steps", type=int, choices=range(4), default=3, help="Warm-start steps"
        )
        p.add_argument("--interpolation", choices=("linear", "idpp"), default="linear")
        p.add_argument("--climb", action=argparse.BooleanOptionalAction, default=True)
    else:
        p = _parser("rollout", "Generate a transition path as extended XYZ.", "path.extxyz")
    p.add_argument("--mode", choices=("deterministic", "flow"), default="deterministic")
    p.add_argument("--flow-steps", type=int, default=3, help="Heun integration steps")
    p.add_argument("--branches", type=int, default=1, help="Flow samples for barrier selection")
    args = p.parse_args(argv)
    if args.branches < 1 or args.flow_steps < 1 or (args.branches > 1 and args.mode != "flow"):
        p.error("Use positive counts and --mode flow for multiple branches")
    model, oracle, _ = _initialize(p, args)
    model.eval()
    inputs = (model, oracle, *_endpoints(args))
    config = dict(
        max_steps=args.steps,
        mode=args.mode,
        n_branches=args.branches,
        flow_steps=args.flow_steps,
        fixed_progress=args.fixed_progress,
        generator=torch.Generator(device=oracle.device).manual_seed(args.seed),
    )
    if bench:
        report = compare_with_ase_neb(
            *inputs,
            fmax=args.fmax,
            neb_steps=args.neb_steps,
            polish_steps=args.polish_steps,
            interpolation=args.interpolation,
            climb=args.climb,
            **config,
        )
        args.output.write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    else:
        result = rollout_transition_path(*inputs, **config)
        report = result.summary()
        write(args.output, result.images, format="extxyz")
    print(json.dumps(report, allow_nan=False))


def rollout_main(argv=None) -> None:
    _predict(argv, bench=False)


def bench_main(argv=None) -> None:
    _predict(argv, bench=True)
