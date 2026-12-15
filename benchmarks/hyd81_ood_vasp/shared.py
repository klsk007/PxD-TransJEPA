"""One shared Hyd81 operator. Training takes only the six boundary endpoint pairs."""

from __future__ import annotations

import random
from dataclasses import replace
from pathlib import Path
from time import perf_counter

import torch
from ase import Atoms

from pxd_trans_jepa import (
    FrozenPxDOracle,
    IsomorphicIntentOperator,
    TransJEPATrainer,
    TransitionPathResult,
    remove_acoustic_translation,
    rollout_transition_path,
)
from pxd_trans_jepa._path import generate_chain
from pxd_trans_jepa.cli import _FORMAT, _save, _sha256
from pxd_trans_jepa.intent_operator import ChordCondition

BOUNDARY = (
    "H3S_140GPa",
    "H3S_210GPa",
    "CaH6_150GPa",
    "CaH6_215GPa",
    "LaH10_165GPa",
    "LaH10_225GPa",
)
SCF_SHA256 = "a98074e952805be27508881b45f423751ecfef27e103699831dfddf9e0eb42f2"


def _check_pairs(pairs):
    if set(pairs) != set(BOUNDARY):
        raise ValueError("Training requires exactly the six boundary-pressure cases")
    for case in BOUNDARY:
        a, b = pairs[case]
        composition = {"H3S": "S2H5", "CaH6": "Ca2H11", "LaH10": "LaH9"}[case.split("_")[0]]
        if (
            any(
                x.symbols.formula.count() != Atoms(composition).symbols.formula.count()
                for x in (a, b)
            )
            or not (a.numbers == b.numbers).all()
            or not (a.cell.array == b.cell.array).all()
            or a.constraints
            or b.constraints
        ):
            raise ValueError(f"{case} needs an unwrapped, fixed-cell unit vacancy pair")


def _crossing(oracle, a, b, steps, generator):
    """Independent one-kick perturbations of a straight crossing, with thermal jitter."""
    chord = remove_acoustic_translation(b.pos - a.pos, a.masses)
    axis = chord / chord.norm().clamp_min(1e-8)
    path = [a]
    for i in range(1, steps):
        linear = a.pos + (i / steps) * chord
        state = oracle.extract_state(a.graph_at(linear))
        if 2 * i == steps:
            condition = ChordCondition.from_midpoint(chord, state.forces, steps)
        noise = torch.randn(
            a.pos.shape, device=a.pos.device, dtype=a.pos.dtype, generator=generator
        )
        force = state.forces - axis * (axis * state.forces).sum()
        kick = 0.04 * force
        kick = kick / (1 + (kick.norm() / (0.28 * chord.norm())).square()).sqrt()
        kick = remove_acoustic_translation(kick + 0.003 * noise, a.masses)
        path.append(oracle.extract_state(a.graph_at(linear + kick)))
    return path + [b], condition


def _calibrate(model, oracle, states, steps, updates=500):
    """Fit just the two scalar readouts to the operator's own six generated bands.

    Progress is index / steps, a proxy for the committor. Energy-to-go labels
    are measured on the zero-step training rollouts. No CI-NEB data enter.
    """
    hidden, distances, targets = [], [], []
    with torch.no_grad():
        for a, b in states.values():
            chain = generate_chain(model, oracle, a, b, steps, create_graph=False, prealigned=True)
            hidden.extend(out.scalar.mean(0) for out in chain.outputs)
            distances.extend((chain.positions[:-1] - chain.positions[-1]).square().sum((1, 2)))
            energies = chain.energies
            targets.extend(energies[i:].max() - energies[i] for i in range(steps))
    x, d2, barrier = torch.stack(hidden), torch.stack(distances), torch.stack(targets)
    q = torch.arange(steps, device=x.device, dtype=x.dtype).repeat(len(states)) / steps
    optimizer = torch.optim.Adam(model.landscape.parameters(), lr=0.008)
    for _ in range(updates):
        optimizer.zero_grad(set_to_none=True)
        qhat, ehat = model.read_landscape(x, d2)
        log_error = torch.log1p(ehat / 0.08) - torch.log1p(barrier / 0.08)
        loss = (qhat - q).square().mean() + 0.05 * log_error.square().mean()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        qhat, ehat = model.read_landscape(x, d2)
    return dict(
        source="training-only zero-step rollouts",
        updates=updates,
        q_mae=float((qhat - q).abs().mean()),
        head_mae_meV=float(1000 * (ehat - barrier)[::steps].abs().mean()),
        training_rollout_barriers_meV=(1000 * barrier[::steps]).tolist(),
    )


def _fit(oracle, states, steps, seed, *, epochs=8, iterations=2, calibration=500):
    generator = torch.Generator(device=oracle.device).manual_seed(seed)
    rng = random.Random(seed)
    model = IsomorphicIntentOperator(
        channels=24,
        step_size=0.20,
        max_step=0.48,
        alpha0=0.01,
        noise_scale=0.012,
        chord_conditioned=True,
    ).to(device=oracle.device, dtype=oracle.dtype)
    trainer = TransJEPATrainer(
        model,
        oracle,
        sadl_weight=0.0001,
        committor_weight=0.002,
        barrier_weight=0.0005,
        barrier_scale_eV=0.1,
    )
    before = oracle.force_calls
    examples = []
    for name, (a, b) in states.items():
        path, probe = _crossing(oracle, a, b, steps, generator)
        examples.extend((path, replace(probe, index=t)) for t in range(steps - 1))
        print("crossing", name, "chord", float(probe.chord.norm()), flush=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.002)
    history = []
    for epoch in range(epochs):
        rng.shuffle(examples)
        losses = []
        for trajectory, condition in examples:
            optimizer.zero_grad(set_to_none=True)
            terms = trainer.stage1_loss(
                trajectory,
                t=condition.index,
                generator=generator,
                prealigned=True,
                condition=condition,
            )
            terms["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append({k: float(v.detach()) for k, v in terms.items()})
        history.append({k: sum(row[k] for row in losses) / len(losses) for k in losses[0]})
        print("stage1", epoch + 1, history[-1]["loss"], flush=True)
    stage1_calls = oracle.force_calls - before

    # Backpropagate each example separately, so only one differentiable
    # path and its implicit SCF response need to reside in GPU memory.
    optimizer = torch.optim.Adam(
        [
            {"params": model.compliance.parameters(), "lr": 0.01},
            {"params": [p for k, p in model.named_parameters() if not k.startswith("compliance.")]},
        ],
        lr=0.0006,
    )
    records = []
    for epoch in range(iterations):
        losses = {}
        order = list(states)
        rng.shuffle(order)
        for name in order:
            optimizer.zero_grad(set_to_none=True)
            a, b = states[name]
            terms = trainer.variational_mep_loss(
                a, b, steps=steps, prealigned=True, checkpoint_oracle=True
            )
            # A log transform balances disparate force scales without using
            # any reference curve or barrier as a chemical scale factor.
            scaled = torch.log1p(terms["loss"] / 0.1)
            scaled.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            losses[name] = {k: float(v.detach()) for k, v in terms.items()}
            print("stage2", epoch + 1, name, losses[name], "calls", oracle.force_calls, flush=True)
        records.append(losses)
    stage2_calls = oracle.force_calls - before - stage1_calls
    model.eval()
    head = _calibrate(model, oracle, states, steps, updates=calibration)
    head["force_calls"] = oracle.force_calls - before - stage1_calls - stage2_calls
    return model, dict(
        stage1_updates=len(examples) * epochs,
        stage1_epoch_means=history,
        stage1_force_calls=stage1_calls,
        stage2_force_calls=stage2_calls,
        checkpoint_oracle=True,
        stage2_updates=iterations * len(states),
        stage2_epoch_losses=records,
        calibration=head,
    )


def train_shared(
    oracle: FrozenPxDOracle,
    pairs: dict[str, tuple[Atoms, Atoms]],
    checkpoint: Path,
    *,
    steps: int = 6,
    seed: int = 8120,
) -> tuple[IsomorphicIntentOperator, dict]:
    """Input endpoints must already use a common identity, winding and COM gauge."""
    _check_pairs(pairs)
    if steps not in (6, 8) or oracle.dtype != torch.float32:
        raise ValueError("Require six or eight intervals and the FP32 oracle")
    torch.manual_seed(seed)
    before, start = oracle.force_calls, perf_counter()
    states = {}
    for case in BOUNDARY:
        a, b = (oracle.extract_state(atoms) for atoms in pairs[case])
        fmax = max(float(state.forces.norm(dim=1).max()) for state in (a, b))
        if not fmax < 1e-3 or not (b.pos - a.pos).norm() > 0:
            raise ValueError(f"{case} invalid endpoints, fmax={fmax}")
        states[case] = a, b
    model, summary = _fit(oracle, states, steps, seed)
    checkpoint = Path(checkpoint)
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    _save(
        checkpoint,
        dict(
            format=_FORMAT,
            dtype="float32",
            config=model.config,
            state_dict=model.state_dict(),
            oracle=dict(kind="scf", sha256=SCF_SHA256),
            cases=list(BOUNDARY),
            steps=steps,
            seed=seed,
        ),
    )
    if checkpoint.stat().st_size >= 1_000_000:
        raise ValueError("Operator exceeds checkpoint size limit")
    summary.update(
        cases=list(BOUNDARY),
        steps=steps,
        seed=seed,
        dtype="float32",
        config=model.config,
        parameters=sum(p.numel() for p in model.parameters()),
        checkpoint_bytes=checkpoint.stat().st_size,
        checkpoint_sha256=_sha256(checkpoint),
        oracle_sha256=SCF_SHA256,
        reference_labels=0,
        endpoint_force_calls=2 * len(states),
        total_force_calls=oracle.force_calls - before,
        wall_time_ms=1000 * (perf_counter() - start),
    )
    return model, summary


def load_shared(checkpoint: Path, oracle: FrozenPxDOracle) -> IsomorphicIntentOperator:
    """Load the operator after the GPU driver has verified the production oracle."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if (
        saved["format"] != _FORMAT
        or saved["dtype"] != "float32"
        or oracle.dtype != torch.float32
        or saved["oracle"] != dict(kind="scf", sha256=SCF_SHA256)
        or saved["cases"] != list(BOUNDARY)
    ):
        raise ValueError("Incompatible training provenance")
    model = IsomorphicIntentOperator(**saved["config"]).to(device=oracle.device, dtype=oracle.dtype)
    model.load_state_dict(saved["state_dict"], strict=True)
    return model.eval()


def infer_shared(
    model: IsomorphicIntentOperator, oracle: FrozenPxDOracle, a: Atoms, b: Atoms, *, steps: int = 6
) -> TransitionPathResult:
    """One deterministic path, including a counted SCF midpoint conditioning call."""
    if oracle.device.type == "cuda":
        torch.cuda.synchronize(oracle.device)
    start = perf_counter()
    result = rollout_transition_path(model.eval(), oracle, a, b, max_steps=steps, prealigned=True)
    if oracle.device.type == "cuda":
        torch.cuda.synchronize(oracle.device)
    result.wall_time_ms = 1000 * (perf_counter() - start)
    if result.n_oracle_calls != steps + 2:
        raise RuntimeError("Unexpected force-call count for chord-conditioned rollout")
    return result
