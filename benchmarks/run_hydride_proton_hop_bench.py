"""Train and measure a periodic bcc Ti2H interstitial hop on CPU.

The seeded standalone SCF model defines this numerical problem. Its predictions
are not a fitted description of experimental titanium hydride.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

import ase
import e3nn
import numpy as np
import pxd_world
import scipy
import torch
from ase import Atoms
from ase.io import write
from pxd_world import VariationalSCFConfig

from pxd_trans_jepa import (
    FrozenPxDOracle,
    IsomorphicIntentOperator,
    TransJEPATrainer,
    align_states,
    aligned_atoms,
    compare_with_ase_neb,
    remove_acoustic_translation,
)
from pxd_trans_jepa.cli import _FORMAT, _save, _sha256

REPORT = Path(__file__).with_name("proton_hop_benchmark.json")
STEPS = 4
SEED = 42
ORACLE_SEED = 1
CRYSTAL_CONFIG = dict(
    width=8,
    flow_channels=4,
    cutoff=2.5,
    flow_steps=1,
    flow_solver="euler",
    g_cutoff=3.0,
)


def endpoints() -> tuple[Atoms, Atoms]:
    """Relaxed tetrahedral sites related by y/z exchange.

    The symmetry-allowed host shift was obtained by solving F_Ti,y = 0
    with Brent's method on [-0.18, 0.18] Å. Verify both force norms below.
    """
    a, u = 2.95, -0.12362702413543258
    initial = Atoms(
        "Ti2H",
        cell=[a] * 3,
        pbc=True,
        positions=[[0, u, 0], [a / 2, a / 2 - u, a / 2], [a / 2, a / 4, 0]],
    )
    final = initial.copy()
    final.positions[:] = final.positions[:, [0, 2, 1]]
    return initial, aligned_atoms(initial, final)


def _crossings(oracle, a, b):
    """Two noisy force-kicked paths, generated before any band optimization."""
    chord = b.pos - a.pos
    linear = [oracle(a.graph_at(a.pos + i * chord / STEPS)) for i in range(1, STEPS)]
    for _ in range(2):
        path = [a]
        for s in linear:
            f = s.forces - chord * (s.forces * chord).sum() / chord.square().sum()
            kick = 3.0 * f + 0.003 * torch.randn_like(s.pos)
            p = s.pos + remove_acoustic_translation(kick, a.masses)
            path.append(oracle(a.graph_at(p)))
        yield path + [b]


def _calibrate_landscape(model, paths):
    """Refit only the two auxiliary scalar outputs on cached Stage-1 data.

    Stage 2 changes the shared features. No reference or generated band
    data enter this readout calibration or its progress targets.
    """
    pooled, distances, barriers, progress = [], [], [], []
    with torch.no_grad():
        for trajectory in paths:
            for i, state in enumerate(trajectory[:-1]):
                goal = trajectory[-1]
                previous = state.pos - trajectory[i - 1].pos if i else None
                out = model(state, goal, previous)
                pooled.append(out.scalar.mean(0))
                distances.append(align_states(state, goal).displacement.square().sum())
                barriers.append(max(s.energy for s in trajectory[i:]) - state.energy)
                progress.append(i / STEPS)
    x, d2, labels = torch.stack(pooled), torch.stack(distances), torch.stack(barriers)
    q_target = x.new_tensor(progress)
    optimizer = torch.optim.Adam(model.landscape.parameters(), lr=0.006)
    for _ in range(350):
        optimizer.zero_grad()
        q, barrier = model.read_landscape(x, d2)
        error = (barrier + 0.001).log() - (labels + 0.001).log()
        loss = (q - q_target).square().mean() + 0.05 * error.square().mean()
        loss.backward()
        optimizer.step()


def _curvature(oracle, atoms):
    """Independent full Cartesian Hessian check at a stationary configuration."""
    state = oracle.extract_state(atoms, create_graph=True)
    rows = [
        -torch.autograd.grad(f, state.pos, retain_graph=True)[0].flatten()
        for f in state.forces.flatten()
    ]
    h = torch.stack(rows)
    return torch.linalg.eigvalsh(0.5 * (h + h.T)).tolist()


def _fit(oracle, initial, final, export):
    start = perf_counter()
    model = IsomorphicIntentOperator(
        channels=16, step_size=0.265, max_step=0.38, alpha0=0.05, noise_scale=0.016
    ).double()
    trainer = TransJEPATrainer(
        model,
        oracle,
        sadl_weight=1e-4,
        committor_weight=0.006,
        barrier_weight=2e-4,
        barrier_scale_eV=1e-3,
    )
    a, b = oracle(initial), oracle(final)
    endpoint_fmax = max(float(s.forces.norm(dim=1).max()) for s in (a, b))
    if endpoint_fmax > 1e-6:
        raise RuntimeError("Endpoints are no longer stationary on this version of the potential")
    paths = list(_crossings(oracle, a, b))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.004)
    for j in range(240):
        optimizer.zero_grad()
        path = paths[j // (STEPS - 1) % len(paths)]
        terms = trainer.stage1_loss(path, t=j % (STEPS - 1))
        terms["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    stage1_calls = oracle.force_calls
    # Only the endpoints and the differentiable SCF enter the L-BFGS closure.
    optimizer = torch.optim.LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=15,
        line_search_fn="strong_wolfe",
        tolerance_change=1e-10,
    )
    evaluations = []

    def objective():
        optimizer.zero_grad()
        terms = trainer.variational_mep_loss(
            a,
            b,
            steps=STEPS,
            arrival_weight=1e-5,
            spring_weight=0.02,
        )
        evaluations.append(float(terms["loss"].detach()))
        scaled = terms["loss"] * 1000
        scaled.backward()
        return scaled

    optimizer.step(objective)
    _calibrate_landscape(model, paths)
    training = dict(
        wall_time_ms=1000 * (perf_counter() - start),
        endpoint_fmax_eV_A=endpoint_fmax,
        endpoint_scf_iterations=a.scf_iters,
        endpoint_scf_residual_rms=float(a.scf_residual_rms),
        endpoint_delta_coeff_norm=float(a.delta_coeff_scf.norm()),
        stage1_updates=240,
        stage1_force_calls=stage1_calls,
        stage2_force_calls=oracle.force_calls - stage1_calls,
        stage2_closure_losses=evaluations,
        scalar_calibration_updates=350,
    )
    if export:
        export.mkdir(parents=True, exist_ok=True)
        write(export / "initial.extxyz", initial)
        write(export / "final.extxyz", final)
        for j, path in enumerate(paths):
            frames = []
            for state in path:
                frame = initial.copy()
                frame.positions[:] = state.pos.numpy()
                frames.append(frame)
            write(export / f"crossing-{j}.extxyz", frames)
        oracle.model.save_checkpoint(export / "scf.pt")
        provenance = dict(kind="scf", sha256=_sha256(export / "scf.pt"))
        _save(
            export / "operator.pt",
            dict(
                format=_FORMAT,
                dtype="float64",
                config=model.config,
                oracle=provenance,
                state_dict=model.state_dict(),
            ),
        )
    return model.eval(), training


@torch.random.fork_rng(devices=[])
def run_benchmark(export: Path | None = None) -> dict:
    torch.random.default_generator.manual_seed(SEED)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        oracle = FrozenPxDOracle.standalone(
            seed=ORACLE_SEED,
            scf_config=VariationalSCFConfig(drive_init_scale=0.1),
            **CRYSTAL_CONFIG,
        )
        initial, final = endpoints()
        model, training = _fit(oracle, initial, final, export)
        report = compare_with_ase_neb(
            model,
            oracle,
            initial,
            final,
            max_steps=STEPS,
            fmax=1e-5,
            polish_steps=3,
            neb_steps=150,
        )
        saddle = initial.copy()
        saddle.positions[:] = report["reference"]["saddle_positions_A"]
        report["validation"] = dict(
            endpoint_hessian_eV_A2=_curvature(oracle, initial),
            saddle_hessian_eV_A2=_curvature(oracle, saddle),
            extra_force_calls=2,
        )
        report["training"] = training
        report["setup"] = dict(
            system="bcc Ti2H",
            oracle="standalone PxDSCFModel",
            oracle_seed=ORACLE_SEED,
            drive_init_scale=0.1,
            world_config=CRYSTAL_CONFIG,
            model_config=model.config,
            seed=SEED,
            steps=STEPS,
            dtype="float64",
            device="cpu",
            threads=1,
            platform=platform.platform(),
            python=platform.python_version(),
            torch=str(torch.__version__),
            scipy=scipy.__version__,
            ase=ase.__version__,
            numpy=np.__version__,
            e3nn=e3nn.__version__,
            pxd_world=pxd_world.__version__,
        )
        return report
    finally:
        torch.set_num_threads(threads)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=REPORT)
    parser.add_argument("--export", type=Path, help="Also save ASE inputs and both checkpoints")
    args = parser.parse_args()
    data = json.dumps(run_benchmark(args.export), indent=2, allow_nan=False)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    args.output.write_text(data + "\n", encoding="utf-8")
    print(data)
