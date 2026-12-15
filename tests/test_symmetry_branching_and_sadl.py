"""A constrained interstitial crossing with a C2 pair of first-order saddles."""

import torch
from ase import Atoms
from pxd_epc.sadl import representation_diagnostics

from pxd_trans_jepa.intent_operator import IsomorphicIntentOperator
from pxd_trans_jepa.oracle import FrozenPxDOracle
from pxd_trans_jepa.trainer import TransJEPATrainer, polar_rows


@torch.random.fork_rng(devices=[])
def test_flow_resolves_both_bypasses_and_retains_polar_rank():
    torch.manual_seed(0)
    oracle = FrozenPxDOracle.standalone(width=8, flow_channels=4, flow_steps=1, g_cutoff=2.2)
    # The two O sites pinch the channel at the origin. Li sites confine
    # the two symmetry-related lateral passes. The host is held rigid.
    cage = Atoms(
        "HO2Li2",
        positions=[[-1, 0, 0], [0, 0, 0.8], [0, 0, -0.8], [0, 2, 0], [0, -2, 0]],
        cell=[8] * 3,
        pbc=True,
    )

    def at(x, y, z=0.0, **kwargs):
        atoms = cage.copy()
        atoms.positions[0] = [x, y, z]
        return oracle.extract_state(atoms, **kwargs)

    start, end, ridge = at(-1, 0), at(1, 0), at(0, 0)
    # Check the measured root in the fixed-host H subspace directly
    # with implicit electronic response, including out-of-plane stability.
    # Newton root of F_H,y(0, y, 0), in Å, for this seeded oracle.
    root = 0.9557935270434793
    saddle = at(0, root, create_graph=True)
    assert saddle.forces[0].norm() < 1e-10
    hessian = -torch.stack(
        [
            torch.autograd.grad(component, saddle.pos, retain_graph=True)[0][0]
            for component in saddle.forces[0]
        ]
    )
    eig = torch.linalg.eigvalsh(hessian)
    assert eig[0] < -0.1 and eig[1] > 0.1
    paths = [[start, at(0, y), end] for y in (root, -root)]
    assert abs(paths[0][1].energy - paths[1][1].energy) < 1e-11
    assert start.energy + 0.02 < paths[0][1].energy < ridge.energy - 0.1

    model = IsomorphicIntentOperator(
        channels=12, step_size=1, max_step=1.95, noise_scale=0.42
    ).double()
    trainer = TransJEPATrainer(
        model, oracle, sadl_weight=0.025, quotient_weight=0.1, barrier_weight=0.01
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.007)
    for k in range(400):
        optimizer.zero_grad()
        terms = trainer.stage1_loss(paths[k % 2])
        terms["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()

    # At inference the only conditioning is the common pair of endpoints.
    # The unconditioned prior is sampled independently for every atom.
    with torch.no_grad():
        mean = model(start, end)
        assert mean.drift[0, 1:].abs().max() < 1e-10
        rows = polar_rows(mean.polar)
        assert rows.shape == (3 * len(cage), model.channels)
        assert representation_diagnostics(rows, center=False)["erank"] > 2
        gen = torch.Generator().manual_seed(66)
        proposals = torch.stack(
            [
                model(start, end, mode="flow", flow_steps=4, generator=gen).displacement
                for _ in range(32)
            ]
        )
    # Express the H proposal relative to the center of the host. The two
    # bands must be well-populated, with little probability near the ridge.
    dx, dy, dz = (proposals[:, 0] - proposals[:, 1:].mean(1)).T
    assert (dy > 0.5).sum() >= 10 and (dy < -0.5).sum() >= 10
    assert (dy.abs() < 0.35).sum() <= 3
    assert (dx - 1).abs().mean() < 0.2 and dz.abs().mean() < 0.2
    for branch in (dy > 0, dy < 0):
        # Evaluate an actual sampled point, the medoid of the branch.
        points = torch.stack((dx[branch] - 1, dy[branch], dz[branch]), dim=-1)
        medoid = torch.cdist(points, points).sum(1).argmin()
        assert at(*points[medoid].tolist()).energy < ridge.energy - 0.07
