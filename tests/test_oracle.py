"""Adapter checks against the actual variational and unrolled PxD potentials."""

from dataclasses import fields

import pytest
import torch
from ase import Atoms
from pxd_epc.backbone import StandaloneDualParityBackbone
from pxd_world import VariationalMultipoleSCF, VariationalSCFConfig

from pxd_trans_jepa.oracle import FrozenPxDOracle


@pytest.fixture(scope="module")
def oracle():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        rng_before = torch.random.get_rng_state()
        wrapped = FrozenPxDOracle.standalone(
            cutoff=3.3,
            g_cutoff=3.0,
            flow_steps=1,
            flow_solver="euler",
            scf_config=VariationalSCFConfig(drive_init_scale=0.1),
        )
        assert torch.equal(rng_before, torch.random.get_rng_state())
        yield wrapped
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def crystal():
    return Atoms(
        "LiH2",
        positions=[[0, 0, 0], [1.4, 0.3, 0], [0.2, -1.3, 0.8]],
        cell=[[4.5, 0.3, 0.1], [0, 4.7, 0.15], [0, 0, 4.8]],
        pbc=True,
        masses=[6.94, 1.008, 2.014],
    )


def test_scf_checkpoint_frozen_state_and_field(oracle, crystal, tmp_path):
    ckpt = tmp_path / "variational.pt"
    oracle.model.save_checkpoint(ckpt)
    restored = FrozenPxDOracle.from_checkpoint(ckpt, dtype=torch.float64)
    torch.nn.Sequential(restored).train()
    assert isinstance(restored.model.backbone, StandaloneDualParityBackbone)
    assert isinstance(restored.model.scf_layer, VariationalMultipoleSCF)
    assert not any(m.training for m in restored.modules())
    assert all(not p.requires_grad and p.grad is None for p in restored.parameters())
    field = torch.tensor([0.02, -0.01, 0.03], dtype=torch.float64, requires_grad=True)
    with torch.inference_mode():
        detached = restored(crystal, external_field=field)
    for item in fields(detached):
        value = getattr(detached, item.name)
        if torch.is_tensor(value):
            assert value.grad_fn is None and not value.requires_grad
    live = oracle(crystal, create_graph=True, external_field=field)
    assert detached.scf_iters > 0 and detached.scf_residual_rms <= 1e-11
    assert detached.coeff.shape == (3, 3, 49)
    assert detached.delta_coeff_scf.norm() > 1e-5
    assert detached.charges.sum().abs() < 1e-13
    torch.testing.assert_close(detached.coeff, live.coeff, rtol=0, atol=1e-13)
    torch.testing.assert_close(detached.forces, live.forces, rtol=0, atol=1e-10)
    assert torch.autograd.grad(live.energy, field)[0].norm() > 0


def test_live_nonleaf_force_hvp_and_virial(oracle, crystal):
    origin = oracle(crystal)
    direction = origin.pos.new_tensor([[0.2, -0.1, 0.4], [-0.5, 0.6, 0.3], [0.1, -0.5, -0.4]])
    t = origin.energy.new_tensor(0.0, requires_grad=True)
    stretch = torch.eye(3, dtype=origin.pos.dtype, requires_grad=True)
    graph = origin.graph_at((origin.pos + t * direction) @ stretch, origin.cell @ stretch)
    live = oracle(graph, compute_stress=True, create_graph=True)
    assert torch.equal(live.masses, origin.masses)
    assert live.delta_coeff_scf.requires_grad
    virial = torch.autograd.grad(live.energy, stretch, retain_graph=True)[0]
    torch.testing.assert_close(virial / live.cell.det(), live.stress, rtol=0, atol=1e-11)
    response = torch.autograd.grad((live.forces * direction).sum(), t)[0]
    # Independently converge the SCF root at both displaced geometries.
    eps = 1e-5
    with torch.inference_mode():
        minus = oracle(origin.graph_at(origin.pos - eps * direction))
        plus = oracle(origin.graph_at(origin.pos + eps * direction))
    fd = ((plus.forces - minus.forces) * direction).sum() / (2 * eps)
    assert fd.abs() > 1e-4
    torch.testing.assert_close(response, fd, rtol=0, atol=1e-8)
    assert all(p.grad is None for p in oracle.parameters())


def test_legacy_epc_checkpoint(oracle, crystal, tmp_path):
    ckpt = tmp_path / "epc.pt"
    oracle.model.base.save_checkpoint(ckpt)
    epc = FrozenPxDOracle.from_checkpoint(ckpt, kind="epc", dtype=torch.float64)
    state = epc(crystal, compute_forces=False)
    assert state.scf_iters is state.stress is state.forces is None
    assert state.delta_coeff_scf.count_nonzero() == 0
    assert state.coeff.norm() > 0
    with pytest.raises(ValueError, match="External fields"):
        epc(crystal, external_field=torch.zeros(3))
