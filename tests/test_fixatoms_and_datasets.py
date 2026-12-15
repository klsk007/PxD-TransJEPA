"""Anchored surface dynamics, ASE comparisons and offline archive isolation."""

import bz2
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.calculators.singlepoint import SinglePointCalculator
from ase.constraints import FixAtoms, FixBondLength
from scipy.spatial.transform import Rotation

from pxd_trans_jepa import (
    FrozenPxDOracle,
    IsomorphicIntentOperator,
    align_states,
    aligned_atoms,
    compare_with_ase_neb,
    datasets,
    remove_acoustic_translation,
    rollout_transition_path,
    variational_mep_loss,
)
from pxd_trans_jepa._path import neb_components
from pxd_trans_jepa.alignment import free_mask_from_atoms


def _slab():
    a = Atoms(
        "Li4H",
        cell=[5.5, 5.6, 8.0],
        pbc=True,
        positions=[
            [0.31, 0.37, 0.6],
            [2.02, 0.51, 0.7],
            [0.49, 0.81, 2.11],
            [2.01, 0.86, 2.14],
            [1.32, 1.15, 3.39],
        ],
        constraint=[FixAtoms(indices=[0]), FixAtoms(indices=[1])],
        tags=[0, 0, 1, 1, 2],
    )
    b = a.copy()
    b.positions[2:] += [[0.03, -0.06, 0.02], [0.02, 0.01, 0.07], [0.32, -0.11, 0.25]]
    return a, b


def _label(a, energy):
    forces = np.full_like(a.positions, 123.0)
    a.calc = SinglePointCalculator(a, energy=energy, forces=forces)
    a.info["E_DFT"] = energy
    a.new_array("F_DFT", forces)
    return a


@pytest.mark.parametrize("method", ["hungarian", "sinkhorn"])
def test_fixed_indices_survive_wrap_and_species_assignment(method):
    a, b = _slab()
    b = b[[0, 1, 3, 2, 4]]
    b.positions[0] += a.cell[1]
    # Try to force a fixed-to-free assignment via the feature distance.
    x = torch.arange(len(a), dtype=torch.float64)
    assignment = align_states(
        a, b, method=method, beta=10, current_features=x, target_features=x[[2, 3, 1, 0, 4]]
    )
    assert assignment.permutation.tolist() == [0, 1, 3, 2, 4]
    if method == "sinkhorn":
        eye = torch.eye(len(a), dtype=x.dtype)
        assert torch.equal(assignment.transport[:2], eye[:2])
        assert torch.equal(assignment.transport[:, :2], eye[:, :2])
    assert assignment.displacement[:2].count_nonzero() == 0
    np.testing.assert_allclose(assignment.displacement[-1], [0.32, -0.11, 0.25], atol=1e-13)
    out = aligned_atoms(a, b)
    np.testing.assert_array_equal(out.positions[:2], a.positions[:2])
    assert free_mask_from_atoms(out).tolist() == [False, False, True, True, True]
    b.positions[1, 2] += 0.01
    with pytest.raises(ValueError, match="Fixed coordinates"):
        align_states(a, b)
    b.set_constraint(FixAtoms(indices=[1]))
    with pytest.raises(ValueError, match="FixAtoms"):
        align_states(a, b)
    b.set_constraint(FixBondLength(2, 3))
    with pytest.raises(ValueError, match="FixAtoms"):
        align_states(a, b)


def test_anchored_frame_vs_mass_projection_and_free_site_tangents():
    a, _ = _slab()
    free = free_mask_from_atoms(a)
    masses = torch.tensor(a.get_masses())
    path = torch.arange(45, dtype=torch.float64).view(3, 5, 3)
    projected = remove_acoustic_translation(path, masses)
    assert torch.equal(projected, remove_acoustic_translation(path, masses, torch.ones_like(free)))
    assert (masses @ projected).abs().max() < 1e-12
    anchored = remove_acoustic_translation(path, masses, free)
    assert torch.equal(anchored[:, free], path[:, free])
    assert not anchored[:, ~free].any() and (masses @ anchored).abs().max() > 1
    energy, force = path.new_tensor([0, 2, 1]), path.roll(1, dims=-1)
    force[:, ~free] = 1e5
    normal, parallel = neb_components(path, energy, force, free)
    expected, along = neb_components(path[:, free], energy, force[:, free])
    assert not normal[:, ~free].any()
    torch.testing.assert_close(normal[:, free], expected)
    torch.testing.assert_close(parallel, along)


@pytest.fixture(scope="module")
def components():
    oracle = FrozenPxDOracle.standalone(cutoff=3.3, g_cutoff=3.0, flow_steps=1, flow_solver="euler")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(10)
        model = IsomorphicIntentOperator(channels=6).double()
    return model, oracle


@pytest.mark.parametrize(
    "r", [Rotation.from_euler("z", 0.79).as_matrix(), np.diag([-1.0, 1.0, 1.0])]
)
@torch.no_grad()
def test_slab_rotation_reflection_and_action_mask(components, r):
    model, oracle = components
    a, b = _slab()
    left, right = oracle(a), oracle(b)
    assert torch.equal(left.free_mask, free_mask_from_atoms(a))
    assert torch.equal(oracle(left.graph_at(left.pos)).free_mask, left.free_mask)
    for frame in (a, b):
        frame.positions[:] = frame.positions @ r.T
        frame.cell = frame.cell.array @ r.T
    transformed = oracle(a), oracle(b)
    r = torch.as_tensor(r)
    noise = left.pos / 38
    for mode in ("flow", "deterministic"):
        out = model(left, right, mode=mode, noise=noise)
        rotated = model(*transformed, mode=mode, noise=noise @ r.T)
        for field in ("displacement", "drift"):
            motion = getattr(out, field)
            assert not motion[:2].any()
            assert (left.masses @ motion).norm() > 1e-6
            torch.testing.assert_close(getattr(rotated, field), motion @ r.T, rtol=0, atol=1e-10)
        torch.testing.assert_close(rotated.barrier, out.barrier, rtol=0, atol=1e-10)
        torch.testing.assert_close(rotated.committor, out.committor, rtol=0, atol=1e-10)
        corrupted = noise.clone()
        corrupted[:2] = 1000
        alternate = model(left, right, mode=mode, noise=corrupted)
        assert torch.equal(out.displacement, alternate.displacement)


def test_rollout_and_ase_see_only_geometry_and_preserve_anchors(components, monkeypatch):
    model, oracle = components
    a, b = _slab()
    _label(a, -500)
    _label(b, -490)
    original = oracle.extract_state
    inputs = []

    def checked(geometry, *args, **kwargs):
        if isinstance(geometry, Atoms):
            assert geometry.calc is None and not geometry.info and "F_DFT" not in geometry.arrays
            inputs.append(geometry)
        return original(geometry, *args, **kwargs)

    monkeypatch.setattr(oracle, "extract_state", checked)
    path = rollout_transition_path(
        model,
        oracle,
        a,
        b,
        max_steps=3,
        mode="flow",
        n_branches=2,
        generator=torch.Generator().manual_seed(19),
        prealigned=True,
    )
    assert len(inputs) == 2 and path.n_oracle_calls == 6
    assert a.calc.results["energy"] == -500 and b.calc.results["energy"] == -490
    for branch in path.branch_images:
        for frame in branch:
            assert torch.equal(free_mask_from_atoms(frame), free_mask_from_atoms(a))
            np.testing.assert_array_equal(frame.positions[:2], a.positions[:2])
            assert "E_DFT" not in frame.info and "F_DFT" not in frame.arrays
            assert not frame.get_forces()[:2].any()
    coeff = torch.stack([original(frame).coeff[-1] for frame in path.images])
    np.testing.assert_allclose(
        path.adsorbate_multipole_changes[1:], coeff.diff(dim=0).flatten(1).norm(dim=1), atol=1e-11
    )
    # Exercise the ASE path without requiring a random standalone potential
    # to admit an actual saddle between these synthetic endpoints.
    report = compare_with_ase_neb(
        model,
        oracle,
        a,
        b,
        max_steps=3,
        fmax=1e5,
        neb_steps=0,
        polish_steps=0,
        interpolation="idpp",
    )
    assert report["reference"]["n_oracle_calls"] == report["linear"]["n_oracle_calls"] == 4
    np.testing.assert_array_equal(report["reference"]["saddle_positions_A"][:2], a.positions[:2])


def test_anchored_variational_force_and_replay(components):
    model, oracle = components
    first, last = _slab()
    frame = rollout_transition_path(model, oracle, first, last, max_steps=2).images[1]
    # One interior image makes ||F_normal||² + ||F_parallel||² exactly
    # the norm squared over movable sites, even with SCF checkpoint replay.
    expected = np.square(frame.get_forces()).sum()
    assert np.square(frame.get_forces(apply_constraint=False)).sum() > expected
    loss = variational_mep_loss(
        model,
        oracle,
        first,
        last,
        steps=2,
        spring_weight=0,
        arrival_weight=0,
        checkpoint_oracle=True,
    )["loss"]
    assert float(loss.detach()) == pytest.approx(expected, abs=1e-11)
    model.zero_grad(set_to_none=True)
    loss.backward()
    assert torch.isfinite(model.residual.weight.grad).all()
    assert model.residual.weight.grad.norm() > 0
    model.zero_grad(set_to_none=True)


def _record(key, split, band, **kwargs):
    free = np.array([free_mask_from_atoms(im).numpy() for im in band])
    return dict(
        path_id=key,
        split=split,
        geometry=band,
        free_mask=free,
        force_mask=free.copy(),
        energy_mask=np.ones(len(band), dtype=bool),
        energy_eV=np.array([im.calc.results["energy"] for im in band]),
        force_eVA=np.array([im.calc.results["forces"] for im in band]),
        **kwargs,
    )


def test_litraj_fp_and_surface_archive_metadata(tmp_path, monkeypatch):
    frames = [_label(_slab()[0], e) for e in [-2.0, 0.1, -1.2]]
    source = SimpleNamespace(
        record=_record,
        litraj=lambda _: [("id", 5, "test", frames, 2.1)],
        fpdeerr=lambda _: [(key, 2, "external", frames, None) for key in ("a", "b")],
        oc=lambda *_: [
            _record("desorption_id_1", "id", frames, subset="barrierless"),
            _record("transfer_ood_2", "ood", frames, subset="matched_ts"),
        ],
    )
    monkeypatch.setattr(datasets, "_reader", lambda _: source)
    (tmp_path / "overlap.json").write_text(json.dumps({"li_reduced_vs_fp": {"Li": ["a"]}}))
    (tmp_path / "fp_audit.csv").write_text("id,largest_end_displacement_species\na,Li\nb,Na\n")
    (li,) = datasets.litraj(tmp_path)
    assert li["split"] == "test" and li["ion"] == "Li" and li["em_archive"] == 2.1
    fp = list(datasets.fpdeerr(tmp_path))
    assert [(r["ion"], r["overlap"]) for r in fp] == [("Li", True), ("Na", False)]
    (slab,) = datasets.oc20neb(tmp_path)
    assert slab["reaction"] == "transfer" and slab["split"] == "ood"
    for rec in [li, *fp, slab]:
        assert rec["energy_eV"].tolist() == [-2.0, 0.1, -1.2]
        for geom in rec["geometry"]:
            assert geom.calc is None and not geom.info and "F_DFT" not in geom.arrays
            assert geom.get_tags()[-1] == 2
            assert torch.equal(free_mask_from_atoms(geom), free_mask_from_atoms(frames[0]))
    assert frames[0].calc is not None and "F_DFT" in frames[0].arrays
    for key in ("energy_mask", "force_mask", "free_mask"):
        rec = _record("id", "train", frames)
        rec[key][1] = False
        with pytest.raises(ValueError):
            datasets._validated(rec)


def test_ca_uses_final_physical_force_block():
    data = b"""POTCAR: A Ca
POTCAR: A O
ions per type = 1 1
direct lattice vectors
4 0 0
0 4 0
0 0 4
TOTAL-FORCE (eV/Angst)
------
0 0 0 0 0 0
1 1 1 0 0 0
FREE ENERGIE OF THE ION-ELECTRON SYSTEM
energy(sigma->0) = 12.0
TOTAL-FORCE (eV/Angst)
------
0 0 0 1 2 3
1 1 1 -1 -2 -3
FREE ENERGIE OF THE ION-ELECTRON SYSTEM
energy(sigma->0) = -20.0
"""
    for source in (data, bz2.compress(data)):
        frame = datasets._last_ca_image(source)
        assert frame.get_chemical_symbols() == ["Ca", "O"]
        assert frame.calc.results["energy"] == -20
        np.testing.assert_array_equal(frame.calc.results["forces"][0], [1, 2, 3])
