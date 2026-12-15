from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms
from ase.mep import NEB

from benchmarks.hyd81_ood_vasp.band_optimizer import solve
from benchmarks.hyd81_ood_vasp.run_hyd81_ood_gpu_bench import (
    baseline,
    canonical_pair,
    center,
    mass_frame,
)
from pxd_trans_jepa._ase_neb import _ImageCalculator


class _Well:
    """Translation invariant curved double well for solver and bookkeeping tests."""

    force_calls = 0

    def extract_state(self, image, compute_forces=True):
        self.force_calls += 1
        d = torch.tensor(image.positions[1] - image.positions[0], requires_grad=True)
        x, y, z = d
        energy = (x**2 - 1) ** 2 + 3 * (y - 1.5 - 0.2 * (1 - x**2)) ** 2 + z**2
        (g,) = torch.autograd.grad(energy, d)
        return SimpleNamespace(energy=energy.detach(), forces=torch.stack((g, -g)))

    __call__ = extract_state


@pytest.mark.parametrize("adaptive", [False, True])
def test_staged_ci_neb_and_costed_baselines(monkeypatch, adaptive):
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    oracle = _Well()
    a = Atoms("SH", positions=[[0, 0, 0], [-1, 1.5, 0]], cell=[8] * 3, pbc=True)
    b = a.copy()
    b.positions[1, 0] = 1
    for idpp in (False, True):
        data = baseline(oracle, a, b, idpp)
        assert data["n_oracle_calls"] == 7 and data["neb_steps"] == 0
    band = [a.copy() for _ in range(6)] + [center(b, a)]
    for im in band:
        im.calc = _ImageCalculator(oracle)
    neb = NEB(band, k=3.0, method="improvedtangent")
    neb.interpolate()
    steps, residual = solve(neb, "test", adaptive=adaptive)
    assert 0 < steps < 240 and residual < 0.005 and neb.climb
    assert abs(neb.energies.max() - 1) < 1e-4
    for image in band:
        np.testing.assert_allclose(image.positions.mean(0), a.positions.mean(0), atol=1e-10)


def test_product_registration_preserves_site_displacements():
    a = Atoms("LaH2", cell=[4] * 3, positions=[[0, 0, 0], [1, 0, 0], [0, 1, 0]], pbc=True)
    b = a.copy()
    b.positions[1] += [0, 0, 1]
    expected = mass_frame(b.positions, a)
    b.positions += [1.6, -0.3, 1.5]
    data = dict(
        cell=a.cell.array.tolist(),
        numbers=a.numbers.tolist(),
        chord_A=3.8,
        A=a.positions.tolist(),
        B=b.positions.tolist(),
    )
    out = canonical_pair(data)
    np.testing.assert_allclose(out["B"], expected, atol=1e-12)
    assert out["before_host_registration"] == data


def test_restore_preserves_hashes_and_excludes_bands(tmp_path, monkeypatch):
    from benchmarks.hyd81_ood_vasp import run_hyd81_ood_gpu_bench as bench

    monkeypatch.setattr(bench, "WORK", tmp_path / "work")
    monkeypatch.setattr(bench, "OUTPUT", tmp_path)
    monkeypatch.setattr(bench, "ALL", ("pair",))
    data = {"A": [[1.2, 0, 0]], "B": [[0, 1.2, 0]]}
    bench.save(tmp_path / "source.json", data)
    digest = bench.sha(tmp_path / "source.json")
    run = dict(endpoints=data, valid=True, stability=dict(endpoint_hash=digest), reference={})
    bench.save(tmp_path / "hyd81_ood_results.json", dict(preflight={"pair": run}))
    bench.restore()
    folder = bench.WORK / "pair"
    assert bench.sha(folder / "endpoints.json") == digest
    assert {p.name for p in folder.iterdir()} == {"endpoints.json", "stability.json"}
    with pytest.raises(FileExistsError):
        bench.restore()


def test_resume_counts_previous_bfgs_and_rechecks_raw_forces(tmp_path, monkeypatch):
    from benchmarks.hyd81_ood_vasp import run_hyd81_ood_gpu_bench as bench
    from benchmarks.hyd81_ood_vasp.report import check_reference

    monkeypatch.setattr(bench, "WORK", tmp_path)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    oracle = _Well()
    a = Atoms("SH", positions=[[0, 0, 0], [-1, 1.5, 0]], cell=[8] * 3, pbc=True)
    b = a.copy()
    b.positions[1, 0] = 1
    folder = tmp_path / "pair"
    pair = dict(
        numbers=a.numbers.tolist(),
        cell=a.cell.array.tolist(),
        fmax=[0, 0],
        A=a.positions.tolist(),
        B=b.positions.tolist(),
        chord_A=2,
    )
    bench.save(folder / "endpoints.json", pair)
    initial = baseline(oracle, a, b, False)
    first = dict(initial, neb_fmax_eV_A=1.0)
    prior = dict(setup={}, endpoints=pair, reference=first, initial=initial, valid=False)
    bench.save(folder / "reference.json", prior)
    bench.reference(oracle, "pair", {}, staged=True, resume=True, adaptive=True)
    run = bench.load(folder / "reference.json")
    check_reference(run)
    assert run["reference"]["optimizer"] == "BFGS then Anderson"
    assert run["reference"]["n_oracle_calls"] == oracle.force_calls - 2
    assert run["reference"]["wall_time_ms"] > initial["wall_time_ms"]
    assert bench.load(folder / "before_continuation.json") == prior
