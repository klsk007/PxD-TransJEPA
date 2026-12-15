"""Compare the symmetry-reduced Hessian to known Cartesian force constants."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from ase import Atoms

from benchmarks.hyd81_ood_vasp.stability import stability


class HarmonicBasins:
    def __init__(self, *basins):
        self.basins = basins
        self.calls = 0

    def __call__(self, image):
        self.calls += 1
        x, h = min(self.basins, key=lambda pair: np.linalg.norm(image.positions - pair[0]))
        force = -h @ (image.positions - x).ravel()
        return SimpleNamespace(forces=torch.tensor(force.reshape(-1, 3)))


def _star(positions, center):
    """Cubic bonds with both transverse and longitudinal stiffnesses."""
    h = np.zeros((positions.size, positions.size))
    for i, pos in enumerate(positions):
        if i == center:
            continue
        direction = pos - positions[center]
        k = 2 * np.eye(3) + np.outer(direction, direction)
        pair = np.zeros(len(positions))
        pair[i], pair[center] = 1, -1
        h += np.kron(np.outer(pair, pair), k)
    return h


def test_cubic_tetrahedron_in_primitive_cell_reuses_mapped_spectrum():
    cell = 5 * (np.ones((3, 3)) - np.eye(3))
    x = np.array([[0, 0, 0], [1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]])
    a = Atoms("SH4", positions=x, cell=cell, pbc=True)
    ha = _star(x, 0)
    b = a[[2, 1, 0, 3, 4]]
    b.positions[:] = b.positions[:, [1, 2, 0]] * [-1, 1, 1] + [0.8, 0.6, 0.5]
    hb = _star(b.positions, 2)
    b.positions[0] += cell[2] - cell[0]
    b.positions[4] += cell[1]
    b.positions[4, 0] += 0.0001  # Within the site matching tolerance.
    oracle = HarmonicBasins((a.positions, ha), (b.positions, hb))
    report = stability(oracle, a, b)
    json.dumps(report, allow_nan=False)
    assert report["A"]["symmetry_count"] == 24
    assert report["calls"] == oracle.calls == 4  # Two baselines, two displaced sites.
    assert report["B"]["reused_from"] == "A"
    assert 0 < report["B"]["mapping"]["max_mismatch_A"] < 0.0005
    for endpoint, h in (("A", ha), ("B", hb)):
        r = report[endpoint]
        assert r["fmax"] == 0
        expected = np.linalg.eigvalsh(h)[3:]
        np.testing.assert_allclose(r["eigenvalues"], expected, atol=1e-10)
        mode = np.asarray(r["softest"])
        np.testing.assert_allclose(mode.sum(axis=0), 0.0, atol=1e-12)
        assert np.linalg.norm(mode) == pytest.approx(1.0)
        np.testing.assert_allclose(h @ mode.ravel(), expected[0] * mode.ravel(), atol=1e-10)


def test_shear_forbids_axis_exchange_and_preserves_unstable_mode():
    cell = [[5, 0.1, 0.05], [0, 5, 0.05], [0, 0, 5]]
    a = Atoms("SH", positions=[[0, 0, 0], [1, 0.2, 0.3]], cell=cell, pbc=True)
    b = a.copy()
    b.positions[:] = a.positions[:, [1, 0, 2]]
    pair = np.array([[1, -1], [-1, 1]]) / 2
    ha = np.kron(pair, np.diag([-2, 4, 5]))
    hb = np.kron(pair, np.diag([3, 4, 5]))
    oracle = HarmonicBasins((a.positions, ha), (b.positions, hb))
    baseline = (np.zeros_like(a.positions), np.zeros_like(b.positions))
    report = stability(oracle, a, b, forces=baseline)
    assert report["calls"] == oracle.calls == 12
    assert report["A"]["symmetry_count"] == 1
    assert report["B"]["reused_from"] is None
    assert report["A"]["lambda_min"] == pytest.approx(-2)
    assert report["B"]["lambda_min"] == pytest.approx(3)
    assert np.asarray(report["A"]["softest"])[:, 1:].max() == pytest.approx(0)
