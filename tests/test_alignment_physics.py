"""Lattice, site, strain and acoustic gauge tests in FP64."""

from itertools import permutations

import numpy as np
import pytest
import torch
from ase import Atoms
from pxd_epc.graph import build_crystal_graph
from e3nn import o3
from scipy.spatial.transform import Rotation

from pxd_trans_jepa.alignment import (
    align_states,
    aligned_atoms,
    irreps_to_strain,
    minimum_image_displacement,
    remove_acoustic_translation,
    strain_to_irreps,
)


def _crystal():
    cell = np.array([[4, 0, 0], [3.8, 0.6, 0], [2.5, 0.5, 3.0]])
    a = Atoms(
        "H3Mg",
        cell=cell,
        pbc=True,
        scaled_positions=[
            [0.35, 0.36, 0.23],
            [0.02, 0.38, 0.91],
            [0.52, 0.69, 0.60],
            [0.17, 0.19, 0.5],
        ],
    )
    b = a.copy()
    b.positions += [[0.1, 0.06, -0.03], [0, 0, 0.1], [-0.02, 0, 0], [0, 0.03, 0]]
    b.set_tags([1, 2, 3, 4])
    b.set_cell(cell @ [[1.01, 0, 0.05], [0.08, 0.96, 0], [0.09, 0.02, 1.2]], scale_atoms=True)
    return a, b


def _rotate(atoms, r):
    result = atoms.copy()
    result.positions[:] = atoms.positions @ r.T
    result.set_cell(atoms.cell.array @ r.T)
    return result


def test_lll_counterexample_and_live_cartesian_and_cell_derivatives():
    a, _ = _crystal()
    cell = torch.tensor(a.cell.array, requires_grad=True)
    # All fractional components are below 1/2. The correct nearest shift
    # nevertheless includes one copy of the oblique second cell vector.
    p = torch.tensor(np.array([0.49, 0.48, -0.11]) @ a.cell.array, requires_grad=True)
    q = torch.zeros_like(p, requires_grad=True)
    d = minimum_image_displacement(p, q, cell)
    torch.testing.assert_close(d, p - cell[1], atol=1e-13, rtol=0)
    assert d.norm() < 0.2 * p.norm()
    assert torch.autograd.gradcheck(minimum_image_displacement, (p, q, cell))


@pytest.mark.parametrize("method", ["hungarian", "sinkhorn"])
def test_wrapping_permutations_acoustic_and_variable_cell(method):
    a, b = _crystal()
    aligned = align_states(a, b, method=method)
    rng = np.random.default_rng(917)
    # Include a uniform translation before minimum-image matching.
    b.positions += [0.016, -0.007, 0.01]
    b.positions += rng.integers(-43, 43, size=(4, 3)) @ b.cell.array
    for permutation in permutations(range(4)):
        bp = b[list(permutation)]
        other = align_states(a, bp, method=method)
        torch.testing.assert_close(other.displacement, aligned.displacement, atol=1e-11, rtol=0)
        torch.testing.assert_close(other.strain, aligned.strain, atol=1e-13, rtol=0)
        assert (torch.tensor(a.get_masses()) @ other.displacement).abs().max() < 1e-12
        assert np.array_equal(bp.numbers[other.permutation.numpy()], a.numbers)
    fixed = aligned_atoms(a, bp)
    assert np.array_equal(fixed.get_tags(), b.get_tags())
    assert np.array_equal(fixed.cell, b.cell)
    cart = fixed.positions @ np.linalg.solve(fixed.cell.array, a.cell.array) - a.positions
    np.testing.assert_allclose(cart, align_states(a, b).displacement.numpy(), atol=1e-11)


@pytest.mark.parametrize("r", [Rotation.from_rotvec([0.79, -1.71, 0.61]).as_matrix(), -np.eye(3)])
def test_orthogonal_equivariance_and_degenerate_matching(r):
    a, b = _crystal()
    base = align_states(a, b)
    np.testing.assert_allclose(
        base.strain.numpy(),
        [[0.01, 0.04, 0.07], [0.04, -0.04, 0.01], [0.07, 0.01, 0.2]],
        atol=1e-13,
    )
    other = align_states(_rotate(a, r), _rotate(b, r))
    np.testing.assert_allclose(other.displacement, base.displacement.numpy() @ r.T, atol=1e-12)
    np.testing.assert_allclose(other.strain, r @ base.strain.numpy() @ r.T, atol=1e-12)
    assert torch.equal(base.permutation, other.permutation)
    # Every H-to-H cost is identical. Mg moves by exactly half a cell.
    a = Atoms("H2Mg", positions=[[1, 2, 0], [3, 2, 0], [0, 0, 1]], cell=[5] * 3, pbc=True)
    b = a.copy()
    b.positions[:] = [[2, 1, 0], [2, 3, 0], [2.5, 0, 1]]
    base = align_states(a, b)
    b.positions[2] += b.cell[0]
    b = b[[1, 0, 2]]
    other = align_states(_rotate(a, r), _rotate(b, r))
    np.testing.assert_allclose(other.displacement, base.displacement.numpy() @ r.T, atol=1e-12)


def test_strain_irreps_match_direct_e3nn_harmonics():
    u = torch.randn(7, 3, dtype=torch.float64, generator=torch.Generator().manual_seed(7))
    tensors = u[:, :, None] * u[:, None, :]
    rep = strain_to_irreps(tensors)
    torch.testing.assert_close(irreps_to_strain(rep), tensors, atol=1e-14, rtol=0)
    torch.testing.assert_close(rep.norm(), tensors.norm(), atol=1e-14, rtol=0)
    harmonics = o3.spherical_harmonics(2, u, normalize=False, normalization="norm")
    torch.testing.assert_close(rep[:, 1:], harmonics * np.sqrt(2 / 3), atol=1e-14, rtol=0)


def test_sinkhorn_transport_and_gradients_from_geometry_and_electronic_features():
    a, b = _crystal()
    # Use live upstream geometry tensors and ASE masses.
    ga, gb = (build_crystal_graph(x, cutoff=1.4, dtype=torch.float64) for x in (a, b))
    ga.masses = torch.tensor(a.get_masses())
    ga.pos.requires_grad_()
    gb.pos.requires_grad_()
    gb.cell.requires_grad_()
    x = torch.arange(4, dtype=torch.float64).requires_grad_()
    y = x.detach().roll(1)
    alignment = align_states(
        ga,
        gb,
        method="sinkhorn",
        temperature=1.2,
        beta=0.15,
        current_features=x,
        target_features=y,
    )
    plan = alignment.transport
    assert (plan[:3, :3] > 0).all()
    assert (plan[:3, 3] == 0).all() and (plan[3, :3] == 0).all()
    for axis in (0, 1):
        torch.testing.assert_close(plan.sum(axis), torch.ones_like(x), atol=1e-13, rtol=0)
    value = alignment.apply(y).square().sum() + alignment.displacement.square().sum()
    for grad in torch.autograd.grad(value, (ga.pos, gb.pos, gb.cell, x)):
        assert grad.isfinite().all() and grad.norm() > 1e-7
    # Large feature weight can overrule the purely geometric assignment.
    hard = align_states(a, b, beta=100, current_features=x, target_features=x[[1, 0, 2, 3]])
    assert hard.permutation.tolist() == [1, 0, 2, 3]


def test_mass_projection_and_incompatible_compositions():
    a, b = _crystal()
    m = torch.tensor(a.get_masses())
    d = torch.randn(9, 4, 3, dtype=m.dtype, generator=torch.Generator().manual_seed(12))
    p = remove_acoustic_translation(d, m)
    assert (m @ p).abs().max() < 1e-12
    torch.testing.assert_close(p, remove_acoustic_translation(p, m), atol=1e-14, rtol=0)
    b.numbers[-1] = 11
    with pytest.raises(ValueError, match="species"):
        align_states(a, b)
