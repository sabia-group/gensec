"""Model Hessians.

The optimizers that use them (gensec/optimize.py) are not tested: no input
option reaches them, and they do not run with recent ASE versions.
"""
import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule

from gensec import precon


def _move(atoms, angle=0.0, shift=(0, 0, 0)):
    atoms = atoms.copy()
    atoms.rotate(angle, "z", center="COM")
    atoms.translate(shift)
    return atoms


def test_rmsd_ignores_translation_and_rotation():
    atoms = molecule("CH3CH2OH")
    everything = list(range(len(atoms)))
    assert precon.Kabsh_rmsd(_move(atoms, 50, (1, 2, 3)), atoms, everything) == pytest.approx(0, abs=1e-7)
    changed = atoms.copy()
    changed.rattle(0.1, seed=0)
    assert 0.01 < precon.Kabsh_rmsd(changed, atoms, everything) < 0.3


def test_sum_rule_and_jitter():
    blocks = np.random.default_rng(0).normal(size=(3, 3, 3, 3))
    blocks = blocks + blocks.transpose(1, 0, 2, 3)
    blocks = blocks + blocks.transpose(0, 1, 3, 2)  # pair forces: every 3x3 block is symmetric
    hessian = precon.ASR(blocks.transpose(0, 2, 1, 3).reshape(9, 9))
    np.testing.assert_allclose(hessian.reshape(3, 3, 3, 3).sum(axis=2), 0, atol=1e-12)
    np.testing.assert_allclose(precon.add_jitter(np.zeros((3, 3)), 0.5), 0.5 * np.eye(3))


def test_positive_and_symmetric_check():
    assert precon.check_positive_symmetric(np.eye(3)) == (True, True)
    assert precon.check_positive_symmetric(-np.eye(3)) == (True, False)
    assert not precon.check_positive_symmetric(np.array([[1.0, 0.5], [0.0, 1.0]]))[0]


def test_pair_coefficients():
    """C6 of a pair of equal atoms is the C6 of the atom; the pair is symmetric."""
    unit = precon.abohr ** 6 * precon.hartree
    assert precon.C6AB("C", "C") == pytest.approx(precon.C6_vdW["C"] * unit)
    assert precon.C6AB("C", "H") == pytest.approx(precon.C6AB("H", "C"))
    assert precon.get_R0AB("C", "H") == pytest.approx((precon.get_R0AB("C", "C") + precon.get_R0AB("H", "H")) / 2)


@pytest.mark.parametrize("build", [precon.LindhHessian, precon.vdwHessian])
def test_model_hessian_is_symmetric_and_positive(build):
    hessian = build(molecule("CH3OH"))
    assert hessian.shape == (18, 18)
    symmetric, positive = precon.check_positive_symmetric(hessian)
    assert symmetric and positive


def test_lindh_hessian_is_stiff_along_the_bond():
    hessian = precon.LindhHessian(Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.74]]))
    assert hessian[2, 2] > 10 and hessian[2, 5] < -10
    assert abs(hessian[0, 0]) < 0.1
    np.testing.assert_allclose(hessian.reshape(2, 3, 2, 3).sum(axis=2), 0.005 * np.array([np.eye(3)] * 2), atol=1e-8)
