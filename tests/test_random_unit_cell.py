import numpy as np
import pytest
from ase.build import molecule
from ase.data.vdw_alvarez import vdw_radii

from gensec.check_input import _check_random_lattice
from gensec.unit_cell_finder import (
    Unit_cell_finder,
    lattice_is_clash_free,
    random_unit_cell,
)


@pytest.mark.parametrize("name", ["C6H6", "CH3CH2OH"])
def test_random_cells_are_clash_free_and_inside_area_window(name):
    mol = molecule(name)
    _, T1_ref, T2_ref = Unit_cell_finder(mol)
    reference_area = np.linalg.norm(np.cross(T1_ref, T2_ref))
    rng = np.random.default_rng(0)

    ratios = []
    for _ in range(30):
        cell, T1, T2 = random_unit_cell(mol, area_factor=(1.05, 1.25), max_tries=500, rng=rng)
        assert lattice_is_clash_free(mol, T1, T2, vdw_radii)
        assert np.allclose(cell.cell[0], T1) and np.allclose(cell.cell[1], T2)
        ratios.append(np.linalg.norm(np.cross(T1, T2)) / reference_area)

    ratios = np.array(ratios)
    assert ratios.min() >= 1.05 - 1e-9
    assert ratios.max() <= 1.25 + 1e-9
    assert ratios.std() > 0.01  # cells really differ


def test_random_cell_angle_stays_in_range():
    mol = molecule("C6H6")
    rng = np.random.default_rng(1)
    for _ in range(20):
        _, T1, T2 = random_unit_cell(mol, min_angle=np.radians(60), max_angle=np.radians(80),
                                     max_tries=500, rng=rng)
        angle = np.degrees(np.arccos(np.dot(T1, T2) / np.linalg.norm(T1) / np.linalg.norm(T2)))
        assert 60 - 1e-6 <= angle <= 80 + 1e-6


def test_close_packing_overlap_is_detected():
    mol = molecule("C6H6")
    assert not lattice_is_clash_free(mol, [2.0, 0, 0], [0, 10.0, 0], vdw_radii)


def test_random_lattice_defaults_and_validation():
    settings = {"random_lattice": {"activate": True}}
    _check_random_lattice(settings)
    assert settings["random_lattice"]["area_factor"] == [1.0, 1.3]
    assert settings["random_lattice"]["max_tries"] == 50

    inactive = {}
    _check_random_lattice(inactive)
    assert inactive["random_lattice"] == {"activate": False}

    with pytest.raises(ValueError, match="area_factor"):
        _check_random_lattice({"random_lattice": {"activate": True, "area_factor": [0.9, 1.2]}})
    with pytest.raises(ValueError, match="Unknown"):
        _check_random_lattice({"random_lattice": {"activate": True, "area": [1, 2]}})
