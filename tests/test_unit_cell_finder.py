"""Close-packed cell of one molecule: the grid search and its options."""
import numpy as np
import pytest
from ase import Atoms
from ase.build import graphene, molecule
from ase.data.vdw_alvarez import vdw_radii

from gensec.check_input import Check_input
from gensec.unit_cell_finder import (
    Unit_cell_finder, create_dimer, find_miminum_displacement, gen_base_sheet, lattice_is_clash_free,
)

R_H = vdw_radii[1]


@pytest.fixture
def finder(workdir, make_parameters):
    """Return a function that runs the finder with settings from an input file."""
    def _run(mol, **settings):
        parameters = Check_input(make_parameters(
            supercell_finder={"activate": True}, unit_cell_finder=settings))
        return Unit_cell_finder(mol, parameters=parameters)
    return _run


def _area(cell):
    return np.linalg.norm(np.cross(cell[0], cell[1]))


def test_displacement_of_two_atoms_is_the_sum_of_radii():
    atom = Atoms("H", positions=[[0, 0, 0]])
    assert find_miminum_displacement(atom, atom, np.array([2.0, 0, 0])) == pytest.approx(2 * R_H)
    dimer, step = create_dimer(atom, np.array([0, 1.0, 0]))
    assert step == pytest.approx(2 * R_H)
    assert dimer.get_distance(0, 1) == pytest.approx(2 * R_H)


def test_displacement_versions():
    """'minimum' may leave the molecule in a gap, 'full' moves it past everything."""
    # The finder only uses rows that are symmetric around the molecule.
    row = Atoms("H3", positions=[[-20, 0, 0], [0, 0, 0], [20, 0, 0]])
    atom = Atoms("H", positions=[[0, 0, 0]])
    x = np.array([1.0, 0, 0])
    assert find_miminum_displacement(row, atom, x, displacement_version="minimum") == pytest.approx(2 * R_H)
    assert find_miminum_displacement(row, atom, x, displacement_version="full") == pytest.approx(20 + 2 * R_H)
    with pytest.raises(ValueError, match="Unknown version"):
        find_miminum_displacement(row, atom, x, displacement_version="other")
    with pytest.raises(ValueError, match="non-zero"):
        find_miminum_displacement(row, atom, np.zeros(3))


def test_single_atom_gives_the_hexagonal_packing(finder):
    """The densest packing of discs of radius r has the area 2 sqrt(3) r^2."""
    cell, T1, T2 = finder(Atoms("H", positions=[[0, 0, 0]]), min_angle=30, max_angle=90, n_steps=61)
    assert _area(cell.cell) == pytest.approx(2 * np.sqrt(3) * R_H ** 2, rel=1e-3)
    assert np.degrees(np.arccos(T1 @ T2 / np.linalg.norm(T1) / np.linalg.norm(T2))) == pytest.approx(60)
    np.testing.assert_allclose([T1, T2], cell.cell[:2])


@pytest.mark.parametrize("settings", [
    {},
    {"scan_first": {"activate": True, "first_n_steps": 4}},
    {"scan_first": {"activate": True, "first_n_steps": 4, "first_select_method": "length"}},
    {"min_angle": 60, "max_angle": 80},
    {"displacement_version": "minimum"},
])
def test_cells_do_not_overlap(finder, settings):
    mol = molecule("CH3CH2OH")
    cell, T1, T2 = finder(mol, **settings)
    np.testing.assert_allclose(cell.positions, mol.positions)
    assert cell.pbc.all() and cell.cell[2, 2] == 100
    # Contact distances are met exactly, so leave room for rounding.
    assert lattice_is_clash_free(mol, T1, T2, vdw_radii * (1 - 1e-9))
    angle = np.degrees(np.arccos(T1 @ T2 / np.linalg.norm(T1) / np.linalg.norm(T2)))
    assert settings.get("min_angle", 20) - 1e-6 <= angle <= settings.get("max_angle", 90) + 1e-6


def test_scanning_the_first_vector_does_not_make_the_cell_larger(finder):
    mol = molecule("CH3CH2OH")
    default = _area(finder(mol)[0].cell)
    scanned = _area(finder(mol, scan_first={"activate": True, "first_n_steps": 7})[0].cell)
    assert scanned <= default + 1e-9


def test_separation_factor_scales_the_contact_distances(finder):
    atom = Atoms("H", positions=[[0, 0, 0]])
    small = finder(atom, seperation_factor=0.5)[1]
    large = finder(atom, seperation_factor=1.0)[1]
    np.testing.assert_allclose(2 * small, large)


@pytest.mark.parametrize("settings", [{}, {"scan_first": {"activate": True, "first_n_steps": 4}}])
def test_adaptive_search(finder, settings):
    """The adaptive search refines the angle, so it is as good as a fine grid."""
    atom = Atoms("H", positions=[[0, 0, 0]])
    cell, _, _ = finder(atom, min_angle=50, max_angle=90, adaptive={"activate": True}, **settings)
    assert _area(cell.cell) == pytest.approx(2 * np.sqrt(3) * R_H ** 2, rel=1e-3)


@pytest.mark.parametrize("name", ["CH3CH2OH", "C6H6", "H2O", "trans-butane"])
@pytest.mark.parametrize("settings", [{}, {"scan_first": {"activate": True, "first_n_steps": 4}}])
def test_adaptive_cells_do_not_overlap(finder, name, settings):
    mol = molecule(name)
    mol.rotate(25, "y")
    _, T1, T2 = finder(mol, adaptive={"activate": True}, **settings)
    assert lattice_is_clash_free(mol, T1, T2, vdw_radii * (1 - 1e-9))


@pytest.mark.parametrize("copies", [1, 2])
def test_base_sheet_holds_the_molecule_in_any_orientation(copies):
    mol, sheet = molecule("CH3CH2OH"), graphene(vacuum=10)
    unit = _area(sheet.cell)
    base = gen_base_sheet(mol, sheet, num_mol=copies)
    radius = np.linalg.norm(mol.positions - mol.positions.mean(axis=0), axis=1).max()
    heights = [_area(base.cell) / np.linalg.norm(base.cell[k]) for k in (0, 1)]
    assert min(heights) >= 2 * radius * copies
    assert len(base) == pytest.approx(2 * _area(base.cell) / unit)
