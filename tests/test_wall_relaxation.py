import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule
from ase.calculators.lj import LennardJones
from ase.db import connect
from ase.io import write

from gensec.check_input import Check_input
from gensec.wall_relaxation import LJ93Wall, WallRelaxation, build_wall, reduce_2d


def toy_calculator():
    return LennardJones(sigma=2.5, epsilon=0.01, rc=8.0, smooth=True)


def flat_benzene():
    mol = molecule("C6H6")
    mol.positions -= mol.get_center_of_mass()
    return mol


def test_wall_forces_match_finite_differences():
    wall = LJ93Wall({"C": 0.05}, {"C": 3.4})
    atoms = Atoms("C2", positions=[[0, 0, 3.1], [1, 0, 4.0]])
    forces = wall.get_forces(atoms)
    for i in range(2):
        d = 1e-5
        up, down = atoms.copy(), atoms.copy()
        up.positions[i, 2] += d
        down.positions[i, 2] -= d
        fd = -(wall.get_potential_energy(up) - wall.get_potential_energy(down)) / (2 * d)
        assert forces[i, 2] == pytest.approx(fd, rel=1e-6)
    assert np.all(forces[:, :2] == 0)


def test_wall_minimum_at_expected_height():
    wall = LJ93Wall({"C": 0.05}, {"C": 3.4})
    z = np.linspace(2.0, 6.0, 4001)
    energies = [wall.get_potential_energy(Atoms("C", positions=[[0, 0, h]])) for h in z]
    assert z[np.argmin(energies)] == pytest.approx(0.4 ** (1 / 6) * 3.4, abs=1e-3)


def test_wall_rejects_atoms_below_plane():
    wall = LJ93Wall({"C": 0.05}, {"C": 3.4})
    with pytest.raises(ValueError):
        wall.get_potential_energy(Atoms("C", positions=[[0, 0, -0.1]]))


def test_default_wall_is_calibrated_on_benzene_on_graphite():
    mol = flat_benzene()
    wall = build_wall(mol)
    heights = np.linspace(2.5, 4.5, 2001)
    energies = []
    for h in heights:
        atoms = mol.copy()
        atoms.positions[:, 2] += h
        energies.append(wall.get_potential_energy(atoms))
    assert heights[np.argmin(energies)] == pytest.approx(3.35, abs=0.01)
    assert min(energies) == pytest.approx(-0.50, abs=0.01)


def test_per_element_overrides_are_unscaled():
    wall = build_wall(Atoms("CH"), {"per_element": {"H": [0.01, 2.5]}, "epsilon_scale": 3.0})
    assert wall.epsilon["H"] == 0.01 and wall.sigma["H"] == 2.5
    assert wall.epsilon["C"] == pytest.approx(3.0 * build_wall(Atoms("C"), {"epsilon_scale": 1.0}).epsilon["C"])


def test_analytic_gradient_matches_finite_differences():
    mol = flat_benzene()
    mol.rotate(20, "x")
    mol.cell = [[7.0, 0.5, 0.0], [1.0, 6.5, 0.0], [0.0, 0.0, 40.0]]
    relax = WallRelaxation({"z_cell_length": 40}, calculator=toy_calculator())
    relax._setup(mol)
    x = np.array([7.0, 0.5, 1.0, 6.5, 3.6])
    _, grad = relax._evaluate(x)
    fd = [(relax._evaluate(x + d)[0] - relax._evaluate(x - d)[0]) / 2e-5 for d in np.eye(5) * 1e-5]
    np.testing.assert_allclose(grad, fd, atol=1e-6)


def test_relaxation_keeps_molecule_rigid_and_converges():
    mol = flat_benzene()
    mol.rotate(30, "z")
    mol.cell = [[8.0, 0.0, 0.0], [2.0, 7.5, 0.0], [0.0, 0.0, 40.0]]
    mol.pbc = True
    relaxed, info = WallRelaxation({"z_cell_length": 40, "fmax": 1e-4}, calculator=toy_calculator()).relax(mol)
    assert info["wall_converged"]
    assert info["wall_energy"] < info["wall_energy_initial"]
    # Rigid: identical internal coordinates and orientation, COM at the relaxed height.
    np.testing.assert_allclose(relaxed.positions - relaxed.get_center_of_mass(),
                               mol.positions - mol.get_center_of_mass(), atol=1e-10)
    assert relaxed.get_center_of_mass()[2] == pytest.approx(info["wall_height"])
    assert np.allclose(relaxed.cell[2], [0, 0, 40])
    assert np.allclose(relaxed.cell[:2, 2], 0)
    assert info["wall_area"] == pytest.approx(abs(np.linalg.det(relaxed.cell[:2, :2])))


def test_reduce_2d_keeps_lattice():
    a1, a2 = np.array([3.0, 0.0]), np.array([10.0, 2.0])
    r1, r2 = reduce_2d(a1, a2)
    assert abs(np.linalg.det([r1, r2])) == pytest.approx(abs(np.linalg.det([a1, a2])))
    assert np.linalg.det([r1, r2]) > 0
    # Each reduced vector is an integer combination of the original basis.
    for v in (r1, r2):
        coefficients = np.linalg.solve(np.array([a1, a2]).T, v)
        np.testing.assert_allclose(coefficients, np.round(coefficients), atol=1e-10)
    assert np.linalg.norm(r2) <= np.linalg.norm(a2)


def parameters():
    return {
        "protocol": {"generate": {"activate": True}},
        "geometry": {"filename": "molecule.extxyz", "format": "extxyz"},
        "fixed_frame": {
            "activate": True, "filename": "surface.extxyz", "format": "extxyz", "is_unit_cell": True,
        },
        "configuration": {
            "coms": {
                "activate": True, "values": "restricted", "same": False,
                "x_axis": [0, 0, 1], "y_axis": [0, 0, 1],
                "z_axis": [5, 5, 1], "z_values": "identical",
            },
            "orientations": {"activate": False, "same": True},
            "torsions": {"activate": False},
            "clashes": {"intramolecular": 2, "with_fixed_frame": 1.5},
        },
        "supercell_finder": {
            "activate": True, "unit_cell_method": "find", "max_attempts": 2,
            "m_range": {"type": "given_range", "max_range_s": [2, 2], "max_range_f": [1, 1]},
            "max_area_diff": 0.9, "z_cell_length": 30,
        },
        "wall_relaxation": {"activate": True},
        "success": 1, "trials": 2,
    }


def test_check_input_defaults_and_validation(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    checked = Check_input(parameters())
    wall = checked["wall_relaxation"]
    assert wall["calculator"]["model"] == "mace_off"
    assert wall["z_cell_length"] == 30
    bad = parameters()
    bad["wall_relaxation"]["typo"] = 1
    with pytest.raises(ValueError):
        Check_input(bad)
    bad = parameters()
    bad["supercell_finder"]["unit_cell_method"] = "inputfile"
    with pytest.raises(ValueError):
        Check_input(bad)
    off = parameters()
    del off["wall_relaxation"]
    assert not Check_input(off)["wall_relaxation"]["activate"]


def test_generation_uses_relaxed_cell_before_supercell_finder(tmp_path, monkeypatch):
    import gensec.protocols as protocols

    monkeypatch.chdir(tmp_path)
    captured = {}

    class ToyWallRelaxation(WallRelaxation):
        def __init__(self, params):
            super().__init__(params, calculator=toy_calculator())

        def relax(self, molecule_with_cell, molecule_sizes=None):
            relaxed, info = super().relax(molecule_with_cell, molecule_sizes)
            captured["cell"] = np.array(relaxed.cell)
            return relaxed, info

    monkeypatch.setattr(protocols, "WallRelaxation", ToyWallRelaxation)
    write("molecule.extxyz", Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=[3, 3, 30], pbc=True))
    write("surface.extxyz", Atoms("C", positions=[[0, 0, 0]], cell=[3, 3, 30], pbc=True))
    protocols.Protocol().run(parameters())
    row = connect("db_generated_visual.db").get(id=1)
    assert row.wall_relaxed
    film = connect("db_generated.db").get(id=1).toatoms()
    # The film COM height above the top substrate layer is the relaxed one.
    assert film.get_center_of_mass()[2] == pytest.approx(row.wall_height)
    # The supercell finder matched the relaxed lattice, not the vdW-contact guess.
    assert abs(np.linalg.det(captured["cell"][:2, :2])) == pytest.approx(row.wall_area)


@pytest.mark.parametrize(
    ("max_atoms", "should_relax"),
    [(2, False), (3, True), (4, True), (None, True)],
)
def test_atom_limit_rejects_impossible_cells_before_wall_relaxation(
    tmp_path, monkeypatch, capsys, max_atoms, should_relax
):
    import gensec.protocols as protocols

    monkeypatch.chdir(tmp_path)
    molecule = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=[3, 3, 30], pbc=True)
    surface = Atoms("C", positions=[[0, 0, 0]], cell=[3, 3, 30], pbc=True)
    write("molecule.extxyz", molecule)
    write("surface.extxyz", surface)
    calls = []

    class RecordingWall:
        def __init__(self, params):
            pass

        def relax(self, molecule_with_cell, molecule_sizes=None):
            calls.append(len(molecule_with_cell))
            raise ValueError("stop after recording relaxation")

    monkeypatch.setattr(protocols, "WallRelaxation", RecordingWall)
    monkeypatch.setattr(protocols, "all_right", lambda *args: True)
    monkeypatch.setattr(protocols, "Unit_cell_finder", lambda mol, parameters: (mol, None, None))
    p = parameters()
    p["trials"] = 1
    if max_atoms is not None:
        p["supercell_finder"]["max_atoms"] = max_atoms
    protocols.Protocol().run(p)

    assert bool(calls) is should_relax
    assert connect("db_generated.db").count() == 0
    if not should_relax:
        assert "at least 3 atoms are required, exceeding max_atoms 2" in capsys.readouterr().out


def test_mace_off_benzene_layer():
    pytest.importorskip("mace")
    from gensec.unit_cell_finder import Unit_cell_finder

    try:
        relax = WallRelaxation({"calculator": {"model": "mace_off", "size": "small"}})
        relax._calc()
    except Exception as error:  # model download not possible
        pytest.skip(f"MACE-OFF not available: {error}")
    mol_with_cell, _, _ = Unit_cell_finder(flat_benzene())
    _, info = relax.relax(mol_with_cell)
    assert info["wall_converged"]
    # Benzene monolayer on graphite: commensurate sqrt(7) x sqrt(7), 36.7 A^2 per molecule.
    assert info["wall_area"] == pytest.approx(36.7, rel=0.1)
    assert info["wall_height"] == pytest.approx(3.35, abs=0.1)


def test_z_contact_samples_around_relaxed_gap(tmp_path, monkeypatch):
    import gensec.protocols as protocols

    monkeypatch.chdir(tmp_path)

    class ToyWallRelaxation(WallRelaxation):
        def __init__(self, params):
            super().__init__(params, calculator=toy_calculator())

    monkeypatch.setattr(protocols, "WallRelaxation", ToyWallRelaxation)
    write("molecule.extxyz", Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=[3, 3, 30], pbc=True))
    write("surface.extxyz", Atoms("C", positions=[[0, 0, 0]], cell=[3, 3, 30], pbc=True))
    p = parameters()
    p["configuration"]["coms"]["z_contact"] = {"activate": True, "min_offset": -0.3, "max_offset": 0.2}
    protocols.Protocol().run(p)
    row = connect("db_generated_visual.db").get(id=1)
    assert row.wall_gap - 0.3 - 1e-9 <= row.z_gap <= row.wall_gap + 0.2 + 1e-9
    assert row.z_gap == pytest.approx(row.z_gap_target)


def test_z_contact_offsets_are_validated(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = parameters()
    p["configuration"]["coms"]["z_contact"] = {"activate": True, "min_offset": 0.5, "max_offset": -0.5}
    with pytest.raises(ValueError):
        Check_input(p)
    p = parameters()
    p["configuration"]["coms"]["z_contact"] = {"activate": True}
    checked = Check_input(p)["configuration"]["coms"]["z_contact"]
    assert (checked["min_offset"], checked["max_offset"]) == (-0.5, 0.5)


def test_default_wall_parameters_cover_h_to_lr():
    from ase.data import chemical_symbols
    from gensec.wall_relaxation import default_wall_parameters

    for symbol in chemical_symbols[1:104]:
        eps, sigma = default_wall_parameters(symbol)
        assert eps > 0 and 2.0 < sigma < 5.0
    with pytest.raises(KeyError):
        default_wall_parameters("Rf")


def two_molecule_cell():
    first = flat_benzene()
    second = flat_benzene()
    second.rotate(70, "x")
    second.rotate(40, "z")
    second.translate([4.5, 3.0, 1.5])
    layer = first + second
    layer.cell = [[10.0, 0.0, 0.0], [1.5, 8.5, 0.0], [0.0, 0.0, 40.0]]
    layer.pbc = True
    return layer


def test_two_molecule_gradient_matches_finite_differences():
    layer = two_molecule_cell()
    relax = WallRelaxation({"z_cell_length": 40}, calculator=toy_calculator())
    relax._setup(layer, [12, 12])
    x = np.array([10.2, 0.3, 1.2, 8.8, 3.6, 4.5])
    _, grad = relax._evaluate(x)
    fd = [(relax._evaluate(x + d)[0] - relax._evaluate(x - d)[0]) / 2e-5 for d in np.eye(6) * 1e-5]
    np.testing.assert_allclose(grad, fd, atol=1e-6)


def test_two_molecules_get_own_heights_and_keep_fractional_positions():
    layer = two_molecule_cell()
    relaxed, info = WallRelaxation({"z_cell_length": 40, "fmax": 1e-4},
                                   calculator=toy_calculator()).relax(layer, [12, 12])
    assert info["wall_converged"] and info["wall_n_molecules"] == 2
    for k, part in enumerate((slice(0, 12), slice(12, 24))):
        before, after = layer[part], relaxed[part]
        # Rigid with fixed orientation.
        np.testing.assert_allclose(after.positions - after.get_center_of_mass(),
                                   before.positions - before.get_center_of_mass(), atol=1e-10)
        assert after.get_center_of_mass()[2] == pytest.approx(info[f"wall_height_m{k}"])
    # The tilted molecule sits higher than the flat one.
    assert info["wall_height_m1"] > info["wall_height_m0"] + 0.5
    assert info["wall_area"] == pytest.approx(abs(np.linalg.det(relaxed.cell[:2, :2])))


def test_in_plane_positions_scale_with_the_cell():
    layer = two_molecule_cell()
    relax = WallRelaxation({"z_cell_length": 40}, calculator=toy_calculator())
    relax._setup(layer, [12, 12])
    cell = np.array(layer.cell)[:2, :2]
    strained = np.array([[1.1, 0.05], [0.0, 0.9]]) @ cell.T
    strained = strained.T
    atoms = relax._layer(np.concatenate([strained.ravel(), [3.5, 4.0]]))
    for part in (slice(0, 12), slice(12, 24)):
        com_before = layer[part].get_center_of_mass()[:2]
        com_after = atoms[part].get_center_of_mass()[:2]
        np.testing.assert_allclose(np.linalg.solve(strained.T, com_after),
                                   np.linalg.solve(cell.T, com_before), atol=1e-10)
