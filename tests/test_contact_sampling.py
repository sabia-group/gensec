import copy

import numpy as np
import pytest
from ase import Atoms
from ase.db import connect
from ase.io import write

from gensec.check_input import Check_input
from gensec.contact_sampling import calculate_z_gap_shift
from gensec.structure import Structure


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
                "z_contact": {"activate": True, "min_distance": 3.0, "max_distance": 3.0},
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
        "success": 1, "trials": 2,
    }


def test_z_gap_for_tilted_replicated_film_is_independent_of_xy_and_cell():
    substrate = Atoms("CC", positions=[[0, 0, -2], [1, 1, 1]],
                      cell=[[4, 0, 1], [1, 3, 0], [0, 0, 20]])
    film = Atoms("H4", positions=[[10, 10, 6], [11, 10, 7],
                                 [20, 20, 5], [21, 20, 6]])
    original = film.positions.copy()
    shift = calculate_z_gap_shift(film, substrate, 2.5)
    assert shift == pytest.approx(-1.5)
    np.testing.assert_array_equal(film.positions, original)
    film.translate([0, 0, shift])
    assert film.positions[:, 2].min() - substrate.positions[:, 2].max() == pytest.approx(2.5)
    film.translate([100, -50, 0])
    assert calculate_z_gap_shift(film, substrate, 2.5) == pytest.approx(0)


def test_z_gap_can_raise_film_and_validates_inputs():
    substrate = Atoms("C", positions=[[0, 0, 2]])
    film = Atoms("H", positions=[[50, 50, 1]])
    assert calculate_z_gap_shift(film, substrate, 3) == pytest.approx(4)
    with pytest.raises(ValueError):
        calculate_z_gap_shift(Atoms(), substrate, 3)
    with pytest.raises(ValueError):
        calculate_z_gap_shift(film, substrate, float("nan"))


@pytest.mark.parametrize("changes", [
    {"min_distance": 0}, {"min_distance": True}, {"max_distance": float("nan")},
    {"max_distance": 2.0}, {"clearance_factor": 0.4},
])
def test_invalid_contact_settings(tmp_path, monkeypatch, changes):
    monkeypatch.chdir(tmp_path)
    p = parameters()
    p["configuration"]["coms"]["z_contact"].update(changes)
    with pytest.raises(ValueError):
        Check_input(p)


def test_contact_defaults_and_unsupported_combinations(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    p = parameters()
    p["configuration"]["coms"]["z_contact"] = {"activate": True}
    settings = Check_input(copy.deepcopy(p))["configuration"]["coms"]["z_contact"]
    assert (settings["min_distance"], settings["max_distance"]) == (2.0, 6.0)
    for edit in ("method", "replicas", "adsorption", "height_filter"):
        invalid = copy.deepcopy(p)
        if edit == "method":
            invalid["supercell_finder"]["unit_cell_method"] = "inputfile"
        elif edit == "replicas":
            invalid["number_of_replicas"] = 2
        elif edit == "adsorption":
            invalid["configuration"]["adsorption"] = {"activate": True}
        else:
            invalid["configuration"]["z_min_max"] = [0, 30]
        with pytest.raises(ValueError):
            Check_input(invalid)


def test_original_manual_height_is_preserved(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write("molecule.extxyz", Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]]))
    p = parameters()
    p["configuration"]["coms"]["z_contact"]["activate"] = False
    p = Check_input(p)
    _, conf = Structure(p).create_configuration(p)
    assert conf["m0c2"] == 5


def test_generation_saves_final_z_gap(tmp_path, monkeypatch):
    from gensec.protocols import Protocol

    monkeypatch.chdir(tmp_path)
    molecule = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=[3, 3, 30], pbc=True)
    substrate = Atoms("C", positions=[[0, 0, 0]], cell=[3, 3, 30], pbc=True)
    write("molecule.extxyz", molecule)
    write("surface.extxyz", substrate)
    Protocol().run(parameters())
    row = connect("db_generated_visual.db").get(id=1)
    film = connect("db_generated.db").get(id=1).toatoms()
    surface = connect("db_generated_frames.db").get(id=1).toatoms()
    assert row.z_gap_target == pytest.approx(3)
    assert row.z_gap == pytest.approx(3)
    assert film.positions[:, 2].min() - surface.positions[:, 2].max() == pytest.approx(3)
    assert "contact_target" not in row and "contact_distance" not in row
    combined = row.toatoms()
    assert len(combined) == len(film) + len(surface)
    np.testing.assert_allclose(combined.positions[:len(film)], film.positions)
    np.testing.assert_allclose(combined.positions[len(film):], surface.positions)
