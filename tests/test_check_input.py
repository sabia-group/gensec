import copy
import json

import numpy as np
import pytest
from ase import Atoms

from gensec.check_input import Check_input
from gensec.relaxation import _resolve_fix_atoms
from gensec.structure import Structure


def _base_parameters():
    return {
        "geometry": {"filename": "geometry.in", "format": "aims"},
        "protocol": {"generate": {"activate": False}, "search": {"activate": False}},
    }


def test_protocol_requires_at_least_one_active_mode():
    params = _base_parameters()

    with pytest.raises(ValueError, match="set one to True"):
        Check_input(params)


def test_protocol_accepts_boolean_legacy_style():
    params = _base_parameters()
    params["protocol"] = {"generate": False, "search": False}

    with pytest.raises(ValueError, match="set one to True"):
        Check_input(params)


def test_fix_atoms_supports_index_and_z_range_modes():
    atoms = Atoms(["H", "He", "Li"], positions=[[0.0, 0.0, -0.2], [0.0, 0.0, 0.0], [0.0, 0.0, 0.2]])

    assert _resolve_fix_atoms(atoms, [0, 2]) == [0, 2]
    assert _resolve_fix_atoms(atoms, [-0.1, 0.1]) == [1]
    assert _resolve_fix_atoms(atoms, []) == []

    assert _resolve_fix_atoms(atoms, [0, 0.1]) == [1]


# Defaults and refused input

def _generate_parameters(**changes):
    return {"geometry": {"filename": "molecule.xyz", "format": "extxyz"},
            "protocol": {"generate": {"activate": True}}, **changes}


def test_defaults_of_a_minimal_input(workdir):
    checked = Check_input(_generate_parameters())
    assert checked["trials"] == 1000 and checked["success"] == 1500
    assert checked["number_of_replicas"] == 1 and checked["name"] == "Unnamed"
    assert checked["protocol"]["check_db"] is False
    assert checked["configuration"]["clashes"] == {"intramolecular": 2.0, "with_fixed_frame": 1.5}
    for block in ("fixed_frame", "mic", "supercell_finder", "wall_relaxation", "duplicates"):
        assert checked[block]["activate"] is False
    for block in ("adsorption", "torsions", "check_forces"):
        assert checked["configuration"][block]["activate"] is False
    with open("checked_parameters.json") as handle:
        assert json.load(handle) == checked


@pytest.mark.parametrize("changes", [{}, {"number_of_replicas": 2}, {"configuration": {"orientations": {"activate": True}}}])
def test_minimal_input_can_be_sampled(workdir, changes):
    checked = Check_input(_generate_parameters(**changes))
    assert checked["configuration"]["orientations"]["values"] == "random"
    Structure(checked).create_configuration(checked)


def test_checking_twice_changes_nothing(workdir, make_parameters):
    parameters = make_parameters(
        supercell_finder={"activate": True},
        configuration={"adsorption": {"activate": True}, "check_forces": {"activate": True}})
    once = Check_input(copy.deepcopy(parameters))
    assert Check_input(copy.deepcopy(once)) == once


def test_check_forces_defaults(workdir, make_parameters):
    checked = Check_input(make_parameters(configuration={"check_forces": {"activate": True}}))
    assert checked["configuration"]["check_forces"] == {"activate": True, "max_force": 0.02, "max_time": 10}


def test_supercell_defaults(workdir, make_parameters):
    checked = Check_input(make_parameters(supercell_finder={"activate": True}))
    finder = checked["supercell_finder"]
    assert finder["unit_cell_method"] == "find" and finder["z_cell_length"] == 100
    assert finder["max_area_diff"] == 0.1 and finder["max_attempts"] == 1
    assert finder["m_range"] == {"type": "max", "max_s": 15, "max_f": 15}
    cell = checked["unit_cell_finder"]
    assert (cell["min_angle"], cell["max_angle"], cell["n_steps"]) == (20, 90, 36)
    assert cell["seperation_factor"] == 1.0 and cell["displacement_version"] == "full"
    assert checked["configuration"]["coms"]["activate"] is True


@pytest.mark.parametrize("given, expected", [
    ({"type": "max", "max_s": 7}, {"type": "max", "max_s": 7, "max_f": 7}),
    ({"type": "given_range"}, {"type": "given_range", "max_range_f": [3, 3], "max_range_s": [10, 10]}),
])
def test_search_range_defaults(workdir, make_parameters, given, expected):
    checked = Check_input(make_parameters(supercell_finder={"activate": True, "m_range": given}))
    assert checked["supercell_finder"]["m_range"] == expected


def test_older_spelling_of_the_cell_height(workdir, make_parameters):
    checked = Check_input(make_parameters(supercell_finder={"activate": True, "Z_cell_length": 40}))
    assert checked["supercell_finder"]["z_cell_length"] == 40


@pytest.mark.parametrize("changes, message", [
    ({"protocol": None}, "No protocol"),
    ({"geometry": None}, "No geometry file"),
    ({"fixed_frame": {"activate": True}}, "no filename"),
    ({"mic": {"activate": True}}, "no pbc"),
    ({"success": "some"}, "integer or 'all'"),
    ({"success": "all"}, "only be used for search"),
    ({"wall_relaxation": True}, "must be an object"),
])
def test_bad_input_is_refused(workdir, make_parameters, changes, message):
    parameters = {key: value for key, value in {**make_parameters(), **changes}.items() if value is not None}
    with pytest.raises(ValueError, match=message):
        Check_input(parameters)


def test_fix_atoms_accepts_a_separate_z_range():
    atoms = Atoms("H3", positions=[[0, 0, 0], [0, 0, 1], [0, 0, 2]])
    assert _resolve_fix_atoms(atoms, None, [2.5, 0.5]) == [1, 2]
    assert _resolve_fix_atoms(atoms, [0], [1.5, 2.5]) == [0, 2]
    with pytest.raises(ValueError, match="exactly two"):
        _resolve_fix_atoms(atoms, None, [1])
    with pytest.raises(ValueError, match="integer atom indices"):
        _resolve_fix_atoms(atoms, [0.5, 1.5, 2.5])
