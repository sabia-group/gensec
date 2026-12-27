"""Sampling of torsions, orientations and positions, and applying them to the molecules."""
import random

import numpy as np
import pytest
from ase import Atom, Atoms
from ase.io import read, write

from gensec.modules import internal_clashes
from gensec.check_input import Check_input
from gensec.modules import create_connectivity_matrix
from gensec.structure import Structure


@pytest.fixture(autouse=True)
def fixed_seed():
    random.seed(1)


@pytest.fixture
def build(workdir, make_parameters):
    """Return a function that builds (structure, checked parameters)."""
    def _build(**changes):
        parameters = Check_input(make_parameters(**changes))
        return Structure(parameters), parameters
    return _build


def _draw(structure, parameters, key, n=60):
    """Draw n configurations and return the values of one degree of freedom."""
    return np.array([structure.create_configuration(parameters)[1][key] for _ in range(n)])


# Torsions

@pytest.mark.parametrize("settings, allowed", [
    ({"values": "random"}, lambda v: np.all((v >= 0) & (v <= 360)) and v.max() > 180),
    ({"values": "restricted", "max_angle": 15}, lambda v: np.all(np.abs(v) <= 15) and v.min() < 0),
    ({"values": "discretized", "angles_linspace": [0, 180, 4]}, lambda v: set(v) == {0, 60, 120, 180}),
])
def test_torsion_values(build, hexane, settings, allowed):
    structure, parameters = build(geometry=hexane, configuration={"torsions": {"activate": True, **settings}})
    assert len(structure.list_of_torsions) == 3
    assert allowed(_draw(structure, parameters, "m0t1"))


def test_torsion_list_can_be_given(build, hexane):
    structure, parameters = build(
        geometry=hexane, configuration={"torsions": {"activate": True, "list_of_tosrions": [[2, 0, 1, 3]]}})
    _, conf = structure.create_configuration(parameters)
    assert [key for key in conf if "t" in key] == ["m0t0"]


# Orientations

def _orientations(**settings):
    return {"configuration": {"orientations": settings}}


def test_random_orientation_has_unit_axis(build):
    structure, parameters = build()
    for _ in range(20):
        _, conf = structure.create_configuration(parameters)
        assert 0 <= conf["m0q0"] <= 360
        assert np.linalg.norm([conf[f"m0q{k}"] for k in (1, 2, 3)]) == pytest.approx(1)


@pytest.mark.parametrize("angles, expected", [
    ({"angle": 90}, {0, 90, 180, 270, 360}),
    ({"angles_linspace": [0, 90, 3]}, {0, 45, 90}),
])
def test_discretized_orientation(build, angles, expected):
    structure, parameters = build(**_orientations(
        values="discretized", vector={"type": "fixed", "x": [0], "y": [0], "z": [1, -1]}, **angles))
    assert set(_draw(structure, parameters, "m0q0")) == expected
    assert set(_draw(structure, parameters, "m0q3")) == {-1, 1}


def test_discretized_orientation_with_exclusion_picks_one_axis(build):
    structure, parameters = build(**_orientations(
        values="discretized", angle=90, vector={"type": "exclusion", "x": [1], "y": [1], "z": [1]}))
    configurations = [structure.create_configuration(parameters)[1] for _ in range(60)]
    axes = {tuple(conf[f"m0q{k}"] for k in (1, 2, 3)) for conf in configurations}
    assert axes == {(1, 0, 0), (0, 1, 0), (0, 0, 1)}


def test_restricted_orientation_range(build):
    structure, parameters = build(**_orientations(
        values="restricted", angle=[10, 20], vector={"x": [0, 0.1], "y": [0, 0.1], "z": [1, 1]}))
    angles = _draw(structure, parameters, "m0q0")
    assert angles.min() >= 10 and angles.max() <= 20
    assert _draw(structure, parameters, "m0q3").min() > 0.98


def test_inactive_orientation_is_the_identity(build):
    structure, parameters = build(**_orientations(activate=False))
    _, conf = structure.create_configuration(parameters)
    assert [conf[f"m0q{k}"] for k in range(4)] == [0, 0, 0, 1]


def test_definite_orientations_are_taken_in_order(build):
    """With 'definite', structure number n gets the n-th angle."""
    structure, parameters = build(**_orientations(
        values="discretized", angles_linspace=[0, 90, 4], vector={"type": "fixed", "x": [0], "y": [0], "z": [1]}))
    angles = [structure.create_configuration(parameters, n)[1]["m0q0"] for n in range(4)]
    assert angles == pytest.approx([0, 30, 60, 90])


# Positions

def test_restricted_positions_lie_on_the_grid(build):
    structure, parameters = build(configuration={"coms": {"x_axis": [0, 2, 3], "y_axis": [5, 5, 1], "z_axis": [3, 4, 2]}})
    assert set(_draw(structure, parameters, "m0c0")) == {0, 1, 2}
    assert set(_draw(structure, parameters, "m0c1")) == {5}
    assert set(_draw(structure, parameters, "m0c2")) == {3, 4}


def test_other_position_modes(build):
    structure, parameters = build(configuration={"coms": {"values": "random"}})
    values = _draw(structure, parameters, "m0c0")
    assert values.min() >= 0 and values.max() <= 10
    structure, parameters = build(configuration={"coms": {"activate": False}})
    _, conf = structure.create_configuration(parameters)
    assert [conf[f"m0c{k}"] for k in range(3)] == [0, 0, 0]


# Several molecules

@pytest.mark.parametrize("same", [True, False])
def test_same_copies_the_first_molecule(build, hexane, same):
    structure, parameters = build(geometry=hexane, number_of_replicas=3, configuration={
        "torsions": {"activate": True, "same": same}, "orientations": {"same": same},
        "coms": {"same": same, "values": "random"}})
    vector, conf = structure.create_configuration(parameters)
    assert len(vector) == len(conf) == 3 * (3 + 4 + 3)
    assert set(structure.extract_conf_keys_from_row()) == set(conf)
    for kind, count in (("t", 3), ("q", 4), ("c", 3)):
        first, last = ([conf[f"m{i}{kind}{k}"] for k in range(count)] for i in (0, 2))
        assert (first == pytest.approx(last)) is same


# Applying a configuration

def test_applied_configuration_can_be_read_back(build, hexane):
    structure, _ = build(geometry=hexane, number_of_replicas=2, configuration={"torsions": {"activate": True}})
    conf = {}
    for i in range(2):
        axis = np.array([1.0, 2.0, 2.0 + i]) / np.linalg.norm([1.0, 2.0, 2.0 + i])
        conf.update({f"m{i}t0": 70.0, f"m{i}t1": 170.0 + i, f"m{i}t2": 290.0})
        conf.update({f"m{i}q0": 40.0, f"m{i}q1": axis[0], f"m{i}q2": axis[1], f"m{i}q3": axis[2]})
        conf.update({f"m{i}c0": 1.0, f"m{i}c1": 2.0, f"m{i}c2": 5.0 + 10 * i})
    template = structure.atoms.copy()
    structure.apply_conf(conf)

    joined = structure.atoms_object()
    assert joined.get_chemical_symbols() == 2 * template.get_chemical_symbols()
    for measured in (structure.get_configuration(joined), structure.read_configuration(joined)):
        assert set(measured) == set(conf)
        for key, value in conf.items():
            assert measured[key] == pytest.approx(value, abs=1e-4), key
    # Bond lengths do not change.
    bonds = np.argwhere(create_connectivity_matrix(template, bothways=False).toarray())
    for molecule in structure.molecules:
        np.testing.assert_allclose(molecule.get_all_distances()[tuple(bonds.T)],
                                   template.get_all_distances()[tuple(bonds.T)], atol=1e-6)


@pytest.fixture
def chain(workdir):
    """Zigzag C14H30 has eleven rotatable bonds."""
    chain = Atoms("C14", positions=[[1.27 * i, 0.84 * (i % 2), 0] for i in range(14)])
    for i, carbon in enumerate(chain.positions.copy()):
        side = 1 if i % 2 else -1
        for z in (-0.89, 0.89):
            chain.append(Atom("H", carbon + [0, 0.63 * side, z]))
    chain += Atoms("H2", positions=[[-0.89, 0.63, 0], [1.27 * 13 + 0.89, 0.21, 0]])
    write("chain.xyz", chain, format="extxyz")
    return {"filename": "chain.xyz"}


def test_long_chain_gets_the_sampled_torsions(build, chain):
    structure, parameters = build(geometry=chain, configuration={
        "torsions": {"activate": True, "values": "restricted", "max_angle": 0}})
    assert len(structure.list_of_torsions) == 11
    conf = {key: 180.0 if "t" in key else value for key, value in structure.create_configuration(parameters)[1].items()}
    structure.apply_conf(conf)
    measured = structure.get_configuration(structure.atoms_object())
    assert [measured[f"m0t{k}"] for k in range(11)] == pytest.approx([180.0] * 11, abs=1e-3)


@pytest.mark.parametrize("same", [True, False])
def test_long_chain_is_stored_with_the_angles_it_has(build, chain, same):
    """Angles that lead to a clash are drawn again; the configuration must hold the new ones."""
    structure, parameters = build(geometry=chain, number_of_replicas=2, configuration={
        "torsions": {"activate": True, "values": "discretized", "angles_linspace": [0, 300, 6], "same": same}})
    changed = 0
    for _ in range(5):
        _, conf = structure.create_configuration(parameters)
        sampled = dict(conf)
        structure.apply_conf(conf)
        changed += conf != sampled
        assert not internal_clashes(structure)
        measured = structure.get_configuration(structure.atoms_object())
        for i, k in np.ndindex(2, 11):
            difference = measured[f"m{i}t{k}"] - conf[f"m{i}t{k}"]
            assert abs((difference + 180) % 360 - 180) < 1e-3
            assert conf[f"m{i}t{k}"] in np.linspace(0, 300, 6)
        assert all(conf[f"m0t{k}"] == conf[f"m1t{k}"] for k in range(11)) is same
    assert changed


def test_eleven_molecules_do_not_mix_their_keys(build):
    """'m1' is part of 'm10': every molecule must still get its own values."""
    structure, parameters = build(number_of_replicas=11, configuration={"coms": {"values": "random"}})
    _, conf = structure.create_configuration(parameters)
    structure.apply_conf(conf)
    for i, molecule in enumerate(structure.molecules):
        np.testing.assert_allclose(molecule.get_center_of_mass(), [conf[f"m{i}c{k}"] for k in range(3)], atol=1e-8)


def test_set_structure_positions(build):
    structure, _ = build(number_of_replicas=2)
    target = read("molecule.xyz") + read("molecule.xyz")
    target.rattle(0.1, seed=0)
    structure.set_structure_positions(target)
    np.testing.assert_allclose(structure.atoms_object().positions, target.positions)


NO_ACTIVATE = pytest.mark.xfail(
    strict=True, raises=KeyError, reason="known bug: blocks without 'activate', such as 'clashes', are not skipped")


@NO_ACTIVATE
def test_order_of_the_configuration_blocks_does_not_matter(build):
    structure, parameters = build()
    blocks = parameters["configuration"]
    parameters["configuration"] = {"clashes": blocks["clashes"], **blocks}
    structure.create_configuration(parameters)


@NO_ACTIVATE
def test_nothing_to_sample_stops_the_run(build):
    structure, parameters = build(configuration={"orientations": {"activate": False}, "coms": {"activate": False}})
    with pytest.raises(SystemExit):
        structure.create_configuration(parameters)
