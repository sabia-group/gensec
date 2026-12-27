"""Adsorption filter: keep only molecules at a given distance from a plane or a point."""
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.db import connect
from ase.io import read

from gensec.check_input import Check_input
from gensec.modules import adsorption_point, adsorption_surface, all_right
from gensec.protocols import Protocol
from gensec.structure import Fixed_frame, Structure


def _surface(**settings):
    return {"configuration": {"adsorption": {"activate": True, "method": "surface", **settings}}}


@pytest.mark.parametrize("settings, expected", [
    ({}, 0.0),                                  # documented default
    ({"surface_z": 1.5}, 1.5),
    ({"surface": 2.5}, 2.5),                    # older name of the key, used by the examples
    ({"surface": 2.5, "surface_z": 0.0}, 2.5),  # checked_parameters.json of an older run
])
def test_surface_height_is_read_from_both_key_names(workdir, make_parameters, settings, expected):
    structure = Structure(Check_input(make_parameters(**_surface(**settings))))
    assert structure.adsorption_surface_Z == expected
    assert structure.adsorption_range == [3, 4]
    assert structure.adsorption_surface_mols == "all"


def test_older_surface_key_is_copied_to_checked_parameters(workdir, make_parameters):
    checked = Check_input(make_parameters(**_surface(surface=2.5)))
    assert checked["configuration"]["adsorption"]["surface_z"] == 2.5


def _structure(heights, molecules="all"):
    """One H2 molecule lying flat at each height, 10 A apart."""
    mols = [Atoms("H2", positions=[[10 * i, 0, z], [10 * i + 0.74, 0, z]]) for i, z in enumerate(heights)]
    return SimpleNamespace(molecules=mols, adsorption_surface_Z=1.0, adsorption_range=[3, 4],
                           adsorption_surface_mols=molecules)


@pytest.mark.parametrize("heights, expected", [
    ([4.5], True),
    ([3.5], False),        # too close to the plane at z = 1
    ([5.5], False),        # too far
    ([-2.5], False),       # below the plane
    ([4.5, 4.2], True),
    ([4.5, 9.0], False),   # "all": every molecule must be in range
])
def test_surface_filter_all_molecules(heights, expected):
    assert bool(adsorption_surface(_structure(heights), None)) is expected


def test_surface_filter_rejects_a_molecule_that_crosses_the_plane():
    structure = _structure([4.5])
    structure.molecules[0].positions[0, 2] = 0.5  # one atom in range, the other below z = 1
    assert not adsorption_surface(structure, None)


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="known bug: 'one' accepts when a molecule is out of range and rejects otherwise")
@pytest.mark.parametrize("heights, expected", [([4.5, 4.2], True), ([9.0, 9.0], False)])
def test_surface_filter_one_molecule(heights, expected):
    assert bool(adsorption_surface(_structure(heights, "one"), None)) is expected


@pytest.mark.parametrize("point, expected", [([0, 0, 2.0], True), ([0, 0, 0.2], False), ([0, 0, 9.0], False)])
def test_point_filter(point, expected):
    structure = _structure([0.0])
    structure.adsorption_point, structure.adsorption_range = point, [0.5, 3.0]
    assert bool(adsorption_point(structure, SimpleNamespace(mic=False))) is expected


def test_point_defaults(workdir, make_parameters):
    parameters = make_parameters(configuration={"adsorption": {"activate": True, "method": "point"}})
    structure = Structure(Check_input(parameters))
    assert structure.adsorption_range == [0.5, 3.0]
    assert structure.adsorption_point == [0.0, 0.0, 0.0]
    assert structure.adsorption_surface is False


@pytest.mark.xfail(strict=True, raises=AssertionError, reason="known bug: the point filter is skipped when there is more than one molecule")
def test_point_filter_with_two_molecules(workdir, make_parameters, slab_frame):
    parameters = Check_input(make_parameters(
        number_of_replicas=2, fixed_frame=slab_frame,
        configuration={"adsorption": {"activate": True, "method": "point", "point": [0, 0, 50.0]}}))
    structure, frame = Structure(parameters), Fixed_frame(parameters)
    structure.molecules[0].translate([0, 0, 5])
    structure.molecules[1].translate([0, 0, 10])
    assert not all_right(structure, frame)


def test_generation_keeps_only_molecules_in_range(workdir, make_parameters, slab_frame):
    """Heights are drawn from 2 to 8 A, but only first contacts at 3 to 4 A are stored."""
    parameters = make_parameters(
        fixed_frame=slab_frame, trials=2000, success=5,
        configuration={"coms": {"z_axis": [2, 8, 60]},
                       "adsorption": {"activate": True, "method": "surface", "range": [3, 4]}})
    Protocol().run(parameters)
    n_atoms = len(read("molecule.xyz"))
    rows = list(connect("db_generated_visual.db").select())
    assert len(rows) == 5
    for row in rows:
        atoms = row.toatoms()
        assert atoms.positions[n_atoms:, 2].max() == pytest.approx(0.0)
        z = atoms.positions[:n_atoms, 2]
        assert np.any((z >= 3) & (z <= 4))
