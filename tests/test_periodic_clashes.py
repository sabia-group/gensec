"""Clash checks in a fixed periodic cell (no supercell finder)."""
from types import SimpleNamespace

import numpy as np
import pytest
from ase import Atoms
from ase.io import write

from gensec.modules import clashes_with_fixed_frame, intramolecular_clashes
from gensec.structure import Structure

CELL = [[6.0, 0.0, 0.0], [0.0, 6.0, 0.0], [0.0, 0.0, 30.0]]


@pytest.fixture
def make_structure(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    write("molecule.xyz", Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]]))

    def build(replicas=1):
        return Structure({
            "geometry": {"filename": "molecule.xyz", "format": "xyz"},
            "number_of_replicas": replicas,
            "mic": {"activate": True, "pbc": np.array(CELL)},
            "configuration": {
                "adsorption": {"activate": False},
                "clashes": {"intramolecular": 2.0, "with_fixed_frame": 1.5},
                "torsions": {"activate": False},
            },
        })

    return build


@pytest.mark.parametrize("x, expected", [(5.0, True), (2.6, False)])
def test_clash_with_periodic_image_of_fixed_frame(make_structure, x, expected):
    """The substrate atom sits at x = 0; at x = 5 only its image is close."""
    structure = make_structure()
    structure.molecules[0].positions += [x, 0, 0]
    substrate = Atoms("Cu", positions=[[0, 0, 0]], cell=CELL, pbc=True)
    frame = SimpleNamespace(fixed_frame=substrate, mic=True, get_len=lambda: 1)
    assert clashes_with_fixed_frame(structure, frame) is expected


@pytest.mark.parametrize("x, expected", [(4.5, True), (3.0, False)])
def test_clash_with_periodic_image_of_other_molecule(make_structure, x, expected):
    structure = make_structure(replicas=2)
    structure.molecules[1].positions += [x, 0, 0]
    assert bool(intramolecular_clashes(structure)) is expected
