"""Helpers shared by the pytest files."""
import copy
import json
from pathlib import Path

import pytest
from ase import Atoms
from ase.build import fcc111, molecule
from ase.io import write

SUPPORTING = Path(__file__).parent / "supporting"


def merge(base, changes):
    """Return a copy of base with the nested dictionary changes applied."""
    result = copy.deepcopy(base)
    for key, value in changes.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


BASE = {
    "name": "test",
    "trials": 200,
    "success": 3,
    "number_of_replicas": 1,
    "geometry": {"filename": "molecule.xyz", "format": "extxyz"},
    "fixed_frame": {"activate": False},
    "mic": {"activate": False},
    "supercell_finder": {"activate": False},
    "configuration": {
        "torsions": {"activate": False, "same": False, "list_of_tosrions": "auto", "values": "random"},
        "orientations": {"activate": True, "same": False, "values": "random"},
        "coms": {"activate": True, "same": False, "values": "restricted",
                 "x_axis": [0, 0, 1], "y_axis": [0, 0, 1], "z_axis": [4, 6, 5]},
        "clashes": {"intramolecular": 2.0, "with_fixed_frame": 1.5},
        "adsorption": {"activate": False},
        "check_forces": {"activate": False},
    },
    "protocol": {"generate": {"activate": True}, "search": {"activate": False, "folder": "search"}, "check_db": False},
    "calculator": {
        "supporting_files_folder": "supporting", "ase_parameters_file": "calc.py",
        "algorithm": "BFGS", "fmax": 0.05, "steps": 30,
    },
}


@pytest.fixture
def make_parameters():
    """Build an input dictionary: the base input with nested changes."""
    return lambda **changes: merge(BASE, changes)


@pytest.fixture
def workdir(tmp_path, monkeypatch):
    """Empty run folder with a molecule, a Cu(111) slab and a fast calculator.

    A run writes its databases to the current folder, so tests must not run in
    the repository.
    """
    monkeypatch.chdir(tmp_path)
    write("molecule.xyz", molecule("H2O"), format="extxyz")
    write("slab.xyz", fcc111("Cu", size=(3, 3, 1), a=3.6, vacuum=15.0, periodic=True), format="extxyz")
    folder = tmp_path / "supporting"
    folder.mkdir()
    (folder / "calc.py").write_text("from ase.calculators.emt import EMT\ncalculator = EMT()\n")
    return tmp_path


@pytest.fixture
def hexane(workdir):
    """Input file entry for hexane, a molecule with three rotatable bonds."""
    from ase.io import read

    write("hexane.xyz", read(SUPPORTING / "molecules" / "hexane.xyz"), format="extxyz")
    return {"filename": "hexane.xyz", "format": "extxyz"}


@pytest.fixture
def slab_frame():
    """Input file entry for the Cu(111) slab."""
    return {"activate": True, "filename": "slab.xyz", "format": "extxyz"}
