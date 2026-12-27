"""Generation runs through Protocol, from the input file to the databases."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from ase import Atoms
from ase.db import connect
from ase.io import read, write

from gensec.protocols import Protocol

ROOT = Path(__file__).parents[1]


def _run(parameters):
    protocol = Protocol()
    protocol.run(parameters)
    return protocol


def _count(name="db_generated"):
    return connect(name + ".db").count()


@pytest.mark.xfail(strict=True, raises=UnboundLocalError,
                   reason="known bug: generation without a fixed frame uses an undefined fixed_frame_sheet")
def test_molecule_without_fixed_frame(workdir, make_parameters):
    _run(make_parameters())
    assert _count() == 3


def test_run_writes_all_outputs(workdir, make_parameters, slab_frame):
    protocol = _run(make_parameters(fixed_frame=slab_frame))
    assert protocol.success == _count() == _count("db_generated_visual") == 3
    row = connect("db_generated.db").get(id=1)
    assert row.toatoms().get_center_of_mass() == pytest.approx([row.m0c0, row.m0c1, row.m0c2])
    assert Path("good_luck.xyz").exists() and Path("checked_parameters.json").exists()


def test_molecule_on_a_slab(workdir, make_parameters, slab_frame):
    _run(make_parameters(fixed_frame=slab_frame, configuration={"coms": {"z_axis": [0, 5, 20]}}))
    for row in connect("db_generated_visual.db").select():
        atoms = row.toatoms()
        assert atoms.get_chemical_symbols() == ["O", "H", "H"] + ["Cu"] * 9
        assert atoms.get_all_distances()[:3, 3:].min() >= 1.5


def test_two_flexible_molecules(workdir, make_parameters, slab_frame, hexane):
    _run(make_parameters(
        fixed_frame=slab_frame,
        geometry=hexane, number_of_replicas=2, trials=2000,
        configuration={"torsions": {"activate": True}, "coms": {"values": "random"}}))
    for row in connect("db_generated.db").select():
        atoms = row.toatoms()
        assert len(atoms) == 40
        assert atoms.get_all_distances()[:20, 20:].min() >= 2.0
        assert atoms.get_dihedral(2, 0, 1, 3) == pytest.approx(row.m0t0 % 360, abs=1e-3)


def test_unit_cell_frame_is_repeated_only_for_the_clash_check(workdir, make_parameters):
    write("cell.xyz", Atoms("Cu", positions=[[0, 0, 0]], cell=[2.5, 2.5, 20], pbc=True), format="extxyz")
    _run(make_parameters(fixed_frame={
        "activate": True, "filename": "cell.xyz", "format": "extxyz", "is_unit_cell": True}))
    assert connect("db_generated_visual.db").get(id=1).toatoms().get_chemical_symbols() == ["O", "H", "H", "Cu"]


def test_second_run_continues_from_the_database(workdir, make_parameters, slab_frame):
    _run(make_parameters(success=2, fixed_frame=slab_frame))
    first = connect("db_generated.db").get(id=1).toatoms()
    for _ in range(2):  # the second time there is nothing left to do
        _run(make_parameters(success=5, fixed_frame=slab_frame))
        assert _count() == 5
    np.testing.assert_allclose(connect("db_generated.db").get(id=1).toatoms().positions, first.positions)


def test_run_stops_after_too_many_failures(workdir, make_parameters, slab_frame):
    protocol = _run(make_parameters(
        trials=4, fixed_frame=slab_frame, configuration={"coms": {"z_axis": [0, 0, 1]}}))
    assert protocol.trials == 4 and _count() == 0
    assert Path("bad_luck.xyz").exists()


@pytest.mark.parametrize("max_force, max_time, stored", [(1000, 10, 3), (1e-6, 10, 0)])
def test_check_forces(workdir, make_parameters, slab_frame, max_force, max_time, stored):
    _run(make_parameters(trials=3, fixed_frame=slab_frame, configuration={
        "check_forces": {"activate": True, "max_force": max_force, "max_time": max_time}}))
    assert _count() == stored


def test_check_forces_rejects_slow_calculations(workdir, make_parameters, slab_frame):
    Path("supporting/calc.py").write_text(
        "import time\nfrom ase.calculators.emt import EMT\n"
        "class Slow(EMT):\n    def calculate(self, *a, **k):\n        time.sleep(5)\n"
        "calculator = Slow()\n")
    _run(make_parameters(trials=1, fixed_frame=slab_frame, configuration={
        "check_forces": {"activate": True, "max_force": 1000, "max_time": 0.2}}))
    assert _count() == 0


def test_check_db_rejects_known_torsions(workdir, make_parameters, slab_frame, hexane):
    """With one discrete torsion that takes two values, only two structures are new."""
    _run(make_parameters(
        geometry=hexane, fixed_frame=slab_frame, success=5, trials=30, protocol={"check_db": True},
        configuration={"torsions": {"activate": True, "list_of_tosrions": [[2, 0, 1, 3]],
                                    "values": "discretized", "angles_linspace": [170, 190, 2]}}))
    angles = sorted(row.m0t0 for row in connect("db_generated.db").select())
    assert angles == pytest.approx([170, 190], abs=1e-3)


@pytest.mark.xfail(strict=True, raises=AssertionError,
                   reason="known bug: without torsions every structure counts as known, so only one is stored")
def test_check_db_without_torsions(workdir, make_parameters, slab_frame):
    _run(make_parameters(trials=20, fixed_frame=slab_frame, protocol={"check_db": True}))
    assert _count() == 3


@pytest.mark.parametrize("value, stored, found", [
    (358.0, 1.0, True), (2.0, 359.0, True), (358.0, 10.0, False), (100.0, 103.0, True), (100.0, 110.0, False)])
def test_find_in_database_is_periodic(workdir, make_parameters, hexane, value, stored, found):
    from gensec.check_input import Check_input
    from gensec.structure import Structure

    parameters = Check_input(make_parameters(geometry=hexane, configuration={"torsions": {"activate": True}}))
    database = connect("known.db")
    database.write(read("hexane.xyz"), m0t0=stored, m0t1=180.0)
    conf = {"m0t0": value, "m0t1": 181.0, "m0q0": 5.0}
    assert Structure(parameters).find_in_database(conf, database, parameters) is found


# Runs with the supercell finder

@pytest.fixture
def layer(workdir):
    """Input blocks for one molecule per film cell on a square Cu cell."""
    write("substrate.xyz", Atoms("Cu", positions=[[0, 0, 0]], cell=[2.5, 2.6, 30], pbc=True), format="extxyz")
    return {
        "trials": 500,
        "fixed_frame": {"activate": True, "filename": "substrate.xyz", "format": "extxyz", "is_unit_cell": True},
        "supercell_finder": {"activate": True, "z_cell_length": 30, "max_attempts": 10, "max_area_diff": 0.3,
                             "m_range": {"type": "given_range", "max_range_s": [4, 4], "max_range_f": [1, 1]}},
        "configuration": {"clashes": {"with_fixed_frame": 2.0}},
    }


def _check_layer(n_molecule):
    films = list(connect("db_generated.db").select())
    assert len(films) == _count("db_generated_frames") == _count("db_generated_visual") == 3
    for film, frame, both in zip(films, connect("db_generated_frames.db").select(), connect("db_generated_visual.db").select()):
        assert film.natoms % n_molecule == 0
        assert both.natoms == film.natoms + frame.natoms
        atoms = both.toatoms()
        assert np.isfinite(atoms.positions).all() and atoms.pbc.all()
        np.testing.assert_allclose(atoms.cell[:], frame.toatoms().cell[:])
        assert atoms.get_all_distances(mic=True)[:film.natoms, film.natoms:].min() >= 1.9


def test_layer_with_unit_cell_finder(layer, make_parameters):
    _run(make_parameters(**layer))
    _check_layer(3)


def test_layer_with_two_molecules_per_cell(layer, make_parameters):
    _run(make_parameters(number_of_replicas=2, **{**layer, "configuration": {
        "coms": {"x_axis": [0, 6, 7], "y_axis": [0, 6, 7]}, "clashes": {"with_fixed_frame": 2.0}}}))
    _check_layer(6)


def test_layer_with_max_atoms_and_forces(layer, make_parameters):
    layer["supercell_finder"]["max_atoms"] = 14
    layer["configuration"]["check_forces"] = {"activate": True, "max_force": 1000, "max_time": 20}
    _run(make_parameters(**layer))
    _check_layer(3)
    assert max(row.natoms for row in connect("db_generated_visual.db").select()) <= 14


def test_layer_with_given_film_cell(layer, make_parameters):
    write("film.xyz", Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]], cell=[4.8, 4.9, 30], pbc=True), format="extxyz")
    layer["supercell_finder"]["unit_cell_method"] = "inputfile"
    _run(make_parameters(geometry={"filename": "film.xyz"}, **layer))
    assert _count() == 3


# Command line

def test_command_line(workdir, make_parameters, slab_frame):
    Path("input.json").write_text(json.dumps(make_parameters(success=1, fixed_frame=slab_frame)))
    path = os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")])
    done = subprocess.run([sys.executable, str(ROOT / "gensec.py"), "input.json"],
                          env={**os.environ, "PYTHONPATH": path}, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert _count() == 1
