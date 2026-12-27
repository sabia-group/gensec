"""Search runs: relaxing the generated structures."""
from pathlib import Path

import numpy as np
import pytest
from ase.calculators.emt import EMT
from ase.constraints import FixAtoms
from ase.db import connect
from ase.io import read, write
from ase.io.trajectory import Trajectory

from gensec.modules import merge_together
from gensec.outputs import Directories
from gensec.protocols import Protocol
from gensec.relaxation import Calculator
from gensec.structure import Fixed_frame, Structure

SEARCH = {"generate": {"activate": False}, "search": {"activate": True, "folder": "search"}}


@pytest.fixture
def generated(workdir):
    """Two different distorted water molecules in the database of generated structures."""
    database = connect("db_generated_visual.db")
    for seed in (1, 2):
        atoms = read("molecule.xyz")
        atoms.rattle(0.08, seed=seed)
        database.write(atoms)
    return database


def _energy(atoms):
    atoms = atoms.copy()
    atoms.calc = EMT()
    return atoms.get_potential_energy()


def _fmax(atoms):
    atoms = atoms.copy()
    atoms.calc = EMT()
    return np.linalg.norm(atoms.get_forces(), axis=1).max()


@pytest.mark.parametrize("algorithm", [
    "BFGS", "BFGSLineSearch", "LBFGS", "LBFGSLineSearch", "GPMin", "MDMin", "FIRE", "unknown"])
def test_all_algorithms_relax(generated, make_parameters, algorithm):
    Protocol().run(make_parameters(
        success="all", protocol=SEARCH, calculator={"algorithm": algorithm, "steps": 300}))
    rows = list(connect("db_relaxed.db").select())
    assert len(rows) == 2
    for start, row in zip(generated.select(), rows):
        assert row.trajectory == start.unique_id
        assert row.energy < _energy(start.toatoms())
        assert _fmax(row.toatoms()) < 0.06
        assert row.toatoms().get_center_of_mass() == pytest.approx([row.m0c0, row.m0c1, row.m0c2])
    folder = Path("search/0000000002")
    assert (folder / "finished").exists()
    assert (folder / "0000000002.in").exists() and (folder / "final_configuration_test.in").exists()


def test_success_limits_the_number_of_relaxations(generated, make_parameters):
    Protocol().run(make_parameters(success=1, protocol=SEARCH))
    assert connect("db_relaxed.db").count() == 1


def test_steps_limit(generated, make_parameters):
    Protocol().run(make_parameters(success=1, protocol=SEARCH, calculator={"algorithm": "FIRE", "steps": 2}))
    assert len(Trajectory("search/0000000002/trajectory_test.traj")) == 3


def test_save_trajectories(generated, make_parameters):
    Protocol().run(make_parameters(success=1, protocol=SEARCH, save_trajectories=True))
    steps = list(connect("db_trajectories.db").select())
    relaxed = connect("db_relaxed.db").get(id=1)
    assert len(steps) == len(Trajectory("search/0000000002/trajectory_test.traj"))
    assert {step.trajectory for step in steps} == {relaxed.trajectory}
    assert relaxed.energy == pytest.approx(min(step.energy for step in steps))
    assert steps[relaxed.step].energy == pytest.approx(relaxed.energy)


def test_generate_and_search_in_one_run(workdir, make_parameters, slab_frame):
    Protocol().run(make_parameters(
        success=2, fixed_frame=slab_frame, protocol={"search": {"activate": True}},
        calculator={"steps": 5, "constraints": {"fix_atoms_z_range": [-1, 0.5]}}))
    assert connect("db_relaxed.db").count() == 2
    for start, row in zip(connect("db_generated_visual.db").select(), connect("db_relaxed.db").select()):
        # The slab is held fixed and the molecule moves.
        np.testing.assert_allclose(row.positions[3:], start.positions[3:], atol=1e-10)
        assert np.abs(row.positions[:3] - start.positions[:3]).max() > 1e-3


def test_fixed_atom_indices(generated, make_parameters):
    Protocol().run(make_parameters(
        success=1, protocol=SEARCH, calculator={"constraints": {"fix_atoms": [0]}}))
    start, end = generated.get(id=1), connect("db_relaxed.db").get(id=1)
    np.testing.assert_allclose(end.positions[0], start.positions[0], atol=1e-10)
    assert np.abs(end.positions[1:] - start.positions[1:]).max() > 1e-3


def test_check_db_skips_relaxed_structures(generated, make_parameters):
    parameters = {"protocol": {**SEARCH, "check_db": True}}
    Protocol().run(make_parameters(success=1, **parameters))
    Protocol().run(make_parameters(success=2, **parameters))
    sources = [row.trajectory for row in connect("db_relaxed.db").select()]
    assert sources == [row.unique_id for row in generated.select()]
    with pytest.raises(RuntimeError, match="no new generated structures"):
        Protocol().run(make_parameters(success=3, **parameters))
    assert Path.cwd().name != "search"  # the run returns to the starting folder


def test_empty_database_is_refused(workdir, make_parameters):
    with pytest.raises(ValueError, match="generate some first"):
        Protocol().run(make_parameters(protocol=SEARCH))


# Restarting an interrupted relaxation

@pytest.fixture
def interrupted(generated, make_parameters, monkeypatch):
    """A relaxation folder without the 'finished' file, and what is needed to finish it."""
    parameters = make_parameters(protocol=SEARCH, calculator={"steps": 100})
    calculator = Calculator(parameters)
    start = generated.get(id=1).toatoms()
    folder = Path("search/0000000001")
    folder.mkdir(parents=True)
    write(folder / "0000000001.in", start, format="aims")
    monkeypatch.chdir("search")
    structure = Structure({**parameters, "geometry": {"filename": "../molecule.xyz", "format": "extxyz"}})

    def finish():
        calculator.finish_relaxation(structure, Fixed_frame(parameters), parameters, calculator)
    return Path("0000000001"), start, finish, lambda steps: calculator.simple_relax(
        start, {**parameters, "calculator": {**parameters["calculator"], "algorithm": "FIRE", "steps": steps}}, str(folder.name))


def test_restart_from_the_trajectory(interrupted):
    folder, start, finish, relax = interrupted
    relax(3)
    first = [atoms.positions for atoms in Trajectory(folder / "trajectory_test.traj")]
    finish()
    assert (folder / "finished").exists()
    images = list(Trajectory(folder / "trajectory_test.traj"))
    # The old steps are kept, and the new ones continue from the last old one.
    for old, new in zip(first, images):
        np.testing.assert_allclose(new.positions, old)
    assert len(images) > len(first)
    assert _fmax(images[-1]) < 0.06
    assert not list(folder.glob("*history*"))


def test_restart_with_an_empty_trajectory(interrupted):
    folder, start, finish, _ = interrupted
    (folder / "trajectory_test.traj").touch()
    finish()
    assert (folder / "finished").exists()
    images = list(Trajectory(folder / "trajectory_test.traj"))
    np.testing.assert_allclose(images[0].positions, start.positions, atol=1e-6)
    assert _fmax(images[-1]) < 0.06


def test_restart_removes_a_damaged_restart_file(interrupted):
    folder, _, finish, relax = interrupted
    relax(3)
    (folder / "qn.pckl").write_bytes(b"damaged")
    finish()
    assert (folder / "finished").exists()


def test_restart_before_the_first_step(interrupted):
    folder, start, finish, _ = interrupted
    finish()
    assert (folder / "finished").exists()
    images = list(Trajectory(folder / "trajectory_test.traj"))
    np.testing.assert_allclose(images[0].positions, start.positions, atol=1e-6)
    assert _fmax(images[-1]) < 0.06


def test_finished_folders_are_left_alone(interrupted):
    folder, _, finish, _ = interrupted
    (folder / "finished").touch()
    finish()
    assert not (folder / "trajectory_test.traj").exists()


# Helpers

def test_constraints_from_input(workdir, make_parameters, slab_frame):
    parameters = make_parameters(fixed_frame=slab_frame, calculator={"constraints": {"fix_atoms": [-0.5, 0.5]}})
    structure, frame = Structure(parameters), Fixed_frame(parameters)
    structure.molecules[0].translate([0, 0, 4])
    atoms = merge_together(structure, frame)
    Calculator(parameters).set_constrains(atoms, parameters)
    assert isinstance(atoms.constraints[0], FixAtoms)
    assert list(atoms.constraints[0].index) == list(range(3, 12))


def test_directories(workdir):
    dirs = Directories({})
    dirs.create_directory({})
    dirs.create_directory({})
    dirs.save_to_directory(read("molecule.xyz"), {})
    folder = Path("0000000002")
    assert Path(dirs.current_dir({})).name == folder.name
    assert len(read(folder / "0000000002.in", format="aims")) == 3
    dirs.finished({})
    dirs.known({})
    assert (folder / "finished").exists() and (folder / "known").exists()
    dirs.dir_num = 1
    dirs.remove_last_directory({})
    assert not Path("0000000001").exists() and dirs.dir_num == 0
