"""Training pipeline: labels, datasets, test sets, the training loop and phase 2.

MACE is replaced by two stand-ins: a 'mace_run_train' script that only writes a
model file, and a calculator class that returns EMT energies with an offset.
"""
import json
import os
import random
import shutil
import stat
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from ase import Atoms
from ase.calculators.emt import EMT
from ase.db import connect
from ase.io import read, write

from gensec import training, training_tools as tools
from gensec.protocols import Protocol

FAKE_TRAIN = f"""#!{sys.executable}
import json, os, sys
args = dict(a[2:].split("=", 1) if "=" in a else (a[2:], True) for a in sys.argv[1:])
json.dump(args, open("train_args.json", "w"))
assert os.path.exists(args["train_file"])
open(args["name"] + ".model", "w").write("model")
"""


class FakeMACE(EMT):
    """EMT with an energy error of 10 meV per atom and exact forces."""

    error = 0.010

    def __init__(self, model_paths=None, device=None, default_dtype=None):
        assert Path(model_paths).exists()
        super().__init__()

    def calculate(self, atoms=None, properties=("energy",), system_changes=("positions",)):
        super().calculate(atoms, properties, system_changes)
        shift = self.error * len(self.atoms)
        for key in ("energy", "free_energy"):
            self.results[key] += shift


@pytest.fixture
def fake_mace(tmp_path, monkeypatch):
    program = tmp_path / "bin" / "mace_run_train"
    program.parent.mkdir()
    program.write_text(FAKE_TRAIN)
    program.chmod(program.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("PATH", f"{program.parent}{os.pathsep}{os.environ['PATH']}")
    calculators = ModuleType("mace.calculators")
    calculators.MACECalculator = FakeMACE
    monkeypatch.setitem(sys.modules, "mace", ModuleType("mace"))
    monkeypatch.setitem(sys.modules, "mace.calculators", calculators)


@pytest.fixture
def training_parameters(workdir, make_parameters, slab_frame):
    def _build(**settings):
        return make_parameters(fixed_frame=slab_frame, training={
            "activate": True, "supporting_files_folder": "supporting", "ase_parameters_file": "calc.py",
            "k_density": 1, "test_set_size": 0, "rmse_energy_target": 20.0, "rmse_force_target": 5.0, **settings})
    return _build


def _database(name, n=10, labeled=False):
    """H2 molecules with growing bond length, so also with different forces."""
    database = connect(name)
    for i in range(n):
        atoms = Atoms("H2", positions=[[0, 0, 0], [0.80 + 0.02 * i, 0, 0]], cell=[8, 8, 8], pbc=True)
        data = {"number": i}
        if labeled:
            atoms.calc = EMT()
            data.update(REF_energy=atoms.get_potential_energy(), REF_forces=atoms.get_forces().flatten().tolist())
            atoms.calc = None
        database.write(atoms, data=data)
    return name


def _numbers(name):
    return [row.data["number"] for row in connect(name).select()]


# Labels and datasets

def test_labels_are_energy_and_forces_of_the_calculator(training_parameters):
    _database("in.db", 3)
    training.compute_labels_on_db(training_parameters(), "in.db", "out.db")
    for row in connect("out.db").select():
        atoms = row.toatoms()
        atoms.calc = EMT()
        assert row.data["REF_energy"] == pytest.approx(atoms.get_potential_energy())
        np.testing.assert_allclose(np.reshape(row.data["REF_forces"], (-1, 3)), atoms.get_forces())
    assert _numbers("out.db") == [0, 1, 2]


def test_failed_labels_are_skipped(training_parameters):
    database = connect("in.db")
    database.write(Atoms("Xe2", positions=[[0, 0, 0], [2, 0, 0]], cell=[8, 8, 8]))  # not in EMT
    _database("in.db", 1)
    training.compute_labels_on_db(training_parameters(), "in.db", "out.db")
    assert _numbers("out.db") == [0]


def test_labelling_can_be_resumed(training_parameters, monkeypatch):
    parameters = training_parameters()
    source = connect("in.db")
    for i in range(3):
        source.write(Atoms("H2", positions=[[0, 0, 0], [0.8, 0, 0]], cell=[8, 8, 8]), data={"number": i, "source_row_id": 10 + i})
    training.compute_labels_on_db(parameters, "in.db", "out.db")
    connect("out.db").delete([2])
    training.compute_labels_on_db(parameters, "in.db", "out.db", resume_existing=True)
    assert sorted(_numbers("out.db")) == [0, 1, 2]


def test_k_grid_scales_with_the_cell():
    reference = Atoms(cell=[2.5, 2.5, 30])
    assert training._k_grid_from_cell(Atoms(cell=[2.5, 5.0, 30]), reference, 12) == (12, 6, 1)
    assert training._k_grid_from_cell(Atoms(cell=[100, 100, 30]), reference, 12) == (1, 1, 1)


def test_dataset_holds_the_labels(training_parameters):
    _database("labeled.db", 4, labeled=True)
    paths = training.prepare_mace_extxyz(training_parameters(), "labeled.db", "set")
    frames = read(paths["train"], ":")
    assert len(frames) == 4
    for atoms, row in zip(frames, connect("labeled.db").select()):
        assert atoms.info["REF_energy"] == pytest.approx(row.data["REF_energy"])
        np.testing.assert_allclose(atoms.arrays["REF_forces"].flatten(), row.data["REF_forces"], atol=1e-7)
    connect("empty.db").count()
    with pytest.raises(ValueError, match="empty"):
        training.prepare_mace_extxyz(training_parameters(), "empty.db", "set")


# The MACE command

def test_training_command(training_parameters, fake_mace):
    Path("train.xyz").touch()
    Path("run").mkdir()
    parameters = training_parameters(mace_output_name="mymodel", mace_args={
        "lr": 0.01, "swa": False, "ema": True, "amsgrad": False, "E0s": {"1": -13.6, "O": -75.0},
        "atomic_numbers": [1, 8], "valid_fraction": 0.2})
    result = training.run_mace_training(parameters, "train.xyz", test_xyz="train.xyz", workdir="run")
    args = json.loads(Path("run/train_args.json").read_text())
    assert args["name"] == "mymodel" and Path("run/mymodel.model").exists()
    assert args["train_file"] == args["test_file"] == str(Path("train.xyz").resolve())
    assert args["lr"] == "0.01" and args["valid_fraction"] == "0.2"
    assert "swa" not in args and args["ema"] is True and args["amsgrad"] == "False"
    assert args["E0s"] == "{1: -13.6, O: -75.0}" and args["atomic_numbers"] == "[1,8]"
    assert result["run_name"] == "mymodel"


def test_training_command_with_validation_file(training_parameters, fake_mace):
    Path("train.xyz").touch()
    training.run_mace_training(training_parameters(), "train.xyz", valid_xyz="valid.xyz")
    args = json.loads(Path("train_args.json").read_text())
    assert args["valid_file"].endswith("valid.xyz") and "valid_fraction" not in args


def test_missing_mace_is_reported(training_parameters, monkeypatch):
    monkeypatch.setenv("PATH", "")
    with pytest.raises(RuntimeError, match="mace_run_train not found"):
        training.run_mace_training(training_parameters(), "train.xyz")


# Helpers

def test_loop_state_and_batches(workdir):
    state = tools._load_loop_state("state.json")
    assert state["next_fps_index"] == 0 and state["round_index"] == 1
    state["next_fps_index"] = 60
    tools._save_loop_state("state.json", state)
    assert tools._load_loop_state("state.json") == state
    assert [tools._round_batch_size(i) for i in (1, 2, 5, 6, 50)] == [60, 50, 25, 20, 20]


def test_test_errors_are_read_from_the_newest_log(workdir):
    Path("logs").mkdir()
    Path("logs/old.log").write_text("| default_default | 9.0 | 9.0 | 1 |\n")
    os.utime("logs/old.log", (0, 0))
    Path("logs/new.log").write_text("| train_default | 1 | 1 | 1 |\n| default_default | 3.0 | 30.0 | 1 |\n"
                                    "| Default_Default | 2.0 | 20.0 | 1 |\n")
    assert tools._parse_mace_test_rmse("logs") == (2.0, 20.0)


def test_newest_model_file(workdir):
    for age, name in enumerate(["b/run1.model", "a/other.model", "a/notes.txt"]):
        Path(name).parent.mkdir(exist_ok=True)
        Path(name).touch()
        os.utime(name, (100 + age, 100 + age))
    assert tools._find_newest_model_file(".").endswith("other.model")
    assert tools._find_newest_model_file(".", "run1").endswith("run1.model")
    Path("c").mkdir()
    assert tools._find_newest_model_file("c") is None


@pytest.mark.parametrize("excluded, kept", [(0, 10), (1, 8), (2, 6)])
def test_highest_force_bins_are_removed(workdir, excluded, kept):
    _database("all.db", 10, labeled=True)
    forces = [tools._get_row_force_marker(row) for row in connect("all.db").select()]
    result = tools._filter_highest_force_bins("all.db", "filtered.db", excluded)
    expected = sorted(np.argsort(forces)[:kept])
    assert _numbers(result) == expected


def test_force_filter_input_is_validated(workdir):
    _database("plain.db", 5)
    for value in (3, -1, "many", 1.5):
        with pytest.raises(ValueError, match="must be 0, 1, or 2"):
            tools._filter_highest_force_bins("plain.db", "out.db", value)
    with pytest.raises(ValueError, match="requires force markers"):
        tools._filter_highest_force_bins("plain.db", "out.db", 1)


def test_test_set_covers_all_force_bins():
    scored = [(float(i), i) for i in range(50)]
    picked = tools._pick_test_ids_from_force_bins(scored, 10, random.Random(0))
    assert len(picked["selected_ids"]) == 10
    assert sorted(i // 10 for i in picked["selected_ids"]) == [0, 0, 1, 1, 2, 2, 3, 3, 4, 4]
    with pytest.raises(ValueError, match="only 50"):
        tools._pick_test_ids_from_force_bins(scored, 51, random.Random(0))


def test_low_energy_selection(workdir):
    database = connect("relaxed.db")
    for i, energy in enumerate([3.0, 1.0, 2.0, 5.0, 4.0, 0.0]):
        database.write(Atoms("H"), data={"number": i, "phase2_relaxed_energy": energy})
    tools._select_low_energy_db("relaxed.db", "low.db", fraction=1 / 3, min_count=1)
    assert _numbers("low.db") == [1, 5]
    tools._select_low_energy_db("relaxed.db", "low.db", fraction=1 / 3, min_count=4)
    assert _numbers("low.db") == [0, 1, 2, 5]


@pytest.mark.parametrize("constraints", [{"fix_atoms": [0]}, {"fix_atoms": [-0.1, 0.1]}, {"fix_atoms_z_range": [-0.1, 0.1]}])
def test_relaxation_with_the_model(training_parameters, fake_mace, constraints):
    connect("start.db").write(Atoms("H2", positions=[[0, 0, 0], [0, 0, 0.9]]))
    Path("x.model").touch()
    parameters = training_parameters(mace_args={"device": "cpu"})
    parameters["calculator"]["constraints"] = constraints
    tools._relax_db_with_model(parameters, "start.db", "x.model", "end.db", fmax=0.01, steps=200)
    row = connect("end.db").get(id=1)
    np.testing.assert_allclose(row.positions[0], 0, atol=1e-10)
    assert row.positions[1, 2] != pytest.approx(0.9, abs=1e-3)
    assert row.data["phase2_relaxed_fmax"] < 0.01 and row.data["phase2_source_row_id"] == 1


def test_model_errors(training_parameters, fake_mace):
    _database("labeled.db", 4, labeled=True)
    Path("x.model").touch()
    metrics = tools._evaluate_model_on_labeled_db(training_parameters(), "x.model", "labeled.db")
    assert metrics["energy_rmse_mev_per_atom"] == pytest.approx(10.0)
    assert metrics["force_rmse_mev_per_a"] == pytest.approx(0.0, abs=1e-6)
    assert metrics["n_structures"] == 4 and metrics["n_atoms"] == 8


# Complete runs

def test_one_shot_training(training_parameters, fake_mace):
    _database("fps.db", 10)
    training.run_training_pipeline(training_parameters(test_set_size=3), "fps.db")
    test, train = _numbers("db_labeled_test.db"), _numbers("db_labeled.db")
    assert len(test) == 3 and sorted(test + train) == list(range(10))
    assert len(read("mace_dataset_train.extxyz", ":")) == 7
    args = json.loads(Path("train_args.json").read_text())
    assert args["test_file"].endswith("mace_dataset_test.extxyz")


def test_one_shot_without_labelling_and_training(training_parameters):
    _database("db_labeled.db", 5, labeled=True)
    training.run_training_pipeline(training_parameters(do_labeling=False, do_training=False), "fps.db")
    assert len(read("mace_dataset_train.extxyz", ":")) == 5
    assert not Path("train_args.json").exists()


def test_loop_stops_when_the_targets_are_reached(training_parameters, fake_mace):
    _database("fps.db", 75)
    parameters = training_parameters(loop_activate=True, test_set_size=5)
    training.run_training_pipeline(parameters, "fps.db")
    state = json.loads(Path("training_state.json").read_text())
    assert state["status"] == "converged" and state["round_index"] == 2
    assert state["history"][0]["test_rmse"]["energy_rmse_mev_per_atom"] == pytest.approx(10.0)
    assert Path("phase1.model").exists() and Path("latest.model").exists()
    test = set(_numbers("db_labeled_test.db"))
    train = _numbers("training_round_001/db_labeled_cumulative_001.db")
    assert len(train) == 60 and not test & set(train)


def test_loop_uses_the_whole_pool_when_targets_are_missed(training_parameters, fake_mace):
    _database("fps.db", 75)
    parameters = training_parameters(loop_activate=True, test_set_size=5, rmse_energy_target=1.0)
    training.run_training_pipeline(parameters, "fps.db")
    state = json.loads(Path("training_state.json").read_text())
    assert state["status"] == "exhausted"
    assert [entry["fps_count"] for entry in state["history"]] == [60, 10]
    assert connect("training_round_002/db_labeled_cumulative_002.db").count() == 70


def _external(training_parameters, name):
    _database(name, 30, labeled=True)
    Path("supporting/calc.py").unlink()  # the reference calculator must not be needed
    training.run_training_pipeline(training_parameters(
        loop_activate=True, test_set_size=5, loop_use_external_labeled_db=True, external_labeled_db=name), "fps.db")
    return _numbers("db_labeled_test.db"), _numbers("training_round_001/db_labeled_cumulative_001.db")


@pytest.mark.parametrize("name", ["labels.db", "db_labeled_global.db"])
def test_loop_with_labels_from_an_earlier_run(training_parameters, fake_mace, name):
    test, train = _external(training_parameters, name)
    assert len(test) == 5
    assert sorted(test + train) == list(range(30))


def test_repeated_test_structures_are_not_used_for_training(training_parameters, fake_mace):
    _database("labels.db", 30, labeled=True)
    test, train = _external(training_parameters, "labels.db")  # writes the same 30 structures again
    assert len(test) == 5
    assert not set(test) & set(train)


def test_labels_of_a_normal_run_with_its_test_set(training_parameters, fake_mace):
    """Start again with the labels and the test set of a run that labelled its own structures."""
    _database("fps.db", 75)
    training.run_training_pipeline(training_parameters(loop_activate=True, test_set_size=5), "fps.db")
    test = _numbers("db_labeled_test.db")
    Path("training_state.json").unlink()
    shutil.rmtree("training_round_001")
    Path("supporting/calc.py").unlink()
    training.run_training_pipeline(training_parameters(
        loop_activate=True, test_set_size=5, loop_use_external_labeled_db=True), "fps.db")
    assert _numbers("db_labeled_test.db") == test
    train = _numbers("training_round_001/db_labeled_cumulative_001.db")
    assert len(train) == 60 and not set(test) & set(train)
    for atoms in read("training_round_001/mace_dataset_train.extxyz", ":"):
        assert "REF_energy" in atoms.info


def test_phase_2(training_parameters, fake_mace, monkeypatch):
    fps = ModuleType("gensec.fps_selection")
    fps.select_structures_fps = lambda frames, n_select: list(range(n_select))
    monkeypatch.setitem(sys.modules, "gensec.fps_selection", fps)
    _database("fps.db", 20)
    parameters = training_parameters(
        loop_activate=True, test_set_size=5, phase2_activate=True, phase2_low_energy_min=6, phase2_fps_n_select=4)
    training.run_training_pipeline(parameters, "fps.db")
    state = json.loads(Path("training_state.json").read_text())
    assert state["phase2"]["status"] == "completed"
    assert Path("final.model").exists()
    assert connect("training_relax/db_relax_all.db").count() == 20
    assert connect("training_relax/db_relax_lowE.db").count() == 7
    assert connect("training_relax/db_labeled_augmented.db").count() == 15 + 4


def test_bad_training_input(training_parameters):
    _database("fps.db", 3)
    with pytest.raises(ValueError, match="No training block"):
        training.run_training_pipeline({}, "fps.db")
    with pytest.raises(ValueError, match="only 3 entries"):
        training.run_training_pipeline(training_parameters(test_set_size=5), "fps.db")
    with pytest.raises(ValueError, match="labeled DB not found"):
        training.run_training_pipeline(training_parameters(do_labeling=False), "fps.db")


def test_training_after_generation(training_parameters, fake_mace):
    parameters = training_parameters()
    parameters["mic"] = {"activate": True, "pbc": [[8, 0, 0], [0, 8, 0], [0, 0, 30]]}
    Protocol().run(parameters)
    assert connect("db_labeled.db").count() == 3
    assert len(read("mace_dataset_train.extxyz", ":")) == 3 and Path("train_args.json").exists()
