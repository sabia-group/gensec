from pathlib import Path
from random import Random

import numpy as np

import gensec.structure as structure_module
from gensec.check_input import Check_input
from gensec.structure import Structure


def test_uniform_tilt_samples_and_applies_planar_molecule_orientations(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = Random(42)
    monkeypatch.setattr(structure_module, "random", rng.random)
    monkeypatch.setattr(structure_module, "randint", rng.randint)
    molecule = Path(__file__).parent / "supporting" / "molecules" / "MePTCDI.in"
    parameters = Check_input({
        "protocol": {"generate": {"activate": True}},
        "geometry": {"filename": str(molecule), "format": "aims"},
        "configuration": {
            "orientations": {"activate": True, "same": True, "values": "uniform_tilt"},
        },
    })
    structure = Structure(parameters)
    axis_tilts = []
    plane_tilts = []

    for _ in range(900):
        _, conf = structure.create_configuration(parameters)
        axis_tilts.append(np.degrees(np.arccos(np.clip(conf["m0q3"], -1, 1))))
        structure.apply_conf(conf)
        positions = structure.molecules[0].positions
        normal = np.linalg.eigh(np.cov(positions.T))[1][:, 0]
        plane_tilts.append(np.degrees(np.arccos(np.clip(abs(normal[2]), 0, 1))))

    axis_bins = np.histogram(axis_tilts, bins=np.arange(0, 91, 10))[0]
    assert np.all((axis_bins >= 65) & (axis_bins <= 140))
    assert sum(tilt < 10 for tilt in plane_tilts) >= 70


def test_uniform_tilt_respects_same_orientation_for_replicas(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    molecule = Path(__file__).parent / "supporting" / "molecules" / "MePTCDI.in"
    parameters = Check_input({
        "protocol": {"generate": {"activate": True}},
        "geometry": {"filename": str(molecule), "format": "aims"},
        "number_of_replicas": 2,
        "configuration": {
            "orientations": {"activate": True, "same": True, "values": "uniform_tilt"},
            "coms": {"activate": False, "same": False},
        },
    })
    _, conf = Structure(parameters).create_configuration(parameters)
    assert [conf[f"m0q{i}"] for i in range(4)] == [conf[f"m1q{i}"] for i in range(4)]
