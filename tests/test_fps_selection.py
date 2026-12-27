"""Farthest point selection of the generated structures."""
import importlib
import sys
from types import ModuleType

import numpy as np
import pytest
from ase import Atoms
from ase.db import connect


@pytest.fixture
def fps(monkeypatch):
    """The module with stand-ins for its optional packages.

    The descriptor is the bond length, and the selection takes the farthest point.
    """
    class FPS:
        def __init__(self, n_to_select, initialize):
            self.n, self.first = n_to_select, initialize

        def fit(self, X):
            chosen = [int(self.first)]
            while len(chosen) < self.n:
                distances = np.linalg.norm(X[:, None] - X[chosen][None], axis=-1).min(axis=1)
                chosen.append(int(np.argmax(distances)))
            self.selected_idx_ = np.array(chosen)

    packages = {"featomic": {"SoapPowerSpectrum": None}, "metatensor": {}, "skmatter": {}}
    for name, content in packages.items():
        module = ModuleType(name)
        module.__dict__.update(content)
        monkeypatch.setitem(sys.modules, name, module)
    sys.modules["skmatter"].sample_selection = ModuleType("sample_selection")
    sys.modules["skmatter"].sample_selection.FPS = FPS
    monkeypatch.delitem(sys.modules, "gensec.fps_selection", raising=False)
    module = importlib.import_module("gensec.fps_selection")
    monkeypatch.setattr(module, "compute_structural_features",
                        lambda frames: np.array([[atoms.get_distance(0, 1)] for atoms in frames]))
    yield module
    sys.modules.pop("gensec.fps_selection", None)


def _database(lengths):
    for length in lengths:
        connect("db_generated_visual.db").write(Atoms("H2", positions=[[0, 0, 0], [length, 0, 0]]))


def _lengths(name="db_generated_fps.db"):
    return [row.toatoms().get_distance(0, 1) for row in connect(name).select()]


def test_most_different_structures_are_selected(workdir, fps):
    _database([1.0, 1.01, 3.0, 1.02, 2.0])
    assert fps.run_fps_selection({"fps_selection": {"n_select": 3}}) == "db_generated_fps.db"
    assert _lengths() == pytest.approx([3.0, 1.0, 2.0])


def test_all_structures_are_kept_and_ordered_by_default(workdir, fps):
    _database([1.0, 3.0, 2.0])
    for _ in range(2):  # a second run replaces the output
        fps.run_fps_selection({"fps_selection": {}})
        assert sorted(_lengths()) == pytest.approx([1.0, 2.0, 3.0])


def test_bad_input(workdir, fps):
    _database([1.0])
    with pytest.raises(ValueError, match="positive"):
        fps.run_fps_selection({"fps_selection": {"n_select": 0}})
    with pytest.raises(ValueError, match="Unsupported"):
        fps.run_fps_selection({"fps_selection": {"n_select": "some"}})
    with pytest.raises(ValueError, match="different files"):
        fps.run_fps_selection({"fps_selection": {}}, "a.db", "./a.db")
    assert fps.select_structures_fps([]) == []


def test_selection_runs_after_generation(workdir, fps, make_parameters, slab_frame):
    from gensec.protocols import Protocol

    Protocol().run(make_parameters(success=4, fixed_frame=slab_frame, fps_selection={"activate": True, "n_select": 2}))
    assert connect("db_generated_fps.db").count() == 2


def test_soap_descriptors():
    """The real descriptors: they do not depend on the orientation, but on the bond length."""
    for package in ("featomic", "metatensor", "skmatter"):
        pytest.importorskip(package)
    from gensec.fps_selection import compute_structural_features, select_structures_fps

    frames = [Atoms("H2", positions=[[0, 0, 0], v]) for v in ([1, 0, 0], [0, 1, 0], [1.6, 0, 0])]
    X = np.asarray(compute_structural_features(frames))
    np.testing.assert_allclose(X[0], X[1], atol=1e-8)
    assert np.linalg.norm(X[0] - X[2]) > 1e-3
    assert 2 in select_structures_fps(frames, 2)
