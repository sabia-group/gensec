import ase.db
import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule
from ase.calculators.singlepoint import SinglePointCalculator

from gensec.check_input import _check_duplicates
from gensec.duplicates import (
    DuplicateFilter,
    cluster_relaxed,
    descriptor_distance,
    structure_descriptor,
)


class PairDescriptor:
    """Cheap stand-in for a MACE calculator: per-atom sums of exp(-r)."""

    def get_descriptors(self, atoms, invariants_only=True):
        distances = atoms.get_all_distances(mic=any(atoms.pbc))
        np.fill_diagonal(distances, np.inf)
        return np.stack([np.exp(-distances).sum(axis=1), np.exp(-distances / 3).sum(axis=1)], axis=1)


SETTINGS = {"model": "fake", "distance_threshold": 1e-3, "energy_threshold": 1e-4}


def _layer(shift=0.0, spacing=6.0):
    atoms = molecule("C6H6")
    atoms.cell = [[spacing, 0, 0], [0, spacing + shift, 0], [0, 0, 20]]
    atoms.pbc = [True, True, False]
    return atoms


def test_descriptor_is_invariant_to_translation():
    calc = PairDescriptor()
    base = structure_descriptor(calc, _layer())
    moved = _layer()
    moved.translate([1.0, 2.0, 0.0])
    moved.wrap()
    assert descriptor_distance(base, structure_descriptor(calc, moved)) < 1e-10
    assert descriptor_distance(base, structure_descriptor(calc, _layer(shift=-1.5))) > 1e-3


def test_descriptor_uses_only_molecule_atoms():
    calc = PairDescriptor()
    mol = _layer()
    frame = Atoms("Ar", positions=[[0, 0, -3]], cell=mol.cell, pbc=mol.pbc)
    desc = structure_descriptor(calc, mol + frame, n_mol_atoms=len(mol))
    assert desc["numbers"] == [1, 6]


def test_different_compositions_are_never_duplicates():
    calc = PairDescriptor()
    a = structure_descriptor(calc, molecule("C6H6"))
    b = structure_descriptor(calc, molecule("H2O"))
    assert descriptor_distance(a, b) == np.inf


def test_filter_rejects_duplicates_stored_in_database(tmp_path):
    db = ase.db.connect(str(tmp_path / "db_generated_visual.db"))
    dup = DuplicateFilter(SETTINGS, descriptor_calculator=PairDescriptor())

    first = _layer()
    desc = dup.describe(first, len(first))
    dup.sync(db)
    assert not dup.is_duplicate(desc)
    db.write(first, data=dup.row_data(desc, len(first)))

    dup.sync(db)
    copy = _layer()
    copy.translate([0.5, 0.5, 0.0])
    copy.wrap()
    assert dup.is_duplicate(dup.describe(copy, len(copy)))
    assert not dup.is_duplicate(dup.describe(_layer(shift=-1.5), len(copy)))


def test_filter_ignores_descriptors_from_other_models(tmp_path):
    db = ase.db.connect(str(tmp_path / "db.db"))
    other = DuplicateFilter({**SETTINGS, "model": "other"}, descriptor_calculator=PairDescriptor())
    atoms = _layer()
    db.write(atoms, data=other.row_data(other.describe(atoms, len(atoms)), len(atoms)))

    dup = DuplicateFilter(SETTINGS, descriptor_calculator=PairDescriptor())
    dup.sync(db)
    assert dup.known == []


def _with_energy(atoms, energy):
    atoms = atoms.copy()
    atoms.calc = SinglePointCalculator(atoms, energy=energy)
    return atoms


def test_cluster_relaxed_keeps_lowest_energy_per_group(tmp_path):
    relaxed = ase.db.connect(str(tmp_path / "db_relaxed.db"))
    natoms = len(_layer())
    moved = _layer()
    moved.translate([0.3, 0.0, 0.0])
    moved.wrap()
    relaxed.write(_with_energy(_layer(), -1.0 * natoms))                        # group A
    relaxed.write(_with_energy(moved, -1.00001 * natoms))                       # group A, lower
    relaxed.write(_with_energy(_layer(shift=-1.5), -0.9 * natoms))              # group B
    relaxed.write(_with_energy(_layer(), -0.95 * natoms))                       # same geometry, other energy

    out = tmp_path / "db_relaxed_unique.db"
    clusters = cluster_relaxed(
        SETTINGS,
        relaxed_db_path=str(tmp_path / "db_relaxed.db"),
        out_db_path=str(out),
        generated_db_path=None,
        descriptor_calculator=PairDescriptor(),
    )

    assert [c["row_id"] for c in clusters] == [2, 4, 3]
    assert clusters[0]["members"] == [2, 1]
    rows = list(ase.db.connect(str(out)).select())
    assert [row.cluster_size for row in rows] == [2, 1, 1]
    assert [row.relaxed_row_id for row in rows] == [2, 4, 3]


def test_check_duplicates_defaults_and_validation():
    params = {"configuration": {}, "duplicates": {"activate": True}}
    _check_duplicates(params)
    assert params["duplicates"]["model"] == "mace_mp:small"
    assert params["duplicates"]["distance_threshold"] == 1e-3
    assert params["duplicates"]["relaxed_distance_threshold"] == 1e-2
    assert params["duplicates"]["energy_threshold"] == 1e-3

    with pytest.raises(ValueError, match="Unknown duplicates"):
        _check_duplicates({"configuration": {}, "duplicates": {"activate": True, "treshold": 1}})
    with pytest.raises(ValueError, match="check_forces"):
        _check_duplicates({"configuration": {}, "duplicates": {"activate": True, "model": "calculator"}})


def test_mace_descriptors_find_translated_copy_and_supercell():
    mace_calculators = pytest.importorskip("mace.calculators")
    try:
        calc = mace_calculators.mace_mp(model="small", device="cpu", default_dtype="float64")
    except Exception as error:  # model download can fail offline
        pytest.skip(f"MACE model not available: {error}")
    base = structure_descriptor(calc, _layer())
    moved = _layer()
    moved.translate([1.0, 2.0, 0.0])
    moved.wrap()
    assert descriptor_distance(base, structure_descriptor(calc, moved)) < 1e-6
    assert descriptor_distance(base, structure_descriptor(calc, _layer().repeat((2, 1, 1)))) < 1e-6
    assert descriptor_distance(base, structure_descriptor(calc, _layer(shift=-1.5))) > 1e-3
