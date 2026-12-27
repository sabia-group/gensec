"""Clash checks and the fixed frame."""
import numpy as np
import pytest
from ase import Atoms
from ase.io import read

from gensec.check_input import Check_input
from gensec.modules import (
    all_right, clashes_with_fixed_frame, internal_clashes, intramolecular_clashes, merge_together,
    return_inf, run_with_timeout_decorator, z_min_max_clashes,
)
from gensec.structure import Fixed_frame, Structure


@pytest.fixture
def build(workdir, make_parameters):
    def _build(**changes):
        parameters = Check_input(make_parameters(**changes))
        return Structure(parameters), Fixed_frame(parameters)
    return _build


def test_internal_clash_is_a_changed_bond(build):
    structure, _ = build()
    assert not internal_clashes(structure)
    molecule = structure.molecules[0]
    molecule.set_distance(1, 2, 0.6)  # the two H atoms of water now count as bonded
    assert internal_clashes(structure)


@pytest.mark.parametrize("gap, clash", [(1.0, True), (4.0, False)])
def test_two_molecules(build, gap, clash):
    structure, frame = build(number_of_replicas=2)
    structure.molecules[1].translate([0, 0, gap])
    assert bool(intramolecular_clashes(structure)) is clash
    assert all_right(structure, frame) is not clash


@pytest.mark.parametrize("height, clash", [(1.0, True), (4.0, False)])
def test_molecule_and_fixed_frame(build, slab_frame, height, clash):
    structure, frame = build(fixed_frame=slab_frame)
    structure.molecules[0].translate([0, 0, height - structure.molecules[0].positions[:, 2].min()])
    assert bool(clashes_with_fixed_frame(structure, frame)) is clash
    assert all_right(structure, frame) is not clash


@pytest.mark.parametrize("limits, clash", [([-1, 1], False), ([0, 1], True), ([-1, 0], True)])
def test_z_min_max(build, limits, clash):
    structure, frame = build(configuration={"z_min_max": limits})  # water spans z = -0.48 to 0.12
    assert bool(z_min_max_clashes(structure)) is clash
    assert all_right(structure, frame) is not clash


def test_fixed_frame_top_is_moved_to_zero(build, slab_frame):
    _, frame = build(fixed_frame=slab_frame)
    assert frame.get_len() == 9
    assert frame.fixed_frame.positions[:, 2].max() == pytest.approx(0)
    given = Atoms("Cu2", positions=[[0, 0, 3], [0, 0, 5]], cell=[4, 4, 20], pbc=True)
    frame = Fixed_frame({}, given)
    assert frame.mic is True
    np.testing.assert_allclose(frame.fixed_frame.positions[:, 2], [-2, 0])


def test_mic_sets_the_cell_on_molecules_and_frame(build, slab_frame):
    cell = [[8, 0, 0], [0, 8, 0], [0, 0, 30]]
    structure, frame = build(fixed_frame=slab_frame, mic={"activate": True, "pbc": cell})
    for atoms in (structure.atoms, structure.molecules[0], frame.fixed_frame):
        np.testing.assert_allclose(atoms.cell[:], cell)
        assert atoms.pbc.all()


def test_merge_puts_molecules_before_the_frame(build, slab_frame):
    structure, frame = build(number_of_replicas=2, fixed_frame=slab_frame)
    merged = merge_together(structure, frame)
    water = read("molecule.xyz").get_chemical_symbols()
    assert merged.get_chemical_symbols() == 2 * water + ["Cu"] * 9
    assert structure.atoms_object_visual(frame) == merged


def test_frame_positions_are_taken_from_the_joined_atoms(build, slab_frame):
    structure, frame = build(fixed_frame=slab_frame)
    merged = merge_together(structure, frame)
    merged.translate([1, 2, 3])
    frame.set_fixed_frame_positions(structure, merged)
    np.testing.assert_allclose(frame.fixed_frame.positions, merged.positions[3:])


def test_timeout_uses_the_backup_function():
    import time

    assert run_with_timeout_decorator(lambda: 3.0, return_inf, timeout=5) == 3.0
    assert run_with_timeout_decorator(lambda: time.sleep(5), return_inf, timeout=0.2) == np.inf
