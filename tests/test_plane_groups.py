import numpy as np
import pytest
from ase import Atoms
from ase.build import molecule

from gensec.check_input import _check_plane_groups
from gensec.plane_groups import (
    PLANE_GROUPS,
    PROPER_GROUPS,
    allowed_groups,
    build_layer,
    group_operations,
    is_chiral,
    is_improper,
    layer_is_clash_free,
    plane_group_cell,
)


def _key(W, t):
    return tuple(np.round(W).astype(int).ravel()), tuple(np.round(np.asarray(t) % 1.0, 6) % 1.0)


@pytest.mark.parametrize("name", sorted(PLANE_GROUPS))
def test_operations_form_a_group(name):
    ops = group_operations(name)
    keys = {_key(W, t) for W, t in ops}
    assert len(keys) == len(ops)
    for W1, t1 in ops:
        for W2, t2 in ops:
            assert _key(W1 @ W2, W1 @ t2 + t1) in keys


def test_group_orders():
    orders = {name: len(group_operations(name)) for name in PLANE_GROUPS}
    assert orders == {"p1": 1, "p2": 2, "pm": 2, "pg": 2, "cm": 4, "p2mm": 4, "p2mg": 4, "p2gg": 4,
                      "c2mm": 8, "p4": 4, "p4mm": 8, "p4gm": 8, "p3": 3, "p3m1": 6, "p31m": 6,
                      "p6": 6, "p6mm": 12}


def test_proper_groups_have_no_mirrors():
    for name in PLANE_GROUPS:
        has_mirror = any(is_improper(W) for W, _ in group_operations(name))
        assert has_mirror == (name not in PROPER_GROUPS)


def test_cartesian_operations_keep_molecules_rigid():
    mol = molecule("CH3CH2OH")
    mol.rotate(25, "x")
    a = np.array([7.0, 0.0])
    b = 7.0 * np.array([np.cos(2 * np.pi / 3), np.sin(2 * np.pi / 3)])
    layer = build_layer(mol, "p6mm", a, b, [0.31, 0.17])
    n = len(mol)
    reference = np.sort(mol.get_all_distances().ravel())
    for k in range(len(layer) // n):
        copy = layer[k * n:(k + 1) * n]
        assert np.allclose(np.sort(copy.get_all_distances().ravel()), reference)
        assert np.isclose(copy.get_center_of_mass()[2], mol.get_center_of_mass()[2])


def _chiral_molecule():
    return Atoms("CHFClBr", positions=[[0, 0, 0], [0, 0, 1.09], [1.35, 0, -0.45],
                                         [-0.88, 1.5, -0.6], [-0.9, -1.6, -0.65]])


def test_chirality_detection():
    assert not is_chiral(molecule("C6H6"))
    assert not is_chiral(molecule("CH3CH2OH"))
    chiral = _chiral_molecule()
    assert is_chiral(chiral)
    mirror = chiral.copy()
    mirror.positions[:, 0] *= -1
    assert is_chiral(mirror)


def test_chiral_molecules_only_get_proper_groups():
    assert sorted(allowed_groups(True)) == sorted(PROPER_GROUPS)
    assert len(allowed_groups(False)) == 17
    with pytest.raises(ValueError, match="chiral"):
        allowed_groups(True, ["pm", "pg"])
    rng = np.random.default_rng(0)
    for _ in range(10):
        _, info = plane_group_cell(_chiral_molecule(), rng=rng, max_tries=200)
        assert info["plane_group"] in PROPER_GROUPS


@pytest.mark.parametrize("group", ["p1", "p2", "pg", "p2gg", "p3", "p4", "p6"])
def test_generated_layers_are_clash_free_and_dense_enough(group):
    mol = molecule("C6H6")
    mol.rotate(30, "x")
    rng = np.random.default_rng(1)
    layer, info = plane_group_cell(mol, groups=[group], chiral=False, max_tries=300, rng=rng)
    assert info["plane_group"] == group
    assert len(layer) == len(mol) * info["n_molecules_cell"] == len(mol) * len(group_operations(group))
    assert layer_is_clash_free(layer, len(mol))
    assert info["area_per_molecule_ratio"] <= 1.5 * 1.3 + 1e-9
    assert layer.info["plane_group"] == group


def test_clash_detection_between_copies():
    mol = molecule("C6H6")
    layer = build_layer(mol, "p2", [3.0, 0.0], [0.0, 3.0], [0.1, 0.1])
    assert not layer_is_clash_free(layer, len(mol))


def _params(**plane_groups):
    return {"number_of_replicas": 1,
            "unit_cell_finder": {"random_lattice": {"activate": False},
                                 "plane_groups": {"activate": True, **plane_groups}}}


def test_check_plane_groups_defaults_and_validation():
    params = _params()
    _check_plane_groups(params)
    settings = params["unit_cell_finder"]["plane_groups"]
    assert settings["groups"] == "all" and settings["chirality"] == "auto"
    assert settings["area_factor"] == [1.0, 1.3] and settings["max_area_ratio"] == 1.5

    with pytest.raises(ValueError, match="groups"):
        _check_plane_groups(_params(groups=["p7"]))
    with pytest.raises(ValueError, match="chirality"):
        _check_plane_groups(_params(chirality="left"))
    with pytest.raises(ValueError, match="Unknown"):
        _check_plane_groups(_params(group="p1"))
    both = _params()
    both["unit_cell_finder"]["random_lattice"]["activate"] = True
    with pytest.raises(ValueError, match="cannot both"):
        _check_plane_groups(both)
    replicas = _params()
    replicas["number_of_replicas"] = 2
    with pytest.raises(ValueError, match="number_of_replicas"):
        _check_plane_groups(replicas)


# --- special positions -------------------------------------------------------

from gensec.plane_groups import molecule_symmetry, orient_for_site, site_stabilizer, _maps_onto_itself, _cartesian_operation


@pytest.mark.parametrize("name, axes, mirrors", [
    ("C6H6", {2: 7, 3: 1, 4: 0, 6: 1}, 7),
    ("C2H4", {2: 3, 3: 0, 4: 0, 6: 0}, 3),
    ("NH3", {2: 0, 3: 1, 4: 0, 6: 0}, 3),
    ("CH3CH2OH", {2: 0, 3: 0, 4: 0, 6: 0}, 1),
])
def test_molecule_symmetry_finds_point_group_elements(name, axes, mirrors):
    mol = molecule(name)
    mol.rotate(37, "x")
    mol.rotate(11, "y")
    sym = molecule_symmetry(mol)
    assert {n: len(v) for n, v in sym["axes"].items()} == axes
    assert len(sym["mirrors"]) == mirrors


@pytest.mark.parametrize("group, site", [("p6mm", (0.0, 0.0)), ("p2mm", (0.5, 0.0)), ("pm", (0.0, 0.3)),
                                         ("p3", (1 / 3, 2 / 3)), ("p2", (0.5, 0.5))])
def test_orient_for_site_makes_molecule_invariant(group, site):
    mol = molecule("C6H6")
    mol.rotate(40, "x")
    a, b = {"p6mm": ([1, 0], [-0.5, np.sqrt(3) / 2]), "p3": ([1, 0], [-0.5, np.sqrt(3) / 2])}.get(
        group, ([1, 0], [0, 1.3]))
    a, b = np.array(a, float), np.array(b, float)
    ops = site_stabilizer(group, np.array(site))
    assert len(ops) > 1
    oriented = orient_for_site(mol, ops, a, b, np.random.default_rng(0))
    assert oriented is not None
    rel = oriented.positions - oriented.get_center_of_mass()
    for W, _ in ops:
        assert _maps_onto_itself(rel, oriented.numbers, _cartesian_operation(W, a, b), 0.1)


def test_orient_for_site_refuses_missing_symmetry():
    mol = molecule("CH3CH2OH")  # only one mirror plane
    ops = site_stabilizer("p2", np.array([0.0, 0.0]))
    assert orient_for_site(mol, ops, np.array([1.0, 0]), np.array([0, 1.0]), np.random.default_rng(0)) is None


@pytest.mark.parametrize("group", ["pm", "p2mm", "c2mm", "p4mm", "p3m1", "p31m", "p6mm"])
def test_special_positions_make_mirror_groups_dense(group):
    mol = molecule("C6H6")
    mol.rotate(30, "x")
    rng = np.random.default_rng(3)
    layer, info = plane_group_cell(mol, groups=[group], chiral=False, special_positions=True,
                                   special_probability=1.0, max_tries=100, rng=rng)
    assert info["special_position"]
    assert layer_is_clash_free(layer, len(mol))
    assert info["n_molecules_cell"] < len(group_operations(group))
    assert len(layer) == info["n_molecules_cell"] * len(mol)


def test_special_positions_option_validation():
    params = _params(special_positions=True)
    _check_plane_groups(params)
    assert params["unit_cell_finder"]["plane_groups"]["special_probability"] == 0.5
    with pytest.raises(ValueError, match="special_probability"):
        _check_plane_groups(_params(special_positions=True, special_probability=2))
