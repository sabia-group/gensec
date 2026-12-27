"""Matching the film cell to the substrate cell."""
import numpy as np
import pytest
from ase import Atoms
from ase.io import write

from gensec.check_input import Check_input
from gensec.supercell_finder import (
    Supercell_finder, _stretch_only_scores, generate_supercell_points, get_supercells, inv2,
    rotate_vectors_to_align, svd2,
)
from gensec.structure import Structure


# Helper functions

def test_supercells_have_the_right_area_and_vectors():
    cell = np.array([[2.0, 0.0], [1.0, 2.0]])
    area, vectors = get_supercells(2, 2, cell)
    filled = area > 0
    np.testing.assert_allclose(area[filled], np.linalg.det(vectors[filled]))
    assert area[0, 2, 0, 3] == pytest.approx(4.0)  # m = (1, 0; 0, 1)
    np.testing.assert_allclose(vectors[0, 2, 0, 3], cell)


@pytest.mark.parametrize("v1, v2", [((1, 0), (0, 1)), ((2, 1), (-1, 3)), ((3, 0), (1, 2)), ((2, -1), (1, 4))])
def test_supercell_holds_one_point_per_unit_cell(v1, v2):
    points = generate_supercell_points(v1, v2)
    assert len(points) == abs(np.linalg.det([v1, v2])).round()
    # No two points are the same up to a supercell vector.
    fractional = points @ np.linalg.inv([v1, v2])
    assert len({tuple(np.round(f % 1, 6) % 1) for f in fractional}) == len(points)


def test_collinear_supercell_vectors_are_refused():
    with pytest.raises(ValueError, match="collinear"):
        generate_supercell_points((1, 2), (2, 4))


def test_small_matrix_helpers_agree_with_numpy():
    matrices = np.random.default_rng(0).normal(size=(20, 2, 2))
    np.testing.assert_allclose(inv2(matrices), np.linalg.inv(matrices))
    U, S, V = svd2(matrices)
    np.testing.assert_allclose(S, np.linalg.svd(matrices, compute_uv=False), atol=1e-6)
    np.testing.assert_allclose(np.einsum("nij,nj,njk->nik", U, S, V), matrices, atol=1e-6)


@pytest.mark.parametrize("v1, v2", [((1, 1), (-1, 1)), ((0, 2), (-3, 1)), ((-1, 0.5), (-1, -3))])
def test_first_vector_is_rotated_onto_x(v1, v2):
    R = rotate_vectors_to_align(np.array(v1, float), np.array(v2, float))
    np.testing.assert_allclose(R @ R.T, np.eye(2), atol=1e-12)
    assert np.linalg.det(R) == pytest.approx(1)
    assert (R @ v1)[1] == pytest.approx(0, abs=1e-12) and (R @ v1)[0] > 0


def test_compressed_candidates_are_excluded():
    scores = _stretch_only_scores(np.array([1.0, 2.0]), np.array([[1.1, 0.9], [1.2, 1.0]]))
    assert list(scores) == [np.inf, 2.0]


# The finder

@pytest.fixture
def finder(workdir, make_parameters):
    """Film: one H2 in a rectangular cell. Substrate: one Cu in a square cell."""
    def _build(film=5.0, substrate=2.5, **settings):
        film_a, film_b = np.broadcast_to(film, 2)
        write("film.xyz", Atoms("H2", positions=[[0, 0, 3], [0.74, 0, 3]], cell=[film_a, film_b, 30], pbc=True), format="extxyz")
        write("substrate.xyz", Atoms("Cu", positions=[[0, 0, 7]], cell=[substrate, substrate, 30], pbc=True), format="extxyz")
        defaults = {"activate": True, "unit_cell_method": "inputfile", "z_cell_length": 30, "max_attempts": 20,
                    "m_range": {"type": "given_range", "max_range_s": [4, 4], "max_range_f": [2, 2]}}
        return Supercell_finder(Check_input(make_parameters(
            geometry={"filename": "film.xyz"}, supercell_finder={**defaults, **settings},
            fixed_frame={"activate": True, "filename": "substrate.xyz", "format": "extxyz", "is_unit_cell": True})))
    return _build


def _areas(finder):
    """Areas per film molecule and per substrate atom in the final cell."""
    area = np.linalg.det(finder.cell[:2, :2])
    return area / (len(finder.F_atoms) / 2), area / len(finder.S_atoms)


def test_commensurate_cells_match_without_strain(finder):
    result = finder()
    result.run()
    assert result.works
    np.testing.assert_allclose(result.Sigma_final, [1, 1], atol=1e-6)
    assert result.lambda_min == pytest.approx(0, abs=1e-6)
    assert _areas(result) == pytest.approx((25.0, 6.25))
    assert len(result.joined_atoms) == len(result.F_atoms) + len(result.S_atoms)
    assert result.cell[0, 1] == pytest.approx(0) and result.cell[2, 2] == 30
    # The substrate is not distorted: its atoms stay 2.5 A apart, also across the boundary.
    distances = result.S_atoms.get_all_distances(mic=True) + 100 * np.eye(len(result.S_atoms))
    assert distances.min() == pytest.approx(2.5)
    assert result.S_atoms.positions[:, 2].max() == pytest.approx(0)  # top of the substrate


def test_film_is_stretched_and_never_compressed(finder):
    result = finder(film=[4.9, 4.7])
    result.run()
    assert np.all(result.Sigma_final >= 1 - 1e-9)
    film, substrate = _areas(result)
    assert substrate == pytest.approx(6.25)  # only the film changes
    assert film == pytest.approx(4.9 * 4.7 * np.prod(result.Sigma_final))
    assert abs(1 - film / (4.9 * 4.7)) < 0.12
    # The cell is stretched, but the molecules stay rigid.
    for i in range(0, len(result.F_atoms), 2):
        assert result.F_atoms.get_distance(i, i + 1) == pytest.approx(0.74)


@pytest.mark.parametrize("stretch", [1.0, 1.02])
@pytest.mark.parametrize("noise", [0, 1e-15])
def test_svd_with_equal_singular_values(stretch, noise):
    """The rotation must be right, also when rounding makes the two values differ a little."""
    rng = np.random.default_rng(0)
    for angle in rng.uniform(0, 2 * np.pi, 50):
        rotation = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        matrix = stretch * rotation + noise * rng.normal(size=(2, 2))
        U, S, V = svd2(matrix)
        np.testing.assert_allclose(U @ np.diag(S) @ V, matrix, atol=1e-10)
        np.testing.assert_allclose(U @ V, rotation, atol=1e-10)
        if stretch == 1:
            assert np.isfinite(_stretch_only_scores(np.zeros(1), S)).all()


@pytest.mark.parametrize("film", [5.0, 4.8])
def test_film_with_equal_stretches_keeps_its_shape(finder, film):
    result = finder(film=film)
    result.run()
    assert np.isfinite(result.F_atoms.positions).all()
    n = len(result.F_geo)
    np.testing.assert_allclose(
        result.F_atoms[:n].get_all_distances(), result.F_geo.get_all_distances(), atol=1e-8)


@pytest.mark.parametrize("film", [
    pytest.param([4.9, 4.7], id="aligned"),
    pytest.param([4.1, 4.4], id="rotated", marks=pytest.mark.xfail(
        strict=True, raises=AssertionError, reason="known bug: the clash check uses the molecules before the film is rotated")),
])
def test_checked_molecules_are_the_stored_film(finder, film):
    """The clash check must see the same molecules that are written to the database."""
    result = finder(film=film)
    result.run()
    checked = Structure(result.parameters, result).atoms_object()
    shift = checked.positions - result.F_atoms.positions
    shift -= shift[0]
    fractional = shift @ np.linalg.inv(result.cell)
    np.testing.assert_allclose((fractional - np.round(fractional)) @ result.cell, 0, atol=1e-6)


def test_no_match_raises(finder):
    with pytest.raises(ValueError, match="No supercell found"):
        finder(film=5.0, substrate=4.1, max_area_diff=1e-6,
               m_range={"type": "given_range", "max_range_s": [1, 1], "max_range_f": [1, 1]}).run()


def test_max_atoms_skips_larger_cells(finder):
    """The limit is dropped on the last attempt, so it needs enough attempts."""
    settings = {"film": [4.3, 4.6], "max_area_diff": 0.3}
    free, limited = finder(**settings), finder(**settings, max_atoms=20)
    free.run()
    limited.run()
    assert free.works and len(free.joined_atoms) > 20
    assert limited.works and len(limited.joined_atoms) <= 20
    assert limited.attempts > free.attempts


@pytest.mark.parametrize("film, substrate, expected", [
    (5.0, 2.5, {"S": (6, 6), "F": (3, 3)}),   # the substrate vector is shorter: max_s sets the range
    (2.5, 5.0, {"S": (2, 2), "F": (4, 4)}),   # the film vector is shorter: max_f sets the range
])
def test_search_range_from_maximum(finder, film, substrate, expected):
    result = finder(film=film, substrate=substrate, m_range={"type": "max", "max_s": 6, "max_f": 4})
    assert (result.max_range_S_1, result.max_range_S_2) == expected["S"]
    assert (result.max_range_F_1, result.max_range_F_2) == expected["F"]


def test_unknown_settings_are_refused(finder):
    with pytest.raises(NotImplementedError, match="m_range"):
        finder(m_range={"type": "other"})
    with pytest.raises(NotImplementedError, match="Unit cell method"):
        finder(unit_cell_method="other")


def test_run_needs_unit_cells(finder):
    parameters = finder().parameters
    with pytest.raises(ValueError, match="Unit cells not set"):
        Supercell_finder(parameters, set_unit_cells=False).run()
