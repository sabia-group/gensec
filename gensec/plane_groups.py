"""Random molecular layers with plane-group symmetry.

A layer is built from one molecule (the asymmetric unit): the molecule is put
at a random fractional position in a random cell of the right lattice system,
and the symmetry operations of the chosen plane group generate the other
molecules of the cell. The cell is then scaled to the smallest size at which
no two molecules overlap, and enlarged by a random area factor.

The operations are those of the 17 plane groups (International Tables for
Crystallography, Vol. A), written as fractional-coordinate maps
x' = W x + t. On a surface the in-plane operations act on the 3D molecule as
rotations about the surface normal and as mirror or glide planes normal to the
surface, so the same tables serve flat-lying and upright molecules.

Mirror and glide operations turn a chiral molecule into its enantiomer, so for
enantiopure chiral molecules only p1, p2, p3, p4 and p6 are allowed.
"""

import numpy as np
from ase import Atoms
from ase.data.vdw_alvarez import vdw_radii

_I = ((1, 0), (0, 1))
_2 = ((-1, 0), (0, -1))
_MX = ((-1, 0), (0, 1))   # x -> -x
_MY = ((1, 0), (0, -1))   # y -> -y
_R4 = ((0, -1), (1, 0))   # (x, y) -> (-y, x)
_R4I = ((0, 1), (-1, 0))  # (x, y) -> (y, -x)
_D = ((0, 1), (1, 0))     # (x, y) -> (y, x)
_DI = ((0, -1), (-1, 0))  # (x, y) -> (-y, -x)
# hexagonal axes (gamma = 120 degrees)
_R3 = ((0, -1), (1, -1))    # (x, y) -> (-y, x - y)
_R3I = ((-1, 1), (-1, 0))   # (x, y) -> (-x + y, -x)
_R6 = ((1, -1), (1, 0))     # (x, y) -> (x - y, x)
_R6I = ((0, 1), (-1, 1))    # (x, y) -> (y, -x + y)
_H_M1 = ((0, -1), (-1, 0))  # (x, y) -> (-y, -x)
_H_M2 = ((-1, 1), (0, 1))   # (x, y) -> (-x + y, y)
_H_M3 = ((1, 0), (1, -1))   # (x, y) -> (x, x - y)
_H_M4 = ((0, 1), (1, 0))    # (x, y) -> (y, x)
_H_M5 = ((1, -1), (0, -1))  # (x, y) -> (x - y, -y)
_H_M6 = ((-1, 0), (-1, 1))  # (x, y) -> (-x, -x + y)

_O = (0.0, 0.0)
_H = 0.5

PLANE_GROUPS = {
    "p1": ("oblique", False, [(_I, _O)]),
    "p2": ("oblique", False, [(_I, _O), (_2, _O)]),
    "pm": ("rectangular", False, [(_I, _O), (_MX, _O)]),
    "pg": ("rectangular", False, [(_I, _O), (_MX, (0.0, _H))]),
    "cm": ("rectangular", True, [(_I, _O), (_MX, _O)]),
    "p2mm": ("rectangular", False, [(_I, _O), (_2, _O), (_MX, _O), (_MY, _O)]),
    "p2mg": ("rectangular", False, [(_I, _O), (_2, _O), (_MX, (_H, 0.0)), (_MY, (_H, 0.0))]),
    "p2gg": ("rectangular", False, [(_I, _O), (_2, _O), (_MX, (_H, _H)), (_MY, (_H, _H))]),
    "c2mm": ("rectangular", True, [(_I, _O), (_2, _O), (_MX, _O), (_MY, _O)]),
    "p4": ("square", False, [(_I, _O), (_2, _O), (_R4, _O), (_R4I, _O)]),
    "p4mm": ("square", False, [(_I, _O), (_2, _O), (_R4, _O), (_R4I, _O),
                               (_MX, _O), (_MY, _O), (_D, _O), (_DI, _O)]),
    "p4gm": ("square", False, [(_I, _O), (_2, _O), (_R4, _O), (_R4I, _O),
                               (_MX, (_H, _H)), (_MY, (_H, _H)), (_D, (_H, _H)), (_DI, (_H, _H))]),
    "p3": ("hexagonal", False, [(_I, _O), (_R3, _O), (_R3I, _O)]),
    "p3m1": ("hexagonal", False, [(_I, _O), (_R3, _O), (_R3I, _O), (_H_M1, _O), (_H_M2, _O), (_H_M3, _O)]),
    "p31m": ("hexagonal", False, [(_I, _O), (_R3, _O), (_R3I, _O), (_H_M4, _O), (_H_M5, _O), (_H_M6, _O)]),
    "p6": ("hexagonal", False, [(_I, _O), (_R3, _O), (_R3I, _O), (_2, _O), (_R6I, _O), (_R6, _O)]),
    "p6mm": ("hexagonal", False, [(_I, _O), (_R3, _O), (_R3I, _O), (_2, _O), (_R6I, _O), (_R6, _O),
                                  (_H_M1, _O), (_H_M2, _O), (_H_M3, _O), (_H_M4, _O), (_H_M5, _O), (_H_M6, _O)]),
}

PROPER_GROUPS = ("p1", "p2", "p3", "p4", "p6")

# Most organic monolayers are p1, p2, pg or p2gg, so these are drawn more often by default.
DEFAULT_WEIGHTS = {name: 1.0 for name in PLANE_GROUPS}
DEFAULT_WEIGHTS.update({"p1": 4.0, "p2": 4.0, "pg": 4.0, "p2gg": 4.0})


def group_operations(name):
    """Return the symmetry operations of a plane group as (W, t) arrays.

    Centred groups (cm, c2mm) include the (1/2, 1/2) centring translation, so
    the operations fill the conventional rectangular cell.
    """
    system, centred, ops = PLANE_GROUPS[name]
    out = [(np.array(W, dtype=float), np.array(t, dtype=float)) for W, t in ops]
    if centred:
        out += [(W, t + 0.5) for W, t in out]
    return out


def is_improper(W):
    """True for mirror and glide operations (determinant -1)."""
    return np.linalg.det(np.asarray(W, dtype=float)) < 0


def allowed_groups(chiral, groups="all"):
    """Plane groups allowed for a molecule.

    Args:
        chiral (bool): The molecule is chiral and enantiopure.
        groups: "all" or a list of group names.
    """
    names = list(PLANE_GROUPS) if groups == "all" else list(groups)
    unknown = [g for g in names if g not in PLANE_GROUPS]
    if unknown:
        raise ValueError(f"Unknown plane groups: {unknown}.")
    if chiral:
        names = [g for g in names if g in PROPER_GROUPS]
    if not names:
        raise ValueError("No plane group left: a chiral molecule needs one of p1, p2, p3, p4, p6.")
    return names


def is_chiral(mol, tol=0.1, n_angles=72):
    """Decide whether a rigid molecule differs from its mirror image.

    Both the molecule and its mirror image are put in their principal-axes
    frames. The mirror image is then compared with the molecule under the
    proper axis sign changes (and, for a symmetric top, rotations about the
    unique axis), matching atoms of the same element by the Hungarian
    algorithm. The molecule is achiral if some match has an RMSD below tol (A).
    """
    from scipy.optimize import linear_sum_assignment

    def frame(positions, masses):
        com = (masses[:, None] * positions).sum(axis=0) / masses.sum()
        rel = positions - com
        inertia = np.einsum("i,ij,ik->jk", masses, rel, rel)
        evals, evecs = np.linalg.eigh(inertia)
        if np.linalg.det(evecs) < 0:
            evecs[:, 2] *= -1
        return rel @ evecs, evals

    numbers = mol.get_atomic_numbers()
    masses = mol.get_masses()
    if len(mol) < 4:
        return False
    a, evals = frame(mol.positions, masses)
    mirrored = mol.positions * np.array([-1.0, 1.0, 1.0])
    b, _ = frame(mirrored, masses)

    scale = max(evals.max(), 1e-12)
    degenerate_axis = None
    if abs(evals[0] - evals[1]) / scale < 1e-3:
        degenerate_axis = 2
    elif abs(evals[1] - evals[2]) / scale < 1e-3:
        degenerate_axis = 0
    angles = np.linspace(0, 2 * np.pi, n_angles, endpoint=False) if degenerate_axis is not None else [0.0]

    signs = [(1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)]
    for sign in signs:
        b_s = b * np.array(sign, dtype=float)
        for angle in angles:
            if degenerate_axis is None:
                b_r = b_s
            else:
                c, s = np.cos(angle), np.sin(angle)
                i, j = [k for k in range(3) if k != degenerate_axis]
                rot = np.eye(3)
                rot[i, i], rot[i, j], rot[j, i], rot[j, j] = c, -s, s, c
                b_r = b_s @ rot.T
            sq = 0.0
            for z in np.unique(numbers):
                m = numbers == z
                cost = ((a[m][:, None, :] - b_r[m][None, :, :]) ** 2).sum(axis=-1)
                r, c_ = linear_sum_assignment(cost)
                sq += cost[r, c_].sum()
            if np.sqrt(sq / len(mol)) < tol:
                return False
    return True


def lattice_shape(system, rng, min_angle=np.radians(20), max_angle=np.pi / 2, ratio_range=2.0):
    """Draw unit-length-scaled in-plane lattice vectors for a lattice system.

    |a| = 1 and |b| = r, with r log-uniform in [1/ratio_range, ratio_range]
    for oblique and rectangular lattices; the angle is drawn in
    [min_angle, max_angle] for oblique lattices and fixed otherwise.
    """
    if system in ("oblique", "rectangular"):
        ratio = np.exp(rng.uniform(-np.log(ratio_range), np.log(ratio_range)))
    else:
        ratio = 1.0
    gamma = {"oblique": None, "rectangular": np.pi / 2, "square": np.pi / 2,
             "hexagonal": 2 * np.pi / 3}[system]
    if gamma is None:
        gamma = rng.uniform(min_angle, max_angle)
    a = np.array([1.0, 0.0])
    b = ratio * np.array([np.cos(gamma), np.sin(gamma)])
    return a, b


def _cartesian_operation(W, a, b):
    """3x3 Cartesian matrix of a fractional 2D operation; z is unchanged."""
    C = np.column_stack([a, b])
    W_cart = C @ W @ np.linalg.inv(C)
    out = np.eye(3)
    out[:2, :2] = W_cart
    return out


def build_layer(mol, group, a, b, frac_position, z_cell_length=100.0):
    """Place the symmetry copies of mol in the cell spanned by a and b.

    Args:
        mol (ase.Atoms): The oriented molecule (asymmetric unit).
        group (str): Plane group name.
        a, b (array of 2): In-plane lattice vectors in A.
        frac_position (array of 2): Fractional in-plane position of mol's COM.

    Returns:
        ase.Atoms with one molecule per operation, molecule after molecule, the
        cell set and periodic boundaries on.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    com = mol.get_center_of_mass()
    rel = mol.positions - com
    C = np.column_stack([a, b])
    layer = Atoms(cell=[[a[0], a[1], 0.0], [b[0], b[1], 0.0], [0.0, 0.0, z_cell_length]], pbc=True)
    for W, t in group_operations(group):
        R = _cartesian_operation(W, a, b)
        frac = (W @ np.asarray(frac_position, dtype=float) + t) % 1.0
        new_com = np.array([*(C @ frac), com[2]])
        copy = mol.copy()
        copy.positions = rel @ R.T + new_com
        layer += copy
    layer.set_constraint()
    return layer


def layer_is_clash_free(layer, molecule_size, vdw_array=vdw_radii, n_images=2):
    """True if no atom overlaps an atom of another molecule or of any image.

    Two atoms overlap when their distance is below the sum of their vdW
    radii. Atoms of the same molecule in the same cell are not compared.
    """
    pos = layer.positions
    radii = vdw_array[layer.get_atomic_numbers()]
    min_sq = np.add.outer(radii, radii) ** 2
    mol_index = np.arange(len(layer)) // molecule_size
    same = mol_index[:, None] == mol_index[None, :]
    diff = pos[:, None, :] - pos[None, :, :]
    a, b = layer.cell[0], layer.cell[1]
    for n in range(-n_images, n_images + 1):
        for m in range(-n_images, n_images + 1):
            dist_sq = ((diff - (n * a + m * b)) ** 2).sum(axis=-1)
            clash = dist_sq < min_sq
            if n == 0 and m == 0:
                clash &= ~same
            if clash.any():
                return False
    return True


def plane_group_cell(mol,
                     groups="all",
                     weights=None,
                     chiral=None,
                     area_factor=(1.0, 1.3),
                     min_angle=np.radians(20),
                     max_angle=np.pi / 2,
                     ratio_range=2.0,
                     max_tries=50,
                     z_cell_length=100.0,
                     vdw_array=vdw_radii,
                     max_area_ratio=1.5,
                     reference_area=None,
                     special_positions=False,
                     special_probability=0.5,
                     symmetry_tolerance=0.1,
                     rng=None):
    """Draw a random symmetric layer cell for one molecule.

    Each try draws a plane group (by weight, from the allowed ones), a cell
    shape for its lattice system, and a fractional position for the molecule,
    then builds the layer and finds by bisection the smallest scale at which
    it is clash-free (s_min). Arrangements whose tightest area per molecule
    is more than max_area_ratio times reference_area are rejected: a molecule
    on a general position close to a mirror line or rotation axis only fits
    in a very dilute cell. The cell is then scaled to s_min * sqrt(f) with f
    uniform in area_factor, so the area is f times the tightest clash-free
    area of that drawn arrangement, and kept if it is still clash-free.

    By default molecules are placed on general positions. In groups with
    mirror lines (pm, cm, p2mm, p2mg, c2mm, p4mm, p3m1, p31m, p6mm) dense
    layers usually need the molecule on the mirror, so these groups are then
    rarely accepted. With special_positions, each try instead puts the
    molecule on a special position (a rotation point or a mirror line of the
    group) with probability special_probability, turning the molecule so that
    its own symmetry matches the site (see orient_for_site); this overrides
    the sampled orientation except for the freedom the site leaves. If the
    molecule lacks the symmetry, the try falls back to a general position.

    Args:
        mol (ase.Atoms): The oriented molecule.
        groups: "all" or a list of plane group names to draw from.
        weights (dict): Relative weights by group name (default DEFAULT_WEIGHTS).
        chiral (bool): Restrict to proper groups; detected with is_chiral if None.
        area_factor (two floats >= 1): Range of the area factor f.
        min_angle, max_angle (float): Angle range for oblique cells (radians).
        ratio_range (float): |b| / |a| is drawn log-uniform in [1/ratio_range, ratio_range].
        max_tries (int): Number of draws before giving up.
        max_area_ratio (float): Largest accepted tightest area per molecule,
            as a multiple of reference_area.
        reference_area (float): Close-packed one-molecule area; computed with
            the default unit cell finder grid search if None.
        special_positions (bool): Also try special positions.
        special_probability (float): Chance per try of a special position.
        symmetry_tolerance (float): Tolerance (A) for the molecule's symmetry.
        z_cell_length (float): Length of the third cell vector.
        vdw_array (np.ndarray): vdW radii indexed by atomic number.
        rng (np.random.Generator): Random number generator.

    Returns:
        (layer, info): layer is an ase.Atoms with Z molecules and the cell set;
        info holds "plane_group", "n_molecules_cell", "area_factor",
        "area_per_molecule_ratio" (final area per molecule / reference_area)
        and "special_position" (True if the molecule sits on a special site).

    Raises:
        ValueError: If no clash-free layer is found in max_tries draws.
    """
    if rng is None:
        rng = np.random.default_rng()
    if chiral is None:
        chiral = is_chiral(mol)
    names = allowed_groups(chiral, groups)
    w = weights or DEFAULT_WEIGHTS
    p = np.array([float(w.get(g, 1.0)) for g in names])
    p = p / p.sum()
    f_min, f_max = float(area_factor[0]), float(area_factor[1])

    if reference_area is None:
        from gensec.unit_cell_finder import create_dimer, find_optimal_second_vector
        dimer, s1 = create_dimer(mol, np.array([1.0, 0.0, 0.0]), vdw_array)
        reference_area = find_optimal_second_vector(
            mol, dimer, s1, min_angle=min_angle, max_angle=max_angle, vdw_array=vdw_array)[3]

    symmetry = molecule_symmetry(mol, symmetry_tolerance) if special_positions else None

    pos = mol.positions - mol.get_center_of_mass()
    extent = 2 * np.linalg.norm(pos[:, :2], axis=1).max() + 2 * vdw_array[mol.get_atomic_numbers()].max()

    for _ in range(max_tries):
        group = names[rng.choice(len(names), p=p)]
        system = PLANE_GROUPS[group][0]
        a1, b1 = lattice_shape(system, rng, min_angle, max_angle, ratio_range)
        frac = rng.uniform(0.0, 1.0, size=2)
        unit = mol
        builder = build_layer
        on_site = False
        if special_positions and rng.uniform() < special_probability:
            site = _special_site(group, rng)
            if site is not None:
                oriented = orient_for_site(mol, site[1], a1, b1, rng, symmetry, symmetry_tolerance)
                if oriented is not None:
                    unit, frac, builder, on_site = oriented, site[0], build_layer_from_site, True

        def free(scale):
            return layer_is_clash_free(builder(unit, group, scale * a1, scale * b1, frac, z_cell_length),
                                       len(mol), vdw_array)

        hi = extent * 0.5
        for _ in range(12):
            if free(hi):
                break
            hi *= 1.5
        else:
            continue
        lo = 0.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if free(mid):
                hi = mid
            else:
                lo = mid
            if hi - lo < 1e-3:
                break
        n_cell = len(builder(unit, group, a1, b1, frac, z_cell_length)) // len(mol)
        tight_area = hi ** 2 * abs(a1[0] * b1[1] - a1[1] * b1[0])
        if tight_area / n_cell > max_area_ratio * reference_area:
            continue
        f = rng.uniform(f_min, f_max)
        scale = hi * np.sqrt(f)
        layer = builder(unit, group, scale * a1, scale * b1, frac, z_cell_length)
        if layer_is_clash_free(layer, len(mol), vdw_array):
            info = {"plane_group": group, "n_molecules_cell": n_cell, "area_factor": float(f),
                    "area_per_molecule_ratio": float(f * tight_area / n_cell / reference_area),
                    "special_position": on_site}
            layer.info.update(info)
            return layer, info

    raise ValueError(f"No clash-free plane-group layer found in {max_tries} tries.")


# ---------------------------------------------------------------------------
# Special positions
# ---------------------------------------------------------------------------

def _unit(v):
    n = np.linalg.norm(v)
    return v / n if n > 1e-8 else None


def _maps_onto_itself(rel, numbers, R, tol):
    """True if R maps the molecule (COM-centred positions) onto itself."""
    from scipy.spatial import cKDTree

    moved = rel @ R.T
    for z in np.unique(numbers):
        m = numbers == z
        dist, _ = cKDTree(rel[m]).query(moved[m])
        if dist.max() > tol:
            return False
    return True


def _rotation(axis, angle):
    """Rotation matrix about a unit axis (Rodrigues)."""
    axis = np.asarray(axis, dtype=float)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def _mirror(normal):
    normal = np.asarray(normal, dtype=float)
    return np.eye(3) - 2 * np.outer(normal, normal)


def molecule_symmetry(mol, tol=0.1):
    """Find the rotation axes and mirror planes of a rigid molecule.

    Candidate directions are the principal axes, the directions from the
    centre of mass to each atom and to the midpoint of each pair of atoms of
    the same element, and the difference vectors of such pairs. A candidate
    is kept when the operation maps every atom to within tol (A) of an atom of
    the same element.

    Returns:
        dict with "axes": {n: [unit vectors]} for proper rotations by 360/n
        degrees (n = 2, 3, 4, 6), and "mirrors": [unit normals].
    """
    numbers = mol.get_atomic_numbers()
    rel = mol.positions - mol.get_center_of_mass()
    _, evecs = np.linalg.eigh(np.einsum("i,ij,ik->jk", mol.get_masses(), rel, rel))
    candidates = [evecs[:, k] for k in range(3)]
    candidates += [rel[i] for i in range(len(mol))]
    for z in np.unique(numbers):
        idx = np.flatnonzero(numbers == z)
        for p in range(len(idx)):
            for q in range(p + 1, len(idx)):
                i, j = idx[p], idx[q]
                candidates.append(rel[i] + rel[j])
                candidates.append(rel[i] - rel[j])
    directions = []
    for c in candidates:
        u = _unit(c)
        if u is None:
            continue
        if all(abs(u @ d) < 0.9995 for d in directions):
            directions.append(u)

    axes = {n: [] for n in (2, 3, 4, 6)}
    mirrors = []
    for u in directions:
        for n in (2, 3, 4, 6):
            if _maps_onto_itself(rel, numbers, _rotation(u, 2 * np.pi / n), tol):
                axes[n].append(u)
        if _maps_onto_itself(rel, numbers, _mirror(u), tol):
            mirrors.append(u)
    return {"axes": axes, "mirrors": mirrors}


def _fixed_points(W, t, rng):
    """A random fractional point fixed by x -> W x + t (mod 1), or None.

    Rotations fix isolated points, mirrors fix lines (a random point on the
    line is returned), glides fix nothing.
    """
    A = W - np.eye(2)
    options = []
    for n1 in (-1, 0, 1):
        for n2 in (-1, 0, 1):
            rhs = -(t + np.array([n1, n2]))
            x, *_ = np.linalg.lstsq(A, rhs, rcond=None)
            if np.allclose(A @ x, rhs, atol=1e-8):
                options.append(x)
    if not options:
        return None
    x = options[rng.integers(len(options))]
    if np.linalg.matrix_rank(A) == 1:
        # mirror: add a random step along the line
        _, _, vt = np.linalg.svd(A)
        x = x + rng.uniform(-1.0, 1.0) * vt[-1] * 3.0
    return x % 1.0


def _same_frac(x, y, tol=1e-6):
    d = (np.asarray(x) - np.asarray(y) + 0.5) % 1.0 - 0.5
    return np.all(np.abs(d) < tol)


def site_stabilizer(group, x):
    """Operations of the group that leave the fractional point x in place."""
    return [(W, t) for W, t in group_operations(group) if _same_frac(W @ x + t, x)]


def orient_for_site(mol, site_ops, a, b, rng, symmetry=None, tol=0.1):
    """Turn mol so that it is invariant under the site operations.

    Args:
        mol (ase.Atoms): The molecule.
        site_ops: Stabilizer operations (W, t) of the site.
        a, b: In-plane lattice vectors (any scale).
        symmetry: Result of molecule_symmetry (computed if None).

    Returns:
        A rotated copy of mol (COM unchanged), or None if the molecule does
        not have the symmetry the site needs.

    The site's rotations act about the surface normal (z), and its mirrors
    are vertical planes. An n-fold site needs an n-fold molecular axis turned
    along z, with a free rotation about z when the site has no mirror. A
    mirror site needs a molecular mirror plane turned to the site's plane,
    with a free rotation about the plane's normal when the site has no
    rotation. Sites with both need an axis and a mirror plane containing it.
    """
    if symmetry is None:
        symmetry = molecule_symmetry(mol, tol)
    R_site = [_cartesian_operation(W, a, b) for W, _ in site_ops]
    proper = [R for R in R_site if np.linalg.det(R) > 0 and not np.allclose(R, np.eye(3))]
    improper = [R for R in R_site if np.linalg.det(R) < 0]
    order = 1 + len(proper)  # rotations about z form a cyclic group of this order
    site_normals = []
    for R in improper:
        w, v = np.linalg.eigh(R)  # mirror: eigenvalue -1 along the normal
        site_normals.append(v[:, np.argmin(w)])

    com = mol.get_center_of_mass()
    rel = mol.positions - com
    numbers = mol.get_atomic_numbers()
    z = np.array([0.0, 0.0, 1.0])

    def rotation_taking(u, v):
        """Proper rotation taking unit vector u to unit vector v."""
        c = np.clip(u @ v, -1.0, 1.0)
        axis = np.cross(u, v)
        if np.linalg.norm(axis) < 1e-8:
            if c > 0:
                return np.eye(3)
            perp = _unit(np.cross(u, [1.0, 0.0, 0.0])) if abs(u[0]) < 0.9 else _unit(np.cross(u, [0.0, 1.0, 0.0]))
            return _rotation(perp, np.pi)
        return _rotation(_unit(axis), np.arccos(c))

    def candidates():
        if order > 1:
            axes = list(symmetry["axes"].get(order, []))
            rng.shuffle(axes)
            for u in axes:
                for sign in rng.permutation([1, -1]):
                    Q = rotation_taking(sign * u, z)
                    if not site_normals:
                        yield _rotation(z, rng.uniform(0, 2 * np.pi)) @ Q
                        continue
                    target = site_normals[0]
                    normals = [Q @ m for m in symmetry["mirrors"] if abs(m @ u) < 1e-3]
                    rng.shuffle(normals)
                    for m in normals:
                        phi = np.arctan2(target[1], target[0]) - np.arctan2(m[1], m[0])
                        yield _rotation(z, phi) @ Q
        else:
            target = site_normals[0]
            mirrors = list(symmetry["mirrors"])
            rng.shuffle(mirrors)
            for m in mirrors:
                Q = rotation_taking(m, target)
                yield _rotation(target, rng.uniform(0, 2 * np.pi)) @ Q

    for Q in candidates():
        oriented = rel @ Q.T
        if all(_maps_onto_itself(oriented, numbers, R, tol) for R in R_site):
            out = mol.copy()
            out.positions = oriented + com
            return out
    return None


def _special_site(group, rng):
    """Draw a special position: (fractional point, stabilizer ops), or None."""
    ops = [(W, t) for W, t in group_operations(group) if not np.allclose(W, np.eye(2))]
    if not ops:
        return None
    for k in rng.permutation(len(ops)):
        x = _fixed_points(*ops[k], rng)
        if x is not None:
            return x, site_stabilizer(group, x)
    return None


def build_layer_from_site(mol, group, a, b, frac_position, z_cell_length=100.0):
    """Like build_layer, but one copy per distinct position (for special sites)."""
    layer = build_layer(mol, group, a, b, frac_position, z_cell_length)
    n = len(mol)
    keep, seen = [], []
    C = np.column_stack([a, b])
    for k in range(len(layer) // n):
        com = layer[k * n:(k + 1) * n].get_center_of_mass()[:2]
        frac = np.linalg.solve(C, com)
        if not any(_same_frac(frac, s, 1e-5) for s in seen):
            seen.append(frac)
            keep.extend(range(k * n, (k + 1) * n))
    return layer[keep]
