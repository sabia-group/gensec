import numpy as np
import ase
from ase.data.vdw_alvarez import vdw_radii
from typing import Optional

'''
Purpose:

Tool used to find unit cells for a given molecule. 
'''

def find_miminum_displacement(mol1: ase.Atoms, mol2: Optional[ase.Atoms] = None, vector: Optional[np.ndarray] = np.array([1, 0, 0]), vdw_array: Optional[np.ndarray] = vdw_radii, displacement_version: Optional[str] = "full") -> float:
    
    
    """
    Finds the smallest displacement (scalar s >= 0) along the direction `vector`
    that must be applied to mol2 so that in the final configuration the distance between
    every atom in mol1 and every atom in mol2 is at least the sum of their vdW radii.
    
    The per-atom vdW radius is determined by looking up the atomic number in the
    provided vdw_radii array.
    
    Parameters:
      mol1 (Atoms): First molecule (fixed).
      mol2 (Atoms): Second molecule (to be translated).
      vector (np.ndarray): A 3-D vector indicating the translation direction.
    
    Returns:
      float: The minimal displacement along the given vector (s, measured along the unit vector)
             required so that no atom pair is overlapping.
    """
    # Normalize the displacement vector
    norm_v = np.linalg.norm(vector)
    if norm_v == 0:
        raise ValueError("Displacement vector must be non-zero.")
    u = vector / norm_v

    if mol2 is None:
        mol2 = mol1.copy()
    
    pos1 = mol1.get_positions()  # shape (N, 3)
    pos2 = mol2.get_positions()  # shape (N, 3)
    
    # Get atomic numbers and corresponding vdW radii for each molecule.
    atomic_nums1 = np.array(mol1.get_atomic_numbers(), dtype=int)
    atomic_nums2 = np.array(mol2.get_atomic_numbers(), dtype=int)
    radii1 = vdw_array[atomic_nums1]  # using atomic numbers as indices
    radii2 = vdw_array[atomic_nums2]
    
    n1 = pos1.shape[0]
    n2 = pos2.shape[0]
    
    s_req_total = 0.0
    
    R_ij = np.add.outer(radii1, radii2)
    d_ij = pos1[:, np.newaxis, :] - pos2[np.newaxis, :, :]
    D_ij = np.einsum('ijk,ijk->ij', d_ij, d_ij)
    B_ij = np.einsum('ijk,k->ij', d_ij, u)
    root_term = B_ij**2 - (D_ij - R_ij**2)

    valid_mask = root_term > 0
    s_ij_p = np.zeros_like(B_ij)
    s_ij_p[valid_mask] = -B_ij[valid_mask] + np.sqrt(root_term[valid_mask])
    s_ij_m = np.zeros_like(B_ij)
    s_ij_m[valid_mask] = -B_ij[valid_mask] - np.sqrt(root_term[valid_mask])
    
    if displacement_version == "full":
        s_req_total = np.max(s_ij_p)  # Ensure positive displacement
        
        return np.maximum(s_req_total, 0.0)
        
    elif displacement_version == "minimum":
        # Only use if you tackle optimal packing. Not really usefull for GenSec
        s_pairs = np.stack([s_ij_m, s_ij_p], axis=-1)
        valid_s_pairs = s_pairs[valid_mask]
        sorted_pairs = valid_s_pairs[np.argsort(valid_s_pairs[:, 0])]
        merged = []
        for start, end in sorted_pairs:
            if not merged:
                merged.append([start, end])
            else:
                _, prev_end = merged[-1]
                if start <= prev_end:
                    merged[-1][1] = max(prev_end, end)
                else:
                    merged.append([start, end])
        for start, end in merged:
            if s_req_total < start:
                return s_req_total
            s_req_total = max(s_req_total, end)
        return s_req_total  # Ensure positive displacement
    else:
        raise ValueError(f"Unknown version: {displacement_version}. Use 'full' or 'minimum'.")


def create_dimer(mol, vector=np.array([1, 0, 0]), vdw_array=vdw_radii, displacement_version="full"):
    """
    Creates a dimer by translating a copy of `mol` along `vector` 
    by the minimal safe displacement.
    
    Parameters:
      mol (ase.Atoms): The original molecule.
      vector (np.ndarray): The direction for the translation (default is x-axis).
      vdw_array (np.ndarray): Array of vdW radii indexed by atomic number.
      
    Returns:
      dimer (ase.Atoms): Combined atom object with the original and translated molecule.
      s1 (float): The displacement magnitude along `vector`.
    """
    s1 = find_miminum_displacement(mol, mol, vector, vdw_array, displacement_version)
    mol_copy = mol.copy()
    unit_vector = vector / np.linalg.norm(vector)
    mol_copy.translate(s1 * unit_vector)
    dimer = mol + mol_copy
    return dimer, s1

def find_optimal_second_vector(mol, dimer1, s1, min_angle=np.radians(20), max_angle=np.pi/2, n_steps=36, safety_stepsize = np.radians(1), vdw_array=vdw_radii, displacement_version="full"):
    """
    Uses a fixed grid search to find the optimal second translation vector.
    
    The candidate vectors lie in the upper half of the xy-plane and are defined as:
         v(θ) = [cos(θ), sin(θ), 0].
    For each candidate, the displacement s2 is computed using `find_miminum_displacement`
    so that the area
         A = s1 * s2 * sin(θ)
    is minimized.
    
    Parameters:
      dimer (ase.Atoms): Combined two-molecule object.
      s1 (float): Displacement from creating the dimer (along x-axis).
      min_angle (float): Minimum allowed angle in radians (default 15°).
      max_angle (float): Maximum allowed angle in radians (default 90°).
      n_steps (int): Number of angles to test.
      vdw_array (np.ndarray): Array of vdW radii.
      
    Returns:
      T2 (np.ndarray): Optimal translation vector (s2 multiplied by the unit-vector).
      s2 (float): Displacement magnitude along the second vector.
      theta_opt (float): Angle corresponding to T2 in radians.
      area_opt (float): Minimal area spanned by T1 and T2.
    """
    best_area = None
    best_vector = None
    best_theta = None
    best_s2 = None
    thetas = np.linspace(min_angle, max_angle, n_steps)
    pos = dimer1.get_positions()
    T1 = pos[len(mol):].mean(axis=0) - pos[:len(mol)].mean(axis=0)
    back = mol.copy()
    back.translate(-T1)
    dimer1 = back + dimer1          # widen to {mol - T1, mol, mol + T1}
    dimer1_pos = dimer1.get_positions()
    atomic_nums1 = np.array(dimer1.get_atomic_numbers(), dtype=int)
    radii1 = vdw_array[atomic_nums1]
    # The second dimer will have the same atomic numbers as the first.
    radii2 = vdw_array[atomic_nums1]
    
    for theta in thetas:
        v_candidate = np.array([np.cos(theta), np.sin(theta), 0])
        s2_candidate = find_miminum_displacement(mol, dimer1, v_candidate, vdw_array, displacement_version)
        area_candidate = s1 * s2_candidate * np.sin(theta)
        
        dimer2_temp = dimer1.copy()
        dimer2_temp.translate(s2_candidate * v_candidate)
        dimer2_pos = dimer2_temp.get_positions()
        R_ij = np.add.outer(radii1, radii2)
        d_ij = dimer1_pos[:, np.newaxis, :] - dimer2_pos[np.newaxis, :, :]
        D_ij = np.sum(d_ij**2, axis=-1)
        
        if np.all(D_ij >= R_ij**2) and (best_area is None or area_candidate < best_area):
            best_area = area_candidate
            best_theta = theta
            best_s2 = s2_candidate
            best_vector = best_s2 * v_candidate
    
    while best_area is None and theta < np.pi + min_angle:
        theta += safety_stepsize
        v_candidate = np.array([np.cos(theta), np.sin(theta), 0])
        s2_candidate = find_miminum_displacement(mol, dimer1, v_candidate, vdw_array, displacement_version)
        area_candidate = s1 * s2_candidate * np.sin(theta)
        
        dimer2_temp = dimer1.copy()
        dimer2_temp.translate(s2_candidate * v_candidate)
        dimer2_pos = dimer2_temp.get_positions()
        R_ij = np.add.outer(radii1, radii2)
        d_ij = dimer1_pos[:, np.newaxis, :] - dimer2_pos[np.newaxis, :, :]
        D_ij = np.sum(d_ij**2, axis=-1)

        if np.all(D_ij >= R_ij**2) and (best_area is None or area_candidate < best_area):
            best_area = area_candidate
            best_theta = theta
            best_s2 = s2_candidate
            best_vector = best_s2 * v_candidate
    
    if best_area is None:
        raise ValueError("No valid translation vector found.")
		
    return best_vector, best_s2, best_theta, best_area


def Unit_cell_finder(mol,
                    z_cell_length=100,
                    scan_first=False,
                    adaptive=False,
                    min_angle=np.radians(20),
                    max_angle=np.pi/2,
                    # Parameters for grid method:
                    n_steps=36,
                    # Parameters for scanning first vector:
                    first_min_angle= 0,
                    first_max_angle= np.pi/2,
                    first_n_steps= 10,
                    first_select_method="area",
                    # Parameters for adaptive method:
                    n_points=5,
                    tolerance=1e-4,
                    max_iterations=10,
                    seperation_factor=1.0,
                    parameters = None,
                    vdw_array=vdw_radii,
                    displacement_version="full"):
    """
    Constructs a periodic arrangement from a molecule using two translation steps,
    with flexible choice between a grid search or adaptive sampling for the second
    translation vector.
    
    Steps:
      1. Duplicate the molecule along the x‑axis using the minimal safe displacement 
         (T1 = s1 * [1, 0, 0]), forming a dimer.
      2. Replicate the dimer with a second translation.
         When adaptive=False, a fixed grid search is performed in the angle domain 
         [min_angle, 90°] to minimize A = s1 * s2 * sin(θ).
         When adaptive=True, an adaptive sampling procedure is used for the same purpose.
      3. The final structure is the combination of the dimer and its translated copy.
    
    Parameters:
      mol (ase.Atoms): The original molecule.
      adaptive (bool): Flag to choose adaptive sampling; if False, grid search is used.
      min_angle (float): Minimum allowed angle (in radians) for the second translation 
                         vector relative to the x‑axis (default: 15°).
      n_steps (int): Number of angles to test in grid search.
      n_points (int): Number of sample points per iteration for adaptive search.
      tolerance (float): Angle tolerance (in radians) for adaptive search termination.
      max_iterations (int): Maximum iterations for adaptive search.
      vdw_array (np.ndarray): Array of vdW radii.
      
    Returns:
      combined (ase.Atoms): The complete periodic arrangement (4 molecules total).
      T1 (np.ndarray): The first translation vector (along the x‑axis).
      T2 (np.ndarray): The second translation vector.
    """
    if parameters is not None:
        min_angle = np.radians(parameters["unit_cell_finder"]["min_angle"])
        max_angle = np.radians(parameters["unit_cell_finder"]["max_angle"])
        n_steps = parameters["unit_cell_finder"]["n_steps"]
        seperation_factor = parameters["unit_cell_finder"]["seperation_factor"]
        scan_first = parameters["unit_cell_finder"]["scan_first"]["activate"]
        adaptive = parameters["unit_cell_finder"]["adaptive"]["activate"]
        displacement_version = parameters["unit_cell_finder"]["displacement_version"]
        if scan_first:
            first_min_angle = np.radians(parameters["unit_cell_finder"]["scan_first"]["first_min_angle"])
            first_max_angle = np.radians(parameters["unit_cell_finder"]["scan_first"]["first_max_angle"])
            first_n_steps = parameters["unit_cell_finder"]["scan_first"]["first_n_steps"]
            first_select_method = parameters["unit_cell_finder"]["scan_first"]["first_select_method"]
        if adaptive:
            n_points = parameters["unit_cell_finder"]["adaptive"]["n_points"]
            tolerance = parameters["unit_cell_finder"]["adaptive"]["tolerance"]
            max_iterations = parameters["unit_cell_finder"]["adaptive"]["max_iterations"]
        
    
    vdw_array = vdw_radii * seperation_factor

    if parameters is not None:
        plane_groups = parameters["unit_cell_finder"].get("plane_groups", {})
        if plane_groups.get("activate", False):
            from gensec.plane_groups import plane_group_cell
            chirality = plane_groups["chirality"]
            layer, _ = plane_group_cell(
                mol,
                groups=plane_groups["groups"],
                weights=plane_groups.get("weights"),
                chiral=None if chirality == "auto" else chirality == "chiral",
                area_factor=plane_groups["area_factor"],
                min_angle=min_angle,
                max_angle=max_angle,
                ratio_range=plane_groups["ratio_range"],
                max_tries=plane_groups["max_tries"],
                max_area_ratio=plane_groups["max_area_ratio"],
                special_positions=plane_groups["special_positions"],
                special_probability=plane_groups["special_probability"],
                symmetry_tolerance=plane_groups["symmetry_tolerance"],
                z_cell_length=z_cell_length,
                vdw_array=vdw_array,
            )
            return layer, layer.cell[0].copy(), layer.cell[1].copy()

        random_lattice = parameters["unit_cell_finder"].get("random_lattice", {})
        if random_lattice.get("activate", False):
            return random_unit_cell(
                mol,
                min_angle=min_angle,
                max_angle=max_angle,
                area_factor=random_lattice["area_factor"],
                random_first_direction=random_lattice["random_first_direction"],
                max_tries=random_lattice["max_tries"],
                z_cell_length=z_cell_length,
                vdw_array=vdw_array,
                displacement_version=displacement_version,
                n_steps=n_steps,
            )
    
    # TODO: Investigate the performance of different methods. Currently we are only using basic grid search. 
    # While there is an adaptive implementation, it only really makes sense for a fixed first vector. 
    # Alternatively one could again use random search. Sample the first vector uniformly in the range [0, pi]
    # and the scond one in the range first angle + constant + [0, pi/2]. One could then follow up with
    # an addaptive optimisation of the best candidate.
    
    
    def evaluate_first(phi1):
        v1 = np.array([np.cos(phi1), np.sin(phi1), 0])
        dimer, s1 = create_dimer(mol, vector=v1, vdw_array=vdw_array)
        T1 = s1 * v1
        # offset second-vector range by phi1
        sec_min = min_angle + phi1
        sec_max = max_angle + phi1
        if adaptive:
            T2, _, _, _ = find_optimal_second_vector_adaptive(
                mol, dimer, s1,
                min_angle=sec_min, max_angle=sec_max,
                n_points=n_points, tolerance=tolerance,
                max_iterations=max_iterations,
                vdw_array=vdw_array)
        else:
            T2, _, _, _ = find_optimal_second_vector(
                mol, dimer, s1,
                min_angle=sec_min, max_angle=sec_max,
                n_steps=n_steps, vdw_array=vdw_array)
        
        # compute actual area of parallelogram
        area = np.linalg.norm(np.cross(T1, T2))
        return area, T1, T2
 
    if scan_first and first_select_method == "area":
        best = None
        for phi1 in np.linspace(first_min_angle, first_max_angle, first_n_steps):
            try:
                area, T1_candidate, T2_candidate = evaluate_first(phi1)
            except ValueError:
                continue
            if best is None or area < best[0]:
                best = (area, T1_candidate, T2_candidate)
        if best is None:
            raise ValueError("No valid unit cell found when scanning first vector.")
        
        _, T1, T2 = best
        
        # Combine the original dimer and its translated copy.
        mol_with_unit_cell = mol.copy()
        mol_with_unit_cell.cell[0] = T1
        mol_with_unit_cell.cell[1] = T2
        mol_with_unit_cell.cell[2] = np.array([0, 0, z_cell_length])
        mol_with_unit_cell.pbc = True
        
        return mol_with_unit_cell, T1, T2
        
    elif scan_first: # Name "length"
        phi_1 = np.linspace(first_min_angle, first_max_angle, first_n_steps)
        s1_array = np.ones_like(phi_1) * 100
        dimer_array = []
        for i, phi in enumerate(phi_1):
            v1 = np.array([np.cos(phi), np.sin(phi), 0])
            dimer_temp, s1_array[i] = create_dimer(mol, vector=v1, vdw_array=vdw_array, displacement_version = displacement_version)
            dimer_array.append(dimer_temp)
        arg_min_s1 = np.argmin(s1_array)
        dimer, s1, phi1 = dimer_array[arg_min_s1], s1_array[arg_min_s1], phi_1[arg_min_s1]
        T1 = s1 * np.array([np.cos(phi1), np.sin(phi1), 0])
        min_angle = min_angle + phi1
        max_angle = max_angle + phi1
        
    else:
        dimer, s1 = create_dimer(mol, vector=np.array([1, 0, 0]), vdw_array=vdw_array, displacement_version=displacement_version)
        T1 = s1 * np.array([1, 0, 0])
        
    if adaptive:
        T2, _, _, _ = find_optimal_second_vector_adaptive(
        mol, dimer, s1,
        min_angle=min_angle,
        max_angle=max_angle,
        n_points=n_points,
        tolerance=tolerance,
        max_iterations=max_iterations,
        vdw_array=vdw_array,
        displacement_version=displacement_version)
            
    else:
        T2, _, _, _ = find_optimal_second_vector(
        mol, dimer, s1,
        min_angle=min_angle,
        max_angle=max_angle,
        n_steps=n_steps,
        vdw_array=vdw_array,
        displacement_version=displacement_version)

    # Combine the original dimer and its translated copy.
    mol_with_unit_cell = mol.copy()
    mol_with_unit_cell.cell[0] = T1
    mol_with_unit_cell.cell[1] = T2
    mol_with_unit_cell.cell[2] = np.array([0, 0, z_cell_length])
    mol_with_unit_cell.pbc = True
    
    return mol_with_unit_cell, T1, T2


def lattice_is_clash_free(mol, T1, T2, vdw_array=vdw_radii, n_images=2):
    """
    Checks that a molecule does not overlap with its periodic images.

    All images mol + n*T1 + m*T2 with |n|, |m| <= n_images (except n = m = 0)
    are compared with the molecule. Two atoms overlap when their distance is
    smaller than the sum of their vdW radii.

    Parameters:
      mol (ase.Atoms): The molecule in the cell.
      T1, T2 (np.ndarray): In-plane lattice vectors.
      vdw_array (np.ndarray): vdW radii indexed by atomic number.
      n_images (int): How many images to check along each lattice vector.

    Returns:
      bool: True if no atom of the molecule overlaps with any image.
    """
    pos = mol.get_positions()
    radii = vdw_array[np.array(mol.get_atomic_numbers(), dtype=int)]
    min_dist_sq = np.add.outer(radii, radii) ** 2
    diff = pos[:, np.newaxis, :] - pos[np.newaxis, :, :]
    for n in range(-n_images, n_images + 1):
        for m in range(-n_images, n_images + 1):
            if n == 0 and m == 0:
                continue
            shift = n * np.asarray(T1) + m * np.asarray(T2)
            dist_sq = np.sum((diff - shift) ** 2, axis=-1)
            if np.any(dist_sq < min_dist_sq):
                return False
    return True


def _second_vector_displacement(mol, T1, v2, vdw_array, displacement_version):
    """Smallest step along v2 that clears the row {mol - T1, mol, mol + T1}."""
    row = mol.copy()
    for sign in (-1, 1):
        image = mol.copy()
        image.translate(sign * np.asarray(T1))
        row += image
    return find_miminum_displacement(mol, row, v2, vdw_array, displacement_version)


def random_unit_cell(mol,
                     min_angle=np.radians(20),
                     max_angle=np.pi / 2,
                     area_factor=(1.0, 1.3),
                     random_first_direction=True,
                     max_tries=50,
                     z_cell_length=100,
                     vdw_array=vdw_radii,
                     displacement_version="full",
                     reference_area=None,
                     n_steps=36,
                     rng=None):
    """
    Draws a random one-molecule unit cell instead of the closest packing.

    The cell is built in four steps:
      1. The direction of the first vector is drawn uniformly in [0, pi)
         (or kept along x when random_first_direction is False), and the
         angle between the two vectors uniformly in [min_angle, max_angle].
      2. A target area A = f * A_ref is drawn with f uniform in area_factor.
         A_ref is the close-packed area that the default grid search finds
         (T1 along x, best angle in [min_angle, max_angle]), so f is a density
         ratio relative to the usual Unit_cell_finder result.
      3. The close-packed area A_dir for the two drawn directions is found
         from the smallest clash-free steps along both vectors. If A < A_dir,
         these directions cannot reach the target density and new ones are
         drawn. Otherwise the extra area is split at random: |T1| grows by
         (A / A_dir)**u with u uniform in [0, 1], and |T2| takes the rest.
      4. The cell is kept only if |T2| still clears the row along T1 and the
         molecule does not overlap with any of its periodic images; otherwise
         new values are drawn. Because tight targets are rejected more often,
         accepted areas lean towards the upper end of area_factor.

    Parameters:
      mol (ase.Atoms): The oriented molecule.
      min_angle, max_angle (float): Range of the angle between T1 and T2 (radians).
      area_factor (sequence of two floats): Range of A / A0, both >= 1.
      random_first_direction (bool): Draw the direction of T1 at random.
      max_tries (int): Number of draws before giving up.
      z_cell_length (float): Length of the third cell vector.
      vdw_array (np.ndarray): vdW radii indexed by atomic number.
      displacement_version (str): Passed to find_miminum_displacement.
      reference_area (float): A_ref; computed with the grid search if None.
      n_steps (int): Grid points for computing A_ref.
      rng (np.random.Generator): Random number generator (default: a new one).

    Returns:
      mol_with_unit_cell (ase.Atoms): The molecule with the drawn cell.
      T1, T2 (np.ndarray): The lattice vectors.

    Raises:
      ValueError: If no clash-free cell is found in max_tries draws.
    """
    if rng is None:
        rng = np.random.default_rng()
    f_min, f_max = float(area_factor[0]), float(area_factor[1])
    if f_min < 1.0 or f_max < f_min:
        raise ValueError("area_factor must be [min, max] with 1 <= min <= max.")

    if reference_area is None:
        dimer, s1_ref = create_dimer(mol, np.array([1.0, 0.0, 0.0]), vdw_array, displacement_version)
        _, _, _, reference_area = find_optimal_second_vector(
            mol, dimer, s1_ref, min_angle=min_angle, max_angle=max_angle,
            n_steps=n_steps, vdw_array=vdw_array, displacement_version=displacement_version)

    for _ in range(max_tries):
        target_area = rng.uniform(f_min, f_max) * reference_area
        phi1 = rng.uniform(0.0, np.pi) if random_first_direction else 0.0
        theta = rng.uniform(min_angle, max_angle)
        v1 = np.array([np.cos(phi1), np.sin(phi1), 0.0])
        v2 = np.array([np.cos(phi1 + theta), np.sin(phi1 + theta), 0.0])

        s1_min = find_miminum_displacement(mol, mol, v1, vdw_array, displacement_version)
        s2_min = _second_vector_displacement(mol, s1_min * v1, v2, vdw_array, displacement_version)
        area_close = s1_min * s2_min * np.sin(theta)
        if area_close <= 0 or target_area < area_close:
            continue

        stretch_1 = (target_area / area_close) ** rng.uniform(0.0, 1.0)
        T1 = stretch_1 * s1_min * v1
        # A longer T1 changes which steps along v2 are free, so recompute.
        s2_free = _second_vector_displacement(mol, T1, v2, vdw_array, displacement_version)
        s2 = target_area / (np.linalg.norm(T1) * np.sin(theta))
        if s2 < s2_free:
            continue
        T2 = s2 * v2

        if lattice_is_clash_free(mol, T1, T2, vdw_array):
            mol_with_unit_cell = mol.copy()
            mol_with_unit_cell.cell[0] = T1
            mol_with_unit_cell.cell[1] = T2
            mol_with_unit_cell.cell[2] = np.array([0, 0, z_cell_length])
            mol_with_unit_cell.pbc = True
            return mol_with_unit_cell, T1, T2

    raise ValueError(f"No clash-free random unit cell found in {max_tries} tries.")


def gen_base_sheet(mol, substrate, safety_factor=1.05, num_mol=1):
    """
    Returns a supercell of the substrate that is guaranteed to 
    fully contain the 2D projection of the molecule when it is 
    arbitrarily rotated.
    
    Parameters:
      mol           : ASE Atoms object for the molecule.
      substrate     : ASE Atoms object for the 2D substrate (e.g. graphene).
      safety_factor : Multiplier (>1) to slightly overestimate the size.
      number_molecules : Number of molecules to be placed on the substrate.
    
    Returns:
      substrate_supercell : An ASE Atoms object representing the repeated substrate.
    """
    atomic_nums = np.array(mol.get_atomic_numbers(), dtype=int)
    radii = vdw_radii[atomic_nums]
    
    pos_3d = mol.get_positions() 
    center = np.mean(pos_3d, axis=0)
    distances = np.linalg.norm(pos_3d - center, axis=1)
    R = (np.max(distances) + np.nanmax(radii)) * num_mol * safety_factor

    cell = substrate.get_cell()[:2, :2]
    a_vec = cell[0]
    b_vec = cell[1]
    L_a = np.linalg.norm(a_vec)
    L_b = np.linalg.norm(b_vec)
    
    cos_phi = np.dot(a_vec, b_vec) / (L_a * L_b)
    cos_phi = np.clip(cos_phi, -1.0, 1.0)
    phi = np.arccos(cos_phi)
    sin_phi = np.sin(phi)
    
    
    # The inscribed circle radius in the supercell spanned by (m*a) and (n*b) is:
    #   r_inscribed = 0.5 * sin(phi) * min(m * L_a, n * L_b)
    # We require r_inscribed >= R, so solve for m and n:
    m = int(np.ceil(2 * R / (L_a * sin_phi)))
    n = int(np.ceil(2 * R / (L_b * sin_phi)))
    
    substrate.set_constraint()
    substrate_supercell = substrate.repeat((m, n, 1))
    
    # Could be changed to generate a square supercell, just a bit more involved.
    
    return substrate_supercell

def find_optimal_second_vector_adaptive(mol, dimer, s1, min_angle=np.radians(25), max_angle=np.pi/2,
                                          n_points=5, tolerance=1e-3, max_iterations=10, vdw_array=vdw_radii, displacement_version="full"):
    """
    Adaptively searches for the optimal second translation vector.
    
    Candidate vectors are in the upper half of the xy-plane and are defined as:
         v(θ) = [cos(θ), sin(θ), 0].
    For each candidate angle in [min_angle, max_angle], the required displacement s2 is 
    computed so that the molecule clears the whole neighbouring row, and the area
    A = s1 * s2 * sin(θ) is then calculated. Cells in which the molecule overlaps with any
    periodic image are skipped. If all angles are skipped, the grid search is used instead.
    
    The algorithm initially samples n_points uniformly over the interval, then refines the search
    about the current best candidate until the interval width is below `tolerance` or max_iterations
    is reached.
    
    Parameters:
      mol (ase.Atoms): The molecule.
      dimer (ase.Atoms): The combined molecule (dimer).
      s1 (float): Displacement from creating the dimer along x-axis.
      min_angle (float): Minimum angle in radians (default 25°).
      max_angle (float): Maximum angle in radians (default 90°).
      n_points (int): Number of sample points per iteration.
      tolerance (float): Angle tolerance for refining the search (in radians).
      max_iterations (int): Maximum number of refinement iterations.
      vdw_array (np.ndarray): Array of vdW radii.
      
    Returns:
      T2_opt (np.ndarray): Optimal second translation vector.
      s2_opt (float): Displacement magnitude along T2.
      theta_opt (float): Angle corresponding to the optimal T2 (in radians).
      area_opt (float): Minimal area spanned by T1 and T2.
    """
    theta_low = min_angle
    theta_high = max_angle
    best_theta = None
    best_s2 = None
    best_area = np.inf
    pos = dimer.get_positions()
    T1 = pos[len(mol):].mean(axis=0) - pos[:len(mol)].mean(axis=0)
    iteration = 0
    
    while (theta_high - theta_low) > tolerance and iteration < max_iterations:
        thetas = np.linspace(theta_low, theta_high, n_points)
        candidate_infos = []
        
        for theta in thetas:
            v_candidate = np.array([np.cos(theta), np.sin(theta), 0])
            s2_candidate = _second_vector_displacement(mol, T1, v_candidate, vdw_array, displacement_version)
            area_candidate = s1 * s2_candidate * np.sin(theta)
            # Contact distances are met exactly, so leave room for rounding.
            if not lattice_is_clash_free(mol, T1, s2_candidate * v_candidate, vdw_array * (1 - 1e-9)):
                area_candidate = np.inf
            candidate_infos.append((theta, s2_candidate, area_candidate))
        
        best_candidate = min(candidate_infos, key=lambda x: x[2])
        if best_candidate[2] < best_area:
            best_theta, best_s2, best_area = best_candidate
        index = np.argmin([info[2] for info in candidate_infos])
        
        if index == 0:
            theta_low = thetas[0]
            theta_high = thetas[1]
        elif index == len(thetas) - 1:
            theta_low = thetas[-2]
            theta_high = thetas[-1]
        else:
            theta_low = thetas[index - 1]
            theta_high = thetas[index + 1]
            
        iteration += 1

    if best_theta is None:
        return find_optimal_second_vector(mol, dimer, s1, min_angle=min_angle, max_angle=max_angle,
                                          vdw_array=vdw_array, displacement_version=displacement_version)

    v_opt = np.array([np.cos(best_theta), np.sin(best_theta), 0])
    T2_opt = best_s2 * v_opt
    
    return T2_opt, best_s2, best_theta, best_area

