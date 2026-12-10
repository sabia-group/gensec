"""Sample closest molecule-substrate atom-centre distances in a final supercell."""

import numpy as np
from ase.geometry import find_mic


def place_at_contact_distance(molecule, substrate, target):
    """Translate a whole film above the substrate to reach the closest 3D distance.

    Only the two lateral cell directions are periodic. All molecular atoms must
    lie at or above the topmost substrate atom; return None if that constraint
    makes the target unattainable for the given lateral registry.
    """
    if not len(molecule) or not len(substrate):
        raise ValueError("Contact sampling requires non-empty molecule and substrate.")
    if not np.isfinite(target) or target <= 0:
        raise ValueError("Contact target must be a finite positive distance.")
    if not np.all(np.isfinite(molecule.positions)) or not np.all(np.isfinite(substrate.positions)):
        raise ValueError("Contact sampling requires finite positions.")
    cell = substrate.cell
    if not np.allclose(cell[:2, 2], 0, atol=1e-10):
        raise ValueError("Contact sampling requires lateral cell vectors in the xy plane.")
    if np.linalg.norm(np.cross(cell[0], cell[1])) < 1e-12:
        raise ValueError("Contact sampling requires two independent lateral cell vectors.")

    vectors = molecule.positions[:, None, :] - substrate.positions[None, :, :]
    lateral = vectors.copy()
    lateral[:, :, 2] = 0.0
    _, distances = find_mic(lateral.reshape(-1, 3), cell, pbc=[True, True, False])
    lateral_sq = distances.reshape(vectors.shape[:2]) ** 2
    dz = vectors[:, :, 2]
    floor = float(substrate.positions[:, 2].max() - molecule.positions[:, 2].min())
    floor_distances = np.sqrt(lateral_sq + (dz + floor) ** 2)
    if float(floor_distances.min()) > target + 1e-9:
        return None

    eligible = lateral_sq <= target ** 2
    roots = np.sqrt(np.maximum(0.0, target ** 2 - lateral_sq[eligible])) - dz[eligible]
    shift = max(floor, float(roots.max()))
    actual_distances = np.sqrt(lateral_sq + (dz + shift) ** 2)
    mol_index, sub_index = np.unravel_index(np.argmin(actual_distances), actual_distances.shape)
    actual = float(actual_distances[mol_index, sub_index])
    if not np.isclose(actual, target, atol=1e-7, rtol=0):
        raise RuntimeError(f"Contact placement mismatch: target {target}, actual {actual}.")
    return shift, actual, int(mol_index), int(sub_index)
