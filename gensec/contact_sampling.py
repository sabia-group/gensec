"""Sample vertical gaps between a film and a substrate."""

import numpy as np


def calculate_z_gap_shift(molecule, substrate, target):
    """Calculate the vertical translation needed to reach a target z-gap.

    The z-gap is the lowest film-atom z coordinate minus the highest
    substrate-atom z coordinate. Neither input is modified.

    :param molecule: Non-empty ASE Atoms object containing the film.
    :param substrate: Non-empty ASE Atoms object containing the substrate.
    :param target: Finite positive z-gap in angstroms.
    :returns: The vertical translation in angstroms to apply to the film.
    :raises ValueError: If an input is empty, the target is invalid, or the
        z coordinates are not finite.
    """
    if not len(molecule) or not len(substrate):
        raise ValueError("Z-gap sampling requires non-empty film and substrate.")
    if isinstance(target, (bool, np.bool_)) or not np.isfinite(target) or target <= 0:
        raise ValueError("Z-gap target must be a finite positive distance.")
    film_z = molecule.positions[:, 2]
    substrate_z = substrate.positions[:, 2]
    if not np.all(np.isfinite(film_z)) or not np.all(np.isfinite(substrate_z)):
        raise ValueError("Z-gap sampling requires finite z coordinates.")

    return float(target - (film_z.min() - substrate_z.max()))
