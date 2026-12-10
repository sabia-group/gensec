"""Periodic intermolecular vdW overlap check (Alvarez radii).

    python clash.py db_generated.db --template MePTCDI.in

The template gives the bond graph and the molecule size; database structures
must be whole multiples of it with matching atom order. Pass an
adsorbate-only database.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from ase import Atoms
from ase.data import chemical_symbols
from ase.data.vdw_alvarez import vdw_radii
from ase.db import connect
from ase.geometry import find_mic
from ase.io import read
from ase.neighborlist import natural_cutoffs, neighbor_list


def molecule_bonds(template: Atoms, bond_factor: float = 1.1) -> list[tuple[int, int]]:
    """Bond list of one molecule, from covalent cutoffs (no periodicity)."""
    template = template.copy()
    template.pbc = False
    i, j = neighbor_list(
        "ij", template, natural_cutoffs(template, mult=bond_factor),
        self_interaction=False,
    )
    bonds = sorted({(int(a), int(b)) for a, b in zip(i, j) if a < b})
    if len(template) > 1 and not bonds:
        raise ValueError("No bonds inferred from the template.")
    return bonds


def unwrap(atoms: Atoms, size: int, bonds: list[tuple[int, int]]) -> tuple[np.ndarray, int]:
    """Make every molecule whole. Returns unwrapped positions and a conflict count.

    Molecules are contiguous blocks of ``size`` atoms. Each is grown from its
    first atom along ``bonds`` using minimum-image bond vectors. A conflict is
    a bond whose two ends disagree about the unwrapped position by >0.1 A,
    which means the molecule wraps onto its own periodic image and cannot be
    made whole; such a structure is already self-overlapping.
    """
    if len(atoms) % size:
        raise ValueError("Atom count is not a multiple of the template size.")
    neighbours: dict[int, list[int]] = {k: [] for k in range(size)}
    for a, b in bonds:
        neighbours[a].append(b)
        neighbours[b].append(a)

    positions = atoms.positions
    unwrapped = np.empty_like(positions)
    conflicts = 0
    for start in range(0, len(atoms), size):
        unwrapped[start] = positions[start]
        placed = {start}
        stack = [start]
        while stack:
            a = stack.pop()
            for offset in neighbours[a - start]:
                b = start + offset
                vector, _ = find_mic(positions[b] - positions[a], atoms.cell, atoms.pbc)
                if b in placed:
                    conflicts += np.linalg.norm(unwrapped[b] - unwrapped[a] - vector) > 0.1
                    continue
                unwrapped[b] = unwrapped[a] + vector
                placed.add(b)
                stack.append(b)
        if len(placed) != size:
            raise ValueError(f"Template bond graph is disconnected ({len(placed)}/{size}).")
    return unwrapped, int(conflicts)


def clashes(atoms: Atoms, size: int, bonds: list[tuple[int, int]],
            tolerance: float = 1e-8) -> dict:
    """Intermolecular vdW overlaps, including each molecule's periodic images.

    Pairs inside the same copy of the same molecule are excluded; the same
    molecule in a *different* periodic image is checked. A negative clearance
    means the atoms are closer than the sum of their Alvarez vdW radii.
    """
    if not atoms.pbc.any():
        raise ValueError("The structure must be periodic.")
    radii = np.asarray(vdw_radii[atoms.numbers], float)
    if not np.all(np.isfinite(radii) & (radii > 0)):
        raise ValueError("Missing an Alvarez vdW radius.")

    whole = atoms.copy()
    whole.positions, conflicts = unwrap(atoms, size, bonds)
    molecule = np.arange(len(atoms)) // size

    # Widest possible radius sum, so no overlap can fall outside the cutoff.
    i, j, shift, distance = neighbor_list(
        "ijSd", whole, 2.0 * radii.max(), self_interaction=False
    )
    # One entry per undirected pair, and drop same-molecule same-copy pairs.
    first = (shift[:, 0] > 0) | ((shift[:, 0] == 0) & (shift[:, 1] > 0)) | (
        (shift[:, 0] == 0) & (shift[:, 1] == 0) & (shift[:, 2] > 0))
    keep = ((i < j) | ((i == j) & first)) & ~(
        (molecule[i] == molecule[j]) & (shift == 0).all(axis=1))
    i, j, shift, distance = i[keep], j[keep], shift[keep], distance[keep]
    clearance = distance - radii[i] - radii[j]

    def pair(k: int) -> dict:
        return {
            "atom_i": int(i[k]), "element_i": chemical_symbols[atoms.numbers[i[k]]],
            "atom_j": int(j[k]), "element_j": chemical_symbols[atoms.numbers[j[k]]],
            "distance_A": float(distance[k]),
            "vdw_sum_A": float(radii[i[k]] + radii[j[k]]),
            "clearance_A": float(clearance[k]),
            "image_shift": tuple(int(s) for s in shift[k]),
        }

    overlapping = np.flatnonzero(clearance < -tolerance)
    return {
        "has_overlap": bool(len(overlapping)),
        "overlap_count": int(len(overlapping)),
        # None when nothing lies within the cutoff, i.e. no contact at all.
        "min_clearance_A": float(clearance.min()) if len(clearance) else None,
        "worst_pair": pair(int(clearance.argmin())) if len(clearance) else None,
        "overlaps": [pair(int(k)) for k in overlapping],
        "molecule_count": len(atoms) // size,
        "unwrap_conflicts": conflicts,
    }


def check_database(database: str | Path, template: Atoms, bond_factor: float = 1.1) -> dict:
    bonds = molecule_bonds(template, bond_factor)
    results = []
    for row in connect(str(database)).select():
        atoms = row.toatoms()
        if not np.array_equal(
            atoms.numbers.reshape(-1, len(template)), 
            np.tile(template.numbers, (len(atoms) // len(template), 1))
        ):
            raise ValueError(f"Row {row.id} does not repeat the template's element order.")
        results.append({"row_id": row.id, **clashes(atoms, len(template), bonds)})
    found = [r["min_clearance_A"] for r in results if r["min_clearance_A"] is not None]
    return {
        "database": str(database),
        "rows_checked": len(results),
        "rows_with_overlaps": sum(r["has_overlap"] for r in results),
        "overlap_count": sum(r["overlap_count"] for r in results),
        "rows_with_unwrap_conflicts": sum(r["unwrap_conflicts"] > 0 for r in results),
        "min_clearance_A": min(found) if found else None,
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("--template", type=Path, required=True,
                        help="one molecule, same atom order as the database")
    parser.add_argument("--bond-factor", type=float, default=1.1)
    parser.add_argument("--report", type=Path, help="write the full JSON report here")
    args = parser.parse_args()

    report = check_database(args.database, read(args.template), args.bond_factor)
    summary = {k: v for k, v in report.items() if k != "results"}
    if args.report:
        args.report.write_text(json.dumps(report, indent=2) + "\n")
        summary["report"] = str(args.report)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
