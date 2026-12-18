"""Duplicate removal with MACE descriptors.

Two structures are treated as duplicates when their structure descriptors are
close. The structure descriptor is built from the invariant per-atom
descriptors of a MACE model: for each element of the molecule atoms, the
per-atom descriptors are averaged, and the averages are concatenated in order
of atomic number. Only the molecule atoms are used, so the substrate, which
is often much larger, does not dilute the comparison; their descriptors still
see the substrate through the MACE cutoff.

Descriptors from different MACE models cannot be compared, so the same fixed
model must be used for a whole database. Every stored descriptor carries the
name of the model that produced it, and descriptors from other models are
ignored.

Two uses:

* ``DuplicateFilter`` rejects newly generated structures that are too close to
  structures already in the generated database.
* ``cluster_relaxed`` groups relaxed structures and keeps the lowest-energy
  member of each group in a separate database.
"""

import ase.db
import numpy as np

DESCRIPTOR_KEY = "mace_descriptor"
MODEL_KEY = "mace_descriptor_model"
N_MOL_ATOMS_KEY = "n_mol_atoms"


def make_descriptor_calculator(settings, calculator=None):
    """Create the MACE calculator used for descriptors.

    Args:
        settings (dict): The ``duplicates`` block of the parameters.
            ``model`` is ``"mace_mp:<size>"``, ``"mace_off:<size>"``, a path
            to a MACE model file, or ``"calculator"`` to reuse ``calculator``.
        calculator: An existing ASE calculator, used when ``model`` is
            ``"calculator"``.

    Returns:
        An object with a MACE-style ``get_descriptors`` method.
    """
    model = settings["model"]
    device = settings.get("device", "cpu")
    if model == "calculator":
        if calculator is None or not hasattr(calculator, "get_descriptors"):
            raise ValueError(
                "duplicates.model 'calculator' needs a MACE calculator from the "
                "calculator settings; set duplicates.model to a MACE model instead."
            )
        return calculator

    from mace import calculators as mace_calculators

    family, _, size = model.partition(":")
    if family == "mace_mp":
        return mace_calculators.mace_mp(model=size or "small", device=device, default_dtype="float64")
    if family == "mace_off":
        return mace_calculators.mace_off(model=size or "small", device=device, default_dtype="float64")
    return mace_calculators.MACECalculator(model_paths=model, device=device, default_dtype="float64")


def structure_descriptor(descriptor_calculator, atoms, n_mol_atoms=None):
    """Return the structure descriptor of ``atoms``.

    Args:
        descriptor_calculator: Object with a MACE-style ``get_descriptors``.
        atoms (ase.Atoms): Full structure (molecules first, then the frame).
        n_mol_atoms (int): Number of molecule atoms at the start of ``atoms``;
            all atoms are used if None.

    Returns:
        dict: ``{"numbers": [...], "vector": np.ndarray}`` where ``numbers``
        lists the atomic numbers in the order their averages are stacked.
    """
    per_atom = descriptor_calculator.get_descriptors(atoms, invariants_only=True)
    if isinstance(per_atom, list):  # committee: average the models
        per_atom = np.mean(per_atom, axis=0)
    per_atom = np.asarray(per_atom, dtype=float)
    if n_mol_atoms is None:
        n_mol_atoms = len(atoms)
    numbers = np.asarray(atoms.get_atomic_numbers()[:n_mol_atoms])
    per_atom = per_atom[:n_mol_atoms]
    elements = sorted(set(int(z) for z in numbers))
    vector = np.concatenate([per_atom[numbers == z].mean(axis=0) for z in elements])
    return {"numbers": elements, "vector": vector}


def descriptor_distance(desc_a, desc_b):
    """Relative distance between two structure descriptors.

    Returns ``|a - b| / max(|a|, |b|)``, or infinity when the molecule
    compositions differ.
    """
    if list(desc_a["numbers"]) != list(desc_b["numbers"]):
        return np.inf
    a = np.asarray(desc_a["vector"])
    b = np.asarray(desc_b["vector"])
    scale = max(np.linalg.norm(a), np.linalg.norm(b))
    if scale == 0:
        return 0.0
    return float(np.linalg.norm(a - b) / scale)


def descriptor_to_data(desc, model_name, n_mol_atoms):
    """Row data for an ASE database row."""
    return {
        DESCRIPTOR_KEY: np.asarray(desc["vector"], dtype=float),
        DESCRIPTOR_KEY + "_numbers": np.asarray(desc["numbers"], dtype=int),
        MODEL_KEY: model_name,
        N_MOL_ATOMS_KEY: int(n_mol_atoms),
    }


def descriptor_from_data(data, model_name):
    """Read a descriptor back from row data, or None if absent or from another model."""
    if data is None or DESCRIPTOR_KEY not in data or data.get(MODEL_KEY) != model_name:
        return None
    return {
        "numbers": [int(z) for z in data[DESCRIPTOR_KEY + "_numbers"]],
        "vector": np.asarray(data[DESCRIPTOR_KEY], dtype=float),
    }


class DuplicateFilter:
    """Rejects generated structures that duplicate ones already stored.

    Args:
        settings (dict): The ``duplicates`` block of the parameters.
        calculator: Existing ASE calculator, for ``model: "calculator"``.
        descriptor_calculator: Ready descriptor calculator (mainly for tests).
    """

    def __init__(self, settings, calculator=None, descriptor_calculator=None):
        self.model_name = settings["model"]
        self.threshold = float(settings["distance_threshold"])
        self.calc = descriptor_calculator or make_descriptor_calculator(settings, calculator)
        self.known = []
        self._last_row_id = 0

    def sync(self, database):
        """Load descriptors of rows added to ``database`` since the last call.

        This also picks up rows written by other processes sharing the database.
        """
        for row in database.select(f"id>{self._last_row_id}"):
            self._last_row_id = max(self._last_row_id, row.id)
            desc = descriptor_from_data(row.data, self.model_name)
            if desc is not None:
                self.known.append(desc)

    def describe(self, atoms, n_mol_atoms):
        return structure_descriptor(self.calc, atoms, n_mol_atoms)

    def closest(self, desc):
        """Smallest distance from ``desc`` to a known descriptor (inf if none)."""
        if not self.known:
            return np.inf
        return min(descriptor_distance(desc, known) for known in self.known)

    def is_duplicate(self, desc):
        return self.closest(desc) < self.threshold

    def add(self, desc):
        self.known.append(desc)

    def row_data(self, desc, n_mol_atoms):
        return descriptor_to_data(desc, self.model_name, n_mol_atoms)


def _n_mol_atoms_for_relaxed(row, generated_db):
    """Find the molecule-atom count of a relaxed row via its generated row."""
    if N_MOL_ATOMS_KEY in (row.data or {}):
        return int(row.data[N_MOL_ATOMS_KEY])
    trajectory = row.get("trajectory")
    if trajectory is None or generated_db is None:
        return None
    for generated in generated_db.select(unique_id=trajectory, limit=1):
        return int((generated.data or {}).get(N_MOL_ATOMS_KEY, len(generated.numbers)))
    if str(trajectory).isdigit():
        try:
            generated = generated_db.get(id=int(trajectory))
        except KeyError:
            return None
        return int((generated.data or {}).get(N_MOL_ATOMS_KEY, len(generated.numbers)))
    return None


def cluster_relaxed(settings,
                    relaxed_db_path="db_relaxed.db",
                    out_db_path="db_relaxed_unique.db",
                    generated_db_path="db_generated_visual.db",
                    calculator=None,
                    descriptor_calculator=None):
    """Group relaxed structures and keep the lowest-energy one per group.

    Structures are visited from lowest to highest energy per atom. Each one
    joins the first kept structure that is within ``relaxed_distance_threshold``
    (falling back to ``distance_threshold``) in descriptor distance and within ``energy_threshold`` (eV/atom) in energy;
    otherwise it starts a new group. The kept structures are written to
    ``out_db_path`` with ``cluster_id`` and ``cluster_size`` keys, and the
    database is rewritten on every call.

    Args:
        settings (dict): The ``duplicates`` block of the parameters.
        relaxed_db_path (str): Database of relaxed structures.
        out_db_path (str): Output database.
        generated_db_path (str): Generated database, used to find how many
            atoms at the start of each structure belong to the molecules.
        calculator: Existing ASE calculator, for ``model: "calculator"``.
        descriptor_calculator: Ready descriptor calculator (mainly for tests).

    Returns:
        list of dict: One entry per group with ``row_id``, ``energy_per_atom``
        and ``members`` (row ids of the relaxed database).
    """
    calc = descriptor_calculator or make_descriptor_calculator(settings, calculator)
    distance_threshold = float(settings.get("relaxed_distance_threshold", settings["distance_threshold"]))
    energy_threshold = float(settings["energy_threshold"])

    relaxed_db = ase.db.connect(relaxed_db_path)
    generated_db = ase.db.connect(generated_db_path) if generated_db_path else None

    entries = []
    for row in relaxed_db.select():
        if row.get("energy") is None:
            continue
        atoms = row.toatoms()
        n_mol = _n_mol_atoms_for_relaxed(row, generated_db)
        entries.append({
            "row": row,
            "energy_per_atom": row.energy / row.natoms,
            "desc": structure_descriptor(calc, atoms, n_mol),
        })
    entries.sort(key=lambda entry: entry["energy_per_atom"])

    clusters = []
    for entry in entries:
        for cluster in clusters:
            if (abs(entry["energy_per_atom"] - cluster["energy_per_atom"]) < energy_threshold
                    and descriptor_distance(entry["desc"], cluster["desc"]) < distance_threshold):
                cluster["members"].append(entry["row"].id)
                break
        else:
            clusters.append({
                "row_id": entry["row"].id,
                "energy_per_atom": entry["energy_per_atom"],
                "desc": entry["desc"],
                "row": entry["row"],
                "members": [entry["row"].id],
            })

    with ase.db.connect(out_db_path, append=False) as out_db:
        for cluster_id, cluster in enumerate(clusters):
            row = cluster["row"]
            out_db.write(
                row.toatoms(),
                key_value_pairs={**row.key_value_pairs,
                                 "cluster_id": cluster_id,
                                 "cluster_size": len(cluster["members"]),
                                 "relaxed_row_id": row.id},
                data={"cluster_members": np.asarray(cluster["members"], dtype=int)},
            )

    print(f"Clustered {len(entries)} relaxed structures into {len(clusters)} groups -> {out_db_path}")
    return [{k: c[k] for k in ("row_id", "energy_per_atom", "members")} for c in clusters]
