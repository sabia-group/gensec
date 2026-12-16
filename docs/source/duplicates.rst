Duplicate removal
=================

GenSec can remove duplicate structures with descriptors from a fixed MACE
model. Two checks are available:

* **Generated structures.** Before a generated structure is written, its
  descriptor is compared with those already in ``db_generated_visual.db``;
  close matches are rejected and count as failed trials. Rows written by other
  processes sharing the database are included.
* **Relaxed structures.** After the search, relaxed structures are grouped and
  the lowest-energy member of each group is written to
  ``db_relaxed_unique.db`` with ``cluster_id``, ``cluster_size`` and
  ``relaxed_row_id`` keys. The database is rewritten on every run.

Settings
--------

.. code-block:: json

   {
     "duplicates": {
       "activate": true,
       "model": "mace_mp:small",
       "device": "cpu",
       "distance_threshold": 1e-3,
       "energy_threshold": 1e-4,
       "check_generated": true,
       "cluster_relaxed": true
     }
   }

``model`` is ``"mace_mp:<size>"``, ``"mace_off:<size>"``, a path to a MACE
model file, or ``"calculator"`` to reuse the MACE calculator from the
calculator settings (needs ``check_forces`` for generated structures).
Descriptors from different models cannot be compared, so keep one fixed model
for a whole database rather than a model that the training loop retrains.
Each stored descriptor records the model name, and descriptors from another
model are ignored.

How structures are compared
---------------------------

MACE gives an invariant descriptor for every atom. For the molecule atoms
only (the substrate would dilute the comparison), the per-atom descriptors are
averaged per element and stacked by atomic number. The distance between two
structures is ``|a - b| / max(|a|, |b|)``. Different molecule compositions are
never duplicates. The descriptor does not change under translation, rotation
or a different choice of supercell for the same packing.

Generated structures are duplicates when the distance is below
``distance_threshold``. Relaxed structures must also be within
``energy_threshold`` in energy per atom (eV/atom).

Choosing thresholds
-------------------

The descriptors respond much more to the internal geometry of the molecule
than to the packing. With rigid molecules, exact duplicates have a distance of
about 1e-15, while different packings of benzene layers tested with
``mace_mp:small`` were 3e-3 or more apart. Copies relaxed into the same
minimum (fmax 0.01 eV/Å) were about 2e-4 apart and within 0.02 meV/atom. The
defaults (1e-3 and 1e-4 eV/atom) follow from these numbers, but they should be
checked for a new system, for example by relaxing a few structures twice from
slightly perturbed starts.

Python reference
----------------

.. py:class:: gensec.duplicates.DuplicateFilter(settings, calculator=None, descriptor_calculator=None)

   Keeps the known descriptors and rejects close matches. ``sync(database)``
   loads rows added since the last call, ``describe(atoms, n_mol_atoms)``
   computes a descriptor, ``is_duplicate(desc)`` and ``closest(desc)``
   compare it with the known ones.

.. py:function:: gensec.duplicates.cluster_relaxed(settings, relaxed_db_path="db_relaxed.db", out_db_path="db_relaxed_unique.db", generated_db_path="db_generated_visual.db", calculator=None, descriptor_calculator=None)

   Group relaxed structures and keep the lowest-energy one per group. Returns
   one dictionary per group with ``row_id``, ``energy_per_atom`` and
   ``members``.
