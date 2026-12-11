Vertical gap sampling
=====================

Vertical gap sampling positions a film above a substrate using the difference
between the lowest film-atom z coordinate and the highest substrate-atom z
coordinate. For each trial, a target gap is drawn uniformly and the entire
film is translated vertically to reach it. The calculation does not use x or y
separations or periodic images.

Configuration
-------------

Add ``z_contact`` under ``configuration.coms`` in the parameters file:

.. code-block:: json

   "z_contact": {
     "activate": true,
     "min_distance": 2.0,
     "max_distance": 6.0
   }

This is a fragment of the parameters file, not a complete JSON document.
The existing ``z_contact`` setting selects vertical gap sampling.
Distances are in angstroms. The default bounds are 2 and 6 angstroms if
omitted; both must be finite and positive, and the maximum must be at least
the minimum.

Requirements and behaviour
--------------------------

* Generation, the fixed frame, COM sampling and the supercell finder must be
  active. Set ``unit_cell_method`` to ``"find"`` and COM ``values`` to
  ``"restricted"``.
* Set ``number_of_replicas`` to 1 and disable ``protocol.check_db``. The final
  supercell may contain multiple film molecules; the lowest atom across the
  entire film defines the gap.
* Adsorption and ``z_min_max`` filters cannot be used with this mode.
* Accepted database rows store ``z_gap_target`` and ``z_gap``. The target and
  measured gap are also logged. Older ``contact_target`` and
  ``contact_distance`` values describe three-dimensional distances, not z-gaps;
  use a fresh run directory to avoid mixing results from the two definitions.

The original random orientation sampler is unchanged. Before constructing the
supercell, the molecule is temporarily placed high enough to clear the
substrate. After gap placement, the usual clash and force checks run separately.
This provisional height and the supercell checks can affect which trials
survive, so accepted distances need not be uniformly distributed.

The gap is measured between atom centres, not van der Waals surfaces: a
2 angstrom gap can overlap van der Waals radii. When ``z_contact`` is inactive
or absent, the original COM-height sampling is retained.

Python reference
----------------

.. autofunction:: gensec.contact_sampling.calculate_z_gap_shift
