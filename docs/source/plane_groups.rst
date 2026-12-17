Plane-group layers
==================

With ``unit_cell_finder.plane_groups`` active, the unit cell finder builds a
cell that holds several symmetry-related copies of the molecule instead of
one. This makes herringbone, antiparallel and other packings with two or more
molecules per cell reachable by random search, as in symmetry-constrained
structure generators such as MAGUS.

.. code-block:: json

   {
     "unit_cell_finder": {
       "min_angle": 20,
       "max_angle": 90,
       "plane_groups": {
         "activate": true,
         "groups": "all",
         "weights": {"p1": 4, "p2": 4, "pg": 4, "p2gg": 4},
         "chirality": "auto",
         "area_factor": [1.0, 1.3],
         "ratio_range": 2.0,
         "max_area_ratio": 1.5,
         "max_tries": 100
       }
     }
   }

How a cell is drawn
-------------------

For each generated structure, with the molecule in its sampled orientation:

1. A plane group is drawn from ``groups`` by ``weights`` (default: 4 for p1,
   p2, pg and p2gg, which are the most common in organic monolayers, and 1 for
   the others).
2. A cell shape for the group's lattice system is drawn: oblique (angle in
   [``min_angle``, ``max_angle``]), rectangular, square or hexagonal, with
   ``|b| / |a|`` log-uniform in [1 / ``ratio_range``, ``ratio_range``] where
   the system allows it.
3. The molecule is put at a random fractional position, and the group's
   operations make the other copies. On a surface the in-plane operations act
   on the 3D molecule as rotations about the normal and as vertical mirror or
   glide planes, so flat-lying and upright molecules are handled alike. The
   copies stay rigid and keep the molecule's height.
4. The cell is shrunk by bisection to the smallest clash-free size. If the
   area per molecule there is more than ``max_area_ratio`` times the
   close-packed one-molecule area, the draw is rejected: this happens when the
   molecule sits close to a rotation axis or mirror line.
5. The area is multiplied by a factor drawn from ``area_factor``, and the cell
   is kept if it is still clash-free.

The structures in the database record ``plane_group`` and
``n_molecules_cell``. The cell then goes through wall relaxation (each copy
is a separate rigid molecule) and the supercell finder as usual.
``plane_groups`` cannot be combined with ``random_lattice`` and needs
``number_of_replicas: 1``, since the group makes the other molecules.

Chirality
---------

Mirror and glide operations turn a chiral molecule into its enantiomer. With
``chirality: "chiral"`` only p1, p2, p3, p4 and p6 are used; with
``"achiral"`` all groups are. ``"auto"`` (default) compares the input molecule
with its mirror image after aligning principal axes and matching atoms of the
same element, and calls it chiral if no match is within 0.1 Å. Use
``"achiral"`` deliberately for a racemic layer of a chiral molecule.

Current limits
--------------

Molecules are placed on general positions only. In groups with mirror lines
(pm, cm, p2mm, p2mg, c2mm, p4mm, p3m1, p31m, p6mm), dense layers normally need
the molecule to sit on the mirror, which a general position never does. These
groups are therefore rarely accepted. Placing molecules with the right
symmetry on special positions is planned.

Python reference
----------------

.. py:function:: gensec.plane_groups.plane_group_cell(mol, groups="all", weights=None, chiral=None, area_factor=(1.0, 1.3), min_angle=np.radians(20), max_angle=np.pi/2, ratio_range=2.0, max_tries=50, z_cell_length=100.0, vdw_array=vdw_radii, max_area_ratio=1.5, reference_area=None, rng=None)

   Draw a random symmetric layer cell. Returns ``(layer, info)`` with
   ``info`` holding ``plane_group``, ``n_molecules_cell``, ``area_factor`` and
   ``area_per_molecule_ratio``. Raises ``ValueError`` if no cell is found.

.. py:function:: gensec.plane_groups.group_operations(name)

   The group's operations as ``(W, t)`` pairs acting on fractional
   coordinates, including the centring translation for cm and c2mm.

.. py:function:: gensec.plane_groups.is_chiral(mol, tol=0.1)

   True if the rigid molecule cannot be superimposed on its mirror image.
