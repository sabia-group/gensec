Molecular unit-cell finder
==========================

The unit-cell finder proposes two in-plane lattice vectors for an oriented
molecule. It uses van der Waals radii when estimating translations between
copies, then searches for a second vector using a fixed angle grid or an
adaptive method. It seeks a compact, densely packed arrangement within the
chosen search range and settings; it does not guarantee a globally densest
packing.

In the generation workflow, ``supercell_finder.unit_cell_method: "find"``
selects this finder before matching the molecular and substrate cells. The
``unit_cell_finder`` parameters control the angle range, grid size, optional
first-vector scan, adaptive search and radius multiplier. The parameter is
currently spelled ``seperation_factor``. Angles in the JSON parameters are in
degrees; the direct Python function arguments use radians.

Random lattices
---------------

By default the finder always returns the tightest packing it finds, so every
generated structure starts from the densest one-molecule lattice. Setting
``random_lattice.activate`` draws a random lattice instead:

.. code-block:: json

   {
     "unit_cell_finder": {
       "min_angle": 20,
       "max_angle": 90,
       "random_lattice": {
         "activate": true,
         "area_factor": [1.0, 1.3],
         "random_first_direction": true,
         "max_tries": 50
       }
     }
   }

For each structure the finder first computes the reference area ``A_ref``
that the default grid search gives. It then draws:

* the direction of the first vector, uniformly in [0°, 180°) (kept along x if
  ``random_first_direction`` is false);
* the angle between the two vectors, uniformly in
  [``min_angle``, ``max_angle``];
* a target area ``f * A_ref`` with ``f`` uniform in ``area_factor``;
* how the extra area is split between the two vectors.

Draws that cannot reach the target area without overlaps, or whose cell makes
the molecule overlap with any of its periodic images, are rejected and drawn
again, up to ``max_tries`` times. Because tight targets are rejected more
often, accepted areas lean towards the upper end of ``area_factor``. If no
cell is found, the configuration is rejected like any other failed one.

Using a known unit cell
-----------------------

If the film lattice vectors are known, put them in the molecular geometry
file and select ``"inputfile"`` instead of finding a new unit cell for each
configuration. For example, a FHI-aims-format file ``film.in`` could start
with the following vectors, followed by the atoms of one molecular unit cell:

.. code-block:: text

   lattice_vector  10.0   0.0   0.0
   lattice_vector   0.0  12.0   0.0
   lattice_vector   0.0   0.0  30.0
   atom             0.0   0.0   0.0  C
   # Add the remaining atoms of the molecular unit cell here.

The lengths above are examples in angstroms. Replace the vectors and atom
coordinates with those for your film. Then use these settings in your
parameters file (alongside your fixed-frame and generation settings):

.. code-block:: json

   {
     "geometry": {"filename": "film.in", "format": "aims"},
     "supercell_finder": {"activate": true, "unit_cell_method": "inputfile"},
     "configuration": {
       "coms": {
         "activate": true,
         "values": "given",
         "z_values": "identical",
         "z_axis": [3.0, 6.0, 7]
       }
     }
   }

The three ``z_axis`` values specify the minimum and maximum molecular
centre-of-mass heights and the number of grid points to sample, in angstroms.
Choose your own sampling range and other configuration settings as needed.
The supercell finder uses the supplied film cell to match the substrate once
before sampling configurations.

.. note::

   This fixes the *input* film unit cell, not necessarily the lattice of the
   final matched film. Supercell matching can stretch the film lattice to
   match the substrate; inspect the resulting cell and transformation if
   exact lattice constants are important. The :doc:`vertical-gap sampler
   <contact_sampling>` currently requires ``unit_cell_method: "find"`` and
   cannot be combined with ``"inputfile"``.

Example
-------

The finder can also be used directly with an ASE molecule:

.. code-block:: python

   from ase import Atoms
   from gensec.unit_cell_finder import Unit_cell_finder

   molecule = Atoms("H2", positions=[[0, 0, 0], [0.74, 0, 0]])
   molecule_with_cell, first_vector, second_vector = Unit_cell_finder(molecule)

``molecule_with_cell`` contains two atoms, just like the input, with the
calculated cell and periodic boundaries set. The cell finder does not match
the molecule to a substrate; see :doc:`supercell_finder` for that step.

Python reference
----------------

.. py:function:: gensec.unit_cell_finder.Unit_cell_finder(mol, z_cell_length=100, scan_first=False, adaptive=False, min_angle=np.radians(20), max_angle=np.pi/2, n_steps=36, first_min_angle=0, first_max_angle=np.pi/2, first_n_steps=10, first_select_method="area", n_points=5, tolerance=1e-4, max_iterations=10, seperation_factor=1.0, parameters=None, vdw_array=vdw_radii, displacement_version="full")

   Find a molecular unit cell using the supplied molecule and search settings.

   :param mol: ASE Atoms object containing the molecule.
   :param z_cell_length: Length of the third cell vector in angstroms.
   :param scan_first: Whether to scan first-vector directions.
   :param adaptive: Whether to use adaptive second-vector sampling.
   :param min_angle: Start of the second-vector angle range, in radians.
   :param max_angle: End of the second-vector angle range, in radians.
   :param n_steps: Number of angles in the fixed-grid search.
   :param first_min_angle: Start of the first-vector scan, in radians.
   :param first_max_angle: End of the first-vector scan, in radians.
   :param first_n_steps: Number of first-vector angles to test.
   :param first_select_method: ``"area"`` selects by area; other values select
       by first-vector length.
   :param n_points: Number of points per adaptive iteration.
   :param tolerance: Convergence tolerance for adaptive sampling, in radians.
   :param max_iterations: Maximum number of adaptive iterations.
   :param seperation_factor: Multiplier for ASE's van der Waals radii.
   :param parameters: Normalized GenSec parameters. When supplied, search
       settings are taken from the ``unit_cell_finder`` block.
   :param vdw_array: Currently overwritten by ASE's van der Waals radii
       scaled by ``seperation_factor``.
   :param displacement_version: Displacement algorithm, ``"full"`` or
       ``"minimum"``.
   :returns: ``(mol_with_unit_cell, T1, T2)``: a copy of the input molecule
       with the selected cell and periodic boundaries, followed by its two
       in-plane cell vectors.

.. py:function:: gensec.unit_cell_finder.random_unit_cell(mol, min_angle=np.radians(20), max_angle=np.pi/2, area_factor=(1.0, 1.3), random_first_direction=True, max_tries=50, z_cell_length=100, vdw_array=vdw_radii, displacement_version="full", reference_area=None, n_steps=36, rng=None)

   Draw a random clash-free one-molecule cell whose area is
   ``area_factor`` times the reference area. Angles in radians.

   :returns: ``(mol_with_unit_cell, T1, T2)`` as for ``Unit_cell_finder``.
   :raises ValueError: If no cell is found in ``max_tries`` draws.

.. py:function:: gensec.unit_cell_finder.lattice_is_clash_free(mol, T1, T2, vdw_array=vdw_radii, n_images=2)

   Return True if the molecule does not overlap with any periodic image
   within ``n_images`` cells along each lattice vector.
