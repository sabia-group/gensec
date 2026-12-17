Molecular structures and fixed frames
=====================================

``Structure`` holds the molecular template and its copies. The generation
workflow samples torsions, orientations and centres of mass, applies the
resulting configuration to those molecules, and combines them into an ASE
Atoms object. ``Fixed_frame`` holds the substrate or other fixed environment
used by the checks.

Configuration workflow
----------------------

With ``parameters`` already normalized by ``Check_input``:

.. code-block:: python

   from gensec.structure import Structure

   structure = Structure(parameters)
   vector, configuration = structure.create_configuration(parameters)
   structure.apply_conf(configuration)
   atoms = structure.atoms_object()

The dictionary uses keys such as ``m0q0`` for a quaternion component and
``m0c2`` for a centre-of-mass z coordinate. Torsion keys such as ``m0t0``
are included when torsions are active. ``get_configuration`` measures these
values from consecutive molecules in an ASE Atoms object, stopping if their
atom symbols no longer match the template.

``Fixed_frame`` shifts the highest frame atom to z = 0 during initialization.
When passed an existing ASE Atoms object, this operation modifies it in place.

Orientation sampling
--------------------

``configuration.orientations.values`` selects how orientations are sampled:

* ``"random"``: samples a rotation angle and randomizes the molecular axis
  direction within one hemisphere octant, favouring tilted orientations.
* ``"uniform_tilt"``: samples the tilt of the mass-weighted principal axis
  uniformly from 0 to 90 degrees relative to the z axis. For planar molecules,
  this approximates the plane normal: 0 degrees is approximately flat-lying.
  For non-planar molecules, this axis may not represent the desired tilt.
  The remaining orientation sampling is the same as in ``"random"``.
* ``"discretized"`` (legacy): chooses angles and direction components from
  specified discrete values.
* ``"restricted"`` (legacy): draws an integer angle and direction components
  from specified ranges. Component bounds do not directly bound the tilt.

The legacy modes lack dedicated validation and tests. In particular,
``"discretized"`` with ``vector.type`` set to ``"exclusion"`` retains one
randomly selected direction component rather than excluding it. Treat these
modes as experimental.
Mode names are not validated; unrecognized names use the ``"restricted"``
code path.

Neither ``"random"`` nor ``"uniform_tilt"`` samples all 3D orientations
uniformly. Measured plane tilts can differ from sampled axis tilts, and
rejection checks or relaxation can change the final distribution.

Python reference
----------------

.. py:class:: gensec.structure.Structure(parameters, supercell_finder=None)
   :no-index:

   :param parameters: GenSec parameters normalized by ``Check_input``.
   :param supercell_finder: Optional configured supercell finder used to create
       molecular copies at its film supercell points.

   .. py:method:: create_configuration(parameters, success=None)
      :no-index:

      Sample the enabled degrees of freedom. Returns a NumPy vector and a
      configuration dictionary. ``success`` is an optional index used for
      definite orientation sampling.

   .. py:method:: apply_conf(conf)
      :no-index:

      Apply a configuration dictionary to the molecular copies in place.

   .. py:method:: atoms_object()
      :no-index:

      Combine the current molecules into an ASE Atoms object.

   .. py:method:: get_configuration(atoms_input)
      :no-index:

      Measure a configuration dictionary from consecutive copies of the
      molecular template in an ASE Atoms object.

.. py:class:: gensec.structure.Fixed_frame(parameters, given_atoms=None)
   :no-index:

   Use ``given_atoms`` as the frame, or read the configured fixed-frame file.
   Any supplied atoms are modified in place when the frame is shifted to z = 0.
