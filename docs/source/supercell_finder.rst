Film-substrate supercell finder
===============================

The supercell finder searches for compatible in-plane supercells of a film
and substrate. It considers candidates whose areas satisfy
``abs(1 - substrate_area / film_area) < max_area_diff``. For each match, it
calculates the transformation from the film cell to the substrate cell.
Candidates are rejected when either principal stretch is less than one:
in order to exclude compression that often leads to overlaps and overly strained structures. Remaining candidates are ranked and checked.

The search operates on the xy components of the first two cell vectors.
``m_range`` controls the candidate search ranges and ``max_attempts`` limits
the number of candidates tried. The film and substrate atoms in the resulting
supercell can include repeated unit cells. The matching does not itself sample
a vertical gap; see :doc:`contact_sampling`.

Typical workflow
----------------

With ``parameters`` already normalized by ``Check_input`` and an oriented
``molecule`` as an ASE Atoms object, the generation workflow follows this
pattern:

.. code-block:: python

   from gensec.supercell_finder import Supercell_finder
   from gensec.unit_cell_finder import Unit_cell_finder

   film_cell, _, _ = Unit_cell_finder(molecule, parameters=parameters)
   finder = Supercell_finder(parameters, set_unit_cells=False)
   finder.set_unit_cell("find", film_cell)
   finder.run()
   if not finder.works:
       raise RuntimeError("No candidate passed the structure checks")
   film, substrate = finder.F_atoms, finder.S_atoms

The substrate unit cell is read from the configured fixed-frame file. The
alternative ``"inputfile"`` method reads the film unit cell from the geometry
file. ``run()`` can raise a ``ValueError`` when there are no area matches or
no matches pass the stretch-only filter; it can also finish with ``works``
false after exhausting the candidate checks.

Python reference
----------------

.. py:class:: gensec.supercell_finder.Supercell_finder(parameters, set_unit_cells=True)

   :param parameters: GenSec parameters normalized by ``Check_input``.
   :param set_unit_cells: Whether to load unit cells during initialization.
       For a film cell found per configuration, set this to false and call
       ``set_unit_cell`` before ``run``.

   .. py:method:: set_unit_cell(unit_cell_method, provided_atoms=None)

      Load the substrate cell and select the film unit cell.

      :param unit_cell_method: ``"inputfile"`` reads the film geometry file;
          ``"find"`` uses ``provided_atoms``.
      :param provided_atoms: ASE Atoms object with the film unit cell, required
          for ``"find"``.

   .. py:method:: run()

      Search candidate supercells and construct film and substrate atoms.
      Check ``works`` after the call. When a candidate is built, ``F_atoms``,
      ``S_atoms`` and ``joined_atoms`` hold the film, substrate and combined
      ASE Atoms objects.
