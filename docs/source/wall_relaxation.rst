Lattice relaxation on a van der Waals wall
==========================================

Before the supercell finder matches the molecular layer to the substrate, the
layer's 2D lattice can be relaxed on a featureless, attractive plane that
stands in for the substrate. This gives lattice constants set by
molecule-molecule interactions (with the substrate only holding the layer
flat at a sensible height), rather than the hard-sphere contact cell from
:doc:`unit_cell_finder`.

Workflow
--------

For each generated trial, after the unit cell finder and before the supercell
finder:

#. Each molecule keeps its sampled orientation and internal geometry (rigid).
   With several molecules per cell, each one is its own rigid body: it gets its
   own COM height, and its in-plane COM keeps its fractional coordinates, so
   the arrangement shrinks, stretches or shears uniformly with the cell.
#. It is placed above a 9-3 Lennard-Jones wall at ``z = 0``.
#. The four in-plane lattice components and the centre-of-mass height above
   the wall are relaxed together with SciPy's L-BFGS-B [Byrd1995]_ [Zhu1997]_
   using analytic gradients. The
   molecule-molecule energy comes from a universal MACE potential; the wall
   adds an analytic per-atom term.
#. The relaxed cell, Lagrange-Gauss reduced to its two shortest vectors
   [Lagrange1773]_ [Gauss1801]_ [Nguyen2009]_, is passed to the supercell finder. The
   wall plane is identified with the topmost substrate atomic layer, so the
   relaxed COM height is kept in the generated structure.

If ``configuration.coms.z_contact`` is also active, the gap is sampled around
the relaxed one instead: the target gap (lowest film atom minus top substrate
atom) is the relaxed gap plus a uniform offset in
[``min_offset``, ``max_offset``] (defaults -0.5 and 0.5 angstrom). The relaxed
gap is stored as ``wall_gap`` and the sampled one as ``z_gap``.

Accepted database rows store ``wall_height`` (layer COM), ``wall_height_m0``, ``wall_height_m1``, ... (per molecule), ``wall_a``, ``wall_b``,
``wall_gamma``, ``wall_area``, the energies ``wall_energy`` (total per
cell), ``wall_energy_ml`` and ``wall_energy_wall``, and
``wall_converged``.

The wall
--------

For an atom of element *i* at height *z*,
``E_i(z) = eps_i [ (2/15)(sigma_i/z)^9 - (sigma_i/z)^3 ]`` with
``eps_i = (2 pi / 3) rho eps_iC sigma_iC^3``. Pair parameters are
Lorentz-Berthelot mixed from UFF (adsorbate, all elements H-Lr) and Steele graphitic carbon
(28 K, 3.40 angstrom), with the graphite density. Two global factors,
``epsilon_scale = 1.832`` and ``sigma_scale = 1.168``, are calibrated so that
flat benzene binds by 0.50 eV at a COM height of 3.35 angstrom (benzene on
graphite); naphthalene then binds by 0.79 eV (experiment 0.82 eV).

Configuration
-------------

.. code-block:: json

   "wall_relaxation": {
     "activate": true,
     "calculator": {"model": "mace_off", "size": "medium", "device": "cpu"},
     "wall": {"epsilon_scale": 1.832, "sigma_scale": 1.168,
              "per_element": {"S": [0.07, 3.6]}},
     "fmax": 0.001,
     "steps": 200
   }

This is a fragment of the parameters file. Only ``activate`` is required.
``calculator.model`` is one of ``mace_off`` (default; organic molecules),
``mace_mp`` (``dispersion`` adds D3, on by default), ``mace_omol`` or
``file`` with ``model_path``. ``per_element`` gives ``[eps_i (eV),
sigma_i (angstrom)]`` directly, without scaling. Other keys:
``initial_height``, ``min_clearance`` (lowest atom never closer than this to
the wall, default 1 angstrom) and ``z_cell_length`` (defaults to the
supercell finder value). The step requires ``supercell_finder`` with
``unit_cell_method: "find"`` and the ``mace-torch`` package.

References
----------

.. [Lagrange1773] J.-L. Lagrange, "Recherches d'arithmétique", Nouveaux
   Mémoires de l'Académie Royale des Sciences et Belles-Lettres de Berlin (1773).
.. [Gauss1801] C. F. Gauss, *Disquisitiones Arithmeticae* (1801), art. 171.
.. [Nguyen2009] P. Q. Nguyen and D. Stehlé, "Low-dimensional lattice basis
   reduction revisited", ACM Trans. Algorithms 5, 46 (2009).
.. [Byrd1995] R. H. Byrd, P. Lu, J. Nocedal and C. Zhu, "A limited memory
   algorithm for bound constrained optimization", SIAM J. Sci. Comput. 16,
   1190 (1995).
.. [Zhu1997] C. Zhu, R. H. Byrd, P. Lu and J. Nocedal, "Algorithm 778:
   L-BFGS-B", ACM Trans. Math. Softw. 23, 550 (1997).

Python reference
----------------

.. autoclass:: gensec.wall_relaxation.WallRelaxation
   :members: relax

.. autoclass:: gensec.wall_relaxation.LJ93Wall
