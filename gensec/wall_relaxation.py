"""Relax a molecular monolayer on a featureless van der Waals wall.

This step sits between the unit cell finder and the supercell finder in the
generation protocol. It takes one molecule in a fixed orientation together
with a first guess for the 2D lattice (from ``Unit_cell_finder``), places the
layer above an isotropic, unstructured, attractive plane, and relaxes only

* the four in-plane lattice components ``a1 = (a1x, a1y)`` and
  ``a2 = (a2x, a2y)``, and
* the height ``h`` of the molecular centre of mass above the plane.

The molecule is kept rigid: its internal geometry and its orientation with
respect to the plane do not change. Molecule-molecule interactions come from
a universal machine-learned potential (MACE by default); the molecule-plane
interaction is an analytic 9-3 Lennard-Jones wall.

9-3 wall
--------
Integrating a 12-6 Lennard-Jones pair interaction over a semi-infinite
continuum of number density ``rho`` gives, for an atom of element ``i`` at a
height ``z`` above the plane,

.. math::

    E_i(z) = \\epsilon_i^{w}\\left[\\frac{2}{15}\\left(\\frac{\\sigma_{iC}}{z}\\right)^9
                              - \\left(\\frac{\\sigma_{iC}}{z}\\right)^3\\right],
    \\qquad \\epsilon_i^{w} = \\frac{2\\pi}{3}\\,\\rho\\,\\epsilon_{iC}\\,\\sigma_{iC}^3 .

``epsilon_iC`` and ``sigma_iC`` are Lorentz-Berthelot mixed between the UFF
parameters of the adsorbate element and the graphitic carbon parameters of
Steele (epsilon = 28 K, sigma = 3.40 A); ``rho`` defaults to the number
density of graphite. Global ``epsilon_scale`` and ``sigma_scale`` factors
(defaults calibrated on benzene and checked on naphthalene on graphite, see
below) set the depth and position of the well, and ``per_element`` overrides
any element directly with unscaled values.
"""

import numpy as np
from ase import Atoms
from ase.calculators.calculator import Calculator, all_changes
from ase.units import kB, kcal, mol
from scipy.optimize import minimize


# UFF (Rappe et al., JACS 114, 10024 (1992)): x_i = r_min in A, D_i in kcal/mol.
_UFF = {
    "H": (2.886, 0.044), "B": (4.083, 0.180), "C": (3.851, 0.105),
    "N": (3.660, 0.069), "O": (3.500, 0.060), "F": (3.364, 0.050),
    "Si": (4.295, 0.402), "P": (4.147, 0.305), "S": (4.035, 0.274),
    "Cl": (3.947, 0.227), "Br": (4.189, 0.251), "I": (4.500, 0.339),
}

# Graphitic carbon (Steele, Surf. Sci. 36, 317 (1973)).
GRAPHITE_EPSILON = 28.0 * kB          # eV
GRAPHITE_SIGMA = 3.40                 # A
GRAPHITE_DENSITY = 0.1133             # atoms / A^3 (2.26 g/cm^3)

# Global scales calibrated so that a flat benzene binds by 0.50 eV with its
# COM 3.35 A above the plane, matching benzene on graphite (Zacharia,
# Ulbricht, Hertel, PRB 69, 155406 (2004)). With these values naphthalene
# binds by 0.79 eV (exp. 0.82 eV). The plane z = 0 therefore plays the role
# of the topmost substrate atomic layer.
DEFAULT_EPSILON_SCALE = 1.832
DEFAULT_SIGMA_SCALE = 1.168


def uff_lj(symbol):
    """Return (epsilon [eV], sigma [A]) for an element from UFF."""
    if symbol not in _UFF:
        raise KeyError(
            f"No default wall parameters for element {symbol}. "
            f"Give them in wall_relaxation.wall.per_element."
        )
    x, d = _UFF[symbol]
    return d * kcal / mol, x / 2 ** (1 / 6)


def default_wall_parameters(symbol, density=GRAPHITE_DENSITY,
                            epsilon_wall=GRAPHITE_EPSILON,
                            sigma_wall=GRAPHITE_SIGMA):
    """Return the 9-3 wall (epsilon_w [eV], sigma [A]) for one element."""
    eps_i, sig_i = uff_lj(symbol)
    eps_ic = np.sqrt(eps_i * epsilon_wall)
    sig_ic = 0.5 * (sig_i + sigma_wall)
    return 2 * np.pi / 3 * density * eps_ic * sig_ic ** 3, sig_ic


class LJ93Wall(Calculator):
    """Flat 9-3 Lennard-Jones wall at ``z = z_wall`` acting on every atom.

    Only energy and forces are implemented. The wall does not depend on the
    cell, so its contribution to the in-plane stress is zero; it is therefore
    reported as zero stress.
    """

    implemented_properties = ["energy", "energies", "forces", "stress"]

    def __init__(self, epsilon, sigma, z_wall=0.0, **kwargs):
        """
        :param epsilon: dict element -> 9-3 well prefactor epsilon_w in eV.
        :param sigma: dict element -> sigma_iC in A.
        :param z_wall: z coordinate of the plane in A.
        """
        super().__init__(**kwargs)
        self.epsilon = dict(epsilon)
        self.sigma = dict(sigma)
        self.z_wall = float(z_wall)

    def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
        super().calculate(atoms, properties, system_changes)
        symbols = self.atoms.get_chemical_symbols()
        eps = np.array([self.epsilon[s] for s in symbols])
        sig = np.array([self.sigma[s] for s in symbols])
        z = self.atoms.positions[:, 2] - self.z_wall
        if np.any(z <= 0):
            raise ValueError("An atom is at or below the van der Waals wall.")
        s3 = (sig / z) ** 3
        s9 = s3 ** 3
        energies = eps * (2.0 / 15.0 * s9 - s3)
        forces = np.zeros((len(self.atoms), 3))
        forces[:, 2] = eps * (18.0 / 15.0 * s9 - 3.0 * s3) / z
        self.results["energies"] = energies
        self.results["energy"] = float(energies.sum())
        self.results["free_energy"] = self.results["energy"]
        self.results["forces"] = forces
        self.results["stress"] = np.zeros(6)


def build_wall(molecule, wall_parameters=None):
    """Create an ``LJ93Wall`` for the elements present in ``molecule``.

    ``wall_parameters`` keys (all optional): ``density`` (A^-3),
    ``epsilon_wall`` (eV), ``sigma_wall`` (A), ``epsilon_scale`` and
    ``per_element`` (dict element -> [epsilon_w eV, sigma A]).
    """
    wp = dict(wall_parameters or {})
    per_element = wp.get("per_element", {})
    scale = float(wp.get("epsilon_scale", DEFAULT_EPSILON_SCALE))
    sigma_scale = float(wp.get("sigma_scale", DEFAULT_SIGMA_SCALE))
    epsilon, sigma = {}, {}
    for symbol in set(molecule.get_chemical_symbols()):
        if symbol in per_element:
            # Explicit values are used as given, without the global scales.
            eps_w, sig = per_element[symbol]
            epsilon[symbol], sigma[symbol] = float(eps_w), float(sig)
            continue
        eps_w, sig = default_wall_parameters(
            symbol,
            density=wp.get("density", GRAPHITE_DENSITY),
            epsilon_wall=wp.get("epsilon_wall", GRAPHITE_EPSILON),
            sigma_wall=wp.get("sigma_wall", GRAPHITE_SIGMA),
        )
        epsilon[symbol] = scale * float(eps_w)
        sigma[symbol] = sigma_scale * float(sig)
    return LJ93Wall(epsilon, sigma, z_wall=0.0)


def make_universal_calculator(settings=None):
    """Return the molecule-molecule calculator.

    ``settings["model"]`` selects the potential:

    * ``"mace_off"`` (default): MACE-OFF for organic molecules.
    * ``"mace_mp"``: MACE-MP foundation model, optionally with D3 dispersion.
    * ``"mace_omol"``: MACE-OMOL.
    * ``"file"``: a MACE model file given by ``model_path``.
    """
    s = dict(settings or {})
    model = s.get("model", "mace_off")
    device = s.get("device", "cpu")
    dtype = s.get("default_dtype", "float64")
    try:
        from mace import calculators as mc
    except ImportError as error:
        raise RuntimeError(
            "wall_relaxation needs the mace-torch package (pip install mace-torch)."
        ) from error
    if model == "mace_off":
        return mc.mace_off(model=s.get("size", "medium"), device=device, default_dtype=dtype)
    if model == "mace_mp":
        return mc.mace_mp(model=s.get("size", "medium"), device=device, default_dtype=dtype,
                          dispersion=bool(s.get("dispersion", True)))
    if model == "mace_omol":
        return mc.mace_omol(model=s.get("size", "extra_large"), device=device, default_dtype=dtype)
    if model == "file":
        return mc.MACECalculator(model_paths=s["model_path"], device=device, default_dtype=dtype)
    raise ValueError(f"Unknown wall_relaxation.calculator.model: {model}")


def reduce_2d(a1, a2):
    """Lagrange-Gauss reduction of a 2D lattice basis, keeping handedness."""
    a1, a2 = np.array(a1, float), np.array(a2, float)
    for _ in range(100):
        if a2 @ a2 < a1 @ a1:
            a1, a2 = a2, a1
        m = np.round((a1 @ a2) / (a1 @ a1))
        if m == 0:
            break
        a2 = a2 - m * a1
    if a1[0] * a2[1] - a1[1] * a2[0] < 0:
        a2 = -a2
    return a1, a2


class WallRelaxation:
    """Relax in-plane lattice and COM height of a rigid molecular layer.

    :param parameters: the ``wall_relaxation`` block of the input file.
    :param calculator: optional ASE calculator for molecule-molecule
        interactions; if omitted, it is built from ``parameters["calculator"]``.
    """

    def __init__(self, parameters=None, calculator=None):
        self.parameters = dict(parameters or {})
        self.calculator = calculator
        self.z_cell_length = float(self.parameters.get("z_cell_length", 100.0))
        self.fmax = float(self.parameters.get("fmax", 1e-3))
        self.steps = int(self.parameters.get("steps", 200))
        self.initial_height = self.parameters.get("initial_height", None)
        self.min_clearance = float(self.parameters.get("min_clearance", 1.0))

    def _calc(self):
        if self.calculator is None:
            self.calculator = make_universal_calculator(self.parameters.get("calculator"))
        return self.calculator

    def _layer(self, x):
        a1 = np.array([x[0], x[1], 0.0])
        a2 = np.array([x[2], x[3], 0.0])
        atoms = Atoms(self._symbols, positions=self._rel + [0.0, 0.0, x[4]],
                      cell=[a1, a2, [0.0, 0.0, self.z_cell_length]], pbc=True)
        return atoms

    def _evaluate(self, x):
        """Energy per molecule and its gradient with respect to x."""
        atoms = self._layer(x)
        atoms.calc = self._calc()
        energy_ml = atoms.get_potential_energy()
        forces = atoms.get_forces()
        stress = atoms.get_stress(voigt=False)
        cell = np.array(atoms.cell)
        volume = atoms.get_volume()
        # Gradient with respect to the cell rows at fixed Cartesian positions.
        # Affine strain: V sigma = G^T cell - sum_i F_i r_i^T  =>  G = cell^-T (V sigma + F^T R)^T
        virial = volume * stress + forces.T @ atoms.positions
        grad_cell = np.linalg.solve(cell.T, virial.T)

        wall_energy = self._wall.get_potential_energy(atoms)
        wall_forces = self._wall.get_forces(atoms)
        # Rigid shift in z: the MACE net force vanishes, only the wall pushes.
        grad_h = -(forces[:, 2].sum() + wall_forces[:, 2].sum())

        grad = np.array([grad_cell[0, 0], grad_cell[0, 1],
                         grad_cell[1, 0], grad_cell[1, 1], grad_h])
        self._last = {"energy_ml": energy_ml, "energy_wall": wall_energy}
        return energy_ml + wall_energy, grad

    def relax(self, molecule_with_cell):
        """Relax a rigid molecule with a 2D cell above the wall.

        :param molecule_with_cell: ASE Atoms holding one molecule whose cell
            rows 0 and 1 are the initial in-plane lattice vectors.
        :returns: (relaxed Atoms, info dict). In the returned Atoms the wall is
            the plane z = 0 and the molecule's COM sits at the relaxed height.
        """
        mol = molecule_with_cell.copy()
        mol.set_constraint()
        mol.calc = None
        self._symbols = mol.get_chemical_symbols()
        com = mol.get_center_of_mass()
        self._rel = mol.positions - com
        self._wall = build_wall(mol, self.parameters.get("wall"))

        h_min = -self._rel[:, 2].min() + self.min_clearance
        h0 = self.initial_height
        if h0 is None:
            # Start the lowest atom near the minimum of the carbon wall well.
            h0 = -self._rel[:, 2].min() + 0.86 * max(self._wall.sigma.values())
        h0 = max(float(h0), h_min)

        cell = np.array(molecule_with_cell.cell)
        x0 = np.array([cell[0, 0], cell[0, 1], cell[1, 0], cell[1, 1], h0])
        e0, _ = self._evaluate(x0)

        history = []

        def fun(x):
            e, g = self._evaluate(x)
            history.append(e)
            return e, g

        bounds = [(None, None)] * 4 + [(h_min, None)]
        result = minimize(fun, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                          options={"maxiter": self.steps, "gtol": self.fmax,
                                   "ftol": 1e-12, "maxcor": 20})
        x = result.x
        e_final, g_final = self._evaluate(x)
        a1, a2 = reduce_2d(x[:2], x[2:4])
        relaxed = self._layer(np.concatenate([a1[:2], a2[:2], [x[4]]]))
        relaxed.info.update(molecule_with_cell.info)

        a, b = np.linalg.norm(a1), np.linalg.norm(a2)
        info = {
            "wall_relaxed": True,
            "wall_converged": bool(np.abs(g_final).max() <= self.fmax),
            "wall_steps": int(result.nit),
            "wall_energy_initial": float(e0),
            "wall_energy": float(e_final),
            "wall_energy_ml": float(self._last["energy_ml"]),
            "wall_energy_wall": float(self._last["energy_wall"]),
            "wall_height": float(x[4]),
            "wall_a": float(a),
            "wall_b": float(b),
            "wall_gamma": float(np.degrees(np.arccos(np.clip(a1 @ a2 / (a * b), -1, 1)))),
            "wall_area": float(abs(a1[0] * a2[1] - a1[1] * a2[0])),
            "wall_max_gradient": float(np.abs(g_final).max()),
        }
        print(
            f"Wall relaxation: E {e0:.4f} -> {e_final:.4f} eV/mol in {result.nit} steps; "
            f"a {a:.3f} A, b {b:.3f} A, gamma {info['wall_gamma']:.2f} deg, "
            f"COM height {x[4]:.3f} A, converged {info['wall_converged']}"
        )
        return relaxed, info
