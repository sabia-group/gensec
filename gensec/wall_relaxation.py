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


# UFF (Rappe et al., JACS 114, 10024 (1992)): x_i = r_min in A, D_i in kcal/mol,
# for all elements H-Lr. Values are identical for all UFF atom types of an element;
# taken from Open Babel's UFF.prm.
_UFF = {
    "H": (2.886, 0.044), "He": (2.362, 0.056), "Li": (2.451, 0.025), "Be": (2.745, 0.085),
    "B": (4.083, 0.180), "C": (3.851, 0.105), "N": (3.660, 0.069), "O": (3.500, 0.060),
    "F": (3.364, 0.050), "Ne": (3.243, 0.042), "Na": (2.983, 0.030), "Mg": (3.021, 0.111),
    "Al": (4.499, 0.505), "Si": (4.295, 0.402), "P": (4.147, 0.305), "S": (4.035, 0.274),
    "Cl": (3.947, 0.227), "Ar": (3.868, 0.185), "K": (3.812, 0.035), "Ca": (3.399, 0.238),
    "Sc": (3.295, 0.019), "Ti": (3.175, 0.017), "V": (3.144, 0.016), "Cr": (3.023, 0.015),
    "Mn": (2.961, 0.013), "Fe": (2.912, 0.013), "Co": (2.872, 0.014), "Ni": (2.834, 0.015),
    "Cu": (3.495, 0.005), "Zn": (2.763, 0.124), "Ga": (4.383, 0.415), "Ge": (4.280, 0.379),
    "As": (4.230, 0.309), "Se": (4.205, 0.291), "Br": (4.189, 0.251), "Kr": (4.141, 0.220),
    "Rb": (4.114, 0.040), "Sr": (3.641, 0.235), "Y": (3.345, 0.072), "Zr": (3.124, 0.069),
    "Nb": (3.165, 0.059), "Mo": (3.052, 0.056), "Tc": (2.998, 0.048), "Ru": (2.963, 0.056),
    "Rh": (2.929, 0.053), "Pd": (2.899, 0.048), "Ag": (3.148, 0.036), "Cd": (2.848, 0.228),
    "In": (4.463, 0.599), "Sn": (4.392, 0.567), "Sb": (4.420, 0.449), "Te": (4.470, 0.398),
    "I": (4.500, 0.339), "Xe": (4.404, 0.332), "Cs": (4.517, 0.045), "Ba": (3.703, 0.364),
    "La": (3.522, 0.017), "Ce": (3.556, 0.013), "Pr": (3.606, 0.010), "Nd": (3.575, 0.010),
    "Pm": (3.547, 0.009), "Sm": (3.520, 0.008), "Eu": (3.493, 0.008), "Gd": (3.368, 0.009),
    "Tb": (3.451, 0.007), "Dy": (3.428, 0.007), "Ho": (3.409, 0.007), "Er": (3.391, 0.007),
    "Tm": (3.374, 0.006), "Yb": (3.355, 0.228), "Lu": (3.640, 0.041), "Hf": (3.141, 0.072),
    "Ta": (3.170, 0.081), "W": (3.069, 0.067), "Re": (2.954, 0.066), "Os": (3.120, 0.037),
    "Ir": (2.840, 0.073), "Pt": (2.754, 0.080), "Au": (3.293, 0.039), "Hg": (2.705, 0.385),
    "Tl": (4.347, 0.680), "Pb": (4.297, 0.663), "Bi": (4.370, 0.518), "Po": (4.709, 0.325),
    "At": (4.750, 0.284), "Rn": (4.765, 0.248), "Fr": (4.900, 0.050), "Ra": (3.677, 0.404),
    "Ac": (3.478, 0.033), "Th": (3.396, 0.026), "Pa": (3.424, 0.022), "U": (3.395, 0.022),
    "Np": (3.424, 0.019), "Pu": (3.424, 0.016), "Am": (3.381, 0.014), "Cm": (3.326, 0.013),
    "Bk": (3.339, 0.013), "Cf": (3.313, 0.013), "Es": (3.299, 0.012), "Fm": (3.286, 0.012),
    "Md": (3.274, 0.011), "No": (3.248, 0.011), "Lr": (3.236, 0.011),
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
    """Lagrange-Gauss reduction of a 2D lattice basis, keeping handedness.

    Returns the basis of the same lattice with the two shortest possible
    vectors (|a1| <= |a2| <= |a2 +- a1|), so the relaxed cell handed to the
    supercell finder is as compact as possible. Algorithm from:

    * J.-L. Lagrange, "Recherches d'arithmetique", Nouv. Mem. Acad. Roy.
      Sci. Belles Lettres Berlin (1773).
    * C. F. Gauss, Disquisitiones Arithmeticae (1801), art. 171.
    * P. Q. Nguyen and D. Stehle, "Low-dimensional lattice basis reduction
      revisited", ACM Trans. Algorithms 5, 46 (2009).
    """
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
    """Relax the in-plane lattice and molecular heights of a rigid layer.

    Every molecule in the cell is a rigid body with fixed orientation. The
    free variables are the four in-plane lattice components and the COM
    height of each molecule above the wall. The in-plane COM of each molecule
    keeps its fractional coordinates, so the relative arrangement of the
    molecules shrinks, stretches or shears uniformly with the cell.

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

    def _setup(self, mol, molecule_sizes=None):
        """Split the layer into rigid molecules and store their geometry."""
        sizes = list(molecule_sizes) if molecule_sizes else [len(mol)]
        if sum(sizes) != len(mol) or min(sizes) < 1:
            raise ValueError("molecule_sizes must add up to the number of atoms.")
        self._symbols = mol.get_chemical_symbols()
        self._index = np.repeat(np.arange(len(sizes)), sizes)
        self._n_mol = len(sizes)
        self._rel = np.empty((len(mol), 3))
        com_xy = np.empty((self._n_mol, 2))
        self._masses = np.empty(self._n_mol)
        for k in range(self._n_mol):
            part = mol[self._index == k]
            com = part.get_center_of_mass()
            self._rel[self._index == k] = part.positions - com
            com_xy[k] = com[:2]
            self._masses[k] = part.get_masses().sum()
        # Fractional in-plane COM coordinates, r_xy = s @ [a1; a2].
        self._frac = np.linalg.solve(np.array(mol.cell)[:2, :2].T, com_xy.T).T
        self._wall = build_wall(mol, self.parameters.get("wall"))

    def _layer(self, x):
        a1 = np.array([x[0], x[1], 0.0])
        a2 = np.array([x[2], x[3], 0.0])
        cell2 = np.array([[x[0], x[1]], [x[2], x[3]]])
        centres = np.column_stack([self._frac @ cell2, x[4:]])
        atoms = Atoms(self._symbols, positions=self._rel + centres[self._index],
                      cell=[a1, a2, [0.0, 0.0, self.z_cell_length]], pbc=True)
        return atoms

    def _evaluate(self, x):
        """Energy per cell and its gradient with respect to x."""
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
        total_forces = forces + self._wall.get_forces(atoms)
        # Rigid translation of each molecule: minus the net force on it.
        net = np.zeros((self._n_mol, 3))
        np.add.at(net, self._index, total_forces)
        # The COMs move with the cell (fixed fractional coordinates):
        # dE/dcell[j, a] += sum_k s_kj * (-net_k[a]).
        grad_cell2 = grad_cell[:2, :2] - self._frac.T @ net[:, :2]
        grad = np.concatenate([grad_cell2.ravel(), -net[:, 2]])
        self._last = {"energy_ml": energy_ml, "energy_wall": wall_energy}
        return energy_ml + wall_energy, grad

    def relax(self, molecule_with_cell, molecule_sizes=None):
        """Relax rigid molecules with a 2D cell above the wall.

        :param molecule_with_cell: ASE Atoms holding the molecules of one cell,
            whose cell rows 0 and 1 are the initial in-plane lattice vectors.
        :param molecule_sizes: number of atoms of each molecule, in order. If
            omitted, all atoms form one rigid body.
        :returns: (relaxed Atoms, info dict). In the returned Atoms the wall is
            the plane z = 0 and each molecule's COM sits at its relaxed height.
        """
        mol = molecule_with_cell.copy()
        mol.set_constraint()
        mol.calc = None
        self._setup(mol, molecule_sizes)

        h_min = np.array([-self._rel[self._index == k, 2].min() + self.min_clearance
                          for k in range(self._n_mol)])
        com_z = np.array([mol[self._index == k].get_center_of_mass()[2] for k in range(self._n_mol)])
        if self.initial_height is None:
            # Keep the sampled relative heights (clash-free from the unit cell finder) and
            # shift the layer so its lowest atom starts near the carbon wall minimum.
            h0 = com_z - mol.positions[:, 2].min() + 0.86 * max(self._wall.sigma.values())
        else:
            # initial_height is the layer COM height; keep the sampled relative heights.
            h0 = com_z - mol.get_center_of_mass()[2] + float(self.initial_height)
        h0 = np.maximum(h0, h_min)

        cell = np.array(molecule_with_cell.cell)
        x0 = np.concatenate([[cell[0, 0], cell[0, 1], cell[1, 0], cell[1, 1]], h0])
        e0, _ = self._evaluate(x0)

        # L-BFGS-B (scipy): R. H. Byrd, P. Lu, J. Nocedal and C. Zhu, SIAM J. Sci.
        # Comput. 16, 1190 (1995); C. Zhu et al., ACM Trans. Math. Softw. 23, 550 (1997).
        bounds = [(None, None)] * 4 + [(h, None) for h in h_min]
        result = minimize(self._evaluate, x0, jac=True, method="L-BFGS-B", bounds=bounds,
                          options={"maxiter": self.steps, "gtol": self.fmax,
                                   "ftol": 1e-12, "maxcor": 20})
        x = result.x
        e_final, g_final = self._evaluate(x)
        a1, a2 = reduce_2d(x[:2], x[2:4])
        # Same lattice, shorter basis: keep the atoms where they are.
        relaxed = self._layer(x)
        relaxed.set_cell([[a1[0], a1[1], 0.0], [a2[0], a2[1], 0.0],
                          [0.0, 0.0, self.z_cell_length]])
        relaxed.info.update(molecule_with_cell.info)

        heights = x[4:]
        a, b = np.linalg.norm(a1), np.linalg.norm(a2)
        info = {
            "wall_relaxed": True,
            "wall_converged": bool(np.abs(g_final).max() <= self.fmax),
            "wall_steps": int(result.nit),
            "wall_n_molecules": int(self._n_mol),
            "wall_energy_initial": float(e0),
            "wall_energy": float(e_final),
            "wall_energy_ml": float(self._last["energy_ml"]),
            "wall_energy_wall": float(self._last["energy_wall"]),
            # COM height of the whole layer; per-molecule heights below.
            "wall_height": float(heights @ self._masses / self._masses.sum()),
            "wall_a": float(a),
            "wall_b": float(b),
            "wall_gamma": float(np.degrees(np.arccos(np.clip(a1 @ a2 / (a * b), -1, 1)))),
            "wall_area": float(abs(a1[0] * a2[1] - a1[1] * a2[0])),
            "wall_max_gradient": float(np.abs(g_final).max()),
        }
        for k, h in enumerate(heights):
            info[f"wall_height_m{k}"] = float(h)
        print(
            f"Wall relaxation: E {e0:.4f} -> {e_final:.4f} eV per cell in {result.nit} steps; "
            f"a {a:.3f} A, b {b:.3f} A, gamma {info['wall_gamma']:.2f} deg, "
            f"COM heights {np.array2string(heights, precision=3)} A, "
            f"converged {info['wall_converged']}"
        )
        return relaxed, info
