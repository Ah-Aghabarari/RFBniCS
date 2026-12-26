# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.13.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# # The excess-supporting-electrolyte limit against PyBaMM
#
# We charge the porous electrode of the negative half-cell of a vanadium redox
# flow battery to its steady state {footcite}`Aghabarari2026`,
# and compare it with PyBaMM {footcite}`Sulzer2021`
# and a reference solution. The results are Figs. 6 and 7 of the paper, see its
# Section IV.B.2. The case is idealized:
#
# - There is no electrolyte flow, $\mathbf{u} = 0$.
# - There is no membrane. In its place, at the side of the electrode opposite
#   the current collector, a reservoir gives an unlimited supply of the
#   vanadium ions: it holds their concentrations at the `composition` of the
#   electrolyte's file, supplies the reactants and removes the products.
#
# ```{literalinclude} ../examples/vanadium_sulfate.toml
# :language: toml
# :caption: examples/vanadium_sulfate.toml
# :start-at: "# The composition"
# ```
#
# The electrode runs galvanostatically: we prescribe the current density,
# and the potentials follow from the solution.
#
# We show how to:
#
# - Build the model of a redox couple and its electrolyte with
#   {py:class}`RedoxHalfCell <rfbnics.cells.RedoxHalfCell>`
# - Solve its steady state in the excess-supporting-electrolyte limit with a
#   {py:class}`Solver <sumfem.solvers.Solver>`
# - Compare the overpotential and the concentrations, their errors and the
#   runtimes of every discretization of RFBniCS with those of PyBaMM
#
# ## The mathematical model
#
# We use the macro-homogeneous porous-electrode model of RFBniCS
# {footcite}`Aghabarari2026` (Section II), after
# {footcite}`NewmanTiedemann1975`. Most parameters are those of Table I
# there, several from {footcite}`MunozPerales2022`. The electrode has the
# width $W$, from the current collector at $x = 0$ to the reservoir at
# $x = W$.
#
# The electrode, of porosity $\varepsilon$, holds two phases that overlap
# everywhere:
#
# - the solid, a mat of carbon fibers, of potential $\phi_s$;
# - the electrolyte, which fills the pores, of potential $\phi_l$.
#
# The electrolyte holds five ions, $\mathrm{V^{2+}}$, $\mathrm{V^{3+}}$,
# $\mathrm{H^+}$, $\mathrm{HSO_4^-}$ and $\mathrm{SO_4^{2-}}$, each of
# concentration $c_k$ and charge number $z_k$. We solve a balance for the first
# four, and sulfate follows from electroneutrality. The specific area $a$ is
# the electrochemically active area per volume of the electrode. On it, the
# reaction $\mathrm{V^{2+} \rightleftharpoons V^{3+} + e^-}$ moves the current
# density $i$ between the phases. The current density $i$ is positive for
# oxidation, when current flows from the solid into the electrolyte.
#
# Charge is conserved in both phases, and each ion is stored, transported
# and produced, as in the model of the half-cell, {eq}`redox-half-cell`.
# There is no electrolyte flow, so the Nernst-Planck flux of each ion,
# {eq}`nernst-planck-flux`, has no advection. The couple releases one
# electron: its oxidation consumes $\mathrm{V^{2+}}$ and produces
# $\mathrm{V^{3+}}$, $\nu_{\mathrm{V^{2+}}} = -1$ and
# $\nu_{\mathrm{V^{3+}}} = 1$, and the other ions take no part.
#
# The reaction proceeds at the Butler-Volmer current density,
# {eq}`butler-volmer-couple`, without mass transfer, with $\mathrm{V^{2+}}$
# as the reduced ion and $\mathrm{V^{3+}}$ as the oxidized ion.
#
# The applied current density $j$ is positive on discharge, negative on
# charge and zero at rest. On discharge, the current enters the solid at
# the current collector and leaves the electrolyte at the reservoir.
#
# ## The excess-supporting-electrolyte limit
#
# When the supporting ions, the protons, hydrogen sulfate and sulfate, far
# outnumber the vanadium ions, they carry nearly all of the current. The
# vanadium ions then do not migrate, {eq}`supported-flux`, and the current of
# the electrolyte follows Ohm's law, {eq}`supported-current`, with the ionic
# conductivity {eq}`ionic-conductivity` of the free electrolyte at the
# reservoir concentrations. At steady state, {eq}`redox-half-cell` reduces to
# the two charge balances and the balances of the two vanadium ions, Eq. (52)
# of the paper.
#
# No ions cross the current collector. The potentials are fixed only up to a
# common constant, which the gauge {eq}`redox-half-cell-gauge` sets. Its
# integral runs over the side of the electrode opposite the current
# collector, here the reservoir at the point $x = W$, so the gauge reads
# $\phi_l(W) = 0$.
#
# The three codes compare the overpotential with Nernst's equilibrium
# potential at the local concentrations:
#
# $$
# \begin{aligned}
#   \eta_{\text{N}} &= \phi_s - \phi_l - E_0
#     - \frac{R T}{F} \ln \frac{c_{\mathrm{V^{3+}}}}{c_{\mathrm{V^{2+}}}}.
# \end{aligned}
# $$ (nernst-overpotential)
#
# Written with $\eta_{\text{N}}$, {eq}`butler-volmer-couple` has the exchange
# current density
# $F k_0 c_{\mathrm{V^{2+}}}^{\alpha_c} c_{\mathrm{V^{3+}}}^{\alpha_a}$, as in
# the paper's Eq. (53).
#
# We import the relevant packages. PyBaMM is an optional dependency of
# RFBniCS, in its `paper-figures` extra. Without it, the figures leave PyBaMM
# out:

# + tags=["hide-input"]
import importlib.util
import pathlib
import tempfile
import time

from mpi4py import MPI

import dolfinx.fem
import dolfinx.mesh
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.constants
import sympy.physics.units as syu
import ufl
from IPython.display import display
from scipy.integrate import solve_bvp
from sumfem import discrete, solvers, symbolic
from sumfem.electrochemistry import Ion, SupportedElectrolyte
from sumfem.models import Accumulation, FibrousMedium
from sumfem.symbolic import ResidualSum
from sumfem.symbolic.si import to_si

from rfbnics import parameters
from rfbnics.cells import DiscontinuousHalfCell, FiniteVolumeHalfCell, RedoxHalfCell
from rfbnics.materials import PorousElectrode, RedoxCouple

PYBAMM = importlib.util.find_spec("pybamm") is not None
if PYBAMM:
    import pybamm
else:
    print("PyBaMM is not installed: the figures leave it out")
# -

# ## The parameters
#
# The three codes read the same files, so that their parameters cannot
# diverge. The case file `ese_1d.toml`, next to this notebook, gives the width
# of the electrode, the applied current density and the temperature. The
# material files of the folder `examples` give the electrolyte,
# `vanadium_sulfate.toml`, the felt, `carbon_felt.toml`, and the couple,
# `vanadium_negative.toml`, each quantity with its unit.
# {py:func}`rfbnics.parameters.load` reads them:

materials = pathlib.Path("../examples")
files = {
    "electrolyte": materials / "vanadium_sulfate.toml",
    "felt": materials / "carbon_felt.toml",
    "couple": materials / "vanadium_negative.toml",
    "case": pathlib.Path("ese_1d.toml"),
}
data = {name: parameters.load(file) for name, file in files.items()}
for name, table in data.items():
    print(f"{name}:\n{parameters.describe(table, '  ')}")

# ## The electrode
#
# The domain is an interval across the electrode, from the current
# collector at $x = 0$ to the reservoir at $x = W$. We locate its ends with
# a tolerance relative to the width, see {ref}`units-length-scale`. We keep
# the marker `Membrane`, the default of
# {py:class}`RedoxHalfCell <rfbnics.cells.RedoxHalfCell>`, for the
# reservoir side, although no membrane is there:


# +
def create_mesh(cells: int, width: float) -> discrete.MeshData:
    """Create the interval across the electrode, with its two ends marked.

    Args:
        cells: The number of cells.
        width: The width of the electrode in m.

    Returns:
        The mesh, with the collector at x = 0 and the reservoir side, the
        marker ``Membrane``, at x = W.
    """
    dtype = dolfinx.default_real_type
    interval = dolfinx.mesh.create_interval(MPI.COMM_WORLD, cells, [0.0, width], dtype=dtype)
    tolerance = 100 * float(np.finfo(dtype).eps) * width
    return discrete.MeshData.from_locators(
        interval,
        {
            0: {
                "CurrentCollector": lambda x: np.isclose(x[0], 0.0, atol=tolerance),
                "Membrane": lambda x: np.isclose(x[0], width, atol=tolerance),
            }
        },
        boundary=True,
    )


# -

# The porous electrode, which fills the interval, is a carbon felt, a mat
# of carbon fibers. Its file gives its porosity, its specific area, the
# conductivity of its fibers and their diameter. The felt is a
# {py:class}`FibrousMedium <sumfem.models.FibrousMedium>`, and the electrode, a
# {py:class}`PorousElectrode <rfbnics.materials.PorousElectrode>`, adds the
# conductivity and the specific area.
# The specific area is given independently of the diameter. The diameter,
# the Kozeny-Carman constant and the pore length of Ergun's drag matter only
# with flow, so they do not change this solution:


# +
def create_electrode(domain: symbolic.Domain, felt: parameters.Parameters) -> PorousElectrode:
    """Create the carbon felt of the electrode.

    Args:
        domain: The domain of the electrode.
        felt: The parameters of the felt's material file.

    Returns:
        The porous electrode, with its conductivity and specific area.
    """
    medium = FibrousMedium("electrode", domain, **felt["medium"])
    return PorousElectrode(
        "electrode",
        medium,
        conductivity=felt["conductivity"],
        specific_area=felt["specific_area"],
    )


# -

# ## The electrolyte
#
# The electrolyte's file gives each ion with its charge number and its
# diffusivity in free electrolyte, in its units, which sumfem converts to SI,
# see {ref}`units-checking`. The diffusivities of $\mathrm{V^{2+}}$ and
# $\mathrm{V^{3+}}$ were measured in the concentrated vanadium electrolyte
# of a flow battery {footcite}`MunozPerales2022` (Table I).
#
# The reservoir gives the concentrations of all ions but sulfate. Sulfate
# moves as well, but its concentration is the one that makes the reservoir
# electroneutral, {eq}`electroneutrality`. It then enters the conductivity
# {eq}`ionic-conductivity` like every other ion, with Faraday's constant and
# the gas constant of SciPy:

# +
FARADAY = scipy.constants.physical_constants["Faraday constant"][0]
GAS_CONSTANT = scipy.constants.R


def compute_reservoir_conductivity(data: dict[str, parameters.Parameters]) -> float:
    """Compute the conductivity of the reservoir's electrolyte, outside the pores.

    Each ion counts at its concentration in the composition, and the last ion
    of the electrolyte, sulfate, at the concentration that makes the reservoir
    electrically neutral.

    Args:
        data: The parameters of the material files and the case file.

    Returns:
        The conductivity in S/m.
    """
    ions = data["electrolyte"]["ions"]
    composition = data["electrolyte"]["composition"]
    concentrations = {ion: to_si(c, syu.mol / syu.m**3) for ion, c in composition.items()}
    *given, balancing = ions
    charge = sum(ion["charge"] * concentrations[ion["name"]] for ion in given)
    concentrations[balancing["name"]] = -charge / balancing["charge"]
    temperature = to_si(data["case"]["temperature"], syu.kelvin)
    return (
        FARADAY**2
        / (GAS_CONSTANT * temperature)
        * sum(
            ion["charge"] ** 2
            * to_si(ion["diffusivity"], syu.m**2 / syu.second)
            * concentrations[ion["name"]]
            for ion in ions
        )
    )


# -

# In the ESE limit, a
# {py:class}`SupportedElectrolyte <sumfem.electrochemistry.SupportedElectrolyte>`
# holds the two vanadium ions, the physical constants and the properties of the
# solution, e.g. its temperature and its conductivity. The half-cell multiplies
# the conductivity by Bruggeman's correction:


# +
def create_electrolyte(
    domain: symbolic.Domain, data: dict[str, parameters.Parameters]
) -> SupportedElectrolyte:
    """Create the electrolyte of the ESE limit, with the couple's ions only.

    Args:
        domain: The domain of the electrode.
        data: The parameters of the material files and the case file.

    Returns:
        The supported electrolyte, with the conductivity of the reservoir.
    """
    couple = data["couple"]
    ions = [
        Ion(ion["name"], ion["charge"], ion["diffusivity"])
        for ion in data["electrolyte"]["ions"]
        if ion["name"] in (couple["reduced"], couple["oxidized"])
    ]
    return SupportedElectrolyte(
        "electrolyte",
        domain,
        ions,
        conductivity=compute_reservoir_conductivity(data) * syu.siemens / syu.m,
        temperature=data["case"]["temperature"],
    )


# -

# ## The reaction and the half-cell
#
# (vanadium-half-cell-couple)=
# A {py:class}`RedoxCouple <rfbnics.materials.RedoxCouple>` gives the
# reaction $\mathrm{V^{2+} \rightleftharpoons V^{3+} + e^-}$,
# {eq}`redox-couple-reaction`. It names the reduced ion, $\mathrm{V^{2+}}$, the
# oxidized ion, $\mathrm{V^{3+}}$, and the number of electrons, which the
# charges of the ions must match. Its kinetics take the standard rate constant
# $k_0$, the formal potential $E_0$ and the transfer coefficients of its file.
# Discharge oxidizes $\mathrm{V^{2+}}$ in this negative half-cell, so
# `oxidation_on_discharge` is true. The positive half-cell of the battery
# reduces its couple, $\mathrm{VO^{2+}/VO_2^+}$, on discharge, so it would set
# `oxidation_on_discharge` to false.
#
# {py:class}`RedoxHalfCell <rfbnics.cells.RedoxHalfCell>` sums the
# models of {eq}`redox-half-cell` for the couple, at the applied current density of
# the case file. The other half-cells discretize the concentrations
# differently, with the same models:


# +
def create_half_cell(
    domain: symbolic.Domain,
    data: dict[str, parameters.Parameters],
    cls: type[RedoxHalfCell] = RedoxHalfCell,
    **options,
) -> RedoxHalfCell:
    """Create the half-cell at the applied current density.

    Args:
        domain: The domain of the electrode.
        data: The parameters of the material files and the case file.
        cls: The class of the half-cell, which discretizes the concentrations.
        options: More arguments of the half-cell, e.g. its inlet.

    Returns:
        The half-cell.
    """
    couple = data["couple"]
    composition = data["electrolyte"]["composition"]
    reservoir = {ion: composition[ion] for ion in (couple["reduced"], couple["oxidized"])}
    current = to_si(data["case"]["current_density"], syu.ampere / syu.m**2)
    return cls(
        domain,
        create_electrolyte(domain, data),
        reservoir,
        RedoxCouple(**couple),
        create_electrode(domain, data["felt"]),
        current=current,
        **options,
    )


# -

# The steady state has no storage of the ions, the time derivatives of
# {eq}`redox-half-cell`, so we leave out the half-cell's
# {py:class}`Accumulation <sumfem.models.Accumulation>` terms:


# +
def create_steady_model(cell: RedoxHalfCell) -> ResidualSum:
    """Create the steady model of a half-cell, without the storage of the ions.

    Args:
        cell: The half-cell.

    Returns:
        The sum of the half-cell's models other than the storage.
    """
    models = [m for m in cell.model.components if not isinstance(m, Accumulation)]
    return ResidualSum(models, name="steady")


# -

# We compare five discretizations of the concentrations. The continuous
# finite elements come in degrees one and two, with the potentials of the
# same degree; the other discretizations have potentials of degree one. The
# discontinuous finite elements and the finite volumes take the reservoir as
# a weak inlet. The condensed finite volumes eliminate the least-squares
# gradients of the concentrations in each Newton step. The hybrid finite
# volumes need the Crouzeix-Raviart element, which has no interval in Basix,
# so they are not among them:

DISCRETIZATIONS = {
    "continuous FE": (RedoxHalfCell, {}),
    "continuous FE (P2)": (RedoxHalfCell, {"potential_degree": 2, "concentration_degree": 2}),
    "discontinuous FE": (DiscontinuousHalfCell, {"inlet": ("Membrane",)}),
    "FV": (FiniteVolumeHalfCell, {"inlet": ("Membrane",)}),
    "condensed FV": (FiniteVolumeHalfCell, {"inlet": ("Membrane",)}),
}

# The function below solves the half-cell. The discretization bounds the
# quadrature degree of the nonlinear kinetics, as RFBniCS does. RFBniCS has no
# gauge in one dimension yet, so we impose $\phi_l(W) = 0$ as a Dirichlet
# condition. The initial state is at rest: the concentrations of the
# reservoir, and the potentials whose difference is the formal potential, with
# the electrolyte at the potential of the gauge. We scale the equations to
# dimensionless ones, see {ref}`units-scaling`, so that Newton's method stops
# at sumfem's tolerance for them, which weighs every equation alike:


# +
def solve(
    cells: int,
    data: dict[str, parameters.Parameters],
    discretization: str = "continuous FE",
    jit_options: dict | None = None,
) -> tuple[discrete.Discretization, RedoxHalfCell]:
    """Solve the steady half-cell on an interval.

    The function creates the mesh and the half-cell, compiles and assembles
    the forms, and solves the nonlinear problem.

    Args:
        cells: The number of cells.
        data: The parameters of the material files and the case file.
        discretization: The discretization, a key of ``DISCRETIZATIONS``.
        jit_options: The options of DOLFINx's just-in-time compilation, e.g.
            the folder of its cache.

    Returns:
        The discretization, which holds the solution, and the half-cell.
    """
    width = to_si(data["case"]["width"], syu.m)
    formal_potential = to_si(data["couple"]["formal_potential"], syu.volt)
    domain = symbolic.Domain("cell", "interval", length_scale=width)
    cls, options = DISCRETIZATIONS[discretization]
    cell = create_half_cell(domain, data, cls, **options)
    model = symbolic.build_system(create_steady_model(cell), factorize_equations=True)
    gauge = symbolic.DirichletBC(cell.phi_l, "Membrane", 0.0)
    inlet = cell.inlet_conditions("Membrane") if cls is RedoxHalfCell else []
    conditions = [*inlet, gauge]
    disc = discrete.discretize(
        [model, *conditions],
        discrete.DomainMaps({domain: create_mesh(cells, width)}),
        max_quadrature_degree=4,
        jit_options=jit_options,
    )
    cell.initialize(disc)
    disc.set({cell.phi_s: formal_potential, cell.phi_l: 0.0})
    if discretization == "condensed FV":
        gradients = list(cell.gradients.values())
        solver = solvers.CondensingSolver(disc[model], gradients, conditions)
    else:
        solver = solvers.Solver(disc[model], conditions)
    solver.solve()
    return disc, cell


# -

# We evaluate the overpotential {eq}`nernst-overpotential` and the
# concentrations at the cell centres, where the finite volumes hold their
# values:


# +
def evaluate_at_centres(
    disc: discrete.Discretization,
    cell: RedoxHalfCell,
    data: dict[str, parameters.Parameters],
) -> list[np.ndarray]:
    """Evaluate the overpotential and the concentrations at the cell centres.

    Args:
        disc: The discretization, which holds the solution.
        cell: The half-cell.
        data: The parameters of the material files and the case file.

    Returns:
        The cell centres, the overpotential, and the concentrations of the
        reduced and the oxidized ion, in the order of x.
    """
    couple = data["couple"]
    phi_s, phi_l = disc.function(cell.phi_s), disc.function(cell.phi_l)
    c_red, c_ox = (
        disc.function(cell.concentrations[ion]) for ion in (couple["reduced"], couple["oxidized"])
    )
    temperature = to_si(data["case"]["temperature"], syu.kelvin)
    thermal = GAS_CONSTANT * temperature / FARADAY
    formal_potential = to_si(couple["formal_potential"], syu.volt)
    eta = phi_s - phi_l - (formal_potential + thermal * ufl.ln(c_ox / c_red))
    mesh = phi_s.function_space.mesh
    x = ufl.SpatialCoordinate(mesh)[0]
    cells = np.arange(mesh.topology.index_map(mesh.topology.dim).size_local, dtype=np.int32)
    centre = np.array([[0.5]], dtype=dolfinx.default_real_type)
    values = [
        dolfinx.fem.Expression(expression, centre).eval(mesh, cells).ravel()
        for expression in (x, eta, c_red, c_ox)
    ]
    order = np.argsort(values[0])
    return [v[order] for v in values]


# -

# ## Dimensionless groups
#
# We check the units of the steady model, see {ref}`units-checking`. The
# repeating quantities are the width of the electrode, the scales of the
# concentration of $\mathrm{V^{2+}}$ and of the solid potential, Faraday's
# constant, the temperature and the diffusivity of $\mathrm{V^{2+}}$. From
# them, by the Buckingham Pi theorem,
# {py:func}`pi_groups <sumfem.symbolic.pi_groups>` gives one dimensionless
# group for every other quantity of the model:

# +
domain = symbolic.Domain("cell", "interval", length_scale=to_si(data["case"]["width"], syu.m))
cell = create_half_cell(domain, data)
steady = symbolic.build_system(create_steady_model(cell), check_units=True)
electrolyte = cell.electrolyte
repeating = [
    domain,
    cell.concentrations["V2"],
    cell.phi_s,
    electrolyte.F,
    electrolyte.T,
    electrolyte.diffusivity("V2"),
]
groups = symbolic.pi_groups(steady, repeating=repeating)
for group in groups:
    print(f"{group.expression} = {group.value:.3g}")


def value_of(name: str) -> float:
    """Return the value of the one group that contains a quantity.

    Args:
        name: The name of the quantity.

    Returns:
        The value of the group.
    """
    (value,) = [g.value for g in groups if name in str(g.expression)]
    return value


# -

# Most groups are ratios of like quantities, such as the diffusivities and
# the concentrations of the ions, or are dimensionless already, such as the
# porosity and the transfer coefficients. Three combinations of groups
# describe the electrode:
#
# - The groups of the rate constant and the specific area multiply to the
#   Damköhler number $a k_0 W^2 / D$ {footcite}`Fogler2020`, which compares
#   the reaction rate with the diffusion rate. Its square root is the
#   Thiele modulus {footcite}`Thiele1939` of a first-order reaction with
#   diffusion. Both are far above one, so diffusion can limit the reaction.
#   Through the Butler-Volmer kinetics, the reaction also depends on the
#   local concentrations and potentials, which shape where it runs.
# - The group of the current of the half-cell is the ratio of the current to
#   the limiting current of diffusion across the electrode, $F D c / W$
#   {footcite}`NewmanBalsara2021`, with the concentration scale of
#   $\mathrm{V^{2+}}$. Above one, diffusion across the electrode may not
#   sustain the current. In the steady state, the reservoir supplies all of
#   the vanadium, by diffusion alone.
# - The groups of the conductivity of the solid and of the gas constant
#   multiply to $\sigma R T / (F^2 D c)$, which compares the conductivity of
#   the solid with an ionic conductivity scale from the diffusivity and the
#   concentration of $\mathrm{V^{2+}}$.
#
# Neither the Damköhler number nor the Thiele modulus is yet on
# [dimless.org](https://dimless.org/docs/numbers/):

# +
damkohler = value_of("rate_constant") * value_of("specific_area")
current_ratio = value_of("cell.current")
conductivity_ratio = value_of("electrode.conductivity") * value_of("electrolyte.R")
print(f"Damkoehler number: {damkohler:.3g}, Thiele modulus: {np.sqrt(damkohler):.3g}")
print(f"Current to limiting current of diffusion: {current_ratio:.3g}")
print(f"Solid conductivity to ionic conductivity scale: {conductivity_ratio:.3g}")
assert damkohler > 1e2 and current_ratio > 1
# -

# ## The parameters in SI units
#
# The reference solution and PyBaMM take plain numbers in SI units. We convert
# the parameters of the files to them, each to its unit, with the
# conductivities outside the pores, without Bruggeman's correction:

# +
UNITS = {
    "width": syu.m,
    "current_density": syu.ampere / syu.m**2,
    "temperature": syu.kelvin,
    "porosity": None,
    "conductivity": syu.siemens / syu.m,
    "specific_area": 1 / syu.m,
    "rate_constant": syu.m / syu.second,
    "anodic_transfer": None,
    "cathodic_transfer": None,
    "electrolyte_conductivity": syu.siemens / syu.m,
    "diffusivity_V2": syu.m**2 / syu.second,
    "diffusivity_V3": syu.m**2 / syu.second,
    "concentration_V2": syu.mol / syu.m**3,
    "concentration_V3": syu.mol / syu.m**3,
}


def create_si_values(data: dict[str, parameters.Parameters]) -> dict[str, float]:
    """Give the parameters of the case as plain numbers in SI units.

    The diffusivities and concentrations are those of the couple's ions,
    under the names ``diffusivity_<ion>`` and ``concentration_<ion>``.

    Args:
        data: The parameters of the material files and the case file.

    Returns:
        The value of each parameter, by name, in its unit of ``UNITS``.
    """
    case, felt, couple = data["case"], data["felt"], data["couple"]
    electrolyte = data["electrolyte"]
    ions = {ion["name"]: ion for ion in electrolyte["ions"]}
    quantities = {
        "width": case["width"],
        "current_density": case["current_density"],
        "temperature": case["temperature"],
        "porosity": felt["medium"]["porosity"],
        "conductivity": felt["conductivity"],
        "specific_area": felt["specific_area"],
        "rate_constant": couple["rate_constant"],
        "anodic_transfer": couple["anodic_transfer"],
        "cathodic_transfer": couple["cathodic_transfer"],
    }
    for ion in (couple["reduced"], couple["oxidized"]):
        quantities[f"diffusivity_{ion}"] = ions[ion]["diffusivity"]
        quantities[f"concentration_{ion}"] = electrolyte["composition"][ion]
    values = {name: float(to_si(q, UNITS[name])) for name, q in quantities.items()}
    values["electrolyte_conductivity"] = compute_reservoir_conductivity(data)
    return values


values = create_si_values(data)
# -

# ## The reference solution
#
# In one dimension, the steady state of {eq}`redox-half-cell` in this limit is
# a boundary-value problem. With the current density $i_l$ of the electrolyte,
# the solid carries $j - i_l$, and the overpotential {eq}`nernst-overpotential`
# and the vanadium concentrations solve the first-order system
#
# $$
# \begin{aligned}
#   \frac{\mathrm{d} \eta_{\text{N}}}{\mathrm{d} x}
#     &= -\frac{j - i_l}{\sigma_{\text{eff}}} + \frac{i_l}{f \kappa}
#     - \frac{R T}{F} \frac{\mathrm{d}}{\mathrm{d} x}
#       \ln \frac{c_{\mathrm{V^{3+}}}}{c_{\mathrm{V^{2+}}}}, \\
#   \frac{\mathrm{d} i_l}{\mathrm{d} x} &= a i, \\
#   \frac{\mathrm{d}^2 c_k}{\mathrm{d} x^2} &= -\frac{\nu_k a i}{F f D_k},
#     \quad k \in \{\mathrm{V^{2+}}, \mathrm{V^{3+}}\},
# \end{aligned}
# $$ (ese-reference-ode)
#
# with Bruggeman's factor $f$, {eq}`bruggeman-factor`. At $x = 0$, $i_l = 0$
# and the gradients of the concentrations vanish; at $x = W$, $i_l = j$ and the
# concentrations are those of the reservoir.
# {py:func}`scipy.integrate.solve_bvp` solves it, in scaled variables, at a
# tight tolerance:

# + tags=["hide-input"]
REFERENCE_TOLERANCE = 1e-10


def solve_reference(values: dict[str, float]):
    """Solve the boundary-value problem across the electrode.

    Args:
        values: The parameters in SI units, see ``create_si_values``.

    Returns:
        A function that gives the overpotential and the concentrations of
        V2+ and V3+ at positions x in m.
    """
    F, R = FARADAY, GAS_CONSTANT
    T, W, j_app = values["temperature"], values["width"], values["current_density"]
    alpha_a, alpha_c = values["anodic_transfer"], values["cathodic_transfer"]
    a, k0 = values["specific_area"], values["rate_constant"]
    epsilon = values["porosity"]
    cV2_b, cV3_b = values["concentration_V2"], values["concentration_V3"]

    # Bruggeman's correction
    D_V2 = values["diffusivity_V2"] * epsilon**1.5
    D_V3 = values["diffusivity_V3"] * epsilon**1.5
    sigma = values["conductivity"] * (1 - epsilon) ** 1.5
    kappa = values["electrolyte_conductivity"] * epsilon**1.5

    # scales
    V_scale = R * T / F
    I_scale = abs(j_app)
    C_scale = cV2_b
    j_hat = j_app / I_scale

    def fun_scaled(xi, Y):
        eta_hat, i_hat, c2_hat, q2, c3_hat, q3 = Y
        eta = V_scale * eta_hat
        i = I_scale * i_hat
        c2 = C_scale * c2_hat
        c3 = C_scale * c3_hat
        p2 = C_scale / W * q2
        p3 = C_scale / W * q3

        dEeq_dx = R * T / F * (p3 / c3 - p2 / c2)
        deta_dx = -(j_app - i) / sigma + i / kappa - dEeq_dx

        f = (
            a
            * F
            * k0
            * c2**alpha_c
            * c3**alpha_a
            * (np.exp(alpha_a * F * eta / (R * T)) - np.exp(-alpha_c * F * eta / (R * T)))
        )

        deta_hat_dxi = W / V_scale * deta_dx
        di_hat_dxi = W / I_scale * f
        dc2_hat_dxi = q2
        dq2_dxi = W**2 * f / (C_scale * F * D_V2)
        dc3_hat_dxi = q3
        dq3_dxi = -(W**2) * f / (C_scale * F * D_V3)

        return np.vstack([deta_hat_dxi, di_hat_dxi, dc2_hat_dxi, dq2_dxi, dc3_hat_dxi, dq3_dxi])

    def bc_scaled(Ya, Yb):
        return np.array(
            [Ya[1], Yb[1] - j_hat, Ya[3], Ya[5], Yb[2] - cV2_b / C_scale, Yb[4] - cV3_b / C_scale]
        )

    xi = np.linspace(0.0, 1.0, 200)
    # Initial guess
    eta_guess = np.linspace(-0.05 if j_app < 0 else 0.05, 0.0, xi.size)
    Y_guess = np.vstack(
        [
            eta_guess / V_scale,
            j_hat * xi,
            np.full_like(xi, cV2_b / C_scale),
            np.zeros_like(xi),
            np.full_like(xi, cV3_b / C_scale),
            np.zeros_like(xi),
        ]
    )

    sol = solve_bvp(
        fun_scaled,
        bc_scaled,
        xi,
        Y_guess,
        tol=REFERENCE_TOLERANCE,
        bc_tol=REFERENCE_TOLERANCE,
        max_nodes=100000,
    )
    assert sol.success, sol.message

    def profiles(x):
        Y = sol.sol(np.asarray(x) / W)
        return V_scale * Y[0], C_scale * Y[2], C_scale * Y[4]

    return profiles


reference = solve_reference(values)
# -

# ## PyBaMM's solution
#
# We build the same problem as a custom {py:class}`pybamm.BaseModel`, in SI
# units. Each unknown, a {py:class}`pybamm.Variable`, has a scale, and PyBaMM
# solves for the unknowns divided by their scales, as sumfem does. We measure
# the solid potential from the formal potential: added to it, the small
# differences of the solid potential between neighbouring cells would be lost
# to round-off. PyBaMM discretizes the model with its finite volumes,
# {py:class}`pybamm.FiniteVolume`, on a uniform mesh,
# {py:class}`pybamm.Uniform1DSubMesh`, with the same gauge $\phi_l(W) = 0$,
# and solves it with its Newton method, `pybamm.NonlinearSolver`.
#
# PyBaMM's mesh lies on the scaled coordinate $\xi = x / W$, so that each
# derivative in $x$ is the derivative in $\xi$ divided by $W$. On the unit
# interval, the vertices of a mesh with a power of two cells are exact in
# floating point, and all cells have the same size. On the interval in metres,
# the vertices are rounded, and the sizes of the cells differ at round-off.
# PyBaMM's finite volumes amplify these differences on fine meshes, while
# RFBniCS is insensitive to them.
#
# PyBaMM names each parameter by a label and its unit, e.g.
# `Diffusivity of V2+ [m2.s-1]`. We create the names from the units of the
# values in SI units, so that no name repeats a unit by hand:

# +
LABELS = {
    "conductivity": "Solid conductivity",
    "electrolyte_conductivity": "Electrolyte conductivity",
    "diffusivity_V2": "Diffusivity of V2+",
    "diffusivity_V3": "Diffusivity of V3+",
    "specific_area": "Surface area per unit volume",
    "concentration_V2": "Reservoir concentration of V2+",
    "concentration_V3": "Reservoir concentration of V3+",
    "current_density": "Applied current density",
    "width": "Electrode thickness",
    "rate_constant": "Standard rate constant",
    "porosity": "Porosity of the porous electrode",
    "temperature": "Temperature",
    "anodic_transfer": "Anodic transfer coefficient",
    "cathodic_transfer": "Cathodic transfer coefficient",
}


def create_name(key: str) -> str:
    """Create PyBaMM's name of a parameter, its label with its SI unit.

    The unit follows PyBaMM's style, e.g. ``Diffusivity of V2+ [m2.s-1]``,
    and ``[-]`` marks a dimensionless parameter.

    Args:
        key: The parameter's key in ``create_si_values``.

    Returns:
        The name of the parameter.
    """
    unit = UNITS[key]
    if unit is None:
        return f"{LABELS[key]} [-]"
    # Positive powers first, e.g. A.m-2
    powers = sorted(
        ((str(base.abbrev), int(power)) for base, power in unit.as_powers_dict().items()),
        key=lambda item: (item[1] < 0, item[0]),
    )
    factors = [f"{base}{power if power != 1 else ''}" for base, power in powers]
    return f"{LABELS[key]} [{'.'.join(factors)}]"


# -

# The model holds the charge balances of the solid and of the electrolyte and
# the balances of the two vanadium ions, the conditions at the current
# collector and the reservoir, and the half-cell at rest as Newton's initial
# guess:


# +
def solve_pybamm(cells: int, values: dict[str, float], tolerance: float = 1e-8):
    """Solve the problem with PyBaMM on a uniform mesh of the scaled coordinate.

    Args:
        cells: The number of finite volumes.
        values: The parameters in SI units, see ``create_si_values``.
        tolerance: The absolute tolerance of Newton's method on the scaled
            unknowns.

    Returns:
        The solution and the mesh.
    """
    p = {key: pybamm.Parameter(create_name(key)) for key in LABELS}
    F = pybamm.constants.F
    thermal_voltage = pybamm.constants.R * p["temperature"] / F
    alpha_a, alpha_c = p["anodic_transfer"], p["cathodic_transfer"]

    # Bruggeman's correction for the fibers and the pores
    epsilon = p["porosity"]
    sigma = p["conductivity"] * (1 - epsilon) ** 1.5
    kappa = p["electrolyte_conductivity"] * epsilon**1.5
    D_V2 = p["diffusivity_V2"] * epsilon**1.5
    D_V3 = p["diffusivity_V3"] * epsilon**1.5
    W = p["width"]

    # The unknowns, with the scales of their changes
    domain = "electrode"
    phi_s = pybamm.Variable(
        "Solid potential above the formal potential [V]", domain=domain, scale=thermal_voltage
    )
    phi_l = pybamm.Variable("Electrolyte potential [V]", domain=domain, scale=thermal_voltage)
    c_V2 = pybamm.Variable(
        "Concentration of V2+ [mol.m-3]", domain=domain, scale=p["concentration_V2"]
    )
    c_V3 = pybamm.Variable(
        "Concentration of V3+ [mol.m-3]", domain=domain, scale=p["concentration_V3"]
    )

    # Butler-Volmer with Nernst's overpotential, V2+ <-> V3+ + e-
    eta = phi_s - phi_l - thermal_voltage * pybamm.log(c_V3 / c_V2)
    i_0 = F * p["rate_constant"] * c_V2**alpha_c * c_V3**alpha_a
    i = i_0 * (
        pybamm.exp(alpha_a * eta / thermal_voltage) - pybamm.exp(-alpha_c * eta / thermal_voltage)
    )
    source = p["specific_area"] * i

    model = pybamm.BaseModel(name="ESE half-cell")
    # The derivatives on the scaled coordinate xi = x / W
    model.algebraic = {
        phi_s: pybamm.div(-sigma * pybamm.grad(phi_s) / W) / W + source,
        phi_l: pybamm.div(-kappa * pybamm.grad(phi_l) / W) / W - source,
        c_V2: pybamm.div(-D_V2 * pybamm.grad(c_V2) / W) / W + source / F,
        c_V3: pybamm.div(-D_V3 * pybamm.grad(c_V3) / W) / W - source / F,
    }
    # The current enters the solid at the collector, xi = 0, and leaves the
    # electrolyte at the reservoir, xi = 1, which holds the concentrations and
    # the gauge
    zero = pybamm.Scalar(0)
    model.boundary_conditions = {
        phi_s: {"left": (-p["current_density"] * W / sigma, "Neumann"), "right": (zero, "Neumann")},
        phi_l: {"left": (zero, "Neumann"), "right": (zero, "Dirichlet")},
        c_V2: {"left": (zero, "Neumann"), "right": (p["concentration_V2"], "Dirichlet")},
        c_V3: {"left": (zero, "Neumann"), "right": (p["concentration_V3"], "Dirichlet")},
    }
    model.initial_conditions = {
        phi_s: zero,
        phi_l: zero,
        c_V2: p["concentration_V2"],
        c_V3: p["concentration_V3"],
    }
    model.variables = {
        "Overpotential [V]": eta,
        "Concentration of V2+ [mol.m-3]": c_V2,
        "Concentration of V3+ [mol.m-3]": c_V3,
    }

    param = pybamm.ParameterValues({create_name(key): values[key] for key in LABELS})
    xi = pybamm.SpatialVariable("xi", domain=[domain], coord_sys="cartesian")
    geometry = {domain: {xi: {"min": zero, "max": pybamm.Scalar(1)}}}
    param.process_model(model)
    param.process_geometry(geometry)
    mesh = pybamm.Mesh(geometry, {domain: pybamm.Uniform1DSubMesh}, {xi: cells})
    pybamm.Discretisation(mesh, {domain: pybamm.FiniteVolume()}).process_model(model)

    solver = pybamm.NonlinearSolver(atol=tolerance, rtol=0.0, step_tol=tolerance)
    return solver.solve(model, [0.0]), mesh


# -

# The finite volumes hold their values at the cell centres, the nodes of
# PyBaMM's mesh, which we scale back to metres:


# +
def evaluate_pybamm_at_centres(solution, mesh, width: float) -> list[np.ndarray]:
    """Evaluate PyBaMM's overpotential and concentrations at the cell centres.

    Args:
        solution: The solution of ``solve_pybamm``.
        mesh: The mesh of ``solve_pybamm``, on the scaled coordinate.
        width: The width of the electrode in m.

    Returns:
        The cell centres, the overpotential, and the concentrations of
        V2+ and V3+.
    """
    names = (
        "Overpotential [V]",
        "Concentration of V2+ [mol.m-3]",
        "Concentration of V3+ [mol.m-3]",
    )
    centres = width * mesh["electrode"].nodes
    return [centres, *(solution[name].entries[:, -1] for name in names)]


# -

# ## Errors and runtimes under mesh refinement
#
# We refine the uniform mesh, and compare every solution with the reference at
# the cell centres, where the finite volumes hold their values and the finite
# elements are evaluated. The relative error of each quantity $q$ is Eq. (46)
# of the paper, integrated with the midpoint rule:
#
# $$
# \begin{aligned}
#   \mathcal{E}(q) &= \left( \frac{\sum_K (q_h(x_K) - q(x_K))^2}
#                           {\sum_K q(x_K)^2} \right)^{1/2}.
# \end{aligned}
# $$ (ese-pybamm-error)


def relative_errors(x: np.ndarray, *profiles: np.ndarray) -> list[float]:
    """Compute the relative errors of profiles at the cell centres.

    Args:
        x: The cell centres in m.
        profiles: The overpotential and the concentrations of V2+ and V3+.

    Returns:
        The relative error of each profile.
    """
    return [
        float(np.sqrt(np.sum((q - exact) ** 2) / np.sum(exact**2)))
        for q, exact in zip(profiles, reference(x))
    ]


# The runtime of a solution is that of the solve function alone: the creation
# of the mesh and of the model, the assembly of the forms and the nonlinear
# solve, not the imports or the evaluation at the cell centres afterwards.
# For RFBniCS, each mesh starts with an empty cache of the just-in-time
# compilation. An untimed warm-up run compiles the forms into it, as a user
# who solves a model more than once compiles them once. We record the
# warm-up's time, then run each solve five times and average:

# +
cells = [2**k for k in range(4, 15)]
runs = 5
profile_cells = 256
codes = list(DISCRETIZATIONS) + (["PyBaMM"] if PYBAMM else [])


def solve_with(code: str, n: int, cache: str):
    """Solve the problem with one code.

    Args:
        code: A discretization of RFBniCS, or ``"PyBaMM"``.
        n: The number of cells.
        cache: The folder of RFBniCS's just-in-time compilation.

    Returns:
        The solution, as the code's evaluation at the cell centres takes it.
    """
    if code == "PyBaMM":
        return solve_pybamm(n, values)
    return solve(n, data, code, {"cache_dir": cache})


def evaluate(code: str, solution) -> list[np.ndarray]:
    """Evaluate a code's solution at the cell centres.

    Args:
        code: A discretization of RFBniCS, or ``"PyBaMM"``.
        solution: The solution of ``solve_with``.

    Returns:
        The cell centres, the overpotential, and the concentrations of
        V2+ and V3+.
    """
    if code == "PyBaMM":
        return evaluate_pybamm_at_centres(*solution, values["width"])
    return evaluate_at_centres(*solution, data)


rows, profiles = [], {}
for code in codes:
    for n in cells:
        seconds = []
        with tempfile.TemporaryDirectory() as cache:
            start = time.perf_counter()
            solve_with(code, n, cache)
            warm_up = time.perf_counter() - start
            for _ in range(runs):
                start = time.perf_counter()
                solution = solve_with(code, n, cache)
                seconds.append(time.perf_counter() - start)
        result = evaluate(code, solution)
        if n == profile_cells:
            profiles[code] = result
        errors = relative_errors(*result)
        rows.append([code, n, *errors, np.mean(seconds), warm_up, *seconds])
        print(f"{code:18s} Nx = {n:5d}: eta error {errors[0]:.3e}, {np.mean(seconds):.3f} s")
columns = ["code", "cells", "error_eta", "error_V2", "error_V3", "mean_s", "warm_up_s"]
columns += [f"run{k + 1}_s" for k in range(runs)]
study = pd.DataFrame(rows, columns=columns)
# -

# At the finest mesh, the errors and the mean runtimes are:

finest = study[study["cells"] == cells[-1]].set_index("code")
display(finest[["error_eta", "error_V2", "error_V3", "mean_s"]])

# Errors below the tolerance of the reference measure the reference rather
# than the code, so we compute the convergence rates of the overpotential only
# from the errors above it:

for code in codes:
    errors = study[study["code"] == code]["error_eta"].to_numpy()
    errors = errors[errors > REFERENCE_TOLERANCE]
    rates = np.log2(errors[:-1] / errors[1:])
    print(f"{code:18s} rates {np.round(rates, 2)}")
    assert rates[-1] > 1.8

# ## Panels of Figs. 6 and 7
#
# Each panel is a figure of its own, written as a PDF file to the folder
# `results`. We first write the errors and the runtimes of every run. The
# legends give the version of PyBaMM:

# +
results = pathlib.Path("results")
results.mkdir(exist_ok=True)
study.to_csv(results / "ese_pybamm_refinement.csv", index=False)
panel_size = (5.0, 3.6)
markers = dict(zip(codes, "o*sd^v"))
labels = {code: code for code in codes}
if PYBAMM:
    labels["PyBaMM"] = f"PyBaMM {pybamm.__version__}"
# -

# Fig. 6(a) shows the overpotential across the electrode on the mesh of
# `profile_cells` cells, against the reference solution:

# +
x = np.linspace(0.0, values["width"], 2001)
eta_exact, c_red_exact, c_ox_exact = reference(x)
figure, axes = plt.subplots(figsize=panel_size, layout="constrained")
axes.plot(1e3 * x, 1e3 * eta_exact, "-", color="k", label="Reference")
for code, (x_h, eta_h, *_) in profiles.items():
    axes.plot(
        1e3 * x_h, 1e3 * eta_h, markers[code], markevery=profile_cells // 16, label=labels[code]
    )
axes.set_xlabel("Position from current collector to reservoir, $x$ (mm)")
axes.set_ylabel(r"Overpotential, $\eta_{\text{N}}$ (mV)")
axes.grid(True)
axes.legend()
figure.savefig(results / "ese_pybamm_overpotential.pdf")
plt.show()
# -

# Fig. 6(b) shows the vanadium concentrations, one ion in each panel. Both
# equal those of the reservoir at $x = W$:

# +
figure, (top, bottom) = plt.subplots(2, 1, figsize=(5.0, 5.4), sharex=True, layout="constrained")
for axes, index, exact, label in (
    (top, 2, c_red_exact, r"$\mathrm{V^{2+}}$"),
    (bottom, 3, c_ox_exact, r"$\mathrm{V^{3+}}$"),
):
    axes.plot(1e3 * x, exact, "-", color="k", label="Reference")
    for code, profile in profiles.items():
        axes.plot(
            1e3 * profile[0],
            profile[index],
            markers[code],
            markevery=profile_cells // 16,
            label=labels[code],
        )
    axes.set_ylabel(rf"{label} (mol/m$^3$)")
    axes.grid(True)
bottom.set_xlabel("Position from current collector to reservoir, $x$ (mm)")
top.legend(fontsize="small")
figure.savefig(results / "ese_pybamm_concentrations.pdf")
plt.show()
# -

# Fig. 7(a) shows the relative error in the overpotential, with the slope of
# second order. As in the convergence rates, it shows only the errors above
# the tolerance of the reference:

# +
figure, axes = plt.subplots(figsize=panel_size, layout="constrained")
for code in codes:
    rows_code = study[(study["code"] == code) & (study["error_eta"] > REFERENCE_TOLERANCE)]
    axes.loglog(rows_code["cells"], rows_code["error_eta"], f"{markers[code]}-", label=labels[code])
first = study[study["code"] == codes[0]]["error_eta"].iloc[0]
slope = first * (np.array(cells) / cells[0]) ** -2.0
axes.loglog(cells, slope, ":", color="k", label=r"$\mathcal{O}(N_x^{-2})$")
axes.set_xlabel("$N_x$ (cells)")
axes.set_ylabel("Relative error")
axes.grid(True)
axes.legend()
figure.savefig(results / "ese_pybamm_error.pdf")
plt.show()
# -

# Fig. 7(b) shows the mean runtime of the five timed runs:

# +
figure, axes = plt.subplots(figsize=panel_size, layout="constrained")
for code in codes:
    rows_code = study[study["code"] == code]
    axes.loglog(rows_code["cells"], rows_code["mean_s"], f"{markers[code]}-", label=labels[code])
axes.set_xlabel("$N_x$ (cells)")
axes.set_ylabel("Runtime (s)")
axes.grid(True)
axes.legend()
figure.savefig(results / "ese_pybamm_runtime.pdf")
plt.show()
# -

# ## References
#
# ```{footbibliography}
# ```
