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

# # Approaching the uniform-concentration limit with the inlet velocity
#
# We compare the steady states of the half-cell at several inlet velocities
# with the uniform-concentration charge-conservation (UCC) limit, which is
# verified against a reference ODE solution in {doc}`ucc_wang_comparison`. The
# result is Fig. 3 of the RFBniCS paper {footcite}`Aghabarari2026`, see its
# Section IV.A.
#
# ## Half-cell equations and their UCC limit
#
# The electrolyte holds the ions $\mathrm{V^{2+}}$, $\mathrm{V^{3+}}$,
# $\mathrm{H^+}$, $\mathrm{HSO_4^-}$ and $\mathrm{SO_4^{2-}}$, of
# concentrations $c_k$ and charge numbers $z_k$. The half-cell is that of the
# {doc}`model <../docs/model/half_cell>`, Eq. (26) of the paper: each ion but
# sulfate is conserved, sulfate follows from electroneutrality, and charge is
# conserved in the electrolyte and in the solid, {eq}`redox-half-cell`. The
# Nernst-Planck fluxes {eq}`nernst-planck-flux` carry the ions with the
# velocity of Darcy flow, {eq}`darcy-flow`, Eq. (23) of the paper. The
# interfacial current density $i$ follows Butler-Volmer kinetics,
# {eq}`butler-volmer-couple`, at the surface concentrations that the mass
# transfer to the fibers sets, {eq}`mass-transfer-balance` and
# {eq}`mass-transfer-correlation` {footcite}`Krishnamurthy2011`.
#
# In the UCC limit, the concentrations equal the inlet concentrations
# throughout the felt and are no longer unknowns. Only the charge balances of
# {eq}`redox-half-cell` remain, Eq. (43) of the paper:
#
# $$
# \begin{aligned}
#   -\nabla \cdot (\sigma_{\text{eff}} \nabla \phi_s) &= -a i, \\
#   -\nabla \cdot (\kappa_{\text{eff}} \nabla \phi_l) &= a i.
# \end{aligned}
# $$ (approach-ucc)
#
# Here $\kappa_{\text{eff}}$ is the ionic conductivity {eq}`ionic-conductivity`
# at the inlet concentrations. The inlet concentrations are the bulk
# concentrations of {eq}`mass-transfer-balance`, whose surface concentrations
# still enter {eq}`butler-volmer-couple`. With one electron, the interfacial
# current density is then a function of the overpotential
# $\eta = \phi_s - \phi_l - E_{\text{eq}}$ alone, Eqs. (13) and (20) of the
# paper at the inlet concentrations:
#
# $$
# \begin{aligned}
#   i &= i_0 \, \frac{e^{\alpha_a F \eta / (R T)} - e^{-\alpha_c F \eta / (R T)}}
#     {1 + \frac{i_0}{F m_\text{red} c_\text{red}^\text{in}} e^{\alpha_a F \eta / (R T)}
#     + \frac{i_0}{F m_\text{ox} c_\text{ox}^\text{in}} e^{-\alpha_c F \eta / (R T)}},
# \end{aligned}
# $$ (approach-ucc-mass-transfer)
#
# with the exchange current density $i_0$ and the equilibrium potential
# $E_{\text{eq}}$ of the inlet concentrations, and the mass-transfer
# coefficients of {eq}`mass-transfer-correlation` at the inlet velocity. For
# fast mass transfer, $m \to \infty$, and with equal transfer coefficients of
# one half, it becomes the hyperbolic sine of Eq. (44c) of the paper:
#
# $$
# \begin{aligned}
#   i &= 2 i_0 \sinh\left( \frac{F \eta}{2 R T} \right).
# \end{aligned}
# $$ (approach-ucc-kinetics)
#
# The mass-transfer coefficients grow only as $v^{0.4}$, so we solve both
# limits: {eq}`approach-ucc-mass-transfer` at the representative velocity, the
# limit that the full model approaches, and {eq}`approach-ucc-kinetics`, the
# limit of fast mass transfer.
#
# We import the relevant packages:

# + tags=["hide-input"]
import pathlib
import time

from mpi4py import MPI

import dolfinx.fem
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.constants
import sympy.physics.units as syu
import ufl
from IPython.display import display
from scipy.integrate import solve_bvp
from sumfem import discrete, solvers, symbolic
from sumfem.electrochemistry import Electrolyte, FiberCorrelation, Ion
from sumfem.models import BoundaryFlux, Conduction, Darcy, FibrousMedium, Source
from sumfem.post_processing import evaluate_over_line

from rfbnics import meshes
from rfbnics.cells import (
    DiscontinuousHalfCell,
    FiniteVolumeHalfCell,
    HalfCell,
    HybridFiniteVolumeHalfCell,
    RedoxHalfCell,
)
from rfbnics.materials import PorousElectrode, RedoxCouple
from rfbnics.operation.potentiostatic import SteadyState

# -

# ## Domain and boundary conditions
#
# The felt has the width $W$, from the current collector at $x = 0$ to the
# membrane at $x = W$, and the height $L$, from the inlet at $y = 0$ to the
# outlet at $y = L$. The electrolyte enters the inlet at the velocity
# $v_{\text{in}}$ with the inlet concentrations, and leaves the outlet at a
# fixed pressure. The current density $j$, negative on charge, enters the
# solid at the current collector and leaves the electrolyte at the membrane,
# which passes only protons. We compare the profiles along the line
# $x = W/2$.
#
# The width and the outlet pressure are from {footcite}`MunozPerales2022`; the
# height and the current density are chosen:


# +
def values(table: dict[str, tuple[float, str]]) -> dict[str, float]:
    """Strip the units from a table of parameters.

    Args:
        table: The value and the unit of each parameter, by name.

    Returns:
        The value of each parameter, by name.
    """
    return {name: value for name, (value, _) in table.items()}


GEOMETRY = {
    "width": (2.5e-3, "m"),
    "height": (1e-2, "m"),
}
BOUNDARY_CONDITIONS = {
    "current_density": (-0.5, "A/m^2"),
    "outlet_pressure": (0.0, "Pa"),
}
p = values(GEOMETRY) | values(BOUNDARY_CONDITIONS)
# -

# ## Symbolic models of the flow and the half-cell
#
# Each ion has its charge number, its diffusivity, in m²/s, and its inlet
# concentration, in mol/m³. The diffusivities of $\mathrm{H^+}$,
# $\mathrm{HSO_4^-}$ and $\mathrm{SO_4^{2-}}$ are from {footcite}`Knehr2012`,
# the rest from {footcite}`MunozPerales2022`, and the inlet concentrations are
# chosen:

# +
IONS = {
    "V2": (2, 8.10e-12, 300.0),
    "V3": (3, 1.65e-11, 300.0),
    "H": (1, 9.312e-9, 1000.0),
    "HSO4": (-1, 1.33e-9, 1000.0),
    "SO4": (-2, 1.065e-9, None),
}
ELECTROLYTE = {
    "temperature": (298.15, "K"),
    "density": (1399.8, "kg/m^3"),
    "viscosity": (6.963e-3, "Pa s"),
}
p |= values(ELECTROLYTE)
# -

# Sulfate has no inlet concentration of its own: the electrolyte is neutral,
# $\sum_k z_k c_k = 0$, which gives it from the other ions:

# +
inlet = {ion: c for ion, (_, _, c) in IONS.items() if c is not None}
inlet["SO4"] = -sum(IONS[ion][0] * c for ion, c in inlet.items()) / IONS["SO4"][0]
print(f"Sulfate at the inlet: {inlet['SO4']:g} mol/m^3")
# -

# The {py:class}`Electrolyte <sumfem.electrochemistry.Electrolyte>` of these
# ions fills a domain of quadrilaterals. Its length scale, the width of the
# felt, sets the scale of gradients in the scaled equations:

# +
domain = symbolic.Domain("felt", "quadrilateral", length_scale=p["width"])
ions = [Ion(name, z, diffusivity) for name, (z, diffusivity, _) in IONS.items()]
electrolyte = Electrolyte("electrolyte", domain, ions, **values(ELECTROLYTE))
# -

# The felt is a {py:class}`FibrousMedium <sumfem.models.FibrousMedium>`, with
# the Kozeny-Carman constant from {footcite}`Shah2008` and the rest from
# {footcite}`MunozPerales2022`:

# +
FELT = {
    "porosity": (0.94, "-"),
    "fiber_diameter": (0.5e-6, "m"),
    "kozeny_carman_constant": (5.55, "-"),
}
p |= values(FELT)
medium = FibrousMedium("felt", domain, **values(FELT))
# -

# The flow is a {py:class}`Darcy <sumfem.models.Darcy>` model, Eq. (23) of the
# paper, with an inflow at the inlet and a fixed outlet pressure. The inlet
# velocity is a parameter, set before each run. Its default, which also scales
# the pressure, is the inlet velocity $Q / (W D)$ of the lowest flow rate $Q$
# of the experiments of {footcite}`MunozPerales2022`, through their felt of
# depth $D$:

# +
EXPERIMENT = {
    "flow_rate": (5e-6 / 60.0, "m^3/s"),
    "depth": (3.0e-2, "m"),
}
experiment = values(EXPERIMENT)
representative_velocity = experiment["flow_rate"] / (p["width"] * experiment["depth"])
inflow = symbolic.Parameter(
    "inlet_velocity",
    domain,
    default=representative_velocity * syu.m / syu.second,
    unit=syu.m / syu.second,
)
resistance = float(symbolic.value_at_defaults(electrolyte.viscosity / medium.permeability))
pressure = symbolic.Field(
    "p",
    domain,
    ("Lagrange", 1),
    unit=syu.pascal,
    scale=resistance * representative_velocity * p["height"],
)
darcy = Darcy("darcy", pressure, medium.permeability, electrolyte.viscosity)
flow = darcy + BoundaryFlux("inflow", pressure, inflow, ("Inlet",))
outlet = symbolic.DirichletBC(pressure, "Outlet", p["outlet_pressure"])
# -

# The felt is a {py:class}`PorousElectrode <rfbnics.materials.PorousElectrode>`,
# on which the {py:class}`RedoxCouple <rfbnics.materials.RedoxCouple>`
# $\mathrm{V^{2+} \rightleftharpoons V^{3+} + e^-}$ reacts; discharge oxidizes
# it, as in the negative half-cell. The transfer coefficients are from
# {footcite}`Shah2008`, the rest from {footcite}`MunozPerales2022`:

# +
ELECTRODE = {
    "conductivity": (3402.1, "S/m"),
    "specific_area": (2.3e4, "1/m"),
}
KINETICS = {
    "rate_constant": (2.5e-7, "m/s"),
    "formal_potential": (-0.36, "V"),
    "anodic_transfer": (0.5, "-"),
    "cathodic_transfer": (0.5, "-"),
}
p |= values(ELECTRODE) | values(KINETICS)
electrode = PorousElectrode("felt", medium, **values(ELECTRODE))
couple = RedoxCouple("V2", "V3", **values(KINETICS), oxidation_on_discharge=True)
# -

# The {py:class}`RedoxHalfCell <rfbnics.cells.RedoxHalfCell>` of
# {eq}`redox-half-cell` combines them in the velocity of the flow, with the
# mass transfer of
# {py:class}`FiberCorrelation <sumfem.electrochemistry.FiberCorrelation>`. With
# the current density given at both boundaries, the potentials are determined
# up to a common constant; the half-cell fixes it with a zero mean of $\phi_l$
# over the membrane, through a Lagrange multiplier, its gauge:

# +
cell = RedoxHalfCell(
    domain,
    electrolyte,
    {ion: inlet[ion] for ion in ("V2", "V3", "H", "HSO4")},
    couple,
    electrode,
    velocity=darcy.superficial_velocity,
    mass_transfer=FiberCorrelation(),
    outlet=("Outlet",),
    proton_flux="H",
    current=p["current_density"],
)
# -

# ## Unit checks and scaled equations
#
# We check the units of every equation and scale it to order one. The time
# derivatives of the half-cell, with backward Euler, take the residence time
# $L / v_{\text{in}}$ of the representative flow, in s, as their reference
# time:

# +
time_scale = p["height"] / representative_velocity
flow_system = symbolic.build_system(flow, check_units=True, factorize_equations=True)
cell_system = symbolic.build_system(
    cell.model,
    substitutions=solvers.BDF(1).substitutions(cell.model),
    check_units=True,
    factorize_equations=True,
    time_scale=time_scale,
)
for name, scale in {**flow_system.equation_scales, **cell_system.equation_scales}.items():
    print(f"{name:10s} {scale:.3e}")
# -

# ## Steady states at four inlet velocities
#
# The mesh, see {py:func}`create_rectangle <rfbnics.meshes.create_rectangle>`:

# +
marked = meshes.create_rectangle(25, 100, p["width"], p["height"])
# -

# We discretize once. Each step takes at least one Newton iteration, which
# prevents a false steady state:

# +
conditions = cell.inlet_conditions("Inlet")
disc = discrete.discretize(
    [flow_system, outlet, cell.model, *conditions],
    discrete.DomainMaps({domain: marked}),
    max_quadrature_degree=4,
)
flow_solver = solvers.Solver(disc[flow_system], [outlet])
simulation = solvers.Simulation(
    disc,
    cell.model,
    conditions,
    clock=symbolic.Clock(domain),
    scheme=solvers.BDF(1),
    petsc_options={
        "snes_linesearch_type": "bt",
        "snes_max_it": 100,
        "snes_force_iteration": True,
    },
    check_units=True,
    factorize_equations=True,
    time_scale=time_scale,
)
# -

# Fig. 3 compares three inlet velocities, in m/s, to which we add the
# representative one. For each, the Péclet and
# Damköhler numbers of Appendix C of the paper, the cell Péclet number, and the
# fraction $X$ of the inlet $\mathrm{V^{2+}}$ converted over the height, with
# the smallest effective diffusivity $D$ and the largest cell diameter $h$:
#
# $$
# \begin{aligned}
#   \mathrm{Pe} &= \frac{v_{\text{in}} L}{D}, \\
#   \mathrm{Da}_c &= \frac{a k_0 L}{v_{\text{in}}}, \\
#   \mathrm{Pe}_h &= \frac{v_{\text{in}} h}{2 D}, \\
#   X &= \frac{|j| L}{W F c^{\text{in}}_{\mathrm{V^{2+}}} v_{\text{in}}}.
# \end{aligned}
# $$ (approach-numbers)

# +
velocities = [1e-7, 1e-6, 1e-5, representative_velocity]
F, R = scipy.constants.physical_constants["Faraday constant"][0], scipy.constants.R
mesh = disc.function(pressure).function_space.mesh
tdim = mesh.topology.dim
cells = np.arange(mesh.topology.index_map(tdim).size_local, dtype=np.int32)
h = mesh.comm.allreduce(mesh.h(tdim, cells).max(initial=0.0), op=MPI.MAX)
diffusivity = p["porosity"] ** 1.5 * min(d for _, d, _ in IONS.values())
for v in velocities:
    peclet = v * p["height"] / diffusivity
    damkohler = p["specific_area"] * p["rate_constant"] * p["height"] / v
    mesh_peclet = v * h / (2.0 * diffusivity)
    converted = abs(p["current_density"]) * p["height"] / (p["width"] * F * inlet["V2"] * v)
    print(
        f"v = {v:.1e} m/s: Pe = {peclet:.2e}, Da_c = {damkohler:.2e}, "
        f"Pe_h = {mesh_peclet:.2e}, X = {converted:.2e}"
    )
# -

# Pe is large at every velocity, but $\mathrm{Da}_c$ falls below one only at
# the representative velocity; the small current keeps $X$ small already at
# the slower ones. $\mathrm{Pe}_h$ exceeds one at the faster velocities, yet
# the profiles stay monotone.
#
# The function below sets the inlet velocity, solves the flow, runs the
# half-cell to its steady state with doubling time steps, see
# {py:class}`SteadyState <rfbnics.operation.potentiostatic.SteadyState>`, and
# evaluates the profiles at points along the line $x = W/2$:

# +
line = ([p["width"] / 2, 0.0], [p["width"] / 2, p["height"]])
points_along = 201


def solve_full(velocity: float) -> dict[str, np.ndarray]:
    """Run the half-cell at an inlet velocity to its steady state.

    Args:
        velocity: The inlet velocity, in m/s.

    Returns:
        The coordinate y along the line, and the concentrations of V2+ and
        V3+ and the overpotential there.
    """
    disc.set({inflow: velocity})
    flow_solver.solve()
    cell.initialize(disc)
    simulation.restart()
    reference = inlet["V2"]
    steady = SteadyState(disc, cell, reference, (-0.05 * reference, 10.0 * reference))
    steps = simulation.run_until(steady, (min(0.1 * 2**k, 1e5) for k in range(200)))
    print(f"v = {velocity:.1e} m/s: steady after {steps} steps")
    # The overpotential, with the equilibrium potential of the local concentrations
    space = disc.function(cell.phi_s).function_space
    overpotential = dolfinx.fem.Function(space)
    overpotential.interpolate(
        dolfinx.fem.Expression(
            disc[cell.reaction.overpotential()], space.element.interpolation_points
        )
    )
    profiles = {}
    for name, function in (
        ("V2", disc.function(cell.concentrations["V2"])),
        ("V3", disc.function(cell.concentrations["V3"])),
        ("eta", overpotential),
    ):
        points, along = evaluate_over_line(function, *line, points_along)
        profiles["y"], profiles[name] = points[:, 1], along[:, 0]
    return profiles


full = {velocity: solve_full(velocity) for velocity in velocities}
# -

# ## Solution in the UCC limit
#
# The parameters of {eq}`approach-ucc`, {eq}`approach-ucc-mass-transfer` and
# {eq}`approach-ucc-kinetics` follow from the inlet concentrations by Eqs. (9),
# (14) and (16) of the paper, with SciPy's constants, and the mass-transfer
# coefficients from the Sherwood correlation of
# {py:class}`FiberCorrelation <sumfem.electrochemistry.FiberCorrelation>`:

# +
thermal = R * p["temperature"] / F
porosity = p["porosity"]
sigma_eff = (1.0 - porosity) ** 1.5 * p["conductivity"]
kappa_eff = (F / thermal) * sum(
    z**2 * porosity**1.5 * diffusivity * inlet[ion] for ion, (z, diffusivity, _) in IONS.items()
)
i0 = F * p["rate_constant"] * np.sqrt(inlet["V2"] * inlet["V3"])
equilibrium = p["formal_potential"] - thermal * np.log(inlet["V2"] / inlet["V3"])
correlation = FiberCorrelation()
reynolds = p["density"] * representative_velocity * p["fiber_diameter"] / p["viscosity"]
sherwood = correlation.sherwood_factor * reynolds**correlation.reynolds_exponent
transfer = {ion: sherwood * IONS[ion][1] / p["fiber_diameter"] for ion in ("V2", "V3")}
print(f"sigma_eff = {sigma_eff:.4g} S/m, kappa_eff = {kappa_eff:.4g} S/m")
print(f"i0 = {i0:.4g} A/m^2, E_eq = {equilibrium:.4g} V")
print(f"m_red = {transfer['V2']:.3g} m/s, m_ox = {transfer['V3']:.3g} m/s")
# -

# The charge balances {eq}`approach-ucc` as
# {py:class}`Conduction <sumfem.models.Conduction>`,
# {py:class}`Source <sumfem.models.Source>` and
# {py:class}`BoundaryFlux <sumfem.models.BoundaryFlux>` components, with the
# interfacial current density of either limit:

# +
domain = symbolic.Domain("felt", "quadrilateral", length_scale=p["width"])
phi_s = symbolic.Field("phi_s", domain, ("Lagrange", 1), unit=syu.volt)
phi_l = symbolic.Field("phi_l", domain, ("Lagrange", 1), unit=syu.volt)
eta = phi_s - phi_l - equilibrium
forward = ufl.exp(p["anodic_transfer"] * eta / thermal)
backward = ufl.exp(-p["cathodic_transfer"] * eta / thermal)
currents = {
    "fast mass transfer": 2.0 * i0 * ufl.sinh(eta / (2.0 * thermal)),
    "mass transfer": i0
    * (forward - backward)
    / (
        1.0
        + i0 * forward / (F * transfer["V2"] * inlet["V2"])
        + i0 * backward / (F * transfer["V3"] * inlet["V3"])
    ),
}
j = p["current_density"]
limits, overpotentials = {}, {}
previous = None
for name, current in currents.items():
    reaction = p["specific_area"] * current
    ucc_model = (
        Conduction("solid", phi_s, sigma_eff)
        + Source("solid_reaction", phi_s, -reaction)
        + BoundaryFlux("collector_current", phi_s, j, ("CurrentCollector",))
        + Conduction("electrolyte", phi_l, kappa_eff)
        + Source("electrolyte_reaction", phi_l, reaction)
        + BoundaryFlux("membrane_current", phi_l, -j, ("Membrane",))
    )
    disc = discrete.discretize([ucc_model], discrete.DomainMaps({domain: marked}))
    # Newton's method for the limit with mass transfer starts from the solution
    # of fast mass transfer, near which its rate is not yet limited
    if previous is not None:
        for field in (phi_s, phi_l):
            disc.function(field).interpolate(previous.function(field))
    solvers.Solver(disc[ucc_model], [], petsc_options={"snes_linesearch_type": "bt"}).solve()
    previous = disc
    space = disc.function(phi_s).function_space
    ucc_overpotential = dolfinx.fem.Function(space)
    ucc_overpotential.interpolate(
        dolfinx.fem.Expression(disc[eta], space.element.interpolation_points)
    )
    points, along = evaluate_over_line(ucc_overpotential, *line, points_along)
    limits[name] = {"y": points[:, 1], "eta": along[:, 0]}
    overpotentials[name] = ucc_overpotential
ucc = limits["mass transfer"]
# -

# The UCC limit is independent of $y$, so across the width its overpotential
# follows an ODE, as in {doc}`ucc_wang_comparison`, here with the current of
# {eq}`approach-ucc-mass-transfer`. With the current density $i_l$ of the
# electrolyte, it reads
#
# $$
# \begin{aligned}
#   \frac{\mathrm{d}\eta}{\mathrm{d}x} &= -\frac{j - i_l}{\sigma_{\text{eff}}}
#     + \frac{i_l}{\kappa_{\text{eff}}}, \\
#   \frac{\mathrm{d}i_l}{\mathrm{d}x} &= a i(\eta), \\
#   i_l(0) &= 0, \\
#   i_l(W) &= j,
# \end{aligned}
# $$ (approach-ucc-ode)
#
# the general form of Eq. (45) of the paper. We solve it with
# {py:func}`scipy.integrate.solve_bvp` and compare it with the limit with mass
# transfer across the width, at mid-height:


# +
def current_with_mass_transfer(overpotential: np.ndarray) -> np.ndarray:
    """Evaluate the current density {eq}`approach-ucc-mass-transfer`.

    Args:
        overpotential: The overpotential, in V.

    Returns:
        The interfacial current density, in A/m^2.
    """
    forward = np.exp(p["anodic_transfer"] * overpotential / thermal)
    backward = np.exp(-p["cathodic_transfer"] * overpotential / thermal)
    return (
        i0
        * (forward - backward)
        / (
            1.0
            + i0 * forward / (F * transfer["V2"] * inlet["V2"])
            + i0 * backward / (F * transfer["V3"] * inlet["V3"])
        )
    )


def solve_ucc_ode():
    """Solve {eq}`approach-ucc-ode` across the width.

    Returns:
        The result of ``solve_bvp``, whose ``sol`` gives the overpotential and
        the current density of the electrolyte at any x.
    """

    def rates(x, y):
        overpotential, current = y
        reaction = p["specific_area"] * current_with_mass_transfer(overpotential)
        return np.vstack([-(j - current) / sigma_eff + current / kappa_eff, reaction])

    def boundary(start, end):
        return np.array([start[1], end[1] - j])

    x = np.linspace(0.0, p["width"], 60)
    guess = np.vstack([np.full(x.size, ucc["eta"].mean()), j * x / p["width"]])
    solution = solve_bvp(rates, boundary, x, guess, tol=1e-10, max_nodes=10**7)
    assert solution.success, solution.message
    return solution


across = ([0.0, p["height"] / 2], [p["width"], p["height"] / 2])
points, along = evaluate_over_line(overpotentials["mass transfer"], *across, points_along)
reference = solve_ucc_ode().sol(points[:, 0])[0]
ode_error = np.linalg.norm(along[:, 0] - reference) / np.linalg.norm(reference)
print(f"Relative L2 error against the ODE across the width: {ode_error:.2e}")
# -

# RFBniCS's limit with mass transfer agrees with the ODE:

assert ode_error < 1e-3

# ## Profiles of the concentrations and the overpotential
#
# The faster the flow, the closer the concentrations stay to their inlet values:

assert (
    np.abs(full[velocities[-1]]["V2"] - inlet["V2"]).max()
    < np.abs(full[velocities[0]]["V2"] - inlet["V2"]).max()
)

# Panel (a) shows both concentrations, and panel (b) the overpotential. Each
# panel is a figure of its own, written as a PDF file to the folder `results`,
# as for Fig. 4. We first write the profiles:


# +
def velocity_label(velocity: float) -> str:
    """Write a velocity in the legend of a figure.

    Args:
        velocity: The velocity, in m/s.

    Returns:
        The velocity with one decimal, times a power of ten, in m/s.
    """
    mantissa, exponent = f"{velocity:.1e}".split("e")
    return rf"$v = {mantissa} \times 10^{{{int(exponent)}}}$ m/s"


results = pathlib.Path("results")
results.mkdir(exist_ok=True)
for velocity, profiles in full.items():
    np.savetxt(
        results / f"ucc_limit_approach_v{velocity:.1e}.csv",
        np.column_stack([profiles["y"], profiles["V2"], profiles["V3"], profiles["eta"]]),
        delimiter=",",
        header="y_m,c_V2_mol_per_m3,c_V3_mol_per_m3,eta_V",
        comments="",
    )
panel_size = (5.0, 3.6)
# -

# Panel (a) shows the concentrations of $\mathrm{V^{2+}}$ and $\mathrm{V^{3+}}$
# along the line, and those of the UCC limit, the inlet concentrations.
# $\mathrm{V^{2+}}$ approaches its limit from above and $\mathrm{V^{3+}}$ from
# below:

# +
figure, (top, bottom) = plt.subplots(2, 1, figsize=(5.0, 5.4), sharex=True, layout="constrained")
for axes, name, label in ((top, "V2", r"V$^{2+}$"), (bottom, "V3", r"V$^{3+}$")):
    for velocity, profiles in full.items():
        axes.plot(1e3 * profiles["y"], profiles[name], label=velocity_label(velocity))
    axes.axhline(inlet[name], linestyle=":", color="k", label="UCC")
    axes.set_ylabel(rf"{label} (mol m$^{{-3}}$)")
    axes.grid(True)
bottom.set_xlabel("Position from inlet to outlet, $y$ (mm)")
top.legend(fontsize="small")
figure.savefig(results / "ucc_limit_approach_concentrations.pdf")
plt.show()
# -

# The faster the flow, the closer the overpotential comes to that of the UCC
# limit with mass transfer. At the representative velocity, it lies closer to
# that limit than to the limit of fast mass transfer:

assert (
    np.abs(full[velocities[-1]]["eta"] - ucc["eta"]).max()
    < np.abs(full[velocities[0]]["eta"] - ucc["eta"]).max()
)
assert np.linalg.norm(full[velocities[-1]]["eta"] - ucc["eta"]) < np.linalg.norm(
    full[velocities[-1]]["eta"] - limits["fast mass transfer"]["eta"]
)

# Panel (b) shows the magnitude of the overpotential along the line, on a
# logarithmic scale, as it falls by orders of magnitude with the flow. The
# dashed line is the UCC limit with the mass transfer of the representative
# velocity, {eq}`approach-ucc-mass-transfer`, and the dotted line the limit of
# fast mass transfer, {eq}`approach-ucc-kinetics`:

# +
figure, axes = plt.subplots(figsize=panel_size, layout="constrained")
for velocity, profiles in full.items():
    axes.semilogy(1e3 * profiles["y"], np.abs(profiles["eta"]), label=velocity_label(velocity))
axes.semilogy(1e3 * ucc["y"], np.abs(ucc["eta"]), "--", color="k", label="UCC")
fast = limits["fast mass transfer"]
axes.semilogy(1e3 * fast["y"], np.abs(fast["eta"]), ":", color="k", label="UCC, fast mass transfer")
axes.set_xlabel("Position from inlet to outlet, $y$ (mm)")
axes.set_ylabel(r"Overpotential $|\eta|$ (V)")
axes.grid(True)
axes.legend(fontsize="small")
figure.savefig(results / "ucc_limit_approach_overpotential.pdf")
plt.show()
# -

# ## Discretizations of the concentrations
#
# The steady states above take continuous concentrations. RFBniCS has five
# discretizations of the concentrations, by finite elements (FE) or finite
# volumes (FV), each shown on a problem of advection and diffusion in the sumfem
# documentation:
#
# - **Continuous FE**: Lagrange elements,
#   {py:class}`RedoxHalfCell <rfbnics.cells.RedoxHalfCell>`, see
#   [Continuous Galerkin](https://scientificcomputing.github.io/sumfem/main/docs/high_peclet/01_continuous_galerkin.html).
# - **Discontinuous FE**: discontinuous concentrations of degree one, with
#   upwinding and weighted averages on the facets,
#   {py:class}`DiscontinuousHalfCell <rfbnics.cells.DiscontinuousHalfCell>`,
#   see [Discontinuous Galerkin with weighted averages](https://scientificcomputing.github.io/sumfem/main/docs/high_peclet/02_weighted_averages.html).
# - **FV**: piecewise constants with upwind two-point fluxes and a
#   non-orthogonal correction by least-squares gradients,
#   {py:class}`FiniteVolumeHalfCell <rfbnics.cells.FiniteVolumeHalfCell>`,
#   see [Two-point finite volumes](https://scientificcomputing.github.io/sumfem/main/docs/high_peclet/03_two_point_fluxes.html).
# - **Condensed FV**: the FV half-cell, whose Newton
#   steps eliminate the least-squares gradients, see
#   [Condensing the gradients](https://scientificcomputing.github.io/sumfem/main/docs/high_peclet/03_two_point_fluxes.html#volumes-section-condensation).
# - **Hybrid FV**: piecewise constants with unknowns on the facets,
#   {py:class}`HybridFiniteVolumeHalfCell <rfbnics.cells.HybridFiniteVolumeHalfCell>`,
#   see [Hybrid finite volumes](https://scientificcomputing.github.io/sumfem/main/docs/high_peclet/04_hybrid_finite_volumes.html).
#
# The finite volume half-cells need simplices, so we compare all of them on the
# same mesh of triangles. The slowest flow lies far from the UCC limit, so the
# comparison leaves it out. The helper below builds the models of this example
# on a domain of triangles, runs the half-cell to its steady state at each
# faster inlet velocity, and returns the profiles along the line and the time
# of each run:


# +
def solve_with(
    cls: type[HalfCell], condense: bool = False, **options
) -> dict[float, dict[str, np.ndarray | float]]:
    """Run a discretization of the half-cell to steady states above the slowest flow.

    Args:
        cls: The class of the half-cell.
        condense: Whether each Newton step eliminates the least-squares
            gradients of the concentrations.
        options: More arguments of the half-cell, e.g. its inlet.

    Returns:
        For each inlet velocity but the slowest: the coordinate y along the
        line, the concentrations of V2+ and V3+ and the overpotential there,
        and the time of the run to the steady state, in s.
    """
    triangles = symbolic.Domain("felt", "triangle", length_scale=p["width"])
    mesh = meshes.create_rectangle(25, 100, p["width"], p["height"], cell_type="triangle")
    fluid = Electrolyte("electrolyte", triangles, ions, **values(ELECTROLYTE))
    felt = FibrousMedium("felt", triangles, **values(FELT))
    speed = symbolic.Parameter(
        "inlet_velocity",
        triangles,
        default=representative_velocity * syu.m / syu.second,
        unit=syu.m / syu.second,
    )
    head = symbolic.Field(
        "p",
        triangles,
        ("Lagrange", 1),
        unit=syu.pascal,
        scale=resistance * representative_velocity * p["height"],
    )
    darcy_flow = Darcy("darcy", head, felt.permeability, fluid.viscosity)
    flow_equations = symbolic.build_system(
        darcy_flow + BoundaryFlux("inflow", head, speed, ("Inlet",)),
        check_units=True,
        factorize_equations=True,
    )
    exit_pressure = symbolic.DirichletBC(head, "Outlet", p["outlet_pressure"])
    half_cell = cls(
        triangles,
        fluid,
        {ion: inlet[ion] for ion in ("V2", "V3", "H", "HSO4")},
        couple,
        PorousElectrode("felt", felt, **values(ELECTRODE)),
        velocity=darcy_flow.superficial_velocity,
        mass_transfer=FiberCorrelation(),
        outlet=("Outlet",),
        proton_flux="H",
        current=p["current_density"],
        **options,
    )
    if cls is RedoxHalfCell:
        inlet_values = half_cell.inlet_conditions("Inlet")
    elif cls is HybridFiniteVolumeHalfCell:
        inlet_values = half_cell.inlet_conditions()
    else:
        inlet_values = []
    discretized = discrete.discretize(
        [flow_equations, exit_pressure, half_cell.model, *inlet_values],
        discrete.DomainMaps({triangles: mesh}),
        max_quadrature_degree=4,
    )
    flow_steps = solvers.Solver(discretized[flow_equations], [exit_pressure])
    eliminated = {"condensed": list(half_cell.gradients.values())} if condense else {}
    stepper = solvers.Simulation(
        discretized,
        half_cell.model,
        inlet_values,
        clock=symbolic.Clock(triangles),
        scheme=solvers.BDF(1),
        petsc_options={
            "snes_linesearch_type": "bt",
            "snes_max_it": 100,
            "snes_force_iteration": True,
        },
        check_units=True,
        factorize_equations=True,
        time_scale=time_scale,
        **eliminated,
    )
    runs = {}
    for velocity in velocities[1:]:
        start = time.perf_counter()
        discretized.set({speed: velocity})
        flow_steps.solve()
        half_cell.initialize(discretized)
        stepper.restart()
        reference = inlet["V2"]
        steady = SteadyState(
            discretized, half_cell, reference, (-0.05 * reference, 10.0 * reference)
        )
        stepper.run_until(steady, (min(0.1 * 2**k, 1e5) for k in range(200)))
        run = {"seconds": time.perf_counter() - start}
        space = discretized.function(half_cell.phi_s).function_space
        overpotential = dolfinx.fem.Function(space)
        overpotential.interpolate(
            dolfinx.fem.Expression(
                discretized[half_cell.reaction.overpotential()],
                space.element.interpolation_points,
            )
        )
        for name, function in (
            ("V2", discretized.function(half_cell.concentrations["V2"])),
            ("V3", discretized.function(half_cell.concentrations["V3"])),
            ("eta", overpotential),
        ):
            points, along = evaluate_over_line(function, *line, points_along)
            run["y"], run[name] = points[:, 1], along[:, 0]
        runs[velocity] = run
    return runs


# -

# We measure each discretization against the UCC solution {eq}`approach-ucc`
# along the line $x = W/2$. The UCC overpotential $\eta_{\text{UCC}}$ is that
# of the limit with mass transfer above, and the UCC concentrations are the inlet
# concentrations. For the overpotential and both concentrations $q$, the
# relative error is
#
# $$
# \begin{aligned}
#   E(q) &= \frac{\| q - q_{\text{UCC}} \|}{\| q_{\text{UCC}} \|},
# \end{aligned}
# $$ (approach-ucc-error)
#
# with the Euclidean norms of the values at the points of the line:


# +
def ucc_errors(run: dict[str, np.ndarray | float]) -> dict[str, float]:
    """Compute the relative errors {eq}`approach-ucc-error` of a run.

    Args:
        run: The profiles of a run, as returned by `solve_with`.

    Returns:
        The relative error of the overpotential and of both concentrations.
    """
    limit = {"eta": ucc["eta"], "V2": inlet["V2"], "V3": inlet["V3"]}
    errors = {}
    for name, reference in limit.items():
        reference = np.broadcast_to(reference, run[name].shape)
        errors[name] = np.linalg.norm(run[name] - reference) / np.linalg.norm(reference)
    return errors


# -

# We run the five discretizations:

# +
DISCRETIZATIONS = {
    "continuous FE": (RedoxHalfCell, {}),
    "discontinuous FE": (DiscontinuousHalfCell, {"inlet": ("Inlet",)}),
    "FV": (FiniteVolumeHalfCell, {"inlet": ("Inlet",)}),
    "condensed FV": (
        FiniteVolumeHalfCell,
        {"inlet": ("Inlet",), "condense": True},
    ),
    "hybrid FV": (HybridFiniteVolumeHalfCell, {"inlet": ("Inlet",)}),
}
compared = {label: solve_with(cls, **options) for label, (cls, options) in DISCRETIZATIONS.items()}
errors = {
    label: {velocity: ucc_errors(run) for velocity, run in runs.items()}
    for label, runs in compared.items()
}
# -

# The faster the flow, the closer every discretization comes to the UCC limit:

for by_velocity in errors.values():
    for name in ("eta", "V2", "V3"):
        along = [by_velocity[velocity][name] for velocity in velocities[1:]]
        assert all(slower > faster for slower, faster in zip(along, along[1:], strict=False))

# The table lists the errors {eq}`approach-ucc-error` of each discretization at
# the representative velocity, and the time of its run to the steady state:

# +
representative = velocities[-1]
columns = {"eta": "E(η)", "V2": "E(V²⁺)", "V3": "E(V³⁺)"}
table = pd.DataFrame.from_dict(
    {
        label: {
            **{
                column: f"{by_velocity[representative][name]:.1e}"
                for name, column in columns.items()
            },
            "Time (s)": f"{compared[label][representative]['seconds']:.0f}",
        }
        for label, by_velocity in errors.items()
    },
    orient="index",
).rename_axis(columns="Discretization")
display(table)
# -

# ## References
#
# ```{footbibliography}
# ```
