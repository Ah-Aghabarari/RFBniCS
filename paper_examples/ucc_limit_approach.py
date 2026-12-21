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
# We charge the negative half-cell of a vanadium redox flow battery in two
# dimensions, at a constant current density, with the electrolyte flowing
# through the felt. The felt has the thickness $W$, from the current collector
# at $x = 0$ to the membrane at $x = W$, and the height $L$, from the inlet at
# $y = 0$ to the outlet at $y = L$. For each of several inlet velocities, the
# full model runs to its steady state. We compare it with the reduced model of
# the uniform-concentration charge-conservation (UCC) limit along the line
# $x = W/2$. In the UCC limit, the concentrations equal the inlet
# concentrations throughout the felt, so only the two potentials are
# unknowns. The UCC limit is verified against a reference ODE solution in
# {doc}`ucc_wang_comparison`.
#
# We show how to:
#
# - Build the half-cell with Darcy flow from a table of parameters
# - Run it to its steady state with growing time steps
# - Solve the charge balances of the UCC limit at the inlet concentrations
#
# The result is Fig. 3 of the RFBniCS paper {footcite}`Aghabarari2026`, with
# the parameters of its Table I, several from {footcite}`MunozPerales2022`.
#
# ## The full model
#
# The felt, of porosity $\varepsilon$, holds two phases that overlap
# everywhere: the solid, of potential $\phi_s$, and the electrolyte in its
# pores, of potential $\phi_l$. The electrolyte holds the ions
# $\mathrm{V^{2+}}$, $\mathrm{V^{3+}}$, $\mathrm{H^+}$, $\mathrm{HSO_4^-}$ and
# $\mathrm{SO_4^{2-}}$, of concentrations $c_k$ and charge numbers $z_k$.
# Charge is conserved in both phases, and each ion but sulfate is stored,
# transported and produced; sulfate follows from electroneutrality:
#
# $$
# \begin{aligned}
#   -\nabla \cdot (\sigma_{\text{eff}} \nabla \phi_s) &= -a i_F, \\
#   \nabla \cdot \mathbf{i}_l &= a i_F, \\
#   \varepsilon \frac{\partial c_k}{\partial t} + \nabla \cdot \mathbf{N}_k &= s_k, \\
#   \sum_k z_k c_k &= 0.
# \end{aligned}
# $$ (approach-half-cell)
#
# In {eq}`approach-half-cell`, $a$ is the specific area and $i_F$ the Faradaic
# current density on it, positive for oxidation. The effective conductivity of
# the solid, the effective diffusivities, the Nernst-Planck flux of diffusion,
# migration and advection with the superficial velocity $\mathbf{v}$, the
# current density of the electrolyte and the production by the reaction are:
#
# $$
# \begin{aligned}
#   \sigma_{\text{eff}} &= (1 - \varepsilon)^{3/2} \sigma, \\
#   D_k^{\text{eff}} &= \varepsilon^{3/2} D_k, \\
#   \mathbf{N}_k &= -D_k^{\text{eff}} \nabla c_k
#     - \frac{z_k F}{R T} D_k^{\text{eff}} c_k \nabla \phi_l + \mathbf{v} c_k, \\
#   \mathbf{i}_l &= F \sum_k z_k \mathbf{N}_k, \\
#   s_{\mathrm{V^{2+}}} &= -\frac{a i_F}{F}, \\
#   s_{\mathrm{V^{3+}}} &= \frac{a i_F}{F}.
# \end{aligned}
# $$ (approach-terms)
#
# Advection adds nothing to $\mathbf{i}_l$ by electroneutrality, and the other
# ions are not produced.
#
# The reaction $\mathrm{V^{2+} \rightleftharpoons V^{3+} + e^-}$ proceeds at
# the Butler-Volmer current density, with transfer coefficients of one half:
#
# $$
# \begin{aligned}
#   i_F &= F k_0 \sqrt{c_{\mathrm{V^{2+}}} c_{\mathrm{V^{3+}}}}
#     \left( \frac{c^{\text{surf}}_{\mathrm{V^{2+}}}}{c_{\mathrm{V^{2+}}}}
#     e^{F \eta / (2 R T)}
#     - \frac{c^{\text{surf}}_{\mathrm{V^{3+}}}}{c_{\mathrm{V^{3+}}}}
#     e^{-F \eta / (2 R T)} \right), \\
#   \eta &= \phi_s - \phi_l - E_{\text{eq}}, \\
#   E_{\text{eq}} &= E_0 - \frac{R T}{F}
#     \ln \frac{c_{\mathrm{V^{2+}}}}{c_{\mathrm{V^{3+}}}}.
# \end{aligned}
# $$ (approach-kinetics)
#
# The standard rate constant is $k_0$ and the formal potential $E_0$. The
# surface concentrations $c^{\text{surf}}$ differ from the bulk ones by the
# mass transfer to the fibers, of a coefficient that grows with the velocity
# {footcite}`Krishnamurthy2011`.
#
# The flow follows Darcy's law in the felt of permeability $K$, with the
# electrolyte's viscosity $\mu$:
#
# $$
# \begin{aligned}
#   \mathbf{v} &= -\frac{K}{\mu} \nabla p, \\
#   \nabla \cdot \mathbf{v} &= 0.
# \end{aligned}
# $$ (approach-darcy)
#
# The electrolyte enters the inlet at the velocity $v_{\text{in}}$ with the
# inlet concentrations, and leaves the outlet at a fixed pressure. The current
# density $j$, negative on charge, enters the solid at the current collector
# and leaves the electrolyte at the membrane, which passes only protons. Their
# flux there carries the current.
#
# ## The UCC limit
#
# A fast flow replaces the electrolyte before the reaction changes it, so the
# concentrations equal the inlet concentrations $c_k^{\text{in}}$ everywhere
# and are no longer unknowns. Only the charge balances remain, without the
# diffusion current:
#
# $$
# \begin{aligned}
#   -\nabla \cdot (\sigma_{\text{eff}} \nabla \phi_s) &= -a i_F, \\
#   -\nabla \cdot (\kappa_{\text{eff}} \nabla \phi_l) &= a i_F.
# \end{aligned}
# $$ (approach-ucc)
#
# The effective ionic conductivity follows from the inlet concentrations:
#
# $$
# \begin{aligned}
#   \kappa_{\text{eff}} &= \frac{F^2}{R T}
#     \sum_k z_k^2 D_k^{\text{eff}} c_k^{\text{in}}.
# \end{aligned}
# $$ (approach-conductivity)
#
# The surface concentrations equal the inlet ones, so {eq}`approach-kinetics`
# takes the hyperbolic-sine form at the inlet's exchange current density and
# equilibrium potential:
#
# $$
# \begin{aligned}
#   i_F &= 2 i_0 \sinh\left(\frac{F \eta}{2 R T}\right), \\
#   i_0 &= F k_0 \sqrt{c^{\text{in}}_{\mathrm{V^{2+}}} c^{\text{in}}_{\mathrm{V^{3+}}}}.
# \end{aligned}
# $$ (approach-ucc-kinetics)
#
# We import the relevant packages:

# + tags=["hide-input"]
import dataclasses
import pathlib

import dolfinx.fem
import matplotlib.pyplot as plt
import numpy as np
import scipy.constants
import sympy.physics.units as syu
import ufl
from sumfem import discrete, solvers, symbolic
from sumfem.electrochemistry import Electrolyte, FiberCorrelation, Ion
from sumfem.models import BoundaryFlux, Conduction, Darcy, FibrousMedium, Source
from sumfem.post_processing import evaluate_over_line

from rfbnics import meshes
from rfbnics.cells import RedoxHalfCell
from rfbnics.materials import PorousElectrode, RedoxCouple
from rfbnics.operation.potentiostatic import SteadyState

# -

# ## The parameters
#
# The parameters of Table I, each with its unit, in SI units:

# +
PARAMETERS = {
    "width": (2.5e-3, "m"),
    "height": (1e-2, "m"),
    "conductivity": (3402.1, "S/m"),
    "specific_area": (2.3e4, "1/m"),
    "porosity": (0.94, "-"),
    "viscosity": (6.963e-3, "Pa s"),
    "density": (1399.8, "kg/m^3"),
    "kozeny_carman_constant": (5.55, "-"),
    "fiber_diameter": (0.5e-6, "m"),
    "rate_constant": (2.5e-7, "m/s"),
    "formal_potential": (-0.36, "V"),
    "temperature": (298.15, "K"),
    "current_density": (-0.5, "A/m^2"),
    "outlet_pressure": (3e5, "Pa"),
}

for name, (value, unit) in PARAMETERS.items():
    print(f"{name:24s} {value:10.5g} {unit}")
p = {name: value for name, (value, _) in PARAMETERS.items()}
# -

# Each ion has its charge number, its diffusivity, in m²/s, and its inlet
# concentration, in mol/m³. Sulfate has none, as it follows from
# electroneutrality:

# +
IONS = {
    "V2": (2, 8.10e-12, 300.0),
    "V3": (3, 1.65e-11, 300.0),
    "H": (1, 9.312e-9, 1000.0),
    "HSO4": (-1, 1.33e-9, 1000.0),
    "SO4": (-2, 1.065e-9, None),
}

inlet = {ion: c for ion, (_, _, c) in IONS.items() if c is not None}
inlet["SO4"] = -sum(IONS[ion][0] * c for ion, c in inlet.items()) / IONS["SO4"][0]
print(f"Sulfate at the inlet: {inlet['SO4']:g} mol/m^3")
# -

# The inlet velocities run from slow to fast, and the profiles are evaluated at
# points along the line $x = W/2$:

velocities = [1e-7, 1e-6, 1e-5]
points_along = 201
F, R = scipy.constants.physical_constants["Faraday constant"][0], scipy.constants.R

# ## The symbolic models
#
# The function below writes the half-cell of {eq}`approach-half-cell` with a
# {py:class}`RedoxHalfCell <rfbnics.cells.RedoxHalfCell>`, and the flow of
# {eq}`approach-darcy` with a {py:class}`Darcy <sumfem.models.Darcy>` model, an
# inflow at the inlet and a fixed pressure at the outlet. The models are
# symbolic: they hold no mesh, only a domain of quadrilaterals, which a mesh
# binds when they are discretized. The pressure has the scale of the pressure
# drop of Darcy's law over the height, for the scaled equations below:


# +
@dataclasses.dataclass(frozen=True)
class Models:
    """The symbolic models of the half-cell and its flow.

    Attributes:
        domain: The domain of the felt.
        flow: The Darcy flow, with the inflow at the inlet.
        outlet: The pressure at the outlet.
        cell: The half-cell, in the flow.
    """

    domain: symbolic.Domain
    flow: symbolic.Residual
    outlet: symbolic.DirichletBC
    cell: RedoxHalfCell


def create_models(velocity: float) -> Models:
    """Create the symbolic models of the half-cell at an inlet velocity.

    Args:
        velocity: The inlet velocity, in m/s.

    Returns:
        The models.
    """
    domain = symbolic.Domain("felt", "quadrilateral")
    ions = [Ion(name, z, diffusivity) for name, (z, diffusivity, _) in IONS.items()]
    electrolyte = Electrolyte(
        "electrolyte", domain, ions, density=p["density"], viscosity=p["viscosity"]
    )
    medium = FibrousMedium(
        "felt",
        domain,
        porosity=p["porosity"],
        fiber_diameter=p["fiber_diameter"],
        kozeny_carman_constant=p["kozeny_carman_constant"],
    )
    electrode = PorousElectrode(
        "felt", medium, conductivity=p["conductivity"], specific_area=p["specific_area"]
    )
    couple = RedoxCouple(
        "V2", "V3", p["rate_constant"], p["formal_potential"], oxidation_on_discharge=True
    )
    resistance = float(symbolic.value_at_defaults(electrolyte.viscosity / medium.permeability))
    pressure = symbolic.Field(
        "p", domain, ("Lagrange", 1), unit=syu.pascal, scale=resistance * velocity * p["height"]
    )
    darcy = Darcy("darcy", pressure, medium.permeability, electrolyte.viscosity)
    inflow = symbolic.Parameter(
        "inlet_velocity", domain, default=velocity * syu.m / syu.second, unit=syu.m / syu.second
    )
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
    return Models(
        domain=domain,
        flow=darcy + BoundaryFlux("inflow", pressure, inflow, ("Inlet",)),
        outlet=symbolic.DirichletBC(pressure, "Outlet", p["outlet_pressure"]),
        cell=cell,
    )


# -

# ## Units and scaling
#
# Before any mesh, we check that every equation has consistent units, and
# scale it to order one: the flow by its pressure scale, and the half-cell, with
# the time derivatives of backward Euler, by a time of the order of the largest
# steps to its steady state. The scaled equations let Newton's method reach its
# tolerance also on steps far longer than those of a cycle. The scales of the
# equations, for the slowest flow:

# +
time_scale = 1e3
models = create_models(velocities[0])
flow_system = symbolic.build_system(models.flow, check_units=True, factorize_equations=True)
cell_system = symbolic.build_system(
    models.cell.model,
    substitutions=solvers.BDF(1).substitutions(models.cell.model),
    check_units=True,
    factorize_equations=True,
    time_scale=time_scale,
)
for name, scale in {**flow_system.equation_scales, **cell_system.equation_scales}.items():
    print(f"{name:10s} {scale:.3e}")
# -

# ## The steady state
#
# The felt is a rectangle of quadrilaterals with its four sides marked, see
# {py:func}`create_rectangle <rfbnics.meshes.create_rectangle>`, and the
# profiles run along its midline $x = W/2$:

marked = meshes.create_rectangle(25, 100, p["width"], p["height"])
line = ([p["width"] / 2, 0.0], [p["width"] / 2, p["height"]])

# The function below binds the models to the mesh, solves the flow, and runs
# the half-cell to its steady state. The time steps double from a small first
# one up to a largest one, until the current density and the concentrations
# change by less than a relative tolerance over a step, see
# {py:class}`SteadyState <rfbnics.operation.potentiostatic.SteadyState>`.
# Each step takes at least one Newton iteration. Near the steady state, the
# residual of the previous solution can already lie below the absolute
# tolerance; without the forced iteration, Newton's method then accepts it
# unchanged, and the run stops at a false steady state. The function returns
# the concentrations of the vanadium ions and the overpotential along the line:


# +
def solve_full(velocity: float) -> dict[str, np.ndarray]:
    """Run the half-cell at an inlet velocity to its steady state.

    Args:
        velocity: The inlet velocity, in m/s.

    Returns:
        The coordinate y along the line, and the concentrations of V2+ and
        V3+ and the overpotential there.
    """
    models = create_models(velocity)
    cell = models.cell
    flow = symbolic.build_system(models.flow, check_units=True, factorize_equations=True)
    conditions = cell.inlet_conditions("Inlet")
    disc = discrete.discretize(
        [flow, models.outlet, cell.model, *conditions],
        discrete.DomainMaps({models.domain: marked}),
        max_quadrature_degree=4,
    )
    solvers.Solver(disc[flow], [models.outlet]).solve()
    cell.initialize(disc)
    simulation = solvers.Simulation(
        disc,
        cell.model,
        conditions,
        clock=symbolic.Clock(models.domain),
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
    reference = inlet["V2"]
    steady = SteadyState(disc, cell, reference, (-0.05 * reference, 10.0 * reference))
    steps = simulation.run_until(steady, (min(0.1 * 2**k, 1e5) for k in range(200)))
    print(f"v = {velocity:g} m/s: steady after {steps} steps")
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
        points, values = evaluate_over_line(function, *line, points_along)
        profiles["y"], profiles[name] = points[:, 1], values[:, 0]
    return profiles


full = {velocity: solve_full(velocity) for velocity in velocities}
# -

# ## The UCC limit
#
# The parameters of {eq}`approach-ucc` follow from the inlet concentrations by
# {eq}`approach-conductivity` and {eq}`approach-ucc-kinetics`:

# +
thermal = R * p["temperature"] / F
porosity = p["porosity"]
sigma_eff = (1.0 - porosity) ** 1.5 * p["conductivity"]
kappa_eff = (F / thermal) * sum(
    z**2 * porosity**1.5 * diffusivity * inlet[ion] for ion, (z, diffusivity, _) in IONS.items()
)
i0 = F * p["rate_constant"] * np.sqrt(inlet["V2"] * inlet["V3"])
equilibrium = p["formal_potential"] - thermal * np.log(inlet["V2"] / inlet["V3"])
print(f"sigma_eff = {sigma_eff:.4g} S/m, kappa_eff = {kappa_eff:.4g} S/m")
print(f"i0 = {i0:.4g} A/m^2, E_eq = {equilibrium:.4g} V")
# -

# The charge balances {eq}`approach-ucc` are sumfem components on the two
# potentials: {py:class}`Conduction <sumfem.models.Conduction>` for the
# conduction, {py:class}`Source <sumfem.models.Source>` for the reaction and
# {py:class}`BoundaryFlux <sumfem.models.BoundaryFlux>` for the current at
# the collector and the membrane. Their potentials are determined up to a
# common constant, which the direct solver handles:

# +
domain = symbolic.Domain("felt", "quadrilateral")
phi_s = symbolic.Field("phi_s", domain, ("Lagrange", 1), unit=syu.volt)
phi_l = symbolic.Field("phi_l", domain, ("Lagrange", 1), unit=syu.volt)
eta = phi_s - phi_l - equilibrium
reaction = p["specific_area"] * 2.0 * i0 * ufl.sinh(eta / (2.0 * thermal))
j = p["current_density"]
ucc_model = (
    Conduction("solid", phi_s, sigma_eff)
    + Source("solid_reaction", phi_s, -reaction)
    + BoundaryFlux("collector_current", phi_s, j, ("CurrentCollector",))
    + Conduction("electrolyte", phi_l, kappa_eff)
    + Source("electrolyte_reaction", phi_l, reaction)
    + BoundaryFlux("membrane_current", phi_l, -j, ("Membrane",))
)
disc = discrete.discretize([ucc_model], discrete.DomainMaps({domain: marked}))
solvers.Solver(disc[ucc_model], []).solve()
space = disc.function(phi_s).function_space
ucc_overpotential = dolfinx.fem.Function(space)
ucc_overpotential.interpolate(dolfinx.fem.Expression(disc[eta], space.element.interpolation_points))
points, values = evaluate_over_line(ucc_overpotential, *line, points_along)
ucc = {"y": points[:, 1], "eta": values[:, 0]}
# -

# ## The profiles
#
# The faster the flow, the closer the concentrations stay to their inlet values,
# and the closer the overpotential comes to that of the UCC limit:

assert (
    np.abs(full[velocities[-1]]["V2"] - inlet["V2"]).max()
    < np.abs(full[velocities[0]]["V2"] - inlet["V2"]).max()
)

# The two panels show the concentrations of the vanadium ions and the
# overpotential along the line, with the UCC limit dotted. We write the figure
# and the profiles to the folder `results`:

# +
results = pathlib.Path("results")
results.mkdir(exist_ok=True)
for velocity, profiles in full.items():
    np.savetxt(
        results / f"ucc_limit_approach_v{velocity:g}.csv",
        np.column_stack([profiles["y"], profiles["V2"], profiles["V3"], profiles["eta"]]),
        delimiter=",",
        header="y_m,c_V2_mol_per_m3,c_V3_mol_per_m3,eta_V",
        comments="",
    )

figure, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
# The concentrations, with the inlet's of the UCC limit
left.axhline(inlet["V2"], linestyle=":", color="k", label=f"UCC, c = {inlet['V2']:g}")
for velocity, profiles in full.items():
    left.plot(
        1e3 * profiles["y"], profiles["V2"], "-o", markevery=20, label=f"V2, v = {velocity:g}"
    )
    left.plot(1e3 * profiles["y"], profiles["V3"], "--", label=f"V3, v = {velocity:g}")
left.set_xlabel("Position from inlet to outlet, y (mm)")
left.set_ylabel("Concentration (mol m⁻³)")
left.legend(fontsize="small", ncols=2)
# The overpotential
for velocity, profiles in full.items():
    right.plot(1e3 * profiles["y"], profiles["eta"], label=f"v = {velocity:g}")
right.plot(1e3 * ucc["y"], ucc["eta"], ":", color="k", label="UCC")
right.set_xlabel("Position from inlet to outlet, y (mm)")
right.set_ylabel("Overpotential, η (V)")
right.legend()
for axes in (left, right):
    axes.grid(True)
figure.savefig(results / "ucc_limit_approach.png", dpi=150)
plt.show()
# -

# ## References
#
# ```{footbibliography}
# ```
