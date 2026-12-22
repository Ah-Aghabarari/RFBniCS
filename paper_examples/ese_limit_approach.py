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

# # Approaching the excess-supporting-electrolyte limit with the acid concentration
#
# We compare the steady states of the half-cell with those of its
# excess-supporting-electrolyte (ESE) limit, as the concentration of the
# supporting electrolyte grows relative to that of vanadium. The result is
# Fig. 5 of the RFBniCS paper {footcite}`Aghabarari2026`, see its Section IV.B.
#
# ## Half-cell equations and their ESE limit
#
# The full model is the half-cell {eq}`redox-half-cell`, Eq. (26) of the paper,
# in the Darcy flow {eq}`darcy-flow`, Eq. (23), as in {doc}`ucc_limit_approach`.
# When the supporting ions, the protons, hydrogen sulfate and sulfate, far
# outnumber the vanadium ions, they carry nearly all of the current. The
# vanadium ions then do not migrate, {eq}`supported-flux`, and the current of
# the electrolyte follows Ohm's law, {eq}`supported-current`, Eq. (47) of the
# paper. The ESE limit solves the balances {eq}`redox-half-cell` of the
# vanadium ions alone, with these flux and current.
#
# The conductivity $\kappa$ of {eq}`supported-current` is that of the solution
# at the inlet concentrations of all ions:
#
# $$
# \begin{aligned}
#   \kappa &= \frac{F^2}{R T} \sum_k z_k^2 D_k c_k^{\text{in}}.
# \end{aligned}
# $$ (ese-conductivity)
#
# The half-cell multiplies it by the factor $f$ of {eq}`bruggeman-factor`, so
# that $f \kappa$ is the effective conductivity of Eq. (48) of the paper, and
# equals {eq}`ionic-conductivity` of the full model at the inlet. The
# supporting ions are not solved for. The solid's charge balance and the
# kinetics are those of the full model.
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
from sumfem import discrete, solvers, symbolic
from sumfem.electrochemistry import (
    Electrolyte,
    FiberCorrelation,
    Ion,
    SupportedElectrolyte,
)
from sumfem.models import BoundaryFlux, Darcy, FibrousMedium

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
# The felt, its flow and its current are those of {doc}`ucc_limit_approach`:
# the electrolyte enters the inlet at $y = 0$ and leaves the outlet at
# $y = L$, and the current density $j$ enters the solid at the current
# collector, $x = 0$, and leaves the electrolyte at the membrane, $x = W$,
# which passes only protons. We charge the half-cell at the two current
# densities of Fig. 5, in A/m², at the inlet velocity of Table I. The width,
# the outlet pressure and the inlet velocity are from
# {footcite}`MunozPerales2022` and Table I of the paper:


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
    "inlet_velocity": (1e-7, "m/s"),
    "outlet_pressure": (0.0, "Pa"),
}
p = values(GEOMETRY) | values(BOUNDARY_CONDITIONS)
current_densities = [-0.45, -0.90]
# -

# ## The electrolyte and its composition
#
# Each ion has its charge number and its diffusivity, in m²/s; those of
# $\mathrm{V^{2+}}$ and $\mathrm{V^{3+}}$ are from {footcite}`MunozPerales2022`,
# the others from {footcite}`Knehr2012`. The electrolyte has the temperature,
# density and viscosity of {footcite}`MunozPerales2022`:

# +
IONS = {
    "V2": (2, 8.10e-12),
    "V3": (3, 1.65e-11),
    "H": (1, 9.312e-9),
    "HSO4": (-1, 1.33e-9),
    "SO4": (-2, 1.065e-9),
}
ELECTROLYTE = {
    "temperature": (298.15, "K"),
    "density": (1399.8, "kg/m^3"),
    "viscosity": (6.963e-3, "Pa s"),
}
p |= values(ELECTROLYTE)
F, R = scipy.constants.physical_constants["Faraday constant"][0], scipy.constants.R
# -

# The composition is characterized by the total inlet concentrations of the
# supporting ions and of vanadium, Eq. (49) of the paper:
#
# $$
# \begin{aligned}
#   C_S &= c_{\mathrm{H^+}}^{\text{in}} + c_{\mathrm{HSO_4^-}}^{\text{in}}
#     + c_{\mathrm{SO_4^{2-}}}^{\text{in}}, \\
#   C_A &= c_{\mathrm{V^{2+}}}^{\text{in}} + c_{\mathrm{V^{3+}}}^{\text{in}}.
# \end{aligned}
# $$ (ese-composition)
#
# Both vanadium ions enter at the concentration of Table I, in mol/m³. For a
# ratio $C_S / C_A$, the protons and hydrogen sulfate enter at the same
# concentration, and sulfate follows from electroneutrality. The smallest
# ratio of Fig. 5 is then that of sulfate alone:


# +
def create_inlet(ratio: float) -> dict[str, float]:
    """Create the inlet concentrations of a ratio of supporting ions to vanadium.

    Args:
        ratio: The ratio C_S / C_A of the total concentrations.

    Returns:
        The inlet concentration of each ion, in mol/m^3.
    """
    vanadium = {"V2": 300.0, "V3": 300.0}
    vanadium_charge = sum(IONS[ion][0] * c for ion, c in vanadium.items())
    sulfate_of_vanadium = vanadium_charge / -IONS["SO4"][0]
    acid = (ratio * sum(vanadium.values()) - sulfate_of_vanadium) / 2.0
    inlet = vanadium | {"H": acid, "HSO4": acid}
    inlet["SO4"] = -sum(IONS[ion][0] * c for ion, c in inlet.items()) / IONS["SO4"][0]
    return inlet


ratios = [1.25, 3.0, 6.0, 12.0, 24.0, 48.0, 96.0]
for ratio in (ratios[0], ratios[-1]):
    print(
        f"C_S/C_A = {ratio:g}: " + ", ".join(f"{k} {c:g}" for k, c in create_inlet(ratio).items())
    )
assert create_inlet(ratios[0])["H"] == 0.0
# -

# ## The felt, the electrode and the couple
#
# The felt, its electrode and the couple
# $\mathrm{V^{2+} \rightleftharpoons V^{3+} + e^-}$ are those of
# {doc}`ucc_limit_approach`, with the Kozeny-Carman constant and the transfer
# coefficients from {footcite}`Shah2008` and the rest from
# {footcite}`MunozPerales2022`:

# +
FELT = {
    "porosity": (0.94, "-"),
    "fiber_diameter": (0.5e-6, "m"),
    "kozeny_carman_constant": (5.55, "-"),
}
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
p |= values(FELT) | values(ELECTRODE) | values(KINETICS)
couple = RedoxCouple("V2", "V3", **values(KINETICS), oxidation_on_discharge=True)
# -

# ## Steady states of the full and the ESE half-cell
#
# The mesh, see {py:func}`create_rectangle <rfbnics.meshes.create_rectangle>`:

marked = meshes.create_rectangle(25, 100, p["width"], p["height"])

# We build each model once, and set the composition, the conductivity and the
# current density before each run. The function below builds the flow and the
# half-cell with an
# {py:class}`Electrolyte <sumfem.electrochemistry.Electrolyte>` of all ions for
# the full model, or a
# {py:class}`SupportedElectrolyte <sumfem.electrochemistry.SupportedElectrolyte>`
# of the vanadium ions for the ESE limit. Their defaults, which also scale the
# equations, are those of a ratio in the middle of the range. The flow does not
# depend on the composition, so the function solves it once. By default, the
# concentrations are continuous, on the mesh above:

# +
reference_ratio = 12.0


def ese_conductivity(inlet: dict[str, float]) -> float:
    """Compute the conductivity of the solution in the ESE limit.

    The half-cell multiplies it by the correction factor of the pores, so the
    product is the conductivity of Eq. (48) of the paper.

    Args:
        inlet: The inlet concentration of each ion, in mol/m^3.

    Returns:
        The conductivity in free electrolyte, in S/m.
    """
    return (
        F**2
        / (R * p["temperature"])
        * sum(z**2 * diffusivity * inlet[name] for name, (z, diffusivity) in IONS.items())
    )


def create_model(
    supported: bool,
    mesh: discrete.MeshData = marked,
    cls: type[HalfCell] = RedoxHalfCell,
    condense: bool = False,
    **options,
) -> dict:
    """Build and discretize the full or the ESE half-cell in its flow.

    Args:
        supported: Whether to build the ESE limit instead of the full model.
        mesh: The marked mesh of the felt.
        cls: The class of the half-cell, which discretizes the concentrations.
        condense: Whether each Newton step eliminates the least-squares
            gradients of the concentrations.
        options: More arguments of the half-cell, e.g. its inlet.

    Returns:
        The discretization, the half-cell, its simulation, the superficial
        velocity of the flow, and whether the model is the ESE limit.
    """
    inlet = create_inlet(reference_ratio)
    cell_type = mesh.mesh.topology.cell_name()
    domain = symbolic.Domain("felt", cell_type, length_scale=p["width"])
    ions = [Ion(name, z, diffusivity) for name, (z, diffusivity) in IONS.items()]
    if supported:
        electrolyte = SupportedElectrolyte(
            "electrolyte",
            domain,
            ions[:2],
            conductivity=ese_conductivity(inlet),
            **values(ELECTROLYTE),
        )
        reservoir, membrane = {ion: inlet[ion] for ion in ("V2", "V3")}, {}
    else:
        electrolyte = Electrolyte("electrolyte", domain, ions, **values(ELECTROLYTE))
        reservoir = {ion: inlet[ion] for ion in ("V2", "V3", "H", "HSO4")}
        membrane = {"proton_flux": "H"}
    medium = FibrousMedium("felt", domain, **values(FELT))
    velocity = p["inlet_velocity"]
    inflow = symbolic.Parameter(
        "inlet_velocity", domain, default=velocity * syu.m / syu.second, unit=syu.m / syu.second
    )
    resistance = float(symbolic.value_at_defaults(electrolyte.viscosity / medium.permeability))
    pressure = symbolic.Field(
        "p",
        domain,
        ("Lagrange", 1),
        unit=syu.pascal,
        scale=resistance * velocity * p["height"],
    )
    darcy = Darcy("darcy", pressure, medium.permeability, electrolyte.viscosity)
    flow = symbolic.build_system(
        darcy + BoundaryFlux("inflow", pressure, inflow, ("Inlet",)),
        check_units=True,
        factorize_equations=True,
    )
    outlet = symbolic.DirichletBC(pressure, "Outlet", p["outlet_pressure"])
    cell = cls(
        domain,
        electrolyte,
        reservoir,
        couple,
        PorousElectrode("felt", medium, **values(ELECTRODE)),
        velocity=darcy.superficial_velocity,
        mass_transfer=FiberCorrelation(),
        outlet=("Outlet",),
        current=current_densities[0],
        **membrane,
        **options,
    )
    if cls is RedoxHalfCell:
        conditions = cell.inlet_conditions("Inlet")
    elif cls is HybridFiniteVolumeHalfCell:
        conditions = cell.inlet_conditions()
    else:
        conditions = []
    disc = discrete.discretize(
        [flow, outlet, cell.model, *conditions],
        discrete.DomainMaps({domain: mesh}),
        max_quadrature_degree=4,
    )
    solvers.Solver(disc[flow], [outlet]).solve()
    eliminated = {"condensed": list(cell.gradients.values())} if condense else {}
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
        time_scale=p["height"] / velocity,
        **eliminated,
    )
    return {
        "disc": disc,
        "cell": cell,
        "simulation": simulation,
        "velocity": darcy.superficial_velocity,
        "supported": supported,
    }


models = {supported: create_model(supported) for supported in (False, True)}
# -

# The function below sets the composition and the current density of a model,
# and runs its half-cell from the inlet concentrations to its steady state, as
# in {doc}`ucc_limit_approach`:


# +
def run_steady(model: dict, ratio: float, current: float) -> None:
    """Run a model to its steady state at a composition and current density.

    Args:
        model: The model, as created by `create_model`.
        ratio: The ratio C_S / C_A of the inlet concentrations.
        current: The current density, in A/m^2, negative on charge.
    """
    disc, cell = model["disc"], model["cell"]
    inlet = create_inlet(ratio)
    settings = {cell.inlet[ion]: inlet[ion] for ion in cell.inlet}
    settings[cell.current] = current
    if model["supported"]:
        settings["electrolyte.conductivity"] = ese_conductivity(inlet)
    disc.set(settings)
    cell.initialize(disc)
    model["simulation"].restart()
    largest = max(inlet.values())
    steady = SteadyState(disc, cell, inlet["V2"], (-0.05 * largest, 10.0 * largest))
    steps = model["simulation"].run_until(steady, (min(0.1 * 2**k, 1e5) for k in range(200)))
    name = "ESE" if model["supported"] else "full"
    print(f"C_S/C_A = {ratio:g}, j = {current:g} A/m^2, {name}: {steps} steps")


# -

# ## Migration and the error of the ESE limit
#
# Fig. 5(a) compares the migration of each vanadium ion in the full model with
# its diffusion and advection, Eq. (50) of the paper,
#
# $$
# \begin{aligned}
#   \frac{\| \mathbf{N}_{k,\text{mig}} \|_{L^2(\Omega)}}
#        {\| \mathbf{N}_{k,\text{diff}} + \mathbf{N}_{k,\text{adv}} \|_{L^2(\Omega)}},
# \end{aligned}
# $$ (ese-migration)
#
# and Fig. 5(b) the relative $L^2$ error of the ESE limit in the overpotential
# and the vanadium concentrations, Eq. (46) of the paper,
#
# $$
# \begin{aligned}
#   \mathcal{E}(q) &= \frac{\| q_{\text{ESE}} - q \|_{L^2(\Omega)}}
#     {\| q \|_{L^2(\Omega)}}.
# \end{aligned}
# $$ (ese-error)
#
# The functions below run both models for one composition and current
# density, and evaluate both measures:


# +
def integral(expression: ufl.core.expr.Expr) -> float:
    """Integrate an expression over the felt.

    Args:
        expression: A scalar expression of functions on the mesh.

    Returns:
        The integral, summed over all processes.
    """
    form = dolfinx.fem.form(expression * ufl.dx)
    return form.mesh.comm.allreduce(dolfinx.fem.assemble_scalar(form), op=MPI.SUM)


def run_both(
    pair: dict[bool, dict], ratio: float, current: float
) -> dict[bool, dict[str, dolfinx.fem.Function]]:
    """Run the full and the ESE half-cell to their steady states.

    Args:
        pair: The full and the ESE model, by whether they are the ESE limit.
        ratio: The ratio C_S / C_A of the inlet concentrations.
        current: The current density, in A/m^2.

    Returns:
        The overpotential and both vanadium concentrations of each model.
    """
    fields = {}
    for supported, model in pair.items():
        run_steady(model, ratio, current)
        disc, cell = model["disc"], model["cell"]
        space = disc.function(cell.phi_s).function_space
        overpotential = dolfinx.fem.Function(space)
        overpotential.interpolate(
            dolfinx.fem.Expression(
                disc[cell.reaction.overpotential()], space.element.interpolation_points
            )
        )
        fields[supported] = {
            "eta": overpotential,
            "V2": disc.function(cell.concentrations["V2"]),
            "V3": disc.function(cell.concentrations["V3"]),
        }
    return fields


def relative_errors(fields: dict[bool, dict[str, dolfinx.fem.Function]]) -> dict[str, float]:
    """Compute the relative error of the ESE limit, Eq. (46) of the paper.

    Args:
        fields: The fields of both models, as returned by `run_both`.

    Returns:
        The error in the overpotential and in both concentrations.
    """
    errors = {}
    for name in ("eta", "V2", "V3"):
        difference = fields[True][name] - fields[False][name]
        errors[name] = np.sqrt(integral(difference**2) / integral(fields[False][name] ** 2))
    return errors


def compare(ratio: float, current: float) -> dict[str, float]:
    """Run the full and the ESE half-cell, and compare them.

    Args:
        ratio: The ratio C_S / C_A of the inlet concentrations.
        current: The current density, in A/m^2.

    Returns:
        The migration ratio, Eq. (50) of the paper, of V2+ and V3+, and
        the relative error of the ESE limit, Eq. (46), in the overpotential
        and in both concentrations.
    """
    fields = run_both(models, ratio, current)
    full = models[False]
    phi_l = full["disc"].function(full["cell"].phi_l)
    velocity = full["disc"][full["velocity"]]
    thermal = R * p["temperature"] / F
    measures = {}
    for ion in ("V2", "V3"):
        z, diffusivity = IONS[ion]
        effective = p["porosity"] ** 1.5 * diffusivity
        c = fields[False][ion]
        migration = -z * effective / thermal * c * ufl.grad(phi_l)
        rest = -effective * ufl.grad(c) + velocity * c
        measures[f"migration_{ion}"] = np.sqrt(
            integral(ufl.inner(migration, migration)) / integral(ufl.inner(rest, rest))
        )
    for name, error in relative_errors(fields).items():
        measures[f"error_{name}"] = error
    return measures


# -

# We compare the two models for every composition and current density:

results = {current: [compare(ratio, current) for ratio in ratios] for current in current_densities}

# The more supporting electrolyte, the less the vanadium ions migrate, and the
# closer the ESE limit comes to the full model:

for current, measures in results.items():
    for name in ("migration_V2", "migration_V3", "error_eta", "error_V2", "error_V3"):
        assert measures[-1][name] < measures[0][name]

# ## Panels of Fig. 5
#
# Each panel is a figure of its own, written as a PDF file to the folder
# `results`. We first write the measures:

# +
results_folder = pathlib.Path("results")
results_folder.mkdir(exist_ok=True)
names = ["migration_V2", "migration_V3", "error_eta", "error_V2", "error_V3"]
for current, measures in results.items():
    np.savetxt(
        results_folder / f"ese_limit_approach_j{abs(current):.2f}.csv",
        np.column_stack([ratios] + [[m[name] for m in measures] for name in names]),
        delimiter=",",
        header="ratio," + ",".join(names),
        comments="",
    )
panel_size = (5.0, 3.6)
lines = {current: line for current, line in zip(current_densities, ("-o", "--s"), strict=True)}
# -

# Panel (a) shows the migration ratio of both vanadium ions:

# +
figure, axes = plt.subplots(figsize=panel_size, layout="constrained")
for current, measures in results.items():
    for color, (ion, label) in enumerate((("V2", r"V$^{2+}$"), ("V3", r"V$^{3+}$"))):
        axes.loglog(
            ratios,
            [m[f"migration_{ion}"] for m in measures],
            lines[current],
            color=f"C{color}",
            label=rf"{label}, $|j| = {abs(current):.2f}$ A m$^{{-2}}$",
        )
axes.set_xlabel(r"$C_S / C_A$")
axes.set_ylabel("Migration over diffusion and advection")
axes.grid(True)
axes.legend(fontsize="small")
figure.savefig(results_folder / "ese_limit_approach_migration.pdf")
plt.show()
# -

# Panel (b) shows the relative error of the ESE limit:

# +
figure, axes = plt.subplots(figsize=panel_size, layout="constrained")
quantities = (
    ("eta", r"$\eta$"),
    ("V2", r"$c_{\mathrm{V^{2+}}}$"),
    ("V3", r"$c_{\mathrm{V^{3+}}}$"),
)
for current, measures in results.items():
    for color, (name, label) in enumerate(quantities):
        axes.loglog(
            ratios,
            [m[f"error_{name}"] for m in measures],
            lines[current],
            color=f"C{color}",
            label=rf"{label}, $|j| = {abs(current):.2f}$ A m$^{{-2}}$",
        )
axes.set_xlabel(r"$C_S / C_A$")
axes.set_ylabel("Relative error")
axes.grid(True)
axes.legend(fontsize="small", ncols=2)
figure.savefig(results_folder / "ese_limit_approach_error.pdf")
plt.show()
# -

# ## Discretizations of the concentrations
#
# The steady states above take continuous concentrations on quadrilaterals.
# We also run the other discretizations of RFBniCS, listed with their sumfem
# demos in {doc}`Fig. 3 <ucc_limit_approach>`. The finite volume half-cells
# need simplices, so we run all of them on a mesh of triangles. Each runs one
# setup only, the most supported composition at the smaller current density,
# where the ESE limit comes closest to the full model. The table lists, for
# each discretization, the relative error {eq}`ese-error` of its ESE limit
# against its full model, and the time of both runs. The errors show how well a
# discretization keeps the ESE limit; the time is its cost:

# +
DISCRETIZATIONS = {
    "continuous": (RedoxHalfCell, {}),
    "finite volume": (FiniteVolumeHalfCell, {"inlet": ("Inlet",)}),
    "condensed finite volume": (
        FiniteVolumeHalfCell,
        {"inlet": ("Inlet",), "condense": True},
    ),
    "hybrid finite volume": (HybridFiniteVolumeHalfCell, {"inlet": ("Inlet",)}),
    "discontinuous": (DiscontinuousHalfCell, {"inlet": ("Inlet",)}),
}
triangles = meshes.create_rectangle(25, 100, p["width"], p["height"], cell_type="triangle")
setup = (ratios[-1], current_densities[0])
discretization_errors, seconds = {}, {}
for label, (cls, options) in DISCRETIZATIONS.items():
    pair = {
        supported: create_model(supported, triangles, cls, **options) for supported in (False, True)
    }
    start = time.perf_counter()
    discretization_errors[label] = relative_errors(run_both(pair, *setup))
    seconds[label] = time.perf_counter() - start
columns = {"eta": "η", "V2": "V²⁺", "V3": "V³⁺"}
table = pd.DataFrame(
    {
        label: {
            **{column: errors[name] for name, column in columns.items()},
            "Time (s)": seconds[label],
        }
        for label, errors in discretization_errors.items()
    }
).T.rename_axis("Discretization")
display(
    table.style.format("{:.1e}", subset=list(columns.values())).format(
        "{:.0f}", subset=["Time (s)"]
    )
)
# -

# Every discretization approaches the ESE limit: its errors lie an order of
# magnitude below those of the least supported composition:

for errors in discretization_errors.values():
    for name, error in errors.items():
        assert error < 0.1 * results[setup[1]][0][f"error_{name}"]

# ## References
#
# ```{footbibliography}
# ```
