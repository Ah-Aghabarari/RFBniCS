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

# # A flow-through flow field against RfbFoam
#
# We solve the steady state of a half-cell with a flow-through flow field
# (FTFF) in 3D, and compare it with RfbFoam {footcite}`Barzegari2026`, a
# solver of the same macro-homogeneous model built on OpenFOAM. The results
# are Fig. 8 of the paper {footcite}`Aghabarari2026`, see its Section
# IV.B.2. The case is RfbFoam's example `FTFF_Model`:
#
# - An $\mathrm{Fe^{2+}}/\mathrm{Fe^{3+}}$ half-cell in a carbon felt, with an
#   excess of supporting electrolyte.
# - Two slots on the side of the current collector feed the felt. The
#   electrolyte enters through one slot, crosses the felt along its length and
#   leaves through the other.
# - The half-cell is potentiostatic: the solid potential is zero at the current
#   collector, and the electrolyte potential is minus the applied voltage at
#   the membrane.
#
# The inlet velocity is that of the paper's practical operating conditions,
# not that of RfbFoam's example. Both codes take the same velocity.
#
# At this velocity, advection dominates diffusion in the felt by orders of
# magnitude on any practical mesh, and the concentrations form layers far
# thinner than a cell. A linear scheme of higher order over- and undershoots
# at such layers, and an undershoot below zero breaks the logarithm of the
# overpotential. We therefore discretize the concentrations with finite
# volumes, an upwind scheme that keeps them within their bounds, see
# {py:class}`FiniteVolumeHalfCell <rfbnics.cells.FiniteVolumeHalfCell>`.
# RfbFoam upwinds the concentrations too.
#
# We show how to:
#
# - Solve the flow, then the half-cell in it, on one mesh or a series of them
# - Configure a direct solver, LU, or iterative solvers with field splits,
#   and compare their runtimes
# - Evaluate the solution at the cell centres of RfbFoam's mesh
# - Compare the cross-sectionally averaged profiles along the flow, and the
#   relative $L^2$ differences of the 3D fields, with RfbFoam's
#
# ```{note}
# The book runs this notebook in serial on the mesh of `SIZES`, so that it
# fits into the build of the documentation. Fig. 8 of the paper uses the
# meshes of `PAPER_SIZES`: set `SIZES = PAPER_SIZES` and run
# `mpirun -n 8 python3 ftff_rfbfoam_comparison.py` in the folder
# `paper_examples`.
# ```
#
# ## The mathematical model
#
# We use the macro-homogeneous porous-electrode model of RFBniCS in the
# excess-supporting-electrolyte limit {footcite}`Aghabarari2026`. For this
# comparison, three of its constitutive relations follow RfbFoam instead.
#
# First, the Faradaic current density per volume $j$ follows from the
# Butler-Volmer equation with the concentrations at the fiber surface, which
# a mass transfer coefficient $k_m$ links to those of the bulk. Written with
# the overpotential against Nernst's potential at the bulk concentrations,
#
# $$
# \begin{aligned}
#   \eta &= \phi_s - \phi_l - E_0
#     - \frac{R T}{F} \ln \frac{c_{\mathrm{Fe^{3+}}}}{c_{\mathrm{Fe^{2+}}}},
# \end{aligned}
# $$ (ftff-overpotential)
#
# the reaction gives
#
# $$
# \begin{aligned}
#   j &= a F k_0 \frac{
#     c_{\mathrm{Fe^{2+}}} e^{\alpha_a F \eta / (R T)}
#     - c_{\mathrm{Fe^{3+}}} e^{-\alpha_c F \eta / (R T)}
#   }{
#     1 + \frac{k_0}{k_m} \left(
#       e^{\alpha_a F \eta / (R T)} + e^{-\alpha_c F \eta / (R T)}
#     \right)
#   },
# \end{aligned}
# $$ (ftff-kinetics)
#
# with the specific area $a$ and the rate constant $k_0 = i_0 / (F
# c_{\text{ref}})$ of the exchange current density $i_0$ at the reference
# concentration $c_{\text{ref}}$, see
# {py:class}`NernstButlerVolmer <sumfem.electrochemistry.NernstButlerVolmer>`.
#
# Second, the mass transfer coefficient is a power of the local speed,
#
# $$
# \begin{aligned}
#   k_m &= g_{km} \left(\frac{|\mathbf{u}|}{u_{\text{ref}}}\right)^{b_{km}},
# \end{aligned}
# $$ (ftff-mass-transfer)
#
# see {py:class}`PowerLawMassTransfer <sumfem.electrochemistry.PowerLawMassTransfer>`.
#
# Third, the diffusivities and the electrolyte conductivity of the felt are
# those of the free electrolyte times $\varepsilon / \tau$, with the porosity
# $\varepsilon$ and the tortuosity $\tau$. A Bruggeman correction
# $\varepsilon^{p}$ gives the same factor with the exponent
#
# $$
# \begin{aligned}
#   p &= \frac{\ln(\varepsilon / \tau)}{\ln \varepsilon}.
# \end{aligned}
# $$ (ftff-bruggeman-exponent)
#
# The flow is Brinkman's in the felt and Navier-Stokes's in the slots.
#
# We import the relevant packages:

# + tags=["hide-input"]
import functools
import math
import pathlib
import time

from mpi4py import MPI

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.constants
import sympy.physics.units as syu
import ufl
from IPython.display import display
from sumfem import discrete, solvers, symbolic
from sumfem.electrochemistry import (
    Ion,
    NernstButlerVolmer,
    PowerLawMassTransfer,
    SupportedElectrolyte,
)
from sumfem.models import PorousMedium
from sumfem.post_processing import evaluate_at_points
from sumfem.symbolic.si import CONCENTRATION, DENSITY, si_factor, to_si

from rfbnics import meshes, parameters
from rfbnics.cells import FiniteVolumeHalfCell, HalfCell, HybridFiniteVolumeHalfCell
from rfbnics.materials import PorousElectrode, RedoxCouple
from rfbnics.models import ChannelFeltFlow, CreepingChannelFeltFlow
from rfbnics.operation import potentiostatic

# -

# ## The parameters
#
# The material files of the folder `examples` give the electrolyte,
# `iron_supported.toml`, the felt of `FTFF_Model`, `ftff_model_felt.toml`,
# and the couple, `iron.toml`, each quantity with its unit.
# {py:func}`rfbnics.parameters.load` reads them:

materials = pathlib.Path("../examples")
files = {
    "electrolyte": materials / "iron_supported.toml",
    "felt": materials / "ftff_model_felt.toml",
    "couple": materials / "iron.toml",
}
data = {name: parameters.load(file) for name, file in files.items()}
if MPI.COMM_WORLD.rank == 0:
    for name, table in data.items():
        print(f"{name}:\n{parameters.describe(table, '  ')}")

# The felt and its slots, in mm, are those of `FTFF_Model`: the membrane at
# the bottom of the felt, the current collector at its top, and the slots
# above it, open at their top. The electrolyte enters the inlet slot with the
# inlet velocity, normal to its opening, and the applied voltage is the
# membrane's electrolyte potential below the collector's solid potential.
# We solve on the meshes of `SIZES`, with the cell size in mm:

# +
FELT = meshes.SlottedFelt(
    width=15.0,
    length=17.0,
    thickness=0.42,
    slot_width=1.0,
    slot_depth=1.0,
    slot_ends=(1.0, 14.0),
    slot_centers=(1.0, 16.0),
)
SLOT_AREA = 12.785
"""The area of a slot's opening, in mm^2."""

INLET_VELOCITY = 1e-3
"""The inlet velocity, in m/s."""

APPLIED_VOLTAGE = 1.0
"""The applied voltage, in V."""

SIZES = (0.3,)
"""The cell sizes of the meshes the book runs, in mm."""

PAPER_SIZES = (0.4, 0.2, 0.15)
"""The cell sizes of the meshes of Fig. 8 of the paper, in mm."""
# -

# We solve with three finite volume discretizations of the concentrations:
#
# - `FV`: {py:class}`FiniteVolumeHalfCell <rfbnics.cells.FiniteVolumeHalfCell>`,
#   two-point fluxes with a correction from least-squares gradients, which are
#   unknowns of their own;
# - `FV, condensed`: the same, with the gradients eliminated in each Newton
#   step before the LU factorization, see
#   {py:class}`CondensingSolver <sumfem.solvers.CondensingSolver>`;
# - `HFV`: {py:class}`HybridFiniteVolumeHalfCell
#   <rfbnics.cells.HybridFiniteVolumeHalfCell>`, hybrid finite volumes with
#   unknowns on the facets.
#
# Finite volumes take the inlet as a boundary flux, and hybrid finite volumes
# fix their facet unknowns there. No ion crosses the membrane, so, as in
# RfbFoam, the least-squares gradients of finite volumes fit a zero normal
# derivative there, as on the walls. In the thin felt, a cell on the membrane
# may otherwise lack a direction for the fit of its gradient:

# +
FV_OPTIONS = {"inlet": ("Inlet",), "walls": ("Walls", "Membrane")}
DISCRETIZATIONS: dict[str, tuple[type[HalfCell], dict[str, tuple[str, ...]], bool]] = {
    "FV": (FiniteVolumeHalfCell, FV_OPTIONS, False),
    "FV, condensed": (FiniteVolumeHalfCell, FV_OPTIONS, True),
    "HFV": (HybridFiniteVolumeHalfCell, {"inlet": ("Inlet",)}, False),
}
"""The half-cell of each discretization, the options that only it takes, and
whether Newton's method condenses its least-squares gradients."""
# -

# ## The flow
#
# The flow is steady and independent of the half-cell, so we solve it first:
# the creeping flow, which is linear, then the full flow from it. Taylor-Hood
# elements discretize the velocity and the pressure. The electrolyte enters
# the inlet against the axis of the felt's thickness, the other boundaries but
# the outlet are no-slip walls, and the outlet is free of traction. The
# pressure scale is the drop of Darcy's law along the felt at the mean speed
# across the felt's section:


def create_flow(
    electrolyte: parameters.Parameters,
    felt: PorousMedium,
    domain: symbolic.Domain,
) -> tuple[symbolic.Field, symbolic.Field, symbolic.Parameter, symbolic.Parameter, list, list]:
    """Create the steady flow: Brinkman in the felt, Navier-Stokes in the slots.

    Args:
        electrolyte: The parameters of the electrolyte.
        felt: The felt, with its porosity and permeability.
        domain: The domain.

    Returns:
        The velocity, the pressure, the viscosity and the density of the
        electrolyte, the creeping and the full flow systems, and their
        Dirichlet conditions.
    """
    inverse_permeability = 1.0 / float(symbolic.value_at_defaults(felt.permeability))
    density = to_si(electrolyte["density"], DENSITY)
    viscosity = density * to_si(electrolyte["kinematic_viscosity"], syu.m**2 / syu.second)
    section_speed = INLET_VELOCITY * SLOT_AREA / (FELT.width * FELT.thickness)
    length = FELT.length * si_factor(syu.millimeter)
    pressure_scale = viscosity * section_speed * length * inverse_permeability
    mu = symbolic.Parameter(
        "electrolyte.viscosity", domain, default=viscosity, unit=syu.pascal * syu.second
    )
    rho = symbolic.Parameter("electrolyte.density", domain, default=density, unit=syu.kg / syu.m**3)
    gdim = domain.gdim
    u = symbolic.Field(
        "u", domain, ("Lagrange", 2, (gdim,)), unit=syu.m / syu.second, scale=INLET_VELOCITY
    )
    p = symbolic.Field("p", domain, ("Lagrange", 1), unit=syu.pascal, scale=pressure_scale)
    porosity, permeability, channels = felt.porosity, felt.permeability, meshes.CHANNELS
    creeping = CreepingChannelFeltFlow(
        "creeping_flow", u, p, porosity, permeability, mu, felt.markers, channels
    )
    flow = ChannelFeltFlow("flow", u, p, porosity, permeability, mu, rho, felt.markers, channels)
    systems = [
        symbolic.build_system(model, check_units=True, factorize_equations=True)
        for model in (creeping, flow)
    ]
    inflow = ufl.as_vector([0.0] * (gdim - 1) + [-INLET_VELOCITY])
    bcs = [
        symbolic.DirichletBC(u, "Inlet", inflow),
        symbolic.DirichletBC(u, ("Walls", "CurrentCollector", "Membrane"), 0.0),
    ]
    return u, p, mu, rho, systems, bcs


# ## The half-cell
#
# The felt's fiber conductivity gives RfbFoam's effective solid conductivity
# after the correction $(1 - \varepsilon)^{3/2}$ of RFBniCS. The rate constant
# is $i_0 / (F c_{\text{ref}})$. The half-cell starts at the formal potential,
# where no current flows:


def create_half_cell(
    domain: symbolic.Domain,
    felt: PorousMedium,
    u: symbolic.Field,
    mu: symbolic.Parameter,
    rho: symbolic.Parameter,
    discretization: str,
) -> HalfCell:
    """Create the half-cell in the flow.

    Args:
        domain: The domain.
        felt: The felt, the porous medium of the electrode.
        u: The velocity of the flow.
        mu: The viscosity of the electrolyte.
        rho: The density of the electrolyte.
        discretization: The discretization of the concentrations, a key of
            :data:`DISCRETIZATIONS`.

    Returns:
        The half-cell, at the formal potential.
    """
    cls, options, _ = DISCRETIZATIONS[discretization]
    felt_data, fluid, kinetics = data["felt"], data["electrolyte"], data["couple"]
    solid = to_si(felt_data["effective_conductivity"], syu.siemens / syu.m)
    electrode = PorousElectrode(
        "electrode",
        felt,
        conductivity=solid / (1.0 - felt_data["porosity"]) ** 1.5 * syu.siemens / syu.m,
        specific_area=felt_data["specific_area"],
    )
    electrolyte = SupportedElectrolyte(
        "electrolyte",
        domain,
        [Ion(ion["name"], ion["charge"], ion["diffusivity"]) for ion in fluid["ions"]],
        conductivity=fluid["conductivity"],
        temperature=to_si(fluid["temperature"], syu.kelvin),
        density=rho,
        viscosity=mu,
    )
    i0 = to_si(kinetics["exchange_current_density"], syu.ampere / syu.m**2)
    c_ref = to_si(kinetics["reference_concentration"], CONCENTRATION)
    couple = RedoxCouple(
        reduced=kinetics["reduced"],
        oxidized=kinetics["oxidized"],
        rate_constant=i0 / (scipy.constants.value("Faraday constant") * c_ref) * syu.m / syu.second,
        formal_potential=kinetics["formal_potential"],
        oxidation_on_discharge=kinetics["oxidation_on_discharge"],
    )
    transfer = felt_data["mass_transfer"]
    return cls(
        domain,
        electrolyte,
        fluid["composition"],
        couple,
        electrode,
        channels=meshes.CHANNELS,
        velocity=u,
        mass_transfer=PowerLawMassTransfer(
            transfer["coefficient"], transfer["exponent"], transfer["reference_speed"]
        ),
        kinetics=NernstButlerVolmer,
        outlet=("Outlet",),
        applied_voltage=kinetics["formal_potential"],
        **options,
    )


# ## The solvers
#
# We solve the flow and the half-cell either directly, with LU factorizations
# by MUMPS, or iteratively, with preconditioners that split the unknowns into
# groups. LU needs no tuning, but on fine meshes its factorizations take most
# of the runtime and the memory.
#
# Newton's method for the half-cell reuses the LU factorization of each time
# step's first iteration as the preconditioner of GMRES. With the gradients
# condensed, MUMPS factorizes the Schur complement of the other unknowns, in
# the field split `rest`:

# +
CELL_LU = {
    "snes_linesearch_type": "bt",
    "snes_max_it": 100,
    "ksp_type": "gmres",
    "ksp_rtol": 1e-10,
    "ksp_max_it": 200,
    "snes_lag_preconditioner": 5,
    "snes_lag_preconditioner_persists": False,
    "mat_mumps_icntl_14": 200,
}
CONDENSED_CELL_LU = {
    **{k: v for k, v in CELL_LU.items() if not k.startswith("mat_mumps")},
    "fieldsplit_rest_mat_mumps_icntl_14": 200,
}
FLOW_LU = {"mat_mumps_icntl_14": 200}
# -

# The iterative solver of the half-cell splits its unknowns into two groups:
# the potentials, and the concentrations with their gradients or their facet
# unknowns. One cycle of BoomerAMG's algebraic multigrid preconditions the
# potentials, and an incomplete LU factorization on each process the
# concentrations. The preconditioner adds the two:


# +
def create_field_splits(cell: HalfCell) -> dict[str, list[symbolic.Field]]:
    """Group the unknowns of a half-cell into the potentials and the concentrations.

    Args:
        cell: The half-cell, of finite or hybrid finite volumes.

    Returns:
        The unknowns of each split, by its name.
    """
    concentrations = list(cell.concentrations.values())
    if isinstance(cell, FiniteVolumeHalfCell):
        concentrations += cell.gradients.values()
    if isinstance(cell, HybridFiniteVolumeHalfCell):
        concentrations += cell.facet_concentrations.values()
    return {"potentials": [cell.phi_s, cell.phi_l], "concentrations": concentrations}


CELL_ITERATIVE = {
    **{k: v for k, v in CELL_LU.items() if not k.startswith(("ksp", "mat_mumps"))},
    "ksp_type": "gmres",
    "ksp_gmres_restart": 200,
    "ksp_rtol": 1e-10,
    "ksp_max_it": 2000,
    "pc_type": "fieldsplit",
    "pc_fieldsplit_type": "additive",
    "fieldsplit_potentials_ksp_type": "preonly",
    "fieldsplit_potentials_pc_type": "hypre",
    "fieldsplit_potentials_pc_hypre_type": "boomeramg",
    "fieldsplit_concentrations_ksp_type": "preonly",
    "fieldsplit_concentrations_pc_type": "bjacobi",
    "fieldsplit_concentrations_sub_pc_type": "ilu",
}
# -

# The iterative solver of the flow splits the velocity from the pressure. Its
# preconditioner is the upper block triangle of the factorization of the
# Jacobian into the velocity block and the Schur complement of the pressure.
# The Schur complement takes the inverse of the velocity block's diagonal,
# which is close to the block itself in the felt, where Darcy's drag
# dominates. One cycle of BoomerAMG preconditions each block. Newton's method
# sets the tolerance of each linear solve by the rule of Eisenstat and
# Walker, which solves accurately only close to the solution:

FLOW_ITERATIVE = {
    "snes_ksp_ew": True,
    "ksp_type": "fgmres",
    "ksp_gmres_restart": 300,
    "ksp_rtol": 1e-10,
    "ksp_max_it": 1000,
    "pc_type": "fieldsplit",
    "pc_fieldsplit_type": "schur",
    "pc_fieldsplit_schur_fact_type": "upper",
    "pc_fieldsplit_schur_precondition": "selfp",
    "fieldsplit_u_ksp_type": "preonly",
    "fieldsplit_u_pc_type": "hypre",
    "fieldsplit_u_pc_hypre_type": "boomeramg",
    "fieldsplit_p_ksp_type": "preonly",
    "fieldsplit_p_pc_type": "hypre",
    "fieldsplit_p_pc_hypre_type": "boomeramg",
}

# We solve each discretization with LU, and the two without condensation also
# iteratively. Condensation already sets the field splits of the gradients and
# the rest:

CONFIGURATIONS = {"LU": ("FV", "FV, condensed", "HFV"), "iterative": ("FV", "HFV")}
"""The discretizations each solver solves."""

# ## The steady state
#

# We ramp the applied voltage from the formal potential with
# {py:func}`ramp_voltage <rfbnics.operation.potentiostatic.ramp_voltage>`,
# then step the half-cell in time with growing steps until
# {py:class}`SteadyState <rfbnics.operation.potentiostatic.SteadyState>`
# finds that the current density and the concentrations no longer change:


def solve_steady_state(
    size: float, discretization: str, solver: str
) -> tuple[discrete.Discretization, HalfCell, dict[str, float]]:
    """Solve the flow and the steady state of the half-cell on one mesh.

    Args:
        size: The cell size, in mm.
        discretization: The discretization of the concentrations, a key of
            :data:`DISCRETIZATIONS`.
        solver: ``"LU"`` or ``"iterative"``, see :data:`CONFIGURATIONS`.

    Returns:
        The discretization, which holds the solution, the half-cell, and the
        runtimes in s of the mesh, the flow and the half-cell, the slowest
        process's.
    """
    comm = MPI.COMM_WORLD
    start = time.perf_counter()
    marked, domain = meshes.create_mesh(
        functools.partial(meshes.create_ftff_cell, felt=FELT),
        size,
        3,
        syu.millimeter,
        FELT.thickness,
    )
    felt_data = data["felt"]
    porosity, tortuosity = felt_data["porosity"], felt_data["tortuosity"]
    felt = PorousMedium(
        "felt",
        domain,
        ("Electrode",),
        porosity=porosity,
        permeability=1.0 / to_si(felt_data["inverse_permeability"], 1 / syu.m**2) * syu.m**2,
        bruggeman_exponent=math.log(porosity / tortuosity) / math.log(porosity),
    )
    u, p, mu, rho, flow_systems, flow_bcs = create_flow(data["electrolyte"], felt, domain)
    cell = create_half_cell(domain, felt, u, mu, rho, discretization)
    conditions = cell.potential_conditions()
    if isinstance(cell, HybridFiniteVolumeHalfCell):
        conditions += cell.inlet_conditions()
    meshed = time.perf_counter()
    disc = discrete.discretize(
        [*flow_systems, *flow_bcs, cell.model, *conditions],
        discrete.DomainMaps({domain: marked}),
        max_quadrature_degree=4,
    )
    iterative = solver == "iterative"
    for system in flow_systems:
        solvers.Solver(
            disc[system],
            flow_bcs,
            petsc_options=FLOW_ITERATIVE if iterative else FLOW_LU,
            field_splits={"u": [u], "p": [p]} if iterative else None,
        ).solve()
    flowed = time.perf_counter()
    cell.initialize(disc)
    clock = symbolic.Clock(domain, dt=1e-2)
    condensed = DISCRETIZATIONS[discretization][2]
    if iterative:
        options, splits = CELL_ITERATIVE, create_field_splits(cell)
    else:
        options, splits = (CONDENSED_CELL_LU if condensed else CELL_LU), None
    simulation = solvers.Simulation(
        disc,
        cell.model,
        conditions,
        clock=clock,
        scheme=solvers.BDF(1),
        petsc_options=options,
        check_units=True,
        factorize_equations=True,
        time_scale=1e3,
        condensed=list(cell.gradients.values()) if condensed else (),
        field_splits=splits,
    )
    formal_potential = to_si(data["couple"]["formal_potential"], syu.volt)
    potentiostatic.ramp_voltage(
        simulation, clock, disc, cell, formal_potential, APPLIED_VOLTAGE, increment=0.05, step=1e-2
    )
    inlet = to_si(data["electrolyte"]["composition"]["Fe2"], CONCENTRATION)
    state = potentiostatic.SteadyState(disc, cell, inlet, (-0.05 * inlet, 4.0 * inlet))
    steps = simulation.run_until(state, (min(1e-2 * 2.0**k, 1e3) for k in range(200)))
    end = time.perf_counter()
    runtimes = {
        name: comm.allreduce(seconds, op=MPI.MAX)
        for name, seconds in (
            ("mesh_s", meshed - start),
            ("flow_s", flowed - meshed),
            ("cell_s", end - flowed),
        )
    }
    if comm.rank == 0:
        print(
            f"{discretization}, {solver}, at h = {size} mm: steady after {steps} steps, "
            f"i = {state.current_density / 10.0:.4f} mA/cm^2, runtimes {runtimes}",
            flush=True,
        )
    return disc, cell, runtimes


# ## RfbFoam's solution
#
# RfbFoam is licensed under the GPL-3.0, so its run is kept apart from
# RFBniCS: the folder `rfbfoam` describes the run, and its script
# `extract_fields.py` saves the felt's cells of RfbFoam's steady state, in
# the coordinates of RFBniCS, to `results/ftff_rfbfoam_fields.npz`. Without
# that file, the notebook solves RFBniCS alone:

reference_file = pathlib.Path("results/ftff_rfbfoam_fields.npz")
reference = dict(np.load(reference_file)) if reference_file.exists() else None
if reference is None:
    print(f"No {reference_file}: the figures leave RfbFoam out")
else:
    assert math.isclose(float(reference["inlet_velocity"]), INLET_VELOCITY)

# ## Evaluating the solution
#
# We evaluate RFBniCS's potentials and concentrations at the centres of
# RfbFoam's cells in the felt, and from them the overpotential
# {eq}`ftff-overpotential`. Each point is evaluated on the process that owns
# it, see {py:func}`evaluate_at_points <sumfem.post_processing.evaluate_at_points>`,
# and gathered on the first process:


def evaluate_fields(
    disc: discrete.Discretization, cell: HalfCell, points: np.ndarray
) -> dict[str, np.ndarray] | None:
    """Evaluate the overpotential, the potentials and the concentrations at points.

    Args:
        disc: The discretization, which holds the solution.
        cell: The half-cell.
        points: The points, in m, the same on every process.

    Returns:
        The values at the points by name, on the first process; ``None`` on
        the others.
    """
    comm = MPI.COMM_WORLD
    fields = {"phi_s": cell.phi_s, "phi_l": cell.phi_l, **cell.concentrations}
    values = {}
    for name, field in fields.items():
        indices, local = evaluate_at_points(disc.function(field), points)
        gathered = comm.gather((indices, local[:, 0]), root=0)
        if comm.rank == 0:
            values[name] = np.full(len(points), np.nan)
            for index, value in gathered:
                values[name][index] = value
    if comm.rank != 0:
        return None
    temperature = to_si(data["electrolyte"]["temperature"], syu.kelvin)
    thermal = scipy.constants.R * temperature / scipy.constants.value("Faraday constant")
    formal_potential = to_si(data["couple"]["formal_potential"], syu.volt)
    values["eta"] = (
        values["phi_s"]
        - values["phi_l"]
        - formal_potential
        - thermal * np.log(values["Fe3"] / values["Fe2"])
    )
    assert not any(np.isnan(v).any() for v in values.values()), "A point lies outside the mesh."
    return values


# The relative $L^2$ difference over the felt weighs each cell by its volume,
# with RfbFoam's field as the reference. The cross-sectional averages along
# the felt take the sections of RfbFoam's background mesh, whose refined
# cells lie within them:

# +
SECTION = 0.25e-3
"""The length of the sections along the felt, in m."""


def relative_difference(values: np.ndarray, reference: np.ndarray, volumes: np.ndarray) -> float:
    """The relative L2 difference of two fields on the same cells.

    Args:
        values: The values of the field.
        reference: The values of the reference field.
        volumes: The volumes of the cells.

    Returns:
        The relative L2 difference.
    """
    return math.sqrt(np.sum(volumes * (values - reference) ** 2) / np.sum(volumes * reference**2))


def average_over_sections(
    y: np.ndarray, values: np.ndarray, volumes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Average a field over the sections across the felt.

    Args:
        y: The positions of the cells along the felt, in m.
        values: The values of the field.
        volumes: The volumes of the cells.

    Returns:
        The middle of each section, in m, and the field's average over it.
    """
    count = round(FELT.length * si_factor(syu.millimeter) / SECTION)
    section = np.minimum((y / SECTION).astype(int), count - 1)
    average = np.bincount(section, volumes * values, count) / np.bincount(section, volumes, count)
    return (np.arange(count) + 0.5) * SECTION, average


# -

# ## The comparison
#
# We solve every configuration on every mesh, and compare each solution with
# RfbFoam's. Without RfbFoam's file, the points are the centres of a uniform
# grid in the felt:

# +
if reference is not None:
    points, volumes = reference["points"], reference["volumes"]
else:
    shape = (60, 68, 8)
    extent = np.array([FELT.width, FELT.length, FELT.thickness]) * si_factor(syu.millimeter)
    axes_points = [(np.arange(n) + 0.5) * e / n for n, e in zip(shape, extent, strict=True)]
    points = np.stack(np.meshgrid(*axes_points, indexing="ij"), axis=-1).reshape(-1, 3)
    volumes = np.full(len(points), np.prod(extent) / len(points))
quantities = ("Fe2", "Fe3", "eta")
rows, profiles = [], {}


def solve_and_compare(size: float, discretization: str, solver: str) -> None:
    """Solve one configuration on one mesh, and compare it with RfbFoam.

    Appends the runtimes, the current density and the differences from
    RfbFoam to ``rows``, and the profiles along the felt to ``profiles``, on
    the first process.

    Args:
        size: The cell size, in mm.
        discretization: The discretization of the concentrations, a key of
            :data:`DISCRETIZATIONS`.
        solver: ``"LU"`` or ``"iterative"``, a key of :data:`CONFIGURATIONS`.
    """
    disc, cell, runtimes = solve_steady_state(size, discretization, solver)
    current = cell.current_density(disc)
    values = evaluate_fields(disc, cell, points)
    if values is None:
        return
    row = {
        "size": size,
        "discretization": discretization,
        "solver": solver,
        **runtimes,
        "current": current,
    }
    if reference is not None:
        for quantity in quantities:
            row[f"difference_{quantity}"] = relative_difference(
                values[quantity], reference[quantity], volumes
            )
        row["difference_current"] = current / float(reference["current_density"]) - 1.0
    rows.append(row)
    profiles[size, discretization, solver] = {
        q: average_over_sections(points[:, 1], values[q], volumes)[1] for q in quantities
    }


# -

# First, LU solves each discretization:

for size in SIZES:
    for name in CONFIGURATIONS["LU"]:
        solve_and_compare(size, name, "LU")

# Then, the iterative solvers solve the discretizations without condensation:

for size in SIZES:
    for name in CONFIGURATIONS["iterative"]:
        solve_and_compare(size, name, "iterative")

# The relative differences from RfbFoam, and the runtimes:

if MPI.COMM_WORLD.rank == 0:
    study = pd.DataFrame(rows)
    display(study)
    results = pathlib.Path("results")
    results.mkdir(exist_ok=True)
    study.to_csv(results / "ftff_rfbfoam_refinement.csv", index=False)

# ## Panels of Fig. 8
#
# Each panel shows the profiles along the felt, from the inlet slot to the
# outlet slot, of finite volumes on each mesh, solved iteratively. Fig. 8(a)
# shows the concentrations:

# +
if MPI.COMM_WORLD.rank == 0:
    y = average_over_sections(points[:, 1], points[:, 1], volumes)[0]
    rfbfoam = (
        {q: average_over_sections(points[:, 1], reference[q], volumes)[1] for q in quantities}
        if reference is not None
        else None
    )
    markers = dict(zip(SIZES, "osd"))
    figure, axes = plt.subplots(figsize=(5.0, 4.6), layout="constrained")
    for quantity, label in (("Fe2", r"$\mathrm{Fe^{2+}}$"), ("Fe3", r"$\mathrm{Fe^{3+}}$")):
        if rfbfoam is not None:
            axes.plot(1e3 * y, rfbfoam[quantity], "-", color="k", label=f"RfbFoam, {label}")
        for size in SIZES:
            axes.plot(
                1e3 * y,
                profiles[size, "FV", "iterative"][quantity],
                markers[size],
                markevery=4,
                fillstyle="none",
                label=f"FV, $h$ = {size} mm, {label}",
            )
    axes.set_xlabel("Position along the felt, $y$ (mm)")
    axes.set_ylabel(r"Concentration (mol/m$^3$)")
    axes.grid(True)
    figure.legend(loc="outside lower center", fontsize="small", ncols=2)
    figure.savefig(results / "ftff_rfbfoam_concentrations.pdf")
    plt.show()
# -

# Fig. 8(b) shows the overpotential:

# +
if MPI.COMM_WORLD.rank == 0:
    figure, axes = plt.subplots(figsize=(5.0, 3.6), layout="constrained")
    if rfbfoam is not None:
        axes.plot(1e3 * y, 1e3 * rfbfoam["eta"], "-", color="k", label="RfbFoam")
    for size in SIZES:
        axes.plot(
            1e3 * y,
            1e3 * profiles[size, "FV", "iterative"]["eta"],
            markers[size],
            markevery=4,
            fillstyle="none",
            label=f"FV, $h$ = {size} mm",
        )
    axes.set_xlabel("Position along the felt, $y$ (mm)")
    axes.set_ylabel(r"Overpotential, $\eta$ (mV)")
    axes.grid(True)
    axes.legend()
    figure.savefig(results / "ftff_rfbfoam_overpotential.pdf")
    plt.show()
# -

# ## References
#
# ```{footbibliography}
# ```
