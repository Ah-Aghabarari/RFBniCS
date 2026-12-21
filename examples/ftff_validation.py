"""The flow-through flow field case, against RfbFoam's and COMSOL's polarization curves.

The case is the validation case of RfbFoam (Barzegari et al., 2026,
https://doi.org/10.26434/chemrxiv.10001658/v1): an Fe2+/Fe3+ half-cell in a
carbon felt with an excess of supporting electrolyte, fed by two slots on the
side of the current collector. The materials are the parameter files
``electrolytes/iron_supported``, ``electrodes/ftff_felt`` and ``couples/iron``.

The electrolyte enters through one slot, crosses the felt along its length
and leaves through the other. The flow is solved first: creeping flow, then
Brinkman flow in the felt and Navier-Stokes flow in the slots. The half-cell
is potentiostatic, with the solid at zero on the current collector and the
electrolyte at -V on the membrane. At each applied voltage of the sweep, the
voltage is ramped from the previous one, and the cell is stepped in time to
its steady state.

In 3D the mesh is the whole cell. In 2D it is the section along the felt's
length and thickness; the slots are uniform across the felt's width but for
their rounded ends, so the section carries the flow per width, and the inlet
velocity is scaled by the area of a slot's opening over the felt's width.

RfbFoam's repository stores the polarization curves of RfbFoam and COMSOL for
the faster flow rate. The script finds them in a checkout of RfbFoam, by default
next to this repository.

Usage: ``python3 examples/ftff_validation.py [--dimension 3]
[--size 0.4] [--flow fast|slow] [--voltages 0.8 1.0 1.2]
[--discretization cg|fv|dg|hybrid] [--condense] [--out-of-core-flow]
[--materials examples] [--results results/rfbfoam/validation] [--rfbfoam ../RfbFoam]``.
"""

import argparse
import collections.abc
import functools
import math
import pathlib

from mpi4py import MPI

import numpy as np
import sympy.physics.units as syu
import ufl
from sumfem import discrete, solvers, symbolic
from sumfem.electrochemistry import (
    Ion,
    NernstButlerVolmer,
    PowerLawMassTransfer,
    SupportedElectrolyte,
)
from sumfem.models import PorousMedium
from sumfem.symbolic.si import CONCENTRATION, DENSITY, si_factor, to_si

from rfbnics import meshes, parameters
from rfbnics.cells import (
    DiscontinuousHalfCell,
    FiniteVolumeHalfCell,
    HalfCell,
    HybridFiniteVolumeHalfCell,
    RedoxHalfCell,
)
from rfbnics.materials import PorousElectrode, RedoxCouple
from rfbnics.models import ChannelFeltFlow, CreepingChannelFeltFlow
from rfbnics.operation import potentiostatic

ROOT = pathlib.Path(__file__).resolve().parents[1]
"""The repository, whose folders are the defaults of the options."""

FELT = meshes.SlottedFelt(
    width=15.0,
    length=17.0,
    thickness=0.47,
    slot_width=1.0,
    slot_depth=1.0,
    slot_ends=(1.0, 14.0),
    slot_centers=(1.0, 16.0),
)
"""The felt and its slots, in mm: the membrane at the bottom of the felt, the
current collector at its top, and the slots above it, open at their top."""

SLOT_AREA = 12.785
"""The area of a slot's opening, in mm^2."""

INLET_VELOCITY = {"slow": 0.005141, "fast": 0.0137852}
"""The inlet velocities of RfbFoam's runs, in m/s, documented as 4.23 and
10.58 mL/min."""

VOLTAGES = (0.77, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15, 1.20)
"""Minus the electrolyte potential on the membrane of RfbFoam's sweep, in V, at
which RfbFoam stores the polarization curves."""

RAMP_INCREMENT, RAMP_STEP = 0.05, 1e-2
"""The largest change of the applied voltage per time step, in V, and the time
step of each change, in s, between the voltages of the sweep."""

FIRST_STEP, STEP_GROWTH, LARGEST_STEP, MAX_STEPS = 1e-2, 2.0, 1e3, 200
"""The time steps to the steady state at each voltage: the first, in s, the
factor by which each grows, the largest, in s, and the most steps to take."""

DISCRETIZATIONS: dict[str, tuple[type[HalfCell], dict[str, tuple[str, ...]]]] = {
    "cg": (RedoxHalfCell, {}),
    "fv": (FiniteVolumeHalfCell, {"inlet": ("Inlet",), "walls": ("Walls",)}),
    "dg": (DiscontinuousHalfCell, {"inlet": ("Inlet",)}),
    "hybrid": (HybridFiniteVolumeHalfCell, {"inlet": ("Inlet",)}),
}
"""The half-cell of each discretization of the concentrations, and the options
that only it takes. Continuous concentrations, and the facet unknowns of
hybrid finite volumes, take the inlet as Dirichlet conditions."""

MUMPS = {"mat_mumps_icntl_14": 200}
"""More working space for MUMPS's LU factorization than its estimate, in
percent, which falls short for the Taylor-Hood flow and the half-cell on these
meshes."""

OUT_OF_CORE_MUMPS = {**MUMPS, "mat_mumps_icntl_22": 1}
"""MUMPS with its factors on disk, in the directory ``MUMPS_OOC_TMPDIR``, for
meshes whose factors of the flow outgrow the memory. The solution is the same."""

CELL_SOLVER = {
    "snes_linesearch_type": "bt",
    "snes_max_it": 100,
    "ksp_type": "gmres",
    "ksp_rtol": 1e-10,
    "ksp_max_it": 200,
    "snes_lag_preconditioner": 5,
    "snes_lag_preconditioner_persists": False,
    **MUMPS,
}
"""Newton's method for the half-cell. The LU factorization is the costliest
part of an iteration, and the Jacobian changes little within a time step, so
GMRES reuses the factorization of a step's first iteration as its
preconditioner. Each step factorizes anew, as the steps change in size."""

CONDENSED_CELL_SOLVER = {
    **{k: v for k, v in CELL_SOLVER.items() if k not in MUMPS},
    **{f"fieldsplit_rest_{k}": v for k, v in MUMPS.items()},
}
"""Newton's method for the half-cell with its least-squares gradients
condensed: as :data:`CELL_SOLVER`, but MUMPS factorizes the Schur complement
of the other unknowns, in the field split ``"rest"`` of
:class:`~sumfem.solvers.CondensingSolver`."""


def create_flow(
    electrolyte: parameters.Parameters,
    felt: PorousMedium,
    domain: symbolic.Domain,
    inlet_velocity: float,
    thickness_axis: int,
) -> tuple[symbolic.Field, symbolic.Parameter, symbolic.Parameter, list, list]:
    """Create the steady flow: Brinkman in the felt, Navier-Stokes in the slots.

    RfbFoam keeps the convection in the felt too, but there it is about 1e-4 of
    the Darcy drag. The electrolyte enters the inlet against the axis of the
    felt's thickness.

    Args:
        electrolyte: The parameters of the electrolyte.
        felt: The felt, with its porosity and permeability.
        domain: The domain.
        inlet_velocity: The inlet velocity, in m/s.
        thickness_axis: The axis of the felt's thickness.

    Returns:
        The velocity, the viscosity and the density of the electrolyte, the
        creeping and the full flow systems, and their Dirichlet conditions.
    """
    fluid = electrolyte
    inverse_permeability = 1.0 / float(symbolic.value_at_defaults(felt.permeability))
    density = to_si(fluid["density"], DENSITY)
    viscosity = density * to_si(fluid["kinematic_viscosity"], syu.m**2 / syu.second)
    length = FELT.length * si_factor(syu.millimeter)
    pressure_scale = viscosity * 3e-2 * length * inverse_permeability
    mu = symbolic.Parameter(
        "electrolyte.viscosity", domain, default=viscosity, unit=syu.pascal * syu.second
    )
    rho = symbolic.Parameter("electrolyte.density", domain, default=density, unit=syu.kg / syu.m**3)
    inflow = [-inlet_velocity if i == thickness_axis else 0.0 for i in range(domain.gdim)]
    # Taylor-Hood elements; first the creeping flow, which is linear, then the
    # flow itself from it. The electrolyte enters the inlet with a given
    # velocity, the other boundaries but the outlet are no-slip walls, and the
    # outlet is free of traction
    gdim = domain.gdim
    velocity = syu.m / syu.second
    u = symbolic.Field("u", domain, ("Lagrange", 2, (gdim,)), unit=velocity, scale=inlet_velocity)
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
    bcs = [
        symbolic.DirichletBC(u, "Inlet", ufl.as_vector(inflow)),
        symbolic.DirichletBC(u, ("Walls", "CurrentCollector", "Membrane"), 0.0),
    ]
    return u, mu, rho, systems, bcs


def create_half_cell(
    electrolyte: parameters.Parameters,
    felt: PorousMedium,
    felt_data: parameters.Parameters,
    couple: parameters.Parameters,
    domain: symbolic.Domain,
    u: symbolic.Field,
    mu: symbolic.Parameter,
    rho: symbolic.Parameter,
    discretization: str,
) -> HalfCell:
    """Create the half-cell.

    The felt's fiber conductivity gives RfbFoam's effective solid conductivity
    after the correction (1 - eps)^1.5. The rate constant is i0 / (F c_ref).

    Args:
        electrolyte: The parameters of the electrolyte.
        felt: The felt, the porous medium of the electrode.
        felt_data: The parameters of the felt.
        couple: The parameters of the redox couple.
        domain: The domain.
        u: The velocity of the flow.
        mu: The viscosity of the electrolyte.
        rho: The density of the electrolyte.
        discretization: The discretization of the concentrations, a key of
            :data:`DISCRETIZATIONS`.

    Returns:
        The half-cell, at the first voltage of the sweep.
    """
    cls, options = DISCRETIZATIONS[discretization]
    data, fluid, kinetics = felt_data, electrolyte, couple
    porosity = data["porosity"]
    solid = to_si(data["effective_conductivity"], syu.siemens / syu.m)
    electrode = PorousElectrode(
        "electrode",
        felt,
        conductivity=solid / (1.0 - porosity) ** 1.5 * syu.siemens / syu.m,
        specific_area=data["specific_area"],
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
        rate_constant=i0 / (96485.33212 * c_ref) * syu.m / syu.second,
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
            transfer["coefficient"],
            transfer["exponent"],
            transfer["reference_speed"],
        ),
        kinetics=NernstButlerVolmer,
        outlet=("Outlet",),
        applied_voltage=VOLTAGES[0] * syu.volt,
        **options,
    )


def load_reference(checkout: pathlib.Path) -> dict[str, np.ndarray]:
    """Load RfbFoam's stored polarization curves of the faster flow rate.

    Args:
        checkout: The checkout of RfbFoam.

    Returns:
        The current densities in mA/cm^2 of COMSOL and of RfbFoam at the
        voltages of :data:`VOLTAGES`.
    """
    stored = checkout / "examples/verification-validation/plot_results/compare_comsol"
    comsol = np.loadtxt(stored / "COMSOL.txt")
    rfbfoam = np.loadtxt(stored / "OF.txt")
    return {"COMSOL": comsol[:, 0], "RfbFoam": rfbfoam[:, 0]}


def print_comparison(
    sweep: collections.abc.Sequence[float],
    voltages: collections.abc.Sequence[float],
    result: np.ndarray,
    reference: dict[str, np.ndarray],
) -> None:
    """Print the current densities next to the stored curves, on rank 0.

    Args:
        sweep: The voltages at which the curves are stored.
        voltages: The applied voltages of the result, from ``sweep``.
        result: The overpotentials and current densities of the run.
        reference: The stored curves of :func:`load_reference`.
    """
    if MPI.COMM_WORLD.rank != 0:
        return
    print(" eta [V]   sumfem   RfbFoam   COMSOL   [mA/cm^2]")
    for voltage, (eta, i) in zip(voltages, result, strict=True):
        k = list(sweep).index(voltage)
        print(
            f" {eta:+.3f}  {i:8.2f}  {reference['RfbFoam'][k]:8.2f}  {reference['COMSOL'][k]:8.2f}"
        )


def main() -> None:
    """Run the sweep and compare it with the stored curves."""
    sweep = list(VOLTAGES)
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dimension", type=int, choices=(2, 3), default=3)
    parser.add_argument("--size", type=float, default=0.4, help="cell size in mm")
    parser.add_argument("--flow", choices=INLET_VELOCITY, default="fast")
    parser.add_argument("--voltages", type=float, nargs="+", default=sweep)
    parser.add_argument("--discretization", choices=DISCRETIZATIONS, default="fv")
    parser.add_argument(
        "--condense",
        action="store_true",
        help="eliminate the gradients of finite volumes before each LU solve",
    )
    parser.add_argument(
        "--out-of-core-flow",
        action="store_true",
        help="keep the LU factors of the flow on disk, in MUMPS_OOC_TMPDIR",
    )
    parser.add_argument(
        "--materials", type=pathlib.Path, default=ROOT / "examples", help="folder of the materials"
    )
    parser.add_argument(
        "--results",
        type=pathlib.Path,
        default=ROOT / "results" / "rfbfoam" / "validation",
        help="folder of the polarization curves",
    )
    parser.add_argument(
        "--rfbfoam",
        type=pathlib.Path,
        default=ROOT.parent / "RfbFoam",
        help="checkout of RfbFoam, with the stored curves",
    )
    args = parser.parse_args()
    # The materials: the electrolyte, the felt and the redox couple
    electrolyte = parameters.load(args.materials / "iron_supported.toml")
    felt_data = parameters.load(args.materials / "ftff_felt.toml")
    couple = parameters.load(args.materials / "iron.toml")
    if MPI.COMM_WORLD.rank == 0:
        for title, data in (("Electrolyte", electrolyte), ("Felt", felt_data), ("Couple", couple)):
            print(f"{title}:\n{parameters.describe(data, '  ')}", flush=True)

    # The mesh: the whole cell in 3D, the section along the felt in 2D
    felt = FELT
    create = meshes.create_ftff_cell if args.dimension == 3 else meshes.create_ftff_section
    marked, domain = meshes.create_mesh(
        functools.partial(create, felt=felt),
        args.size,
        args.dimension,
        syu.millimeter,
        felt.thickness,
    )
    if MPI.COMM_WORLD.rank == 0:
        cells = marked.mesh.topology.index_map(args.dimension).size_global
        print(f"Cells: {cells}", flush=True)
    inlet_velocity = INLET_VELOCITY[args.flow]
    if args.dimension == 2:
        # The area of a slot's opening over the felt's width, both in mm
        inlet_velocity = inlet_velocity * SLOT_AREA / felt.width
    thickness_axis = args.dimension - 1

    # The flow, then the half-cell in it
    # The felt: its permeability from RfbFoam's inverse permeability, and the
    # Bruggeman exponent that gives RfbFoam's correction eps / tau of the
    # diffusivities and the liquid conductivity
    porosity, tortuosity = felt_data["porosity"], felt_data["tortuosity"]
    medium = PorousMedium(
        "felt",
        domain,
        ("Electrode",),
        porosity=porosity,
        permeability=1.0 / to_si(felt_data["inverse_permeability"], 1 / syu.m**2) * syu.m**2,
        bruggeman_exponent=math.log(porosity / tortuosity) / math.log(porosity),
    )
    u, mu, rho, flow_systems, flow_bcs = create_flow(
        electrolyte, medium, domain, inlet_velocity, thickness_axis
    )
    cell = create_half_cell(
        electrolyte, medium, felt_data, couple, domain, u, mu, rho, args.discretization
    )
    if args.condense and not isinstance(cell, FiniteVolumeHalfCell):
        raise ValueError(
            f"Only finite volumes have gradients to condense, not {args.discretization!r}."
        )
    conditions = cell.potential_conditions()
    if isinstance(cell, RedoxHalfCell):
        conditions += cell.inlet_conditions("Inlet")
    elif isinstance(cell, HybridFiniteVolumeHalfCell):
        conditions += cell.inlet_conditions()
    disc = discrete.discretize(
        [*flow_systems, *flow_bcs, cell.model, *conditions],
        discrete.DomainMaps({domain: marked}),
        max_quadrature_degree=4,
    )
    flow_solver = OUT_OF_CORE_MUMPS if args.out_of_core_flow else MUMPS
    for system in flow_systems:
        solvers.Solver(disc[system], flow_bcs, petsc_options=flow_solver).solve()
    cell.initialize(disc)
    clock = symbolic.Clock(domain, dt=1e-2)
    simulation = solvers.Simulation(
        disc,
        cell.model,
        conditions,
        clock=clock,
        scheme=solvers.BDF(1),
        petsc_options=CONDENSED_CELL_SOLVER if args.condense else CELL_SOLVER,
        check_units=True,
        factorize_equations=True,
        time_scale=1e3,
        condensed=list(cell.gradients.values()) if args.condense else (),
    )

    # The sweep: ramp to each voltage, then step to the steady state. In a dead
    # zone, Fe3+ diffuses out more slowly than Fe2+ diffuses in, so it can exceed
    # the sum of the inlet concentrations before a run diverges
    inlet = to_si(electrolyte["composition"]["Fe2"], CONCENTRATION)
    diverged = (-0.05 * inlet, 4.0 * inlet)
    formal_potential = to_si(couple["formal_potential"], syu.volt)
    rows, previous = [], sweep[0]
    for voltage in args.voltages:
        potentiostatic.ramp_voltage(
            simulation,
            clock,
            disc,
            cell,
            previous,
            voltage,
            increment=RAMP_INCREMENT,
            step=RAMP_STEP,
        )
        # The concentrations are P0 or P1, continuous or discontinuous, whose
        # degrees of freedom bound them, so the check of divergence holds
        state = potentiostatic.SteadyState(disc, cell, inlet, diverged)
        steps = simulation.run_until(
            state,
            (min(FIRST_STEP * STEP_GROWTH**k, LARGEST_STEP) for k in range(MAX_STEPS)),
        )
        previous = voltage
        eta = voltage - formal_potential
        current = state.current_density / 10.0
        rows.append((eta, current))
        if MPI.COMM_WORLD.rank == 0:
            print(
                f"V = {voltage:.2f} V, eta = {eta:+.3f} V: "
                f"i = {current:8.2f} mA/cm^2 after {steps} steps, "
                f"concentrations in [{state.low:.4g}, {state.high:.4g}] mol/m^3",
                flush=True,
            )
    result = np.array(rows)
    geometry = "cell_3d" if args.dimension == 3 else "section_2d"
    name = f"ftff_{geometry}_{args.discretization}_{args.flow}_h{args.size:g}.csv"
    if MPI.COMM_WORLD.rank == 0:
        args.results.mkdir(parents=True, exist_ok=True)
        np.savetxt(args.results / name, result, header="eta_applied_V i_mA_per_cm2", comments="")
        print(f"Results in {args.results / name}")
    if args.flow == "fast":
        print_comparison(sweep, args.voltages, result, load_reference(args.rfbfoam))


if __name__ == "__main__":
    main()
