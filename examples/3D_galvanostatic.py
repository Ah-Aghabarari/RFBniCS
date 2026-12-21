"""A galvanostatic negative vanadium half-cell in 3D, fed by two slots.

The felt is fed by two slots of rounded ends below it, on the side of the
current collector, see :func:`rfbnics.meshes.create_flow_through_cell`. The
electrolyte enters through the open face of one slot, crosses the felt and
leaves through the other. The flow is solved first: creeping flow, then
Brinkman-Forchheimer flow in the felt and Navier-Stokes flow in the slots,
see :mod:`rfbnics.models.flow`. The half-cell then follows the
schedule, with the current through the collector scaled by the ratio of the
membrane area to the collector area. The materials are the parameter files
``electrolytes/vanadium_sulfate``, ``electrodes/carbon_felt`` and
``couples/vanadium_negative``.

The default cell size keeps the LU factors of the flow in memory; for meshes
of 0.05 to 0.1 mm, ``--out-of-core-flow`` keeps them on disk.

Usage: ``python3 examples/3D_galvanostatic.py [--size 0.2] [--out-of-core-flow]``.
"""

import argparse
import functools
import pathlib

from mpi4py import MPI

import numpy as np
import sympy.physics.units as syu
import ufl
from sumfem import discrete, solvers, symbolic
from sumfem.electrochemistry import Electrolyte, FiberCorrelation, Ion
from sumfem.models import FibrousMedium
from sumfem.symbolic.si import DENSITY, VISCOSITY, si_factor

from rfbnics import meshes, parameters
from rfbnics.cells import RedoxHalfCell
from rfbnics.materials import PorousElectrode, RedoxCouple
from rfbnics.models import ChannelFeltForchheimerFlow, CreepingChannelFeltFlow
from rfbnics.operation.galvanostatic import History, Mode, Schedule, Stage

ROOT = pathlib.Path(__file__).resolve().parents[1]
"""The repository, whose folders are the defaults of the options."""

FELT = meshes.SlottedFelt(
    width=15.0,
    length=17.0,
    thickness=0.42,
    slot_width=1.0,
    slot_depth=1.0,
    slot_ends=(1.5, 13.5),
    slot_centers=(1.0, 16.0),
)
"""The felt and its slots, below it, in mm."""

MARKERS = ("Electrode",)
"""The cell markers of the felt."""

SCHEDULE = Schedule(
    (Stage(Mode.CHARGE, 112.0), Stage(Mode.REST, 105.5), Stage(Mode.DISCHARGE, 112.0)),
    current_density=0.5,
)
"""Charge, rest and discharge, with their durations in s, at a current density
of a magnitude in A/m^2."""

TIMES = np.unique(
    np.concatenate(
        (
            np.linspace(0.0, 2.0, 21),  # charge: steps of 0.1 s
            np.linspace(2.0, 12.0, 11),  # 1 s
            np.linspace(12.0, 112.0, 11),  # 10 s
            np.linspace(112.0, 112.5, 6),  # rest: 0.1 s
            np.linspace(112.5, 117.5, 6),  # 1 s
            np.linspace(117.5, 217.5, 11),  # 10 s
            np.linspace(217.5, 219.5, 21),  # discharge: 0.1 s
            np.linspace(219.5, 229.5, 11),  # 1 s
            np.linspace(229.5, 329.5, 11),  # 10 s
        )
    )
)
"""The times of the steps, in s, with steps growing after each switch of the schedule."""

INLET_VELOCITY = 1e-7
"""The velocity into the inlet slot, along x, in m/s."""

MUMPS = {"mat_mumps_icntl_14": 200}
"""More working space for MUMPS's LU factorization than its estimate, in
percent, which falls short for the Taylor-Hood flow on these meshes."""

OUT_OF_CORE_MUMPS = {**MUMPS, "mat_mumps_icntl_22": 1}
"""MUMPS with its factors on disk, in the directory ``MUMPS_OOC_TMPDIR``, for
meshes whose factors of the flow outgrow the memory. The solution is the same."""

SOLVER = {
    "snes_linesearch_type": "bt",
    "snes_atol": 1e-13,
    "snes_rtol": 1e-8,
    "snes_stol": 1e-10,
    "snes_max_it": 100,
    **MUMPS,
}
"""Newton's method with a backtracking line search."""


def main() -> None:
    """Solve the flow, then charge, rest and discharge the half-cell."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--size", type=float, default=0.2, help="cell size in mm")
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
        default=ROOT / "results" / "galvanostatic",
        help="folder of the voltage history",
    )
    args = parser.parse_args()

    marked, domain = meshes.create_mesh(
        functools.partial(meshes.create_flow_through_cell, felt=FELT),
        args.size,
        3,
        syu.millimeter,
        FELT.thickness,
    )
    mesh = marked.mesh
    if MPI.COMM_WORLD.rank == 0:
        cells = mesh.topology.index_map(mesh.topology.dim).size_global
        print(f"Cells: {cells}", flush=True)
    # The materials: the electrolyte, the felt and the redox couple
    electrolyte_data = parameters.load(args.materials / "vanadium_sulfate.toml")
    felt_data = parameters.load(args.materials / "carbon_felt.toml")
    couple_data = parameters.load(args.materials / "vanadium_negative.toml")
    if MPI.COMM_WORLD.rank == 0:
        for title, data in (
            ("Electrolyte", electrolyte_data),
            ("Felt", felt_data),
            ("Couple", couple_data),
        ):
            print(f"{title}:\n{parameters.describe(data, '  ')}", flush=True)
    viscosity = symbolic.Parameter(
        "electrolyte.viscosity",
        domain,
        default=electrolyte_data["viscosity"],
        unit=VISCOSITY,
    )
    density = symbolic.Parameter(
        "electrolyte.density",
        domain,
        default=electrolyte_data["density"],
        unit=DENSITY,
    )
    ions = [Ion(ion["name"], ion["charge"], ion["diffusivity"]) for ion in electrolyte_data["ions"]]
    electrolyte = Electrolyte("electrolyte", domain, ions, density=density, viscosity=viscosity)
    medium = FibrousMedium("electrode", domain, MARKERS, **felt_data["medium"])
    electrode = PorousElectrode(
        "electrode",
        medium,
        conductivity=felt_data["conductivity"],
        specific_area=felt_data["specific_area"],
    )
    couple = RedoxCouple(**couple_data)
    reservoir = electrolyte_data["composition"]
    channels = meshes.CHANNELS
    inlet_velocity = INLET_VELOCITY
    # The pressure drop of Darcy flow at the inlet velocity across the felt
    resistance = float(symbolic.value_at_defaults(viscosity / medium.permeability))
    pressure_scale = resistance * inlet_velocity * FELT.width * si_factor(syu.millimeter)
    # The flow: Taylor-Hood elements; first the creeping flow, which is linear,
    # then the flow itself from it. The electrolyte enters the inlet with a
    # given velocity, the other boundaries but the outlet are no-slip walls,
    # and the outlet is free of traction
    u = symbolic.Field(
        "u", domain, ("Lagrange", 2, (3,)), unit=syu.m / syu.second, scale=inlet_velocity
    )
    p = symbolic.Field("p", domain, ("Lagrange", 1), unit=syu.pascal, scale=pressure_scale)
    felt = electrode.markers
    creeping = CreepingChannelFeltFlow(
        "creeping_flow",
        u,
        p,
        electrode.porosity,
        medium.permeability,
        viscosity,
        felt,
        channels,
    )
    flow = ChannelFeltForchheimerFlow(
        "flow",
        u,
        p,
        electrode.porosity,
        medium.permeability,
        medium.forchheimer,
        viscosity,
        density,
        felt,
        channels,
    )
    flow_systems = [
        symbolic.build_system(model, check_units=True, factorize_equations=True)
        for model in (creeping, flow)
    ]
    flow_bcs = [
        symbolic.DirichletBC(u, "Inlet", ufl.as_vector([inlet_velocity, 0.0, 0.0])),
        symbolic.DirichletBC(u, ("Walls", "CurrentCollector", "Membrane"), 0.0),
    ]
    clock = symbolic.Clock(domain)
    cell = RedoxHalfCell(
        domain,
        electrolyte,
        reservoir,
        couple,
        electrode,
        channels=channels,
        velocity=u,
        mass_transfer=FiberCorrelation(),
        outlet=("Outlet",),
        proton_flux=True,
        current=SCHEDULE.create_current_density(domain, clock),
    )
    inlet = cell.inlet_conditions("Inlet")
    disc = discrete.discretize(
        [*flow_systems, *flow_bcs, cell.model, *inlet],
        discrete.DomainMaps({domain: marked}),
        max_quadrature_degree=4,
    )
    flow_solver = OUT_OF_CORE_MUMPS if args.out_of_core_flow else MUMPS
    for system in flow_systems:
        solvers.Solver(disc[system], flow_bcs, petsc_options=flow_solver).solve()
    cell.balance_currents(disc)
    cell.initialize(disc)
    simulation = solvers.Simulation(
        disc,
        cell.model,
        inlet,
        clock=clock,
        scheme=solvers.BDF(1),
        petsc_options=SOLVER,
    )
    history = History(disc, cell, clock, SCHEDULE)
    for dt in np.diff(TIMES):
        disc.set({clock.dt: dt})
        simulation.run(num_steps=1, callback=history)
    history.write(args.results / f"3D_transient_h{args.size:g}_voltage_history.csv")


if __name__ == "__main__":
    main()
