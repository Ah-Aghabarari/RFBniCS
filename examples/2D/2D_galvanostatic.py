"""A galvanostatic negative vanadium half-cell in 2D, with flow.

The electrode is a section of the felt, across its thickness from the
current collector at x = 0 to the membrane, and along its height from the
inlet at y = 0 to the outlet. The electrolyte flows through it by Darcy's
law, from a uniform inflow at the inlet to a fixed pressure at the outlet.
The inlet holds the concentrations of the reservoir, the ions leave with the
flow through the outlet, and protons carry the current through the
membrane. The materials are the parameter files
``electrolytes/vanadium_sulfate``, ``electrodes/carbon_felt`` and
``couples/vanadium_negative``.

Usage: ``python3 examples/2D/2D_galvanostatic.py [--nx 25] [--ny 100]
[--cell-type quadrilateral|triangle]``.
"""

import argparse
import pathlib

from mpi4py import MPI

import sympy.physics.units as syu
from sumfem import discrete, solvers, symbolic
from sumfem.electrochemistry import Electrolyte, FiberCorrelation, Ion
from sumfem.models import BoundaryFlux, Darcy, FibrousMedium
from sumfem.symbolic.si import DENSITY, VISCOSITY

from rfbnics import meshes, parameters
from rfbnics.cells import RedoxHalfCell
from rfbnics.materials import PorousElectrode, RedoxCouple
from rfbnics.operation.galvanostatic import History, Mode, Schedule, Stage, Steps

RESULTS = pathlib.Path(__file__).resolve().parents[2] / "results" / "galvanostatic"
"""The folder of the results."""

WIDTH, HEIGHT = 2.5e-3, 1e-2
"""The thickness and the height of the felt, in m."""

MARKERS: tuple[str, ...] = ()
"""The cell markers of the felt: the whole domain."""

SCHEDULE = Schedule(
    (Stage(Mode.CHARGE, 112.0), Stage(Mode.REST, 105.5), Stage(Mode.DISCHARGE, 112.0)),
    current_density=0.5,
)
"""Charge, rest and discharge, with their durations in s, at a current density
of a magnitude in A/m^2."""

STEPS = (
    Steps(20, 0.1),
    Steps(10, 1.0),
    Steps(10, 10.0),
    Steps(5, 0.1),
    Steps(5, 1.0),
    Steps(10, 10.0),
    Steps(20, 0.1),
    Steps(10, 1.0),
    Steps(10, 10.0),
)
"""The time steps, in s, growing after each switch of the schedule."""

INLET_VELOCITY = 1e-7
"""The superficial velocity into the inlet, in m/s."""

OUTLET_PRESSURE = 3e5
"""The pressure at the outlet, in Pa."""

SOLVER = {
    "snes_linesearch_type": "bt",
    "snes_atol": 1e-10,
    "snes_rtol": 1e-10,
    "snes_stol": 1e-10,
    "snes_max_it": 100,
}
"""Newton's method with a backtracking line search."""


def main() -> None:
    """Solve the flow, then charge, rest and discharge the half-cell."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--nx", type=int, default=25, help="cells across the felt")
    parser.add_argument("--ny", type=int, default=100, help="cells along the felt")
    parser.add_argument(
        "--cell-type", choices=("quadrilateral", "triangle"), default="quadrilateral"
    )
    args = parser.parse_args()

    marked = meshes.create_rectangle(args.nx, args.ny, WIDTH, HEIGHT, args.cell_type)
    domain = symbolic.Domain.from_mesh("cell", marked.mesh)
    # The materials: the electrolyte, the felt and the redox couple
    electrolyte_data = parameters.load("electrolytes/vanadium_sulfate")
    felt_data = parameters.load("electrodes/carbon_felt")
    couple_data = parameters.load("couples/vanadium_negative")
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
    # Darcy flow through the felt, from a uniform inflow to a fixed outlet pressure
    p = symbolic.Field("p", domain, ("Lagrange", 1), unit=syu.pascal)
    darcy = Darcy("darcy", p, medium.permeability, viscosity)
    inflow = symbolic.Parameter(
        "flow.inlet_velocity",
        domain,
        default=INLET_VELOCITY * syu.m / syu.second,
        unit=syu.m / syu.second,
    )
    darcy_flow = darcy + BoundaryFlux("inflow", p, inflow, ("Inlet",))
    outlet = symbolic.DirichletBC(p, "Outlet", OUTLET_PRESSURE)
    clock = symbolic.Clock(domain)
    cell = RedoxHalfCell(
        domain,
        electrolyte,
        reservoir,
        couple,
        electrode,
        velocity=darcy.superficial_velocity,
        mass_transfer=FiberCorrelation(),
        outlet=("Outlet",),
        proton_flux=True,
        current=SCHEDULE.create_current_density(domain, clock),
    )
    inlet = cell.inlet_conditions("Inlet")
    disc = discrete.discretize(
        [darcy_flow, outlet, cell.model, *inlet],
        discrete.DomainMaps({domain: marked}),
        max_quadrature_degree=4,
    )
    solvers.Solver(disc[darcy_flow], [outlet]).solve()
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
    for steps in STEPS:
        disc.set({clock.dt: steps.size})
        simulation.run(num_steps=steps.count, callback=history)
    history.write(RESULTS / "2D_transient_voltage_history.csv")


if __name__ == "__main__":
    main()
