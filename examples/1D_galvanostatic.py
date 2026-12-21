"""A galvanostatic negative vanadium half-cell in 1D.

The electrode spans the thickness of the felt, from the current collector at
x = 0 to the membrane, with no flow. The membrane holds the concentrations of
the electrolyte as prepared, and the current enters through the collector and
leaves through the membrane. The materials are the parameter files
``electrolytes/vanadium_sulfate``, ``electrodes/carbon_felt`` and
``couples/vanadium_negative``.

Usage: ``python3 examples/1D_galvanostatic.py [--cells 250]``.
"""

import argparse
import pathlib

from mpi4py import MPI

import numpy as np
from sumfem import discrete, solvers, symbolic
from sumfem.electrochemistry import Electrolyte, Ion
from sumfem.models import FibrousMedium
from sumfem.symbolic.si import DENSITY, VISCOSITY

from rfbnics import meshes, parameters
from rfbnics.cells import RedoxHalfCell
from rfbnics.materials import PorousElectrode, RedoxCouple
from rfbnics.operation.galvanostatic import History, Mode, Schedule, Stage

ROOT = pathlib.Path(__file__).resolve().parents[1]
"""The repository, whose folders are the defaults of the options."""

WIDTH = 2.5e-3
"""The thickness of the felt, in m."""

MARKERS: tuple[str, ...] = ()
"""The cell markers of the felt: the whole domain."""

SCHEDULE = Schedule(
    (Stage(Mode.CHARGE, 112.0), Stage(Mode.REST, 50.5), Stage(Mode.DISCHARGE, 112.0)),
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
            np.linspace(112.5, 122.5, 11),  # 1 s
            np.linspace(122.5, 162.5, 21),  # 2 s
            np.linspace(162.5, 164.5, 21),  # discharge: 0.1 s
            np.linspace(164.5, 174.5, 11),  # 1 s
            np.linspace(174.5, 274.5, 11),  # 10 s
        )
    )
)
"""The times of the steps, in s, with steps growing after each switch of the schedule."""

SOLVER = {
    "snes_linesearch_type": "bt",
    "snes_atol": 1e-8,
    "snes_rtol": 1e-10,
    "snes_stol": 1e-10,
    "snes_max_it": 100,
}
"""Newton's method with a backtracking line search."""


def main() -> None:
    """Charge, rest and discharge the half-cell, and write its voltage history."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cells", type=int, default=250, help="number of cells")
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

    marked = meshes.create_interval(args.cells, WIDTH)
    domain = symbolic.Domain.from_mesh("cell", marked.mesh)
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
    clock = symbolic.Clock(domain)
    cell = RedoxHalfCell(
        domain,
        electrolyte,
        reservoir,
        couple,
        electrode,
        current=SCHEDULE.create_current_density(domain, clock),
    )
    inlet = cell.inlet_conditions("Membrane")
    disc = discrete.discretize(
        [cell.model, *inlet],
        discrete.DomainMaps({domain: marked}),
        max_quadrature_degree=4,
    )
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
    history.write(args.results / "1D_transient_voltage_history.csv")


if __name__ == "__main__":
    main()
