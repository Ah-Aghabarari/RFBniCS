"""Galvanostatic runs: a schedule of charge, rest and discharge, the current
density it gives a half-cell, and the cell's voltage history.

The schedule enters the model as a current density that is piecewise constant
in time, so any time stepping runs it, e.g. adaptive steps that end at its
switches.
"""

import csv
import dataclasses
import enum
import itertools
import pathlib
import typing

from mpi4py import MPI

import sympy.physics.units as syu
import ufl
from sumfem import discrete, symbolic
from sumfem.electrochemistry import HalfCell

__all__ = [
    "FIELDNAMES",
    "History",
    "HistoryRow",
    "Mode",
    "Schedule",
    "Stage",
    "Steps",
]


class Mode(enum.StrEnum):
    """The mode of a stage."""

    CHARGE = "charge"
    REST = "rest"
    DISCHARGE = "discharge"

    @property
    def sign(self) -> float:
        """The sign of the current density: negative on charge."""
        match self:
            case Mode.CHARGE:
                return -1.0
            case Mode.REST:
                return 0.0
            case Mode.DISCHARGE:
                return 1.0


@dataclasses.dataclass(frozen=True)
class Stage:
    """A stage of a schedule: a mode, held for a duration.

    Attributes:
        mode: The mode.
        duration: The duration, in s.
    """

    mode: Mode
    duration: float


@dataclasses.dataclass(frozen=True)
class Schedule:
    """Stages of charge, rest and discharge at one current density, in order.

    Attributes:
        stages: The stages.
        current_density: The magnitude of the current density, in A/m^2.
    """

    stages: tuple[Stage, ...]
    current_density: float

    @property
    def ends(self) -> tuple[float, ...]:
        """The time at which each stage ends, in s, from a start at zero."""
        return tuple(itertools.accumulate(stage.duration for stage in self.stages))

    def stage(self, t: float) -> Stage:
        """Return the stage at a time.

        Args:
            t: The time, in s, within the schedule.

        Returns:
            The stage.

        Raises:
            ValueError: If the time is outside the schedule.
        """
        if t >= 0.0:
            for stage, end in zip(self.stages, self.ends, strict=True):
                if t < end:
                    return stage
        raise ValueError(f"The time {t} s is outside the schedule.")

    def create_current_density(
        self, domain: symbolic.Domain, clock: symbolic.Clock
    ) -> ufl.core.expr.Expr:
        r"""Create the current density of the schedule, positive on discharge.

        The current density of a step is that of the stage at the middle of
        the step, :math:`t - \Delta t / 2`. A step that ends at a switch thus
        takes the current of the stage it ends, although its end time may
        miss the switch by round-off. After the schedule, the cell rests.
        The magnitude is the parameter ``"schedule.current_density"``.

        Args:
            domain: The domain of the magnitude.
            clock: The clock of the simulation.

        Returns:
            The current density, in A/m^2.
        """
        magnitude = symbolic.Parameter(
            "schedule.current_density",
            domain,
            default=self.current_density,
            unit=syu.ampere / syu.m**2,
            doc="Magnitude of the current density of the schedule",
        )
        middle = clock.t - clock.dt / 2
        current: ufl.core.expr.Expr = ufl.as_ufl(0.0) * magnitude
        for stage, end in reversed(tuple(zip(self.stages, self.ends, strict=True))):
            current = ufl.conditional(ufl.lt(middle, end), stage.mode.sign * magnitude, current)
        return current


@dataclasses.dataclass(frozen=True)
class Steps:
    """Time steps of one size.

    Attributes:
        count: The number of steps.
        size: The size of each step, in s.
    """

    count: int
    size: float


class HistoryRow(typing.TypedDict):
    """A row of the voltage history: the state after a time step.

    Attributes:
        time_s: The time, in s.
        mode: The mode of the step.
        current_density_A_per_m2: The current density, in A/m^2.
        phi_s_cc_V: The mean solid potential on the current collector, in V.
        phi_l_mem_V: The mean electrolyte potential on the membrane, in V.
        negative_half_cell_voltage_V: The half-cell voltage, in V.
        state_of_charge: The state of charge.
    """

    time_s: float
    mode: Mode
    current_density_A_per_m2: float
    phi_s_cc_V: float
    phi_l_mem_V: float
    negative_half_cell_voltage_V: float
    state_of_charge: float


FIELDNAMES = tuple(HistoryRow.__annotations__)
"""The columns of the voltage history, those of :class:`HistoryRow`."""


class History:
    """The voltage history of a half-cell run by a schedule.

    A simulation calls an instance after each step, which records a row and
    prints it on rank 0. The potentials are measured from the cell's gauge,
    so only their difference, the voltage, is defined.
    """

    def __init__(
        self,
        disc: discrete.Discretization,
        cell: HalfCell,
        clock: symbolic.Clock,
        schedule: Schedule,
    ):
        """Start an empty history.

        Args:
            disc: The discretization.
            cell: The half-cell, with the schedule's current density.
            clock: The clock of the simulation.
            schedule: The schedule.
        """
        self._disc = disc
        self._cell = cell
        self._clock = clock
        self._schedule = schedule
        self._rows: list[HistoryRow] = []

    @property
    def rows(self) -> tuple[HistoryRow, ...]:
        """The rows so far, one per step."""
        return tuple(self._rows)

    def __call__(self, t: float, step: int) -> None:
        """Record the state after a step.

        Args:
            t: The time, in s.
            step: The step number.
        """
        disc, cell = self._disc, self._cell
        middle = t - float(disc.value(self._clock.dt)) / 2
        mode = self._schedule.stage(middle).mode
        row: HistoryRow = {
            "time_s": t,
            "mode": mode,
            "current_density_A_per_m2": mode.sign * self._schedule.current_density,
            "phi_s_cc_V": cell.collector_potential(disc),
            "phi_l_mem_V": cell.membrane_potential(disc),
            "negative_half_cell_voltage_V": cell.voltage(disc),
            "state_of_charge": cell.state_of_charge(disc),
        }
        self._rows.append(row)
        if MPI.COMM_WORLD.rank == 0:
            print(
                f"t = {t:7.1f} s, {mode:9s}: voltage "
                f"{row['negative_half_cell_voltage_V']:+.8f} V, state of "
                f"charge {row['state_of_charge']:.6f}",
                flush=True,
            )

    def write(self, output: pathlib.Path) -> None:
        """Write the history as a CSV file on rank 0.

        Args:
            output: The file.
        """
        if MPI.COMM_WORLD.rank != 0:
            return
        output.parent.mkdir(parents=True, exist_ok=True)
        with open(output, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=FIELDNAMES)
            writer.writeheader()
            writer.writerows(self._rows)
        print(f"Voltage history in {output}", flush=True)
