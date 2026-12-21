"""Potentiostatic runs: the voltage ramp and the steady state of a half-cell at
an applied voltage.

A sweep of applied voltages changes the voltage with :func:`ramp_voltage`, and
then runs the cell with :meth:`sumfem.solvers.Simulation.run_until` until a
:class:`SteadyState` holds at each voltage.
"""

import math

from mpi4py import MPI

import numpy as np
from sumfem import discrete, solvers, symbolic
from sumfem.post_processing import function_range
from sumfem.solvers.simulation import owned

from rfbnics.cells import HalfCell

__all__ = ["SteadyState", "ramp_voltage"]


class SteadyState:
    """Criterion for the steady state of a half-cell at an applied voltage.

    :meth:`sumfem.solvers.Simulation.run_until` calls an instance after each
    step. The cell is steady when its current density and its concentrations
    both stop changing between steps. The current density alone does not
    suffice: as an integral over the electrode, it can settle while the
    concentrations in a dead zone still grow.
    """

    def __init__(
        self,
        disc: discrete.Discretization,
        cell: HalfCell,
        reference_concentration: float,
        diverged: tuple[float, float],
        tolerance: float = 1e-6,
    ):
        """Record the state of the cell, against which the first step is compared.

        Args:
            disc: The discretization.
            cell: The half-cell.
            reference_concentration: The concentration to which the change of
                the concentrations is relative, in mol/m^3, e.g. the inlet's.
            diverged: Concentrations outside this range, in mol/m^3, mark a
                diverging run. The check uses the extreme degrees of freedom,
                see :func:`sumfem.post_processing.function_range`. These
                bound the concentrations only for Lagrange elements of degree
                0 and 1, continuous or discontinuous. For higher degrees, a
                concentration can leave the range between its degrees of
                freedom unnoticed.
            tolerance: The relative change of the current density, and of
                the concentrations relative to ``reference_concentration``, at
                the steady state.
        """
        self._disc = disc
        self._cell = cell
        self._reference_concentration = reference_concentration
        self._diverged = diverged
        self._tolerance = tolerance
        self._fields = [disc.function(c) for c in cell.concentrations.values()]
        self._previous = [owned(f).copy() for f in self._fields]
        # NaN until the first step, which then never counts as settled
        self._current_density = self._low = self._high = math.nan

    @property
    def current_density(self) -> float:
        """The current density after the last step, in A/m^2."""
        return self._current_density

    @property
    def low(self) -> float:
        """The smallest concentration after the last step, in mol/m^3."""
        return self._low

    @property
    def high(self) -> float:
        """The largest concentration after the last step, in mol/m^3."""
        return self._high

    def __call__(self, t: float, step: int) -> bool:
        """Whether the cell is steady after a step.

        Args:
            t: The time, in s.
            step: The step number.

        Returns:
            Whether the current density and the concentrations changed by at
            most the tolerance over the step.

        Raises:
            RuntimeError: If a concentration leaves the range ``diverged``.
        """
        current = self._cell.current_density(self._disc)
        new = [owned(f).copy() for f in self._fields]
        ranges = [function_range(f) for f in self._fields]
        self._low = min(r[0] for r in ranges)
        self._high = max(r[1] for r in ranges)
        if self._low < self._diverged[0] or self._high > self._diverged[1]:
            raise RuntimeError(
                f"The concentrations diverge at step {step}: "
                f"[{self._low:.4g}, {self._high:.4g}] mol/m^3."
            )
        comm = self._fields[0].function_space.mesh.comm
        change = comm.allreduce(
            max(np.abs(n - o).max(initial=0.0) for n, o in zip(new, self._previous, strict=True)),
            op=MPI.MAX,
        )
        previous, self._current_density, self._previous = self._current_density, current, new
        settled = abs(current - previous) <= self._tolerance * max(abs(current), 1.0)
        return settled and change <= self._tolerance * self._reference_concentration


def ramp_voltage(
    simulation: solvers.Simulation,
    clock: symbolic.Clock,
    disc: discrete.Discretization,
    cell: HalfCell,
    start: float,
    end: float,
    *,
    increment: float,
    step: float,
) -> None:
    """Change the applied voltage in increments, one time step each.

    Note:
        This is an internal numerical helper, not part of the experiment.
        Newton's method converges from one steady state to the next one after
        a small change of the voltage, but not always after a large one. The
        steady state at the new voltage does not depend on the ramp, so the
        ramp's steps have no physical meaning.

    The clock keeps ``step`` as its time step.

    Args:
        simulation: The simulation of the cell.
        clock: Its clock.
        disc: The discretization.
        cell: The half-cell, potentiostatic, with its applied voltage a
            parameter, as for a voltage given as a number or a quantity.
        start: The applied voltage of the current state, in V.
        end: The new applied voltage, in V.
        increment: The largest change of the voltage per time step, in V.
        step: The time step of each increment, in s.

    Raises:
        ValueError: If the applied voltage is not a parameter, e.g. of a
            galvanostatic cell, which has none.
    """
    applied_voltage = cell.applied_voltage
    if not isinstance(applied_voltage, symbolic.Parameter):
        raise ValueError(
            "Ramping the voltage needs a potentiostatic cell with its applied voltage a parameter."
        )
    count = max(1, math.ceil(abs(end - start) / increment - 1e-9))
    disc.set({clock.dt: step})
    for voltage in np.linspace(start, end, count + 1)[1:-1]:
        disc.set({applied_voltage: voltage})
        simulation.run(num_steps=1)
    disc.set({applied_voltage: end})
