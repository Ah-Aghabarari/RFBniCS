"""Steady flow of the electrolyte through a felt fed by channels.

In the felt, the flow is Brinkman flow, with the felt's porosity and
permeability, or Brinkman-Forchheimer flow, which adds the inertial drag of
the fibers. In the channels, it is Navier-Stokes flow. The models hold the
laws alone: the caller chooses the elements of the velocity and the
pressure, the boundary conditions and how to solve the flow, e.g. from
:class:`CreepingChannelFeltFlow`, the creeping limit, which is linear.
"""

import typing

import ufl
from sumfem.models import Brinkman, BrinkmanForchheimer, NavierStokes, Stokes
from sumfem.symbolic import Field, ResidualSum

__all__ = ["ChannelFeltFlow", "ChannelFeltForchheimerFlow", "CreepingChannelFeltFlow"]

Coefficient: typing.TypeAlias = float | ufl.core.expr.Expr
"""A coefficient of the flow: a number, or an expression with a unit."""


class CreepingChannelFeltFlow(ResidualSum):
    """Creeping flow through a felt fed by channels.

    Brinkman flow in the felt and Stokes flow in the channels: the limit of
    :class:`ChannelFeltFlow` without inertia, which is linear.

    Args:
        name: Name of the flow, and prefix of its summands' names.
        velocity: The superficial velocity.
        pressure: The pressure.
        porosity: The porosity of the felt.
        permeability: The permeability of the felt.
        viscosity: The viscosity of the electrolyte.
        felt: The cell markers of the felt.
        channels: The cell markers of the channels.
    """

    def __init__(
        self,
        name: str,
        velocity: Field,
        pressure: Field,
        porosity: Coefficient,
        permeability: Coefficient,
        viscosity: Coefficient,
        felt: tuple[str, ...],
        channels: tuple[str, ...],
    ):
        u, p = velocity, pressure
        felt_flow = Brinkman(f"{name}_felt", u, p, porosity, permeability, viscosity, markers=felt)
        channel_flow = Stokes(f"{name}_channels", u, p, viscosity, markers=channels)
        super().__init__([felt_flow, channel_flow], name=name)


class ChannelFeltFlow(ResidualSum):
    """Steady flow through a felt fed by channels.

    Brinkman flow in the felt and Navier-Stokes flow in the channels.

    Args:
        name: Name of the flow, and prefix of its summands' names.
        velocity: The superficial velocity.
        pressure: The pressure.
        porosity: The porosity of the felt.
        permeability: The permeability of the felt.
        viscosity: The viscosity of the electrolyte.
        density: The density of the electrolyte.
        felt: The cell markers of the felt.
        channels: The cell markers of the channels.
    """

    def __init__(
        self,
        name: str,
        velocity: Field,
        pressure: Field,
        porosity: Coefficient,
        permeability: Coefficient,
        viscosity: Coefficient,
        density: Coefficient,
        felt: tuple[str, ...],
        channels: tuple[str, ...],
    ):
        u, p = velocity, pressure
        felt_flow = Brinkman(f"{name}_felt", u, p, porosity, permeability, viscosity, markers=felt)
        channel_flow = NavierStokes(f"{name}_channels", u, p, viscosity, density, markers=channels)
        super().__init__([felt_flow, channel_flow], name=name)


class ChannelFeltForchheimerFlow(ResidualSum):
    """Steady flow through a felt fed by channels, with inertial drag in the felt.

    Brinkman-Forchheimer flow in the felt and Navier-Stokes flow in the
    channels.

    Args:
        name: Name of the flow, and prefix of its summands' names.
        velocity: The superficial velocity.
        pressure: The pressure.
        porosity: The porosity of the felt.
        permeability: The permeability of the felt.
        forchheimer: The Forchheimer coefficient of the felt.
        viscosity: The viscosity of the electrolyte.
        density: The density of the electrolyte.
        felt: The cell markers of the felt.
        channels: The cell markers of the channels.
    """

    def __init__(
        self,
        name: str,
        velocity: Field,
        pressure: Field,
        porosity: Coefficient,
        permeability: Coefficient,
        forchheimer: Coefficient,
        viscosity: Coefficient,
        density: Coefficient,
        felt: tuple[str, ...],
        channels: tuple[str, ...],
    ):
        u, p = velocity, pressure
        felt_flow = BrinkmanForchheimer(
            f"{name}_felt",
            u,
            p,
            porosity,
            permeability,
            forchheimer,
            viscosity,
            density,
            markers=felt,
        )
        channel_flow = NavierStokes(f"{name}_channels", u, p, viscosity, density, markers=channels)
        super().__init__([felt_flow, channel_flow], name=name)
