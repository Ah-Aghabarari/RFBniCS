"""Models of redox flow battery half-cells: the laws, without their discretization.

- :mod:`rfbnics.models.flow`: steady flow of the electrolyte through a felt
  fed by channels.
"""

from .flow import ChannelFeltFlow, ChannelFeltForchheimerFlow, CreepingChannelFeltFlow

__all__ = ["ChannelFeltFlow", "ChannelFeltForchheimerFlow", "CreepingChannelFeltFlow"]
