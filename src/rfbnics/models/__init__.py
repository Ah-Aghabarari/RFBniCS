"""Models of redox flow battery half-cells: the laws, without their discretization.

- :mod:`rfbnics.models.flow`: steady flow of the electrolyte through a felt
  fed by channels.
- :mod:`rfbnics.models.electrode_flow`: the flow of the electrolytes through
  the electrodes of a full cell, :class:`ElectrodeFlow`, e.g.
  :class:`DarcyFlow`, created from a :class:`FlowSetup`.
"""

from .electrode_flow import DarcyFlow, ElectrodeFlow, FlowSetup
from .flow import ChannelFeltFlow, ChannelFeltForchheimerFlow, CreepingChannelFeltFlow

__all__ = [
    "ChannelFeltFlow",
    "ChannelFeltForchheimerFlow",
    "CreepingChannelFeltFlow",
    "DarcyFlow",
    "ElectrodeFlow",
    "FlowSetup",
]
