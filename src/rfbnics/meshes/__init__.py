"""Meshes of redox flow battery half-cells, with the markers of sumfem's cells.

The markers name the regions and boundaries of a half-cell:

- cells: ``"Electrode"``, the felt, and ``"InletChannel"`` and
  ``"OutletChannel"``, the channels or slots that feed it, if any;
- facets: ``"CurrentCollector"`` and ``"Membrane"``, the faces of the felt,
  ``"Inlet"`` and ``"Outlet"``, where the electrolyte enters and leaves, and
  ``"Walls"``, the rest of the boundary of a mesh with channels.

- :mod:`rfbnics.meshes.electrodes`: the 1D and 2D electrodes, built directly;
- :mod:`rfbnics.meshes.flow_through`: felts fed by two slots of rounded ends,
  built with Gmsh in mm;
- :mod:`rfbnics.meshes.from_gmsh`: a marked mesh in metres from a Gmsh model.
"""

from .electrodes import create_interval, create_rectangle
from .flow_through import (
    CHANNELS,
    FACETS,
    SlottedFelt,
    create_flow_through_cell,
    create_ftff_cell,
    create_ftff_section,
)
from .from_gmsh import create_mesh

__all__ = [
    "CHANNELS",
    "FACETS",
    "SlottedFelt",
    "create_flow_through_cell",
    "create_ftff_cell",
    "create_ftff_section",
    "create_interval",
    "create_mesh",
    "create_rectangle",
]
