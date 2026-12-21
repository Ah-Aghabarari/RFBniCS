"""Cells of a redox flow battery, assembled from sumfem's electrochemistry
materials and models.

- Half-cells, negative or positive, of any redox couple and electrolyte: the abstract
  :class:`~rfbnics.cells.HalfCell` holds their model. Its subclasses
  discretize the concentrations: :class:`~rfbnics.cells.RedoxHalfCell` by
  continuous elements, :class:`~rfbnics.cells.FiniteVolumeHalfCell` by
  piecewise constants, :class:`~rfbnics.cells.HybridFiniteVolumeHalfCell` by
  piecewise constants with facet unknowns, and
  :class:`~rfbnics.cells.DiscontinuousHalfCell` by discontinuous elements.
- Full cells: :class:`~rfbnics.cells.FullCell`, two half-cells, each a
  :class:`~rfbnics.cells.HalfCellSpec`, and a membrane between them, a
  :class:`~rfbnics.cells.MembraneSpec`, with the flow of the electrolytes from
  their tanks, a :class:`~rfbnics.cells.FlowSpec`.
"""

from .full_cell import FullCell
from .half_cell import (
    DiscontinuousHalfCell,
    FiniteVolumeHalfCell,
    HalfCell,
    HybridFiniteVolumeHalfCell,
    RedoxHalfCell,
)
from .specs import FlowSpec, HalfCellSpec, MembraneSpec

__all__ = [
    "DiscontinuousHalfCell",
    "FiniteVolumeHalfCell",
    "FlowSpec",
    "FullCell",
    "HalfCell",
    "HybridFiniteVolumeHalfCell",
    "HalfCellSpec",
    "MembraneSpec",
    "RedoxHalfCell",
]
