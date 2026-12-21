"""The 1D and 2D electrodes of a half-cell, with their facets marked."""

from mpi4py import MPI

import dolfinx.mesh
import numpy as np
from sumfem import discrete

__all__ = ["create_interval", "create_rectangle"]


def create_interval(cells: int, width: float) -> discrete.MeshData:
    """Create the 1D electrode, with its two ends marked.

    Args:
        cells: The number of cells.
        width: The thickness of the felt, from the collector at x = 0 to the
            membrane, in m.

    Returns:
        The marked mesh.
    """
    mesh = dolfinx.mesh.create_interval(MPI.COMM_WORLD, cells, [0.0, width])
    return discrete.MeshData.from_locators(
        mesh,
        {
            0: {
                "CurrentCollector": lambda x: np.isclose(x[0], 0.0),
                "Membrane": lambda x: np.isclose(x[0], width),
            }
        },
        boundary=True,
    )


def create_rectangle(
    nx: int, ny: int, width: float, height: float, cell_type: str = "quadrilateral"
) -> discrete.MeshData:
    """Create the 2D electrode, with its sides marked.

    The felt spans its thickness along x, from the collector at x = 0 to the
    membrane, and its height along y, from the inlet at y = 0 to the outlet.

    Args:
        nx: The number of cells across the thickness.
        ny: The number of cells along the height.
        width: The thickness of the felt, in m.
        height: The height of the felt, in m.
        cell_type: The cell type, ``"quadrilateral"`` or ``"triangle"``.

    Returns:
        The marked mesh.
    """
    mesh = dolfinx.mesh.create_rectangle(
        MPI.COMM_WORLD,
        np.array([[0.0, 0.0], [width, height]]),
        [nx, ny],
        cell_type=dolfinx.mesh.to_type(cell_type),
    )
    return discrete.MeshData.from_locators(
        mesh,
        {
            1: {
                "CurrentCollector": lambda x: np.isclose(x[0], 0.0),
                "Membrane": lambda x: np.isclose(x[0], width),
                "Inlet": lambda x: np.isclose(x[1], 0.0),
                "Outlet": lambda x: np.isclose(x[1], height),
            }
        },
        boundary=True,
    )
