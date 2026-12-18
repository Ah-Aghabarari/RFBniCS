"""A marked mesh in metres from a Gmsh model in any unit of length."""

import collections.abc

from mpi4py import MPI

import dolfinx.io.gmsh
import dolfinx.mesh
import gmsh
import sympy
from sumfem import discrete, symbolic
from sumfem.symbolic.si import si_factor

__all__ = ["create_mesh"]

OPTIONS = ("General.Terminal", "Mesh.MeshSizeMin", "Mesh.MeshSizeMax")
"""The Gmsh options that :func:`create_mesh` and the geometry builders set, and
that :func:`create_mesh` restores afterwards."""

MODEL = "rfbnics.meshes"
"""The name of the Gmsh model that :func:`create_mesh` builds and removes."""


def create_mesh(
    create_geometry: collections.abc.Callable[[float], None],
    size: float,
    gdim: int,
    unit: sympy.Expr,
    length_scale: float,
) -> tuple[discrete.MeshData, symbolic.Domain]:
    """Create a marked mesh from a Gmsh model, and its domain, in metres.

    The geometry is built in a Gmsh model of its own, which is removed
    afterwards. Gmsh is left as it was found: initialized only if it was, with
    its current model and the values of :data:`OPTIONS` restored.

    Args:
        create_geometry: Creates the Gmsh model, with its physical groups, and
            meshes it with cells of a given size, in ``unit``, e.g.
            :func:`~rfbnics.meshes.create_ftff_cell` with its felt bound.
        size: The size of the cells, in ``unit``.
        gdim: The dimension of the mesh.
        unit: The unit of length of the Gmsh model, e.g.
            ``sympy.physics.units.millimeter``.
        length_scale: The reference length of the domain, in ``unit``, see
            :class:`~sumfem.symbolic.Domain`.

    Returns:
        The marked mesh and its domain, named ``"cell"``.
    """
    initialized = gmsh.isInitialized()
    if not initialized:
        gmsh.initialize()
    options = {name: gmsh.option.getNumber(name) for name in OPTIONS}
    current = gmsh.model.getCurrent()
    gmsh.model.add(MODEL)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        if MPI.COMM_WORLD.rank == 0:
            create_geometry(size)
        data = dolfinx.io.gmsh.model_to_mesh(
            gmsh.model,
            MPI.COMM_WORLD,
            0,
            gdim=gdim,
            ghost_mode=dolfinx.mesh.GhostMode.shared_facet,
        )
    finally:
        gmsh.model.remove()
        if current in gmsh.model.list():
            gmsh.model.setCurrent(current)
        for name, value in options.items():
            gmsh.option.setNumber(name, value)
        if not initialized:
            gmsh.finalize()
    factor = si_factor(unit)
    data.mesh.geometry.x[:] *= factor
    domain = symbolic.Domain.from_mesh("cell", data.mesh, length_scale=length_scale * factor)
    return discrete.MeshData.from_gmsh(data), domain
