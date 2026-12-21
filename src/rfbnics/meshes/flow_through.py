"""Flow-through cells: a felt fed by two slots of rounded ends, built with Gmsh in mm.

The slots run across the felt's width, one near each end of its length. The
electrolyte enters through the open face of one slot, crosses the felt along
its length and leaves through the other. The models are in mm, which
:func:`rfbnics.meshes.create_mesh` takes as their unit.
"""

import dataclasses

import gmsh

__all__ = [
    "CHANNELS",
    "FACETS",
    "SlottedFelt",
    "create_flow_through_cell",
    "create_ftff_cell",
    "create_ftff_section",
]

CHANNELS = ("InletChannel", "OutletChannel")
"""The cell markers of the two channels."""

FACETS = ("Inlet", "Outlet", "CurrentCollector", "Membrane", "Walls")
"""The facet markers of a flow-through cell."""


@dataclasses.dataclass(frozen=True)
class SlottedFelt:
    """A felt fed by two slots of rounded ends, in mm.

    The slots run across the felt's width, one near each end of its length.
    The electrolyte enters through the open face of one slot, crosses the
    felt along its length and leaves through the other.

    Attributes:
        width: The felt's extent along the slots.
        length: The felt's extent from slot to slot.
        thickness: The felt's thickness, from the membrane to the collector.
        slot_width: The width of a slot, along the felt's length.
        slot_depth: The depth of a slot, along the felt's thickness.
        slot_ends: Where the slots start and end along the felt's width.
        slot_centers: The centers of the inlet and the outlet slot along the
            felt's length.
    """

    width: float
    length: float
    thickness: float
    slot_width: float
    slot_depth: float
    slot_ends: tuple[float, float]
    slot_centers: tuple[float, float]


def _add_regions(dim: int, fragments: list[list[tuple[int, int]]]) -> None:
    """Add the physical groups of the felt and the two slots.

    Args:
        dim: The dimension of the regions.
        fragments: The entities of the felt and of each slot, as Gmsh's
            ``fragment`` returns them.
    """
    for name, entities in zip(("Electrode", *CHANNELS), fragments, strict=True):
        gmsh.model.addPhysicalGroup(dim, [t for d, t in entities if d == dim], name=name)


def _add_boundaries(dim: int, boundaries: dict[str, list[int]]) -> None:
    """Add the physical groups of the boundaries of a flow-through cell.

    Args:
        dim: The dimension of the boundaries.
        boundaries: The entities of each facet marker.
    """
    for name, tags in boundaries.items():
        gmsh.model.addPhysicalGroup(dim, tags, name=name)


def create_ftff_cell(size: float, felt: SlottedFelt) -> None:
    """Create the Gmsh model of the flow-through flow field cell, in mm.

    The felt spans its width along x, its length along y and its thickness
    along z: the membrane at z = 0, the current collector at the felt's top,
    and the slots above it, open at their top.

    Args:
        size: The largest cell size, in mm.
        felt: The felt.
    """
    occ = gmsh.model.occ

    def create_slot(center: float) -> int:
        """Create a slot, a box with half cylinders at its ends.

        Args:
            center: The center of the slot along the felt's length, in mm.

        Returns:
            The tag of the slot's volume.
        """
        radius = felt.slot_width / 2
        start, end = felt.slot_ends[0] + radius, felt.slot_ends[1] - radius
        box = occ.addBox(
            start,
            center - radius,
            felt.thickness,
            end - start,
            felt.slot_width,
            felt.slot_depth,
        )
        caps = [
            occ.addCylinder(x, center, felt.thickness, 0.0, 0.0, felt.slot_depth, radius)
            for x in (start, end)
        ]
        fused, _ = occ.fuse([(3, box)], [(3, cap) for cap in caps])
        return fused[0][1]

    box = occ.addBox(0.0, 0.0, 0.0, felt.width, felt.length, felt.thickness)
    slots = [create_slot(center) for center in felt.slot_centers]
    occ.synchronize()
    _, fragments = occ.fragment([(3, box)], [(3, s) for s in slots])
    occ.synchronize()
    _add_regions(3, fragments)
    boundaries: dict[str, list[int]] = {name: [] for name in FACETS}
    top, tol = felt.thickness + felt.slot_depth, 1e-6
    for dim, tag in gmsh.model.getEntities(2):
        volumes, _ = gmsh.model.getAdjacencies(dim, tag)
        if len(volumes) == 2:
            continue
        _, ymin, zmin, _, ymax, zmax = gmsh.model.getBoundingBox(dim, tag)
        flat = abs(zmax - zmin) < tol
        if flat and abs(zmin) < tol:
            boundaries["Membrane"].append(tag)
        elif flat and abs(zmin - felt.thickness) < tol:
            boundaries["CurrentCollector"].append(tag)
        elif flat and abs(zmin - top) < tol:
            inlet = (ymin + ymax) / 2 < felt.length / 2
            boundaries["Inlet" if inlet else "Outlet"].append(tag)
        else:
            boundaries["Walls"].append(tag)
    _add_boundaries(2, boundaries)
    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.model.mesh.generate(3)


def create_ftff_section(size: float, felt: SlottedFelt) -> None:
    """Create the Gmsh model of the 2D section of the flow-through flow field cell, in mm.

    The section is the plane of the felt's length and thickness: the length
    along x and the thickness along y, with the membrane at y = 0, the
    current collector at the felt's top and the slots above it.

    Args:
        size: The largest cell size, in mm.
        felt: The felt.
    """
    occ = gmsh.model.occ
    box = occ.addRectangle(0.0, 0.0, 0.0, felt.length, felt.thickness)
    half = felt.slot_width / 2
    slots = [
        occ.addRectangle(center - half, felt.thickness, 0.0, felt.slot_width, felt.slot_depth)
        for center in felt.slot_centers
    ]
    occ.synchronize()
    _, fragments = occ.fragment([(2, box)], [(2, s) for s in slots])
    occ.synchronize()
    _add_regions(2, fragments)
    boundaries: dict[str, list[int]] = {name: [] for name in FACETS}
    top, tol = felt.thickness + felt.slot_depth, 1e-6
    for dim, tag in gmsh.model.getEntities(1):
        surfaces, _ = gmsh.model.getAdjacencies(dim, tag)
        if len(surfaces) == 2:
            continue
        xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(dim, tag)
        horizontal = abs(ymax - ymin) < tol
        if horizontal and abs(ymin) < tol:
            boundaries["Membrane"].append(tag)
        elif horizontal and abs(ymin - felt.thickness) < tol:
            boundaries["CurrentCollector"].append(tag)
        elif horizontal and abs(ymin - top) < tol:
            inlet = (xmin + xmax) / 2 < felt.length / 2
            boundaries["Inlet" if inlet else "Outlet"].append(tag)
        else:
            boundaries["Walls"].append(tag)
    _add_boundaries(1, boundaries)
    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.model.mesh.generate(2)


def create_flow_through_cell(size: float, felt: SlottedFelt) -> None:
    """Create the Gmsh model of a flow-through cell with the slots below the felt, in mm.

    The felt spans its thickness along x, its length along y and its width
    along z. The slots lie at x in [0, depth], open at x = 0, and the felt at
    x in [depth, depth + thickness]: the current collector at x = depth and
    the membrane at the far face. The mesh is optimized with Netgen.

    Args:
        size: The largest cell size, in mm; the smallest is half of it.
        felt: The felt.
    """
    occ = gmsh.model.occ

    def create_slot(center: float) -> int:
        """Create a slot, a box with half cylinders at its ends.

        Args:
            center: The center of the slot along the felt's length, in mm.

        Returns:
            The tag of the slot's volume.
        """
        radius = felt.slot_width / 2
        start, end = felt.slot_ends
        box = occ.addBox(0.0, center - radius, start, felt.slot_depth, felt.slot_width, end - start)
        caps = [
            occ.addCylinder(0.0, center, z, felt.slot_depth, 0.0, 0.0, radius) for z in (start, end)
        ]
        fused, _ = occ.fuse([(3, box)], [(3, cap) for cap in caps])
        return fused[0][1]

    box = occ.addBox(felt.slot_depth, 0.0, 0.0, felt.thickness, felt.length, felt.width)
    slots = [create_slot(center) for center in felt.slot_centers]
    occ.synchronize()
    _, fragments = occ.fragment([(3, box)], [(3, s) for s in slots])
    occ.synchronize()
    _add_regions(3, fragments)
    boundaries: dict[str, list[int]] = {name: [] for name in FACETS}
    tol = 1e-4
    for dim, tag in gmsh.model.getEntities(2):
        volumes, _ = gmsh.model.getAdjacencies(dim, tag)
        if len(volumes) == 2:
            continue
        xmin, ymin, _, xmax, ymax, _ = gmsh.model.getBoundingBox(dim, tag)
        flat = abs(xmax - xmin) < tol
        if flat and abs(xmin) < tol:
            center = (ymin + ymax) / 2
            inlet, outlet = felt.slot_centers
            near_inlet = abs(center - inlet) < abs(center - outlet)
            boundaries["Inlet" if near_inlet else "Outlet"].append(tag)
        elif flat and abs(xmin - felt.slot_depth) < tol:
            boundaries["CurrentCollector"].append(tag)
        elif flat and abs(xmin - felt.slot_depth - felt.thickness) < tol:
            boundaries["Membrane"].append(tag)
        else:
            boundaries["Walls"].append(tag)
    _add_boundaries(2, boundaries)
    gmsh.option.setNumber("Mesh.MeshSizeMin", size / 2)
    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.model.mesh.generate(3)
    gmsh.model.mesh.optimize("Netgen")
