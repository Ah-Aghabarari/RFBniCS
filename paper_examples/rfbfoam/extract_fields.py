"""Extract RfbFoam's fields in the felt of the FTFF case, for Fig. 8.

The script reads the steady state of RfbFoam's case ``FTFF_Model``, written
in ASCII with the cell centres ``C`` and the cell volumes ``V``, and saves the
felt's cells to a NumPy file that ``ftff_rfbfoam_comparison.py`` reads:

- ``points``: the cell centres in the coordinates of RFBniCS's
  :class:`~rfbnics.meshes.SlottedFelt`, in m;
- ``volumes``: the cell volumes, in m^3;
- ``Fe2``, ``Fe3``: the concentrations, in mol/m^3;
- ``eta``: the overpotential, in V;
- ``phi_s``, ``phi_l``: the potentials of the solid and the electrolyte, in V;
- ``inlet_velocity``: the speed at the inlet, in m/s;
- ``current_density``: RfbFoam's current density, in A/m^2.

RfbFoam's felt lies between the membrane at y = 0 and the current collector
at y = thickness, along z from -length to 0, with the inlet slot near
z = -length. RFBniCS's felt lies along y from 0 to length, with the membrane
at z = 0, so a centre (x, y, z) of RfbFoam is (x, z + length, y) in RFBniCS.

Usage: ``python3 rfbfoam/extract_fields.py CASE [--time 1]
[--output results/ftff_rfbfoam_fields.npz]``, from ``paper_examples``.
"""

import argparse
import pathlib
import re

import numpy as np

THICKNESS, LENGTH = 0.42e-3, 17.0e-3
"""The felt's thickness and length, in m."""


def read_internal_field(path: pathlib.Path) -> np.ndarray:
    """Read the internal field of an ASCII OpenFOAM field file.

    Args:
        path: The field file.

    Returns:
        The cell values, one row per cell for vectors.

    Raises:
        ValueError: If the internal field is uniform.
    """
    text = path.read_text()
    kind, _, rest = text.partition("internalField")[2].partition("\n")
    if "nonuniform" not in kind:
        raise ValueError(f"{path} has a uniform internal field.")
    count, _, rest = rest.lstrip().partition("\n")
    body = rest.lstrip()[1:]
    values = body[: body.index("\n)")]
    if "vector" in kind:
        values = values.replace("(", " ").replace(")", " ")
        return np.array(values.split(), dtype=float).reshape(int(count), 3)
    return np.array(values.split(), dtype=float)


def read_inlet_velocity(case: pathlib.Path) -> float:
    """Read the speed of the uniform inlet velocity of the initial conditions.

    Args:
        case: The case folder.

    Returns:
        The speed, in m/s.
    """
    text = (case / "0" / "U").read_text()
    inlet = text[text.index("inlet") :]
    vector = re.search(r"uniform\s*\(([^)]*)\)", inlet)
    assert vector is not None, "The inlet of 0/U has no uniform value."
    return float(np.linalg.norm(np.array(vector.group(1).split(), dtype=float)))


def read_current_density(case: pathlib.Path) -> float:
    """Read RfbFoam's last reported current density from its log.

    Args:
        case: The case folder, with RfbFoam's log ``log.RfbFoam``.

    Returns:
        The current density, in A/m^2.
    """
    lines = re.findall(r"i \(mA/cm\^2\) ,  eta \(V\) : (\S+) ,", (case / "log.RfbFoam").read_text())
    # 1 mA/cm^2 is 10 A/m^2
    return 10.0 * float(lines[-1])


def main() -> None:
    """Extract the felt's fields and save them."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("case", type=pathlib.Path, help="the case folder of RfbFoam's run")
    parser.add_argument("--time", default="1", help="the time folder of the steady state")
    parser.add_argument(
        "--output", type=pathlib.Path, default=pathlib.Path("results/ftff_rfbfoam_fields.npz")
    )
    args = parser.parse_args()
    folder = args.case / args.time
    centres = read_internal_field(folder / "C")
    felt = (centres[:, 1] >= 0.0) & (centres[:, 1] <= THICKNESS)
    x, y, z = centres[felt].T
    fields = {
        name: read_internal_field(folder / source)[felt]
        for name, source in (
            ("volumes", "V"),
            ("Fe2", "CR"),
            ("Fe3", "CO"),
            ("eta", "deltaPhi"),
            ("phi_s", "Phi1"),
            ("phi_l", "Phi2"),
        )
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        points=np.column_stack([x, z + LENGTH, y]),
        inlet_velocity=read_inlet_velocity(args.case),
        current_density=read_current_density(args.case),
        **fields,
    )
    volume = fields["volumes"].sum() * 1e9
    print(f"{felt.sum()} cells of the felt, {volume:.4f} mm^3, in {args.output}")


if __name__ == "__main__":
    main()
