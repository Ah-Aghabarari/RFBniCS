"""Plot the polarization curves of the flow-through flow field case against RfbFoam's.

The figure reads the finite volume sweeps that ``ftff_validation.py`` writes,
in 2D and 3D, and the polarization curves of RfbFoam and COMSOL stored in
RfbFoam's repository. The left panel shows the stored curves, the finest 2D
section and each 3D mesh. The right panel shows each 2D mesh and COMSOL
relative to RfbFoam.

A sweep is drawn only if its overpotentials are those of RfbFoam's sweep;
others, e.g. of a run with fewer voltages, are left out with a message.

Usage: ``python3 examples/plot_validation.py [--flow fast] [--materials examples]
[--results results/rfbfoam/validation] [--rfbfoam ../RfbFoam] [--output figure.png]``.
"""

import argparse
import pathlib

import matplotlib
import numpy as np
import sympy.physics.units as syu
from ftff_validation import INLET_VELOCITY, ROOT, VOLTAGES, load_reference
from matplotlib.figure import Figure
from sumfem.symbolic.si import to_si

from rfbnics import parameters


def load_sweeps(
    results: pathlib.Path, prefix: str, overpotentials: np.ndarray
) -> dict[float, np.ndarray]:
    """Load the sweeps of one geometry over the given overpotentials, by mesh size.

    Args:
        results: The folder of the sweeps.
        prefix: The start of the file names, e.g. ``"ftff_section_2d_fv_fast"``,
            followed by ``_h<size>.csv``.
        overpotentials: The overpotentials of the sweep, in V.

    Returns:
        The current densities, in mA/cm^2, of each mesh size, in mm, from
        coarse to fine.
    """
    sweeps = {}
    for path in results.glob(f"{prefix}_h*.csv"):
        eta, current = np.loadtxt(path, skiprows=1, ndmin=2, unpack=True)
        if eta.shape != overpotentials.shape or not np.allclose(eta, overpotentials):
            print(f"Left out {path.name}: its overpotentials are not those of the sweep")
            continue
        sweeps[float(path.stem.split("_h")[-1])] = current
    return dict(sorted(sweeps.items(), reverse=True))


def plot(
    eta: np.ndarray,
    reference: dict[str, np.ndarray],
    section: dict[float, np.ndarray],
    cell: dict[float, np.ndarray],
    formal_potential: float,
    title: str,
) -> Figure:
    """Plot the polarization curves and their differences to RfbFoam.

    Args:
        eta: The applied overpotentials of the sweep, in V.
        reference: The stored curves of RfbFoam and COMSOL, in mA/cm^2.
        section: The current densities of the 2D section, by mesh size.
        cell: The current densities of the 3D cell, by mesh size.
        formal_potential: The formal potential of the couple, in V.
        title: The title of the left panel.

    Returns:
        The figure.
    """
    width, height = matplotlib.rcParams["figure.figsize"]
    figure = Figure(figsize=(2 * width, height), layout="constrained")
    left, right = figure.subplots(1, 2)
    # The meshes of a geometry in shades of one colormap, light for coarse and
    # dark for fine, so that the convergence reads as a gradient
    blues = matplotlib.colormaps["Blues"](np.linspace(0.4, 0.95, len(section)))
    purples = matplotlib.colormaps["Purples"](np.linspace(0.4, 0.95, len(cell)))

    # Left panel: the polarization curves
    # The stored curves of RfbFoam and COMSOL
    left.plot(eta, reference["RfbFoam"], "-o", color="C0", label="RfbFoam (stored)")
    left.plot(eta, reference["COMSOL"], "-s", color="C1", label="COMSOL (stored)")
    # The 2D section: its finest mesh alone
    if section:
        finest = min(section)
        left.plot(eta, section[finest], "-^", color="C2", label=f"2D section, {finest:g} mm")
    # The 3D cell: each mesh, dashed
    for (size, current), color in zip(cell.items(), purples, strict=True):
        left.plot(eta, current, "--D", color=color, label=f"3D cell, {size:g} mm")
    left.set_xlabel(f"applied overpotential η = V − {formal_potential:g} V [V]")
    left.set_ylabel("current density [mA/cm²]")
    left.set_title(title, loc="left")
    left.legend(loc="lower right")
    left.grid(True)

    # Right panel: the difference to RfbFoam, in percent, without the first
    # voltage of the sweep, whose current is near zero
    shown = slice(1, None)
    rfbfoam = reference["RfbFoam"][shown]
    # RfbFoam itself is the zero line
    right.axhline(0.0, color="black", label="RfbFoam")
    # The 2D section: each mesh
    for (size, current), color in zip(section.items(), blues, strict=True):
        difference = 100 * (current[shown] / rfbfoam - 1)
        right.plot(eta[shown], difference, "-o", color=color, label=f"2D section, {size:g} mm")
    # COMSOL, in its colour of the left panel
    comsol = 100 * (reference["COMSOL"][shown] / rfbfoam - 1)
    right.plot(eta[shown], comsol, "-s", color="C1", label="COMSOL")
    right.set_xlabel("applied overpotential η [V]")
    right.set_ylabel("difference to RfbFoam [%]")
    right.set_title("Difference to RfbFoam, by mesh size", loc="left")
    right.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    right.grid(True)
    return figure


def main() -> None:
    """Plot the results and write the figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--flow", choices=INLET_VELOCITY, default="fast")
    parser.add_argument(
        "--materials", type=pathlib.Path, default=ROOT / "examples", help="folder of the materials"
    )
    parser.add_argument(
        "--results",
        type=pathlib.Path,
        default=ROOT / "results" / "rfbfoam" / "validation",
        help="folder of the polarization curves",
    )
    parser.add_argument(
        "--rfbfoam",
        type=pathlib.Path,
        default=ROOT.parent / "RfbFoam",
        help="checkout of RfbFoam, with the stored curves",
    )
    parser.add_argument(
        "--output", type=pathlib.Path, help="the figure; ftff_results.png in the results folder"
    )
    args = parser.parse_args()

    formal_potential = to_si(
        parameters.load(args.materials / "iron.toml")["formal_potential"], syu.volt
    )
    eta = np.array(VOLTAGES) - formal_potential
    figure = plot(
        eta,
        load_reference(args.rfbfoam),
        load_sweeps(args.results, f"ftff_section_2d_fv_{args.flow}", eta),
        load_sweeps(args.results, f"ftff_cell_3d_fv_{args.flow}", eta),
        formal_potential,
        f"Polarization curves, inlet velocity {INLET_VELOCITY[args.flow]:g} m/s",
    )
    output = args.output or args.results / "ftff_results.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=150)
    print(output)


if __name__ == "__main__":
    main()
