"""Plot the voltage histories of the galvanostatic examples against RFBniCS 1.0's.

The figure reads the histories that the scripts of ``examples/1D``,
``examples/2D`` and ``examples/3D`` write, and RFBniCS 1.0's 1D and 2D
histories in ``results/rfbnics-1.0``; RFBniCS 1.0 wrote no 3D history. It
has one panel per dimension, and prints the largest difference to RFBniCS
1.0 in 1D and 2D.

Usage: ``python3 examples/plot_voltage_histories.py
[--output results/galvanostatic/voltage_histories.png]``.
"""

import argparse
import pathlib

import matplotlib
import numpy as np
from matplotlib.figure import Figure

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "galvanostatic"
"""The folder of the results."""

RFBNICS_1 = ROOT / "results" / "rfbnics-1.0"
"""The voltage histories of RFBniCS 1.0's examples."""


def load(path: pathlib.Path) -> tuple[np.ndarray, np.ndarray]:
    """Load the times and the voltages, the first and sixth columns, of a history.

    Args:
        path: The CSV file of the history.

    Returns:
        The times, in s, and the half-cell voltages, in V.
    """
    time, voltage = np.loadtxt(path, delimiter=",", skiprows=1, usecols=(0, 5), unpack=True)
    return time, voltage


def plot(panels: dict[str, dict[str, tuple[np.ndarray, np.ndarray]]]) -> Figure:
    """Plot voltage histories side by side.

    Args:
        panels: For each panel, by title, the histories by label: the times,
            in s, and the half-cell voltages, in V. The first history of a
            panel is drawn solid, the others dashed.

    Returns:
        The figure.
    """
    width, height = matplotlib.rcParams["figure.figsize"]
    figure = Figure(figsize=(width * len(panels) * 0.7, height), layout="constrained")
    axes = figure.subplots(1, len(panels), squeeze=False)[0]
    for ax, (title, histories) in zip(axes, panels.items(), strict=True):
        # The histories of a run: the first solid, the others dashed on top
        # of it, so that curves that agree still show both
        for k, (label, (time, voltage)) in enumerate(histories.items()):
            ax.plot(time, 1e3 * voltage, "-" if k == 0 else "--", label=label)
        # The voltage axis in mV, written out in full: the voltages vary by
        # fractions of a millivolt around a few hundred millivolts
        ax.ticklabel_format(axis="y", useOffset=False)
        ax.set_xlabel("time [s]")
        ax.set_ylabel("half-cell voltage [mV]")
        ax.set_title(title, loc="left")
        ax.legend()
        ax.grid(True)
    return figure


def main() -> None:
    """Plot the histories, print their largest differences, and write the figure."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=pathlib.Path, default=RESULTS / "voltage_histories.png")
    args = parser.parse_args()

    panels = {}
    # 1D and 2D, against RFBniCS 1.0 at the same times
    for dim in ("1D", "2D"):
        ours = load(RESULTS / f"{dim}_transient_voltage_history.csv")
        theirs = load(RFBNICS_1 / f"{dim}_transient_voltage_history.csv")
        if ours[0].shape != theirs[0].shape or not np.allclose(ours[0], theirs[0]):
            raise ValueError(f"The {dim} histories are not at the same times.")
        difference = np.abs(ours[1] - theirs[1]).max()
        print(f"{dim}: largest difference to RFBniCS 1.0 {difference:.3e} V")
        panels[f"{dim} half-cell"] = {"RFBniCS 1.0": theirs, "RFBniCS 2.0": ours}
    # 3D, one history per mesh
    cells = sorted(RESULTS.glob("3D_transient_h*_voltage_history.csv"))
    if cells:
        sizes = [path.stem.removeprefix("3D_transient_h").split("_")[0] for path in cells]
        panels["3D half-cell"] = {
            f"{size} mm": load(path) for size, path in zip(sizes, cells, strict=True)
        }
    figure = plot(panels)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(args.output, dpi=150)
    print(args.output)


if __name__ == "__main__":
    main()
