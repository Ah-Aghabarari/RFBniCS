# Copyright (C) 2026 Jørgen S. Dokken
#
# SPDX-License-Identifier:    GPL-3.0-only
"""Run Wang et al.'s solver over the meshes of Fig. 4 and write its overpotentials.

Solves the galvanostatic problem of Wang et al. with their fully coupled Newton
method (run case 4 of their ``main.py``), whose electrode potential is fixed at
the current collector, on Nx x Ny cells. For each mesh, the script writes the
overpotential at the cell centres of a row next to the midline, and the time of
the nonlinear solve, to a CSV file that ``paper_examples/ucc_wang_comparison.py``
reads. Their solver is the package ``porous_electrode_solver`` of this folder,
installed with ``python3 -m pip install .``. It is GPL-3.0 code, so this script
is too; RFBniCS only reads its output.

The solver stores its matrices as dense arrays, so its memory grows with the
square of the number of cells: about 10 GB at 1024 x 10 cells, and 40 GB at
2048 x 10.
"""

import argparse
import pathlib
import time

import numpy as np
import scipy.constants
from porous_electrode_solver.bultervolmerclassic import bultervolmerclassic
from porous_electrode_solver.newton_raphson import newton_raphson

# The parameters of their main.py, in SI units, with the constants of
# scipy.constants as in their modified modules
WIDTH, HEIGHT, DEPTH = 5.0e-3, 1.0e-1, 1.0e-1
DIFFUSIVITY = 2.4e-10
POROSITY = 0.78
CONDUCTIVITY = 1000.0
FORMAL_POTENTIAL = -0.255
CURRENT = 4.0
C2, C3 = 27.0, 1053.0
F, R = scipy.constants.physical_constants["Faraday constant"][0], scipy.constants.R
T = 298.15


def solve(nx: int, ny: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Solve on nx x ny cells.

    Args:
        nx: The number of cells across the thickness.
        ny: The number of cells along the height.

    Returns:
        The cell centres across the thickness, the overpotential there in a row
        next to the midline, and the time of the nonlinear solve in seconds.
    """
    n = nx * ny
    dx, dy = WIDTH / nx, HEIGHT / ny
    kappa = F**2 / (R * T) * DIFFUSIVITY * (2**2 * C2 + 3**2 * C3)
    sigma_field = np.full((ny, nx), (1.0 - POROSITY) ** 1.5 * CONDUCTIVITY)
    kappa_field = np.full((ny, nx), POROSITY**1.5 * kappa)
    current_density = CURRENT / (HEIGHT * DEPTH)
    equilibrium = FORMAL_POTENTIAL + R * T / F * np.log(C3 / C2)
    phi_e = np.zeros((n, 1))
    phi_l = np.full((n, 1), -equilibrium)
    # The boundary values of their main.py: the electrode at the collector,
    # x = 0, at zero potential, and the current through the electrolyte at the
    # membrane, x = W
    start = time.perf_counter()
    x, _, _ = newton_raphson(
        nx, ny, dx, dy, sigma_field, kappa_field, phi_e, phi_l,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, current_density, 4,
    )  # fmt: skip
    seconds = time.perf_counter() - start
    _, _, eta = bultervolmerclassic(x[:n].reshape(ny, nx), x[n : 2 * n].reshape(ny, nx), C3, C2)
    return (np.arange(nx) + 0.5) * dx, eta[ny // 2], seconds


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--cells", type=int, nargs="+", default=[2**k for k in range(3, 12)],
        help="Numbers of cells across the thickness",
    )  # fmt: skip
    parser.add_argument("--cells-along", type=int, default=10, help="Cells along the height")
    parser.add_argument(
        "--output", type=pathlib.Path, default=pathlib.Path("results/wang_refinement.csv"),
        help="The CSV file to write",
    )  # fmt: skip
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for nx in args.cells:
        centres, eta, seconds = solve(nx, args.cells_along)
        rows += [(nx, args.cells_along, xc, e, seconds) for xc, e in zip(centres, eta)]
        print(f"Nx = {nx:5d}: solve {seconds:.3f} s")
        # Written after each mesh, so that a run stopped on a large mesh keeps the others
        np.savetxt(
            args.output, rows, delimiter=",", comments="",
            header="cells_x,cells_y,x,overpotential,solve_s",
            fmt=["%d", "%d", "%.17g", "%.17g", "%.6g"],
        )  # fmt: skip
