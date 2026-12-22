# ---
# jupyter:
#   jupytext:
#     text_representation:
#       extension: .py
#       format_name: light
#       format_version: '1.5'
#       jupytext_version: 1.13.6
#   kernelspec:
#     display_name: Python 3 (ipykernel)
#     language: python
#     name: python3
# ---

# # The uniform-concentration limit against a reference ODE solution
#
# We verify the uniform-concentration charge-conservation (UCC) limit of the
# half-cell against an ordinary differential equation (ODE) and against the
# solver of Wang et al. {footcite}`Wang2025`. The result is Fig. 4 of the
# RFBniCS paper {footcite}`Aghabarari2026`, see its Section IV.A.
#
# ## Charge balances in the UCC limit
#
# At a high flow rate, the concentrations equal the inlet concentrations
# throughout the electrode. Of the half-cell {eq}`redox-half-cell`, only the
# charge balances remain, with the potentials of the solid, $\phi_s$, and of
# the electrolyte, $\phi_l$, as unknowns. They exchange the interfacial current
# density $i$ of {eq}`butler-volmer-couple` on the specific area $a$, Eq. (44)
# of the paper:
#
# $$
# \begin{aligned}
#   -\nabla \cdot (\sigma_{\text{eff}} \nabla \phi_s) &= -a i, \\
#   -\nabla \cdot (\kappa_{\text{eff}} \nabla \phi_l) &= a i, \\
#   i &= 2 i_0 \sinh\left(\frac{F \eta}{2 R T}\right), \\
#   \eta &= \phi_s - \phi_l - E_{\text{eq}}.
# \end{aligned}
# $$ (ucc-model)
#
# The effective ionic conductivity $\kappa_{\text{eff}}$,
# {eq}`ionic-conductivity`, the exchange current density $i_0$ and the
# equilibrium potential $E_{\text{eq}}$ are evaluated at the inlet
# concentrations. The kinetics are {eq}`butler-volmer-couple` with one
# electron, equal transfer coefficients of one half, and the inlet
# concentrations at the surface. The overpotential $\eta$ is measured from
# $E_{\text{eq}}$ here, not from the formal potential.
#
# We import the relevant packages:

# + tags=["hide-input"]
import pathlib
import time

import dolfinx.fem
import matplotlib.pyplot as plt
import numpy as np
import scipy.constants
import sympy.physics.units as syu
import ufl
from scipy.integrate import solve_bvp
from sumfem import discrete, solvers, symbolic
from sumfem.models import BoundaryFlux, Conduction, Source
from sumfem.post_processing import evaluate_over_line

from rfbnics import meshes

# -

# ## Domain and boundary conditions
#
# We adopt the problem of Wang et al. The electrode has the width $W$,
# from the current collector at $x = 0$ to the membrane at $x = W$, and the
# height $L$. The applied current density $j$, which charges the electrode,
# enters the solid at the current collector and leaves the electrolyte at the
# membrane; the other boundaries carry no current. The potentials are then
# determined up to a common constant, which drops out of $\eta$.
#
# ## Parameters of Table II
#
# The parameters of Wang et al., Table II of the paper, each with its unit, in
# SI units. Both vanadium ions have the same diffusivity, and the current
# density charges the electrode:

# +
PARAMETERS = {
    "width": (5e-3, "m"),
    "height": (1e-1, "m"),
    "conductivity": (1000.0, "S/m"),
    "porosity": (0.78, "-"),
    "specific_area": (1.64e4, "1/m"),
    "diffusivity": (2.4e-10, "m^2/s"),
    "concentration_V2": (27.0, "mol/m^3"),
    "concentration_V3": (1053.0, "mol/m^3"),
    "rate_constant": (1.7e-7, "m/s"),
    "formal_potential": (-0.255, "V"),
    "temperature": (298.15, "K"),
    "current_density": (-400.0, "A/m^2"),
}

p = {name: value for name, (value, _) in PARAMETERS.items()}
# -

# Faraday's and the gas constant are SciPy's, in the finite element solution
# and in the reference ODE solution alike:

F, R = scipy.constants.physical_constants["Faraday constant"][0], scipy.constants.R

# We compute the effective ionic conductivity $\kappa_{\text{eff}}$, the
# exchange current density $i_0$ and the equilibrium potential
# $E_{\text{eq}}$ from the concentrations by Eqs. (9), (14) and (16) of the
# paper:

# +
c2, c3 = p["concentration_V2"], p["concentration_V3"]
p["electrolyte_conductivity"] = (
    p["porosity"] ** 1.5
    * F**2
    / (R * p["temperature"])
    * p["diffusivity"]
    * (2**2 * c2 + 3**2 * c3)
)
p["exchange_current_density"] = F * p["rate_constant"] * np.sqrt(c2 * c3)
p["equilibrium_potential"] = p["formal_potential"] + R * p["temperature"] / F * np.log(c3 / c2)
for name in ("electrolyte_conductivity", "exchange_current_density", "equilibrium_potential"):
    print(f"{name:26s} {p[name]:.6g}")
# -

# ## Symbolic model of the charge balances
#
# Each term of the weak form of {eq}`ucc-model` is a sumfem component on the
# two potentials:
# {py:class}`Conduction <sumfem.models.Conduction>` for the conduction,
# {py:class}`Source <sumfem.models.Source>` for the reaction and
# {py:class}`BoundaryFlux <sumfem.models.BoundaryFlux>` for the current at
# each boundary:

# +
domain = symbolic.Domain("electrode", "quadrilateral")
phi_s = symbolic.Field("phi_s", domain, ("Lagrange", 1), unit=syu.volt)
phi_l = symbolic.Field("phi_l", domain, ("Lagrange", 1), unit=syu.volt)
eta = phi_s - phi_l - p["equilibrium_potential"]
reaction = (
    p["specific_area"]
    * 2.0
    * p["exchange_current_density"]
    * ufl.sinh(F * eta / (2.0 * R * p["temperature"]))
)
sigma_eff = (1.0 - p["porosity"]) ** 1.5 * p["conductivity"]
j = p["current_density"]
model = (
    Conduction("solid", phi_s, sigma_eff)
    + Source("solid_reaction", phi_s, -reaction)
    + BoundaryFlux("collector_current", phi_s, j, ("CurrentCollector",))
    + Conduction("electrolyte", phi_l, p["electrolyte_conductivity"])
    + Source("electrolyte_reaction", phi_l, reaction)
    + BoundaryFlux("membrane_current", phi_l, -j, ("Membrane",))
)
# -

# ## Finite element solution on a rectangle
#
# The function below binds the model to a mesh of $N_x \times N_y$
# quadrilaterals with its collector and membrane marked, see
# {py:func}`create_rectangle <rfbnics.meshes.create_rectangle>`, and solves it
# with Lagrange elements of degree one. It returns the overpotential, the time
# of the nonlinear solve, after the forms are compiled, and the number of
# degrees of freedom:


# +
def solve_ucc(nx: int, ny: int) -> tuple[dolfinx.fem.Function, float, int]:
    """Solve the charge balances on a mesh of the electrode.

    Args:
        nx: The number of cells across the width.
        ny: The number of cells along the height.

    Returns:
        The overpotential, the time of the nonlinear solve in s, and the
        number of degrees of freedom.
    """
    marked = meshes.create_rectangle(nx, ny, p["width"], p["height"])
    disc = discrete.discretize([model], discrete.DomainMaps({domain: marked}))
    solver = solvers.Solver(disc[model], [])
    start = time.perf_counter()
    solver.solve()
    seconds = time.perf_counter() - start
    space = disc.function(phi_s).function_space
    overpotential = dolfinx.fem.Function(space, name="eta")
    overpotential.interpolate(dolfinx.fem.Expression(disc[eta], space.element.interpolation_points))
    return overpotential, seconds, 2 * space.dofmap.index_map.size_global


# -

# ## Reference ODE solution across the width
#
# The solution does not depend on $y$, so {eq}`ucc-model` reduces to an ODE for
# the overpotential across the width, Eq. (45) of the paper. We solve it
# as a first-order system, with the current density $i_l$ of the electrolyte:
#
# $$
# \begin{aligned}
#   \frac{\mathrm{d}\eta}{\mathrm{d}x} &= -\frac{j - i_l}{\sigma_{\text{eff}}}
#     + \frac{i_l}{\kappa_{\text{eff}}}, \\
#   \frac{\mathrm{d}i_l}{\mathrm{d}x} &= a i(\eta), \\
#   i_l(0) &= 0, \\
#   i_l(W) &= j.
# \end{aligned}
# $$ (ucc-reference-ode)
#
# We solve it with {py:func}`scipy.integrate.solve_bvp` at a tight tolerance:


# +
def solve_reference_ode():
    """Solve {eq}`ucc-reference-ode` across the width.

    Returns:
        The result of ``solve_bvp``, whose ``sol`` gives the overpotential and
        the current density of the electrolyte at any x.
    """
    sigma_eff = (1.0 - p["porosity"]) ** 1.5 * p["conductivity"]
    kappa, j = p["electrolyte_conductivity"], p["current_density"]

    def rates(x, y):
        eta, current = y
        reaction = (
            2.0
            * p["specific_area"]
            * p["exchange_current_density"]
            * np.sinh(F * eta / (2.0 * R * p["temperature"]))
        )
        return np.vstack([-(j - current) / sigma_eff + current / kappa, reaction])

    def boundary(start, end):
        return np.array([start[1], end[1] - j])

    x = np.linspace(0.0, p["width"], 60)
    guess = np.vstack([np.linspace(np.sign(j) * 0.05, 0.0, x.size), j * x / p["width"]])
    solution = solve_bvp(rates, boundary, x, guess, tol=1e-10, max_nodes=10**8)
    assert solution.success, solution.message
    return solution


ode_solution = solve_reference_ode()
# -

# ## Convergence under mesh refinement
#
# We refine the mesh across the width at a fixed number of cells along the
# height, and compare the overpotential on the midline $y = L/2$ with the
# reference ODE solution by the relative $L^2$ error, integrated with the
# trapezoidal rule on points much finer than the cells:

# +
cells = [2**k for k in range(3, 12)]
cells_along, samples_per_cell = 10, 16
errors, seconds = [], []
for nx in cells:
    eta_h, elapsed, dofs = solve_ucc(nx, cells_along)
    points, values = evaluate_over_line(
        eta_h,
        [0.0, p["height"] / 2],
        [p["width"], p["height"] / 2],
        samples_per_cell * nx + 1,
    )
    x, values = points[:, 0], values[:, 0]
    reference = ode_solution.sol(x)[0]
    error = np.sqrt(np.trapezoid((values - reference) ** 2, x) / np.trapezoid(reference**2, x))
    errors.append(error)
    seconds.append(elapsed)
    print(f"Nx = {nx:5d}, {dofs:6d} dofs: relative error {error:.3e}, solve {elapsed:.3f} s")
errors, seconds = np.array(errors), np.array(seconds)
# -

# The error falls with the square of the cell size, as for Lagrange elements
# of degree one:

rates = np.log2(errors[:-1] / errors[1:])
print(f"Observed rates: {np.round(rates, 3)}")
assert np.all(rates > 1.9)

# ## Comparison with an independent finite volume implementation
#
# Wang et al.'s solver,
# [porous_electrode_solver](https://github.com/harrywang1129/porous_electrode_solver),
# discretizes {eq}`ucc-model` with cell-centred finite volumes and solves it
# with a fully coupled Newton method. Their code is licensed under the
# GPL-3.0, so it is kept apart from RFBniCS, in the folder `wang_et_al`, with
# Faraday's constant and the gas constant set to the values used here.
#
# To include Wang et al.'s solver, install it with
# `python3 -m pip install ./wang_et_al` and run
# `python3 wang_et_al/run_refinement.py` from this folder before the notebook.
# The script solves on the same meshes, and writes the overpotential at the
# cell centres and the time of each solve to `results/wang_refinement.csv`.
# Their overpotential lives at the cell centres, so we integrate its relative
# $L^2$ error with the midpoint rule there:

# +
wang_file = pathlib.Path("results/wang_refinement.csv")
wang = None
if wang_file.exists():
    data = np.loadtxt(wang_file, delimiter=",", skiprows=1)
    wang_cells = np.unique(data[:, 0]).astype(int)
    wang_errors, wang_seconds = [], []
    for nx in wang_cells:
        rows = data[data[:, 0] == nx]
        exact = ode_solution.sol(rows[:, 2])[0]
        wang_errors.append(np.sqrt(np.sum((rows[:, 3] - exact) ** 2) / np.sum(exact**2)))
        wang_seconds.append(rows[0, 4])
        print(f"Nx = {nx:5d}: relative error {wang_errors[-1]:.3e}, solve {wang_seconds[-1]:.3f} s")
    # The errors and runtimes, and the overpotential of the finest mesh
    wang = {
        "cells": wang_cells,
        "errors": np.array(wang_errors),
        "seconds": np.array(wang_seconds),
        "x": rows[:, 2],
        "eta": rows[:, 3],
    }
else:
    print(f"No {wang_file}: the figure leaves out Wang et al.'s solver")
# -

# The two scripts time their solves in separate runs, so their runtimes are
# comparable only when both ran on the same machine.
#
# ## Panels of Fig. 4
#
# Each panel of Fig. 4 of the paper is a figure of its own, written as a PDF
# file to the folder `results`, so that it can replace the panel of the paper.
# Wang et al.'s curves are included if their file exists. We first write the
# errors and runtimes:

# +
results = pathlib.Path("results")
results.mkdir(exist_ok=True)
np.savetxt(
    results / "ucc_wang_refinement.csv",
    np.column_stack([cells, errors, seconds]),
    delimiter=",",
    header="cells,relative_error,solve_s",
    comments="",
)
panel_size = (5.0, 3.6)
# -

# Panel (a) shows the overpotential of the finest mesh against the reference
# ODE solution, across the width in mm:

# +
figure, axes = plt.subplots(figsize=panel_size, layout="constrained")
axes.plot(1e3 * x, values, "o-", markevery=len(x) // 10, label="RFBniCS")
if wang is not None:
    axes.plot(1e3 * wang["x"], wang["eta"], "--", label="Wang et al.")
axes.plot(1e3 * x, reference, ":", color="k", label="Reference ODE solution")
axes.set_xlabel("Position from current collector to membrane, $x$ (mm)")
axes.set_ylabel(r"Overpotential, $\eta$ (V)")
axes.grid(True)
axes.legend()
figure.savefig(results / "ucc_wang_overpotential.pdf")
plt.show()
# -

# Panel (b) shows the relative error, with the slope of second order:

# +
figure, axes = plt.subplots(figsize=panel_size, layout="constrained")
axes.loglog(cells, errors, "o-", label="RFBniCS")
if wang is not None:
    axes.loglog(wang["cells"], wang["errors"], "s--", label="Wang et al.")
slope = errors[0] * (np.array(cells) / cells[0]) ** -2.0
axes.loglog(cells, slope, ":", color="k", label=r"$\mathcal{O}(N_x^{-2})$")
axes.set_xscale("log", base=2)
axes.set_xlabel("$N_x$ (elements)")
axes.set_ylabel("Relative error")
axes.grid(True)
axes.legend()
figure.savefig(results / "ucc_wang_error.pdf")
plt.show()
# -

# Panel (c) shows the time of the nonlinear solve, with the slope of first
# order through the finest mesh of RFBniCS, and that of second order through
# the second-finest mesh of Wang et al., over their four finest meshes:

# +
figure, axes = plt.subplots(figsize=panel_size, layout="constrained")
axes.loglog(cells, seconds, "o-", label="RFBniCS")
if wang is not None:
    axes.loglog(wang["cells"], wang["seconds"], "s--", label="Wang et al.")
    # Over the four finest meshes, below which the solve grows more slowly
    fine = wang["cells"][-4:]
    quadratic = wang["seconds"][-2] * (fine / fine[-2]) ** 2
    axes.loglog(fine, quadratic, "-.", color="k", label=r"$\mathcal{O}(N_x^2)$")
linear = seconds[-1] * np.array(cells) / cells[-1]
axes.loglog(cells, linear, ":", color="k", label=r"$\mathcal{O}(N_x)$")
axes.set_xscale("log", base=2)
axes.set_xlabel("$N_x$ (elements)")
axes.set_ylabel("Runtime (s)")
axes.grid(True)
axes.legend()
figure.savefig(results / "ucc_wang_runtime.pdf")
plt.show()
# -

# ## References
#
# ```{footbibliography}
# ```
