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

# # The uniform-concentration limit against an ODE benchmark
#
# We solve the porous-electrode problem of Wang et al. {footcite}`Wang2025`
# with their parameters, and compare the solution with a high-resolution
# benchmark. The electrode has the thickness $W$, from the current collector at
# $x = 0$ to the membrane at $x = W$, and the height $L$. It is charged at a
# constant current density. The electrolyte flows so fast that its
# concentrations stay at their inlet values: the uniform-concentration
# charge-conservation (UCC) limit.
#
# We show how to:
#
# - Write the charge balances of the UCC limit with sumfem's components
# - Solve the ordinary differential equation that the problem reduces to,
#   as a benchmark
# - Measure the error and the time of the solve as the mesh is refined
# - Compare with the solver of Wang et al.
#
# The result is Fig. 4 of the RFBniCS paper {footcite}`Aghabarari2026`. Wang
# et al.'s solver,
# [porous_electrode_solver](https://github.com/harrywang1129/porous_electrode_solver),
# discretizes the same equations with cell-centred finite volumes and solves
# them with a fully coupled Newton method. Their code is licensed under the
# GPL-3.0, so it is kept apart from RFBniCS, in the folder `wang_et_al`, with
# Faraday's constant and the gas constant set to the values used here. A script
# there writes its results to a file, which this notebook reads if it exists.
#
# ## The mathematical model
#
# The electrode holds two phases that overlap everywhere: the solid, of
# potential $\phi_s$, and the electrolyte in its pores, of potential $\phi_l$.
# With the concentrations fixed, only the charge balances of the two phases
# remain, coupled by the Faradaic current density $i_F$ on the specific area $a$:
#
# $$
# \begin{aligned}
#   -\nabla \cdot (\sigma_{\text{eff}} \nabla \phi_s) &= -a i_F, \\
#   -\nabla \cdot (\kappa_{\text{eff}} \nabla \phi_l) &= a i_F.
# \end{aligned}
# $$ (ucc-charge)
#
# Here $\sigma_{\text{eff}}$ is the effective conductivity of the solid, the
# conductivity $\sigma$ corrected for the porosity $\varepsilon$ by Bruggeman's
# relation, and $\kappa_{\text{eff}}$ the effective ionic conductivity, see
# {eq}`ucc-derived`:
#
# $$
# \begin{aligned}
#   \sigma_{\text{eff}} &= (1 - \varepsilon)^{3/2} \sigma.
# \end{aligned}
# $$ (ucc-solid-conductivity)
#
# The transfer coefficients are one half, and the surface concentrations equal
# the bulk ones, so the Butler-Volmer current density takes the hyperbolic-sine
# form, with the exchange current density $i_0$:
#
# $$
# \begin{aligned}
#   i_F &= 2 i_0 \sinh\left(\frac{F \eta}{2 R T}\right), \\
#   \eta &= \phi_s - \phi_l - E_{\text{eq}}.
# \end{aligned}
# $$ (ucc-kinetics)
#
# The overpotential $\eta$ subtracts the equilibrium potential $E_{\text{eq}}$;
# $F$ is Faraday's constant, $R$ the gas constant and $T$ the temperature.
#
# The applied current density $j$, positive on discharge, enters the solid at
# the current collector $\Gamma_{\text{cc}}$ and leaves the electrolyte at the
# membrane $\Gamma_{\text{mem}}$. The other boundaries carry no current:
#
# $$
# \begin{aligned}
#   -\sigma_{\text{eff}} \nabla \phi_s \cdot \mathbf{n} &= -j
#     && \text{on } \Gamma_{\text{cc}}, \\
#   -\kappa_{\text{eff}} \nabla \phi_l \cdot \mathbf{n} &= j
#     && \text{on } \Gamma_{\text{mem}}.
# \end{aligned}
# $$ (ucc-boundary)
#
# Multiplying {eq}`ucc-charge` by test functions $v_s$ and $v_l$, integrating
# by parts and inserting {eq}`ucc-boundary` gives the weak form:
#
# $$
# \begin{aligned}
#   \int_\Omega \sigma_{\text{eff}} \nabla \phi_s \cdot \nabla v_s \,\mathrm{d}x
#     + \int_\Omega a i_F v_s \,\mathrm{d}x
#     - \int_{\Gamma_{\text{cc}}} j v_s \,\mathrm{d}s &= 0, \\
#   \int_\Omega \kappa_{\text{eff}} \nabla \phi_l \cdot \nabla v_l \,\mathrm{d}x
#     - \int_\Omega a i_F v_l \,\mathrm{d}x
#     + \int_{\Gamma_{\text{mem}}} j v_l \,\mathrm{d}s &= 0.
# \end{aligned}
# $$ (ucc-weak)
#
# The potentials are determined up to a common constant, which drops out of
# $\eta$. The direct solver finds one of the solutions of the singular system.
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

# ## The parameters
#
# The parameters of Wang et al., each with its unit, in SI units. Both
# vanadium ions have the same diffusivity, and the current density charges the
# electrode:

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

for name, (value, unit) in PARAMETERS.items():
    print(f"{name:26s} {value:10.5g} {unit}")
p = {name: value for name, (value, _) in PARAMETERS.items()}
# -

# Faraday's and the gas constant are SciPy's, in the solution and in the
# benchmark alike:

F, R = scipy.constants.physical_constants["Faraday constant"][0], scipy.constants.R

# The concentrations $c_2$ of $\mathrm{V}^{2+}$ and $c_3$ of $\mathrm{V}^{3+}$, of
# charges $z_2$ and $z_3$, their diffusivity $D$, the rate constant $k_0$ and
# the formal potential $E^0$ give the effective ionic conductivity, the
# exchange current density and the equilibrium potential:
#
# $$
# \begin{aligned}
#   \kappa_{\text{eff}} &= \varepsilon^{3/2} \frac{F^2}{R T} D
#     \left( z_2^2 c_2 + z_3^2 c_3 \right), \\
#   i_0 &= F k_0 \sqrt{c_2 c_3}, \\
#   E_{\text{eq}} &= E^0 + \frac{R T}{F} \ln\frac{c_3}{c_2}.
# \end{aligned}
# $$ (ucc-derived)
#
# We compute them with these constants, rather than take the rounded values of
# Wang et al.'s table, which used other values of the constants:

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

# ## The symbolic model
#
# Each integral of {eq}`ucc-weak` is a sumfem component on the two potentials:
# {py:class}`Conduction <sumfem.models.Conduction>` for the conduction,
# {py:class}`Source <sumfem.models.Source>` for the reaction and
# {py:class}`BoundaryFlux <sumfem.models.BoundaryFlux>` for the current at
# each boundary. The model is symbolic: it holds no mesh, only a domain of
# quadrilaterals, which each mesh of the refinement study binds:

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

# ## The finite element solution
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
        nx: The number of cells across the thickness.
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

# ## The benchmark
#
# The boundary conditions do not depend on $y$, so neither does the solution.
# The overpotential then follows from an ordinary differential equation across
# the thickness. With the current density of the electrolyte $i_l$ along $x$,
# the solid carries the rest of the applied current, $j - i_l$, and
# {eq}`ucc-charge` becomes a first-order system:
#
# $$
# \begin{aligned}
#   \frac{\mathrm{d}\eta}{\mathrm{d}x} &= -\frac{j - i_l}{\sigma_{\text{eff}}}
#     + \frac{i_l}{\kappa_{\text{eff}}}, \\
#   \frac{\mathrm{d}i_l}{\mathrm{d}x} &= a i_F(\eta).
# \end{aligned}
# $$ (ucc-benchmark)
#
# The electrolyte carries no current into the collector, and all of it out
# through the membrane:
#
# $$
# \begin{aligned}
#   i_l(0) &= 0, \\
#   i_l(W) &= j.
# \end{aligned}
# $$ (ucc-benchmark-boundary)
#
# We solve {eq}`ucc-benchmark` with `scipy.integrate.solve_bvp` at a tight
# tolerance:


# +
def solve_benchmark():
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


benchmark = solve_benchmark()
# -

# ## The refinement study
#
# We refine the mesh across the thickness at a fixed number of cells along the
# height, and compare the overpotential on the midline $y = L/2$ with the
# benchmark by the relative $L^2$ error
#
# $$
# \begin{aligned}
#   \mathcal{E} &= \frac{\| \eta_h(\cdot, L/2) - \eta_{\text{ref}} \|_{L^2(0, W)}}
#     {\| \eta_{\text{ref}} \|_{L^2(0, W)}},
# \end{aligned}
# $$ (ucc-error)
#
# which the trapezoidal rule integrates on points much finer than the cells:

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
    reference = benchmark.sol(x)[0]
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

# ## Wang et al.'s solver
#
# To include Wang et al.'s solver, install it with
# `python3 -m pip install ./wang_et_al` and run
# `python3 wang_et_al/run_refinement.py` from this folder before the notebook.
# The script solves on the same meshes, and writes the overpotential at the
# cell centres and the time of each solve to `results/wang_refinement.csv`.
# Their overpotential lives at the cell centres, so we measure its error
# {eq}`ucc-error` with the midpoint rule there:

# +
wang_file = pathlib.Path("results/wang_refinement.csv")
wang = None
if wang_file.exists():
    data = np.loadtxt(wang_file, delimiter=",", skiprows=1)
    wang_cells = np.unique(data[:, 0]).astype(int)
    wang_errors, wang_seconds = [], []
    for nx in wang_cells:
        rows = data[data[:, 0] == nx]
        exact = benchmark.sol(rows[:, 2])[0]
        wang_errors.append(np.sqrt(np.sum((rows[:, 3] - exact) ** 2) / np.sum(exact**2)))
        wang_seconds.append(rows[0, 4])
        print(f"Nx = {nx:5d}: relative error {wang_errors[-1]:.3e}, solve {wang_seconds[-1]:.3f} s")
    wang = (wang_cells, np.array(wang_errors), np.array(wang_seconds))
else:
    print(f"No {wang_file}: the figure leaves out Wang et al.'s solver")
# -

# The two scripts time their solves in separate runs, so their runtimes are
# comparable only when both ran on the same machine.
#
# ## The figure
#
# The three panels show the overpotential of the finest mesh against the
# benchmark, the error with the slope of second order, and the time of the
# solve, with those of Wang et al.'s solver if their file exists. We write the
# figure and its data to the folder `results`:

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

figure, (left, middle, right) = plt.subplots(1, 3, figsize=(14, 4.2), layout="constrained")
# The overpotential across the thickness, in mm
left.plot(1e3 * x, values, "-", label="RFBniCS")
left.plot(1e3 * x, reference, ":", color="k", label="Benchmark")
left.set_xlabel("Position from current collector to membrane, x (mm)")
left.set_ylabel("Overpotential, η (V)")
# The relative error, with the slope of second order
middle.loglog(cells, errors, "o-", label="RFBniCS")
middle.loglog(
    cells, errors[0] * (np.array(cells) / cells[0]) ** -2.0, ":", color="k", label="O(N⁻²)"
)
middle.set_xlabel("Nx (elements)")
middle.set_ylabel("Relative error")
# The time of the nonlinear solve
right.loglog(cells, seconds, "o-", label="RFBniCS")
if wang is not None:
    middle.loglog(wang[0], wang[1], "s--", label="Wang et al.")
    right.loglog(wang[0], wang[2], "s--", label="Wang et al.")
right.set_xlabel("Nx (elements)")
right.set_ylabel("Runtime (s)")
for axes in (middle, right):
    axes.set_xscale("log", base=2)
for axes in (left, middle, right):
    axes.grid(True)
    axes.legend()
figure.savefig(results / "ucc_wang_comparison.png", dpi=150)
plt.show()
# -

# ## References
#
# ```{footbibliography}
# ```
