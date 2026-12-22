# Scripts of the paper's figures

Each script makes one figure of *RFBniCS: An open-source simulation framework for redox flow
batteries*. The scripts are notebooks in jupytext's light format, like the demos: each states the
mathematics it solves, holds its parameters in a table at its start, and writes its figure and
data to the folder `results` of the working directory. Run one as a script, e.g.
`python3 ucc_wang_comparison.py`, or open it as a notebook with jupytext.

| Figure | Script | Output | Status |
|---|---|---|---|
| 1 | — | schematic of a redox flow battery | no script |
| 2 | — | schematics of the 1D, 2D and 3D domains | no script |
| 3 | [`ucc_limit_approach.py`](ucc_limit_approach.py) | `ucc_limit_approach_concentrations.pdf`, `ucc_limit_approach_overpotential.pdf`, a CSV of the profiles per inlet velocity | ready |
| 4 | [`ucc_wang_comparison.py`](ucc_wang_comparison.py) | `ucc_wang_overpotential.pdf`, `ucc_wang_error.pdf`, `ucc_wang_runtime.pdf`, `ucc_wang_refinement.csv` | ready; Wang et al.'s curves need [`wang_et_al`](wang_et_al/README.md) first |
| 5 | [`ese_limit_approach.py`](ese_limit_approach.py) | `ese_limit_approach_migration.pdf`, `ese_limit_approach_error.pdf`, a CSV of the measures per current density | ready |
| 6 | — | PyBaMM comparison, profiles | to do, from `comparisons/pybamm` |
| 7 | — | PyBaMM comparison, error and runtime | to do |
| 8 | — | RfbFoam comparison | to do; needs RfbFoam's fields |
| 9 | — | time-step and mesh convergence of the transient 2D model | to do |
| 10 | — | one charge-rest-discharge cycle | to do |
| 11 | — | potentials and Faradaic current at two times | to do |
