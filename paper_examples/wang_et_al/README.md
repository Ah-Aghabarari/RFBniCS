# Wang et al.'s solver for Fig. 4

The figure `ucc_wang_comparison.py` compares RFBniCS with the solver of Wang et al., [porous_electrode_solver](https://github.com/harrywang1129/porous_electrode_solver), on the same meshes.
Their code is licensed under the GNU General Public License v3.0, and so is everything in this folder, see [`LICENSE`](LICENSE).
The folder is kept apart from RFBniCS, which is MIT licensed: RFBniCS never imports the solver, and only reads the file that `run_refinement.py` writes.

## Changes from the original

The package `porous_electrode_solver`, in `src`, holds the modules of their solver that its Newton methods need, copied from commit [59b35ef](https://github.com/harrywang1129/porous_electrode_solver/tree/59b35efcc3569f4c30628108b0ced6ec771a02b6).
Each changed module states its change at its top.

- **The physical constants.** `bultervolmerclassic.py`, `jacobian.py` and `source_residual.py` take Faraday's constant and the gas constant from `scipy.constants` instead of 96485 and 8.314.
- **The imports.** `newton_raphson.py` imports the other modules relatively, so that the modules form a package that pip installs.
- **New files.** `__init__.py` makes the folder a package, and `pyproject.toml` describes it to pip.

The other modules, and the numerical methods of all of them, are unchanged.
The driver `run_refinement.py` is not part of their code: it sets up the galvanostatic problem as their `main.py` does, and calls their fully coupled Newton method on each mesh.

## Running

From `paper_examples`, install the package, run the driver, and then the figure, which reads the driver's file `results/wang_refinement.csv` if it exists:

```bash
python3 -m pip install ./wang_et_al
python3 wang_et_al/run_refinement.py
python3 ucc_wang_comparison.py
```

The solver stores its matrices as dense arrays, so the finest mesh needs about 40 GB of memory; `--cells` takes fewer meshes.
