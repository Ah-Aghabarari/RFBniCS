# RfbFoam's run for Fig. 8

The figure `ftff_rfbfoam_comparison.py` compares RFBniCS with [RfbFoam](https://github.com/mbarzegary/RfbFoam) on RfbFoam's flow-through case `examples/cases/FTFF_Model`.
RfbFoam is licensed under the GNU General Public License v3.0, so it is kept apart from RFBniCS: RFBniCS never runs or imports RfbFoam, and only reads the file that `extract_fields.py` writes.

## RfbFoam

We run the `rfbnics-comparison` branch of the fork [Ah-Aghabarari/RfbFoam](https://github.com/Ah-Aghabarari/RfbFoam/tree/rfbnics-comparison), built against OpenFOAM v2612.
The branch reads the limits of RfbFoam's flow and scalar loops from an optional dictionary `RfbFoam` in `system/fvSolution`; without it, they keep RfbFoam's defaults.

## Changes to the case

We copy `examples/cases/FTFF_Model` and change:

- **The inlet velocity.** `0/U` sets the inlet to the velocity of `INLET_VELOCITY` in the notebook, `uniform (0 -1e-3 0)`.
- **The tolerances.** `system/fvSolution` ends with

  ```
  RfbFoam
  {
      maxFlowIters    20000;
      flowResTol      1e-8;
      maxScalarIters  20000;
      scalarResTol    1e-8;
  }
  ```

  so that both loops converge to the tolerance of RFBniCS's Newton method instead of stopping at the defaults.
- **The output.** `system/controlDict` sets `writePrecision 10`.
- **The mesh's cell counts.** `system/blockMeshDict` computes them with `#eval` instead of `#calc`, which OpenFOAM refuses to compile as root.
- **The processes.** `system/decomposeParDict` sets `numberOfSubdomains` to the cores of the machine.

## Running

In the copied case, with OpenFOAM's environment sourced, run the case and write the cell centres and volumes:

```bash
./Allrun
postProcess -func writeCellCentres -latestTime
postProcess -func writeCellVolumes -latestTime
```

Then, from `paper_examples`, extract the felt's fields and run the figure, which reads `results/ftff_rfbfoam_fields.npz` if it exists:

```bash
python3 rfbfoam/extract_fields.py path/to/FTFF_Model
python3 ftff_rfbfoam_comparison.py
```
