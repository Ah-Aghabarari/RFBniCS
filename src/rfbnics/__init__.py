"""Redox flow battery cells built on sumfem's models.

- :mod:`rfbnics.cells`: half-cells and full cells, assembled from sumfem's
  electrochemistry materials and models;
- :mod:`rfbnics.materials`: porous electrodes and redox couples;
- :mod:`rfbnics.meshes`: the meshes of the cells, with their markers;
- :mod:`rfbnics.models`: the laws of the cells, such as the flows of the
  electrolyte;
- :mod:`rfbnics.parameters`: the parameter files of the materials;
- :mod:`rfbnics.units`: the units of the parameter files;
- :mod:`rfbnics.operation`: galvanostatic and potentiostatic runs.
"""

import importlib.metadata

__version__ = importlib.metadata.version("RFBniCS")
