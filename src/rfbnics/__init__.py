"""Redox flow battery half-cells built on sumfem's models.

The package holds the parts that the half-cells share:

- :mod:`rfbnics.meshes`: the meshes of the half-cells, with their markers;
- :mod:`rfbnics.models`: the laws of the half-cells, such as the flows of the
  electrolyte;
- :mod:`rfbnics.parameters`: the parameter files of the materials;
- :mod:`rfbnics.units`: the units of the parameter files;
- :mod:`rfbnics.operation`: galvanostatic and potentiostatic runs.
"""

import importlib.metadata

__version__ = importlib.metadata.version("RFBniCS")
