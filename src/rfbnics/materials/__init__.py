"""Materials of the cells: porous electrodes and redox couples.

- Porous electrodes: :class:`PorousElectrode`, a porous medium of sumfem, see
  :class:`~sumfem.models.PorousMedium`, whose solid conducts and reacts.
- Redox couples: :class:`RedoxCouple`, the reaction of a half-cell.
"""

from .couple import RedoxCouple
from .electrode import PorousElectrode

__all__ = ["PorousElectrode", "RedoxCouple"]
