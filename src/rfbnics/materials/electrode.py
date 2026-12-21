"""Porous electrodes: porous media filled with electrolyte, whose solid conducts
and reacts."""

from __future__ import annotations

import sympy.physics.units as syu
import ufl
from sumfem.electrochemistry import Region
from sumfem.models import PorousMedium, bruggeman
from sumfem.symbolic import ExpressionOrDefault, expression_or_parameter

__all__ = ["PorousElectrode"]


class PorousElectrode:
    """A porous medium filled with electrolyte, whose solid conducts and reacts.

    The medium, e.g. a :class:`~sumfem.models.FibrousMedium` for a carbon felt,
    gives the cells, the porosity and the resistance to flow. The electrode adds
    the conductivity of the solid and the specific area of the reaction.

    Args:
        name: Prefix of the electrode's parameters, ``"<name>.conductivity"`` and
            ``"<name>.specific_area"``.
        medium: The porous medium, on whose domain the parameters are.
        conductivity: The conductivity of the solid, in S/m or with units: an
            expression, used as given, or the default of its parameter, see
            :func:`~sumfem.symbolic.expression_or_parameter`.
        specific_area: The specific area, in 1/m or with units, an expression
            or a default as the conductivity.
    """

    _medium: PorousMedium
    """The porous medium."""

    _conductivity: ufl.core.expr.Expr
    """Conductivity of the solid."""

    _specific_area: ufl.core.expr.Expr
    """Specific area."""

    def __init__(
        self,
        name: str,
        medium: PorousMedium,
        conductivity: ExpressionOrDefault = None,
        specific_area: ExpressionOrDefault = None,
    ):
        self._medium = medium
        self._conductivity = expression_or_parameter(
            f"{name}.conductivity",
            conductivity,
            medium.domain,
            unit=syu.siemens / syu.m,
            doc="Conductivity of the solid",
        )
        self._specific_area = expression_or_parameter(
            f"{name}.specific_area",
            specific_area,
            medium.domain,
            unit=1 / syu.m,
            doc="Specific area",
        )

    @property
    def medium(self) -> PorousMedium:
        """The porous medium, with the resistance to flow."""
        return self._medium

    @property
    def markers(self) -> tuple[str, ...]:
        """Cell markers of the electrode, those of its medium."""
        return self._medium.markers

    @property
    def porosity(self) -> ufl.core.expr.Expr:
        """Porosity of the medium."""
        return self._medium.porosity

    @property
    def region(self) -> Region:
        """The electrolyte-filled pores, as a region."""
        return Region.from_medium(self._medium)

    @property
    def specific_area(self) -> ufl.core.expr.Expr:
        """Specific area."""
        return self._specific_area

    def effective_conductivity(self) -> ufl.core.expr.Expr:
        r"""Bruggeman's conductivity of the solid.

        That is :math:`\sigma_\text{eff} = (1 - \varepsilon)^{3/2} \sigma`, with
        the conductivity :math:`\sigma` of the solid and the porosity
        :math:`\varepsilon`.
        """
        return bruggeman(self._conductivity, 1.0 - self.porosity)
