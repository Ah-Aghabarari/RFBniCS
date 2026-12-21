"""Redox couples and their reactions."""

from __future__ import annotations

import functools
import types
import typing

from sumfem.electrochemistry import Ion
from sumfem.symbolic import ExpressionOrDefault

__all__ = ["Arguments", "RedoxCouple"]


class Arguments(typing.TypedDict, total=False):
    """The arguments of :class:`RedoxCouple`, for :meth:`RedoxCouple.reconstruct`."""

    reduced: str
    oxidized: str
    rate_constant: ExpressionOrDefault
    formal_potential: ExpressionOrDefault
    oxidation_on_discharge: bool
    electrons: int
    anodic_transfer: ExpressionOrDefault
    cathodic_transfer: ExpressionOrDefault
    reactants: typing.Mapping[str, int] | None
    products: typing.Mapping[str, int] | None


class RedoxCouple:
    """A redox couple and its reaction at an electrode.

    Oxidation turns the reduced ion into the oxidized one, as the reaction
    ``reactants -> products + n e-``. The reactants hold the reduced ion and
    the products the oxidized one, and either may hold other species of the
    reaction, e.g. VO2+ + H2O -> VO2+ + 2 H+ + e- consumes water and
    produces protons. The coefficients are those of
    :class:`~sumfem.models.RateReaction`. The kinetics are those of
    :class:`~sumfem.electrochemistry.ButlerVolmer`, in the concentrations of
    the couple.

    The rate constant, the formal potential and the transfer coefficients
    are each an expression, used as given, e.g. a rate constant of a
    temperature field by Arrhenius' law, or the default of the parameter of
    the half-cell of the couple, see
    :func:`~sumfem.symbolic.expression_or_parameter`.

    Args:
        reduced: Name of the reduced ion, e.g. ``"V2"``.
        oxidized: Name of the oxidized ion, e.g. ``"V3"``.
        rate_constant: Standard rate constant, in m/s or with units.
        formal_potential: Formal potential, in V or with units.
        oxidation_on_discharge: Whether discharge oxidizes the couple, as in
            the negative half-cell of a battery; the positive half-cell
            reduces its couple on discharge.
        electrons: Number of electrons ``n`` the reaction transfers.
        anodic_transfer: Anodic transfer coefficient.
        cathodic_transfer: Cathodic transfer coefficient.
        reactants: The coefficient of each ion that oxidation consumes, by
            name. Defaults to the reduced ion alone, e.g.
            ``{"VO": 1, "H2O": 1}``.
        products: The coefficient of each ion that oxidation produces.
            Defaults to the oxidized ion alone, e.g. ``{"VO2": 1, "H": 2}``.

    Raises:
        ValueError: If the reactants lack the reduced ion or the products the
            oxidized one.
    """

    reduced: str
    """Name of the reduced ion."""

    oxidized: str
    """Name of the oxidized ion."""

    rate_constant: ExpressionOrDefault
    """Standard rate constant."""

    formal_potential: ExpressionOrDefault
    """Formal potential."""

    oxidation_on_discharge: bool
    """Whether discharge oxidizes the couple."""

    electrons: int
    """Number of electrons the reaction transfers."""

    anodic_transfer: ExpressionOrDefault
    """Anodic transfer coefficient."""

    cathodic_transfer: ExpressionOrDefault
    """Cathodic transfer coefficient."""

    _given_reactants: typing.Mapping[str, int] | None
    """The reactants as given, ``None`` for the reduced ion alone."""

    _given_products: typing.Mapping[str, int] | None
    """The products as given, ``None`` for the oxidized ion alone."""

    def __init__(
        self,
        reduced: str,
        oxidized: str,
        rate_constant: ExpressionOrDefault,
        formal_potential: ExpressionOrDefault,
        oxidation_on_discharge: bool,
        electrons: int = 1,
        anodic_transfer: ExpressionOrDefault = 0.5,
        cathodic_transfer: ExpressionOrDefault = 0.5,
        reactants: typing.Mapping[str, int] | None = None,
        products: typing.Mapping[str, int] | None = None,
    ):
        self.reduced = reduced
        self.oxidized = oxidized
        self.rate_constant = rate_constant
        self.formal_potential = formal_potential
        self.oxidation_on_discharge = oxidation_on_discharge
        self.electrons = electrons
        self.anodic_transfer = anodic_transfer
        self.cathodic_transfer = cathodic_transfer
        self._given_reactants = reactants
        self._given_products = products
        if reduced not in self.reactants or oxidized not in self.products:
            raise ValueError(
                f"The reactants {dict(self.reactants)} must hold the reduced ion "
                f"{reduced!r}, and the products {dict(self.products)} the oxidized "
                f"ion {oxidized!r}."
            )

    @functools.cached_property
    def reactants(self) -> typing.Mapping[str, int]:
        """The coefficient of each ion that oxidation consumes, by name."""
        return types.MappingProxyType(dict(self._given_reactants or {self.reduced: 1}))

    @functools.cached_property
    def products(self) -> typing.Mapping[str, int]:
        """The coefficient of each ion that oxidation produces, by name."""
        return types.MappingProxyType(dict(self._given_products or {self.oxidized: 1}))

    def reconstruct(self, **changes: typing.Unpack[Arguments]) -> RedoxCouple:
        """Create the couple with some of its arguments changed.

        The reactants and products are those given, so that a couple with the
        default ones takes those of its new ions.

        Args:
            changes: The arguments to change, by name.

        Returns:
            The new couple.
        """
        arguments: Arguments = {
            "reduced": self.reduced,
            "oxidized": self.oxidized,
            "rate_constant": self.rate_constant,
            "formal_potential": self.formal_potential,
            "oxidation_on_discharge": self.oxidation_on_discharge,
            "electrons": self.electrons,
            "anodic_transfer": self.anodic_transfer,
            "cathodic_transfer": self.cathodic_transfer,
            "reactants": self._given_reactants,
            "products": self._given_products,
        }
        arguments.update(changes)
        return RedoxCouple(**arguments)

    @property
    def species(self) -> tuple[str, ...]:
        """Names of the ions of the reaction: the reactants, then the products."""
        return (*self.reactants, *self.products)

    def check(self, ions: typing.Sequence[Ion]) -> None:
        """Check the reaction against the ions of an electrolyte.

        Raises:
            ValueError: If an ion of the reaction is not among the ions, or
                the reaction does not conserve charge.
        """
        charges = {ion.name: ion.charge for ion in ions}
        missing = [ion for ion in self.species if ion not in charges]
        if missing:
            raise ValueError(f"The electrolyte has no ions {missing} of the reaction.")
        produced = sum(nu * charges[ion] for ion, nu in self.products.items())
        consumed = sum(nu * charges[ion] for ion, nu in self.reactants.items())
        if produced - consumed != self.electrons:
            raise ValueError(
                f"{dict(self.reactants)} -> {dict(self.products)} + "
                f"{self.electrons} e- does not conserve charge: the charge "
                f"goes from {consumed} to {produced}."
            )
