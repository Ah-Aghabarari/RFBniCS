"""The units of the parameter files: their symbols, and the units they write.

A parameter file writes a quantity as a table ``{value, unit}``, with the unit
in the symbols of :data:`UNITS`, e.g. ``{ value = 8.1e-12, unit = "m**2/s" }``.
"""

import sympy
import sympy.physics.units as syu

__all__ = ["UNITS", "parse"]

UNITS = {
    "m": syu.m,
    "mm": syu.millimeter,
    "um": syu.micrometer,
    "s": syu.second,
    "kg": syu.kg,
    "mol": syu.mol,
    "A": syu.ampere,
    "K": syu.kelvin,
    "V": syu.volt,
    "S": syu.siemens,
    "Pa": syu.pascal,
}
"""The symbols of units, and the sympy units they stand for."""


def parse(symbols: str) -> sympy.Expr:
    """Return the unit that a string of the symbols of :data:`UNITS` writes.

    Args:
        symbols: The unit, e.g. ``"m**2/s"``.

    Returns:
        The unit, e.g. ``meter**2/second``.
    """
    return sympy.parse_expr(symbols, local_dict=UNITS)
