"""Parameter files: the data of the materials of a half-cell, read from TOML.

Each file describes one material, so that a material is defined once and
shared by every case that uses it:

- ``electrolytes/``: ``vanadium_sulfate``, ``iron_supported``;
- ``electrodes/``: ``carbon_felt``, ``ftff_felt``;
- ``couples/``: ``vanadium_negative``, ``iron``.

A file writes a quantity as a table ``{value, unit}``, see
:mod:`rfbnics.units`; :func:`load` returns it as a sympy quantity, the value
times its unit. Plain numbers and strings stay as they are. Where a file's
entries are the arguments of a class, e.g. ``couples/vanadium_negative`` of
:class:`~rfbnics.materials.RedoxCouple`, they pass to it as its keyword
arguments; ``electrodes/carbon_felt`` holds those of its medium in a table of
its own.

The geometry, the operating conditions and the discretization of a case are
not materials, and are part of each demo.
"""

import importlib.resources
import pathlib
import tomllib
import typing

import sympy

from rfbnics import units

__all__ = ["Entry", "Parameters", "Scalar", "describe", "load"]

Scalar: typing.TypeAlias = str | int | float | bool
"""A plain value of a parameter file."""

_Read: typing.TypeAlias = "Scalar | list[_Read] | dict[str, _Read]"
"""An entry of a parameter file as TOML reads it."""

Entry: typing.TypeAlias = "Scalar | sympy.Expr | list[Entry] | dict[str, Entry]"
"""An entry of loaded parameters: a plain value, a quantity, or a list or a
table of entries."""

Parameters: typing.TypeAlias = dict[str, Entry]
"""The parameters of a file, as :func:`load` returns them."""


def _quantities(entry: _Read) -> Entry:
    """Return an entry of a file with each table ``{value, unit}`` as a quantity.

    Args:
        entry: An entry, a table or a list of them.

    Returns:
        The entry, with its quantities.
    """
    if isinstance(entry, dict):
        if set(entry) == {"value", "unit"}:
            return entry["value"] * units.parse(str(entry["unit"]))
        return {name: _quantities(value) for name, value in entry.items()}
    if isinstance(entry, list):
        return [_quantities(value) for value in entry]
    return entry


def load(name: str | pathlib.Path) -> Parameters:
    """Load a parameter file, with its quantities.

    Args:
        name: A file of the package, e.g. ``"electrolytes/vanadium_sulfate"``,
            or the path of a TOML file.

    Returns:
        The parameters, with each table ``{value, unit}`` as a sympy quantity.
    """
    path = pathlib.Path(name)
    if path.suffix == ".toml":
        text = path.read_text(encoding="utf-8")
    else:
        text = importlib.resources.files(__package__).joinpath(f"{name}.toml").read_text()
    return typing.cast(Parameters, _quantities(tomllib.loads(text)))


def describe(parameters: Parameters, indent: str = "") -> str:
    """Describe parameters as indented text, one entry per line.

    Args:
        parameters: The parameters of :func:`load`, or a table of them.
        indent: The indentation of the table.

    Returns:
        The description.
    """
    lines = []
    for key, entry in parameters.items():
        if isinstance(entry, dict):
            lines.append(f"{indent}{key}:")
            lines.append(describe(entry, indent + "  "))
        elif isinstance(entry, list) and entry and isinstance(entry[0], dict):
            lines.append(f"{indent}{key}:")
            for item in typing.cast(list[Parameters], entry):
                lines.append(f"{indent}  -")
                lines.append(describe(item, indent + "    "))
        else:
            lines.append(f"{indent}{key}: {entry}")
    return "\n".join(lines)
