"""Switches and records shared by several files."""

__all__ = []


_tracing = [0]      # above 0 while f is being turned into a formula


_naming = [0]       # above 0 if that formula may also hold erf, gamma, ... by name


_comparing = [0]    # above 0 while a plot reads an inequality: then x < y is a part of the formula


_drawing = [0]      # above 0 if it may hold floor, ceil, sign and normal_pdf(...) too, for a plot


_proving = [0]      # above 0 while a proof calls f: then sqrt(2), pi() and so on must
#                     be intervals, because a rounded number would spoil the proof


_proving_complex = [0]   # above 0 if that proof is about complex numbers


_wanted = [None]     # digits that find_root, integral, ... need from what they call

LIBRARY = {}         # every name in the library, filled in by ashmath/__init__.py;
#                      tells the formula printer which functions are ashmath's own


class _Live:
    """A number that can change later, such as a plot's slider. _now() is what it
    stands for: a Num, or an Expr while a formula is being written out."""

    __slots__ = ()


class _WithUnits:
    """A number with a unit. sqrt, sin and so on use its own methods."""

    __slots__ = ()
