"""Switches and records shared by several files."""

__all__ = []


_tracing = [0]      # above 0 while f is being turned into a formula


_wanted = [None]     # digits that find_root, integral, ... need from what they call

LIBRARY = {}         # every name in the library, filled in by ashmath/__init__.py;
#                      tells the formula printer which functions are ashmath's own
