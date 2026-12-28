"""Clifford theory: how the characters of a group split over a normal subgroup. (It has nothing to do with Clifford algebras.)"""

from .splitting import CliffordSplit, CliffordTheory
from .sources import is_monomial_group, monomial_source, primitive_source

__all__ = ["CliffordTheory", "CliffordSplit", "monomial_source", "primitive_source", "is_monomial_group"]
