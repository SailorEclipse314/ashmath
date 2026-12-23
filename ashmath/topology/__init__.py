"""Topology: shapes made of triangles and their homology, finite spaces, and sets of real numbers."""

from .fundamental_group import FundamentalGroup
from .complexes import SimplicialComplex
from .finite_spaces import FiniteSpace, is_topology
from .real_sets import RealSet

__all__ = ["SimplicialComplex", "FundamentalGroup", "FiniteSpace", "is_topology", "RealSet"]
