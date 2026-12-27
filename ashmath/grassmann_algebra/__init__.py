"""Grassmann algebra: numbers that change sign when you swap them, their functions, derivatives and integrals, and matrices with them."""

from .anticommuting import GrassmannAlgebra, GrassmannNumber
from .gaussians import berezin_integral, fermion_operators, pfaffian, wick_average
from .supermatrices import Supermatrix

__all__ = ["GrassmannAlgebra", "GrassmannNumber",
           "berezin_integral", "pfaffian", "wick_average", "fermion_operators",
           "Supermatrix"]
