"""Functional differential equations, where the change depends on y as a whole function: integrals and slopes of the past, looking ahead, the pantograph equation."""

from .solving import FunctionalSolution, solve_functional
from .pantographs import pantograph

__all__ = ["FunctionalSolution", "solve_functional", "pantograph"]
