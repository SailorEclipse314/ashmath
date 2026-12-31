"""Differential-algebraic equations, where some equations have no derivatives: their index, starting values that fit, solutions, linear systems, and equations on a grid."""

from .linear import LinearDAE
from .partial import PDAESolution, solve_pdae
from .solving import DAESolution, solve_dae
from .systems import DAE

__all__ = ["DAE", "solve_dae", "DAESolution", "LinearDAE", "solve_pdae", "PDAESolution"]
