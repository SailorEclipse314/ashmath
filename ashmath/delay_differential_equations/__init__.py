"""Delay differential equations, where the change depends on what was some time ago: solutions, formulas, and which delays are stable."""

from .solving import DDESolution, solve_dde
from .by_hand import delay_formulas
from .stability import DelaySystem

__all__ = ["DDESolution", "solve_dde", "delay_formulas", "DelaySystem"]
