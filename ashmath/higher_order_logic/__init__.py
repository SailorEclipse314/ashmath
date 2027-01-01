"""Higher-order logic, where sets and functions can be looked for, and be what "for all" is about."""

from .terms import HigherOrderTerm
from .unification import higher_order_unify
from .theory import HigherOrderLogic

__all__ = ["HigherOrderTerm", "HigherOrderLogic", "higher_order_unify"]
