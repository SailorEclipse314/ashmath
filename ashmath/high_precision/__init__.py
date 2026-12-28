"""High-precision mathematics: relations between numbers, what a number could be, sums to very many digits, and digits that are proven."""

from .lattices import lattice_reduction
from .relations import find_polynomial, identify, integer_relation
from .sums import bbp_digits, split_sum
from .sure_digits import digits_lost, proven_value

__all__ = ["integer_relation", "find_polynomial", "identify", "lattice_reduction", "split_sum", "bbp_digits", "proven_value", "digits_lost"]
