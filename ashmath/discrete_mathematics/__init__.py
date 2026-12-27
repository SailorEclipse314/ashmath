"""Discrete mathematics: recurrences as formulas, generating functions, counting with inclusion and exclusion, and arrangements."""

from .recurrences import master_theorem, Recurrence, solve_recurrence
from .generating_functions import coefficient_formula, generating_function
from .counting import (
    compositions, count_solutions, inclusion_exclusion, integer_solutions, restricted_permutations, rook_numbers, surjections)
from .arrangements import de_bruijn_sequence, gray_code, josephus, stable_matching, towers_of_hanoi

__all__ = ["Recurrence", "solve_recurrence", "master_theorem",
           "generating_function", "coefficient_formula",
           "inclusion_exclusion", "surjections", "rook_numbers", "restricted_permutations", "compositions", "count_solutions",
           "integer_solutions",
           "gray_code", "de_bruijn_sequence", "stable_matching", "josephus", "towers_of_hanoi"]
