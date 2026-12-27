"""Representations of finite groups as matrices, how they split, and how angular momenta add."""

from .representations import GroupRepresentation, mckay_graph
from .irreducible import irreducible_representations, representation_from_character
from .symmetric_groups import (
    kostka_number, littlewood_richardson, schur_polynomial, specht_representation)
from .angular_momentum import (
    clebsch_gordan, spin_matrices, wigner_3j, wigner_6j, wigner_9j, wigner_d_matrix)

__all__ = ["GroupRepresentation", "irreducible_representations", "representation_from_character", "mckay_graph",
           "specht_representation", "littlewood_richardson", "kostka_number", "schur_polynomial",
           "clebsch_gordan", "wigner_3j", "wigner_6j", "wigner_9j", "wigner_d_matrix", "spin_matrices"]
