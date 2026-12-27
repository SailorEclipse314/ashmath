"""Clifford algebras: products of vectors, rotors, gamma matrices and spinors."""

from .geometric_numbers import CliffordAlgebra, CliffordNumber
from .gamma_matrices import (
    charge_conjugation_matrix, chirality_matrix, gamma_matrices, pauli_matrices, spinor_kinds)
from .spinors import (
    dirac_spinor, direction_of_spinor, slash, spin_matrix, spinor_bilinears, spinor_from_direction)

__all__ = ["CliffordAlgebra", "CliffordNumber",
           "pauli_matrices", "gamma_matrices", "chirality_matrix", "charge_conjugation_matrix", "spinor_kinds",
           "spinor_from_direction", "direction_of_spinor", "slash", "dirac_spinor", "spin_matrix", "spinor_bilinears"]
