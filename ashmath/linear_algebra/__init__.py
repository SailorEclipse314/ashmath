"""Linear algebra on Matrix and Vector."""

from .row_reduction import (
    column_space, left_null_space, null_space, nullity, rank, row_space, rref)
from .subspaces import (
    basis, change_of_basis, coordinates, dimension, is_independent, linear_combination, span,
    Subspace)
from .linear_maps import LinearMap
from .forms import SesquilinearForm, takagi
from .complex_structures import AntilinearMap, ComplexStructure, complexify, realify
from .eigen import (
    characteristic_polynomial, diagonalize, eigenvalues, eigenvectors, is_diagonalizable,
    jordan_form)
from .orthogonality import (
    angle, gram_schmidt, inner, is_orthogonal_set, is_orthonormal_set, norm,
    orthogonal_complement, project)
from .decompositions import (
    adjugate, cholesky, cofactor, cond, expm, kron, least_squares, lu, minor, pinv, qr, svd)
from .schur import schur
from .matrix_functions import logm, powm, sqrtm

__all__ = ["rref", "rank", "nullity", "null_space", "column_space", "row_space",
           "left_null_space", "Subspace", "span", "basis", "dimension", "is_independent",
           "linear_combination", "coordinates", "change_of_basis", "LinearMap",
           "AntilinearMap", "SesquilinearForm", "ComplexStructure", "realify", "complexify", "takagi",
           "characteristic_polynomial", "eigenvalues", "eigenvectors", "is_diagonalizable",
           "diagonalize", "jordan_form", "inner", "norm", "angle", "project", "gram_schmidt",
           "orthogonal_complement", "is_orthogonal_set", "is_orthonormal_set", "lu", "qr",
           "cholesky", "svd", "pinv", "least_squares", "cond", "expm", "adjugate", "minor",
           "cofactor", "kron", "schur", "sqrtm", "logm", "powm"]
