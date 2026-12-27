"""Numerical algebra: sparse matrices, solving large systems step by step, a few eigenvalues of large matrices, and bounds for errors."""

from .sparse import SparseLU, SparseMatrix
from .iterative import (
    bicgstab, conjugate_gradient, gauss_seidel, gmres, IterativeSolution, minimal_residual, Preconditioner,
    preconditioner, sparse_least_squares)
from .large_eigenvalues import arnoldi, sparse_eigenvalues
from .errors import (
    condition_estimate, proven_eigenvalues, proven_solve, refined_solve, solution_errors, SolutionErrors)

__all__ = ["SparseMatrix", "SparseLU",
           "conjugate_gradient", "minimal_residual", "gmres", "bicgstab", "gauss_seidel", "sparse_least_squares",
           "IterativeSolution", "preconditioner", "Preconditioner",
           "sparse_eigenvalues", "arnoldi",
           "condition_estimate", "solution_errors", "SolutionErrors", "refined_solve", "proven_solve", "proven_eigenvalues"]
