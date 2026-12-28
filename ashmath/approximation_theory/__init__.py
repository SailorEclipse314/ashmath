"""Approximation theory: best polynomials and fractions, Chebyshev series, least squares, B-splines, and bounds for the error."""

from .chebyshev_series import ChebyshevSeries
from .best import best_polynomial, best_rational, BestApproximation
from .rational import rational_approximation, RationalApproximation
from .least_squares import least_squares_approximation, LeastSquaresApproximation
from .pieces import BSpline, hermite_interpolate
from .error_bounds import bernstein_polynomial, interpolation_error_bound, interpolation_points, jackson_bound, lebesgue_constant, modulus_of_continuity

__all__ = ["best_polynomial", "best_rational", "BestApproximation", "ChebyshevSeries", "rational_approximation", "RationalApproximation",
           "least_squares_approximation", "LeastSquaresApproximation", "BSpline", "hermite_interpolate", "bernstein_polynomial",
           "interpolation_points", "lebesgue_constant", "interpolation_error_bound", "modulus_of_continuity", "jackson_bound"]
