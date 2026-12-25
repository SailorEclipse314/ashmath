"""Derivatives, integrals, roots, vector calculus, sums, limits, finite differences, umbral
calculus and fractional calculus."""

from .derivatives import derivative, formula, hessian, jacobian, partial, UnknownFunction
from .integrals import integral
from .antiderivatives import antiderivative
from .roots import find_root, polyroots
from .contours import arc, circle, contour_integral, curve, line, Path
from .vector_calculus import (
    curl, directional_derivative, divergence, gradient, laplacian, line_integral, VectorField)
from .series import inf, levin, nprod, nsum, richardson, shanks
from .limits import limit
from .exact_sums import antidifference, exact_sum
from .differences import (
    difference, difference_weights, falling_factorial, falling_powers, from_falling_powers,
    rising_factorial)
from .umbral import (
    appell_sequence, binomial_sequence, ShefferSequence, ShiftInvariantOperator, umbral,
    umbral_sequence)
from .fractional import fractional_derivative, fractional_integral
from .taylor_series import taylor, Taylor
from .power_series import power_series, PowerSeries
from .piecewise import piecewise
from .function_fractions import FunctionFraction, generalized_continued_fraction
from .optimization import maximize, minimize
from .quadrature import gauss_quadrature, gauss_rule
from .proofs import proven_integral, proven_maximum, proven_minimum, proven_roots
from .complex_analysis import (
    count_poles, count_zeros, proven_contour_integral, proven_laurent, proven_poles,
    proven_residue, proven_taylor, proven_zeros)

__all__ = ["UnknownFunction", "derivative", "formula", "partial", "jacobian", "hessian", "integral",
           "antiderivative", "find_root",
           "polyroots", "contour_integral", "circle", "arc", "line", "curve", "Path",
           "VectorField", "gradient", "divergence", "curl", "line_integral", "laplacian",
           "directional_derivative", "inf", "nsum", "nprod", "shanks", "richardson", "levin",
           "limit", "antidifference", "exact_sum", "difference",
           "difference_weights", "falling_factorial", "rising_factorial", "falling_powers",
           "from_falling_powers", "ShefferSequence", "appell_sequence", "binomial_sequence",
           "umbral_sequence", "ShiftInvariantOperator", "umbral", "fractional_derivative",
           "fractional_integral", "taylor", "Taylor", "power_series", "PowerSeries", "piecewise",
           "generalized_continued_fraction", "FunctionFraction", "minimize", "maximize", "gauss_rule", "gauss_quadrature",
           "proven_roots", "proven_integral", "proven_minimum", "proven_maximum",
           "proven_zeros", "proven_poles", "count_zeros", "count_poles", "proven_residue",
           "proven_taylor", "proven_laurent", "proven_contour_integral"]
