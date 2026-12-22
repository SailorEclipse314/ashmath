"""Derivatives, integrals, roots, vector calculus, sums and limits."""

from .derivatives import derivative, formula, jacobian, partial
from .integrals import integral
from .antiderivatives import antiderivative
from .roots import find_root, polyroots
from .contours import arc, circle, contour_integral, curve, line, Path
from .vector_calculus import (
    curl, directional_derivative, divergence, gradient, laplacian, line_integral, VectorField)
from .series import inf, levin, nprod, nsum, richardson, shanks
from .limits import limit
from .optimization import maximize, minimize
from .quadrature import gauss_quadrature, gauss_rule

__all__ = ["derivative", "formula", "partial", "jacobian", "integral",
           "antiderivative", "find_root",
           "polyroots", "contour_integral", "circle", "arc", "line", "curve", "Path",
           "VectorField", "gradient", "divergence", "curl", "line_integral", "laplacian",
           "directional_derivative", "inf", "nsum", "nprod", "shanks", "richardson", "levin",
           "limit", "minimize", "maximize", "gauss_rule", "gauss_quadrature"]
