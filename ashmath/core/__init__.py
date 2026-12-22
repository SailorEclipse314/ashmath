"""Numbers, elementary functions, formulas, vectors, matrices and polynomials."""

# The order matters: each file may use the ones before it.
from . import integers
from . import state
from . import arithmetic
from . import constants
from . import text
from . import number
from .num import I, Num
from .functions import (
    acos, acosh, arg, asin, asinh, atan, atanh, conjugate, cos, cosh, cot, csc, e, exp, imag,
    is_integer, is_real, ln, log, pi, real, root, sec, sin, sinh, sqrt, tan, tanh)
from .interval import Interval
from .complex_interval import ComplexInterval
from . import taylor
from . import dual
from . import expressions
from . import slopes
from . import precision
from . import compiled
from . import floats
from .vector import cross, dot, Vector, VectorFunction
from .matrix import det, inverse, Matrix, solve
from .polynomial import Polynomial

__all__ = ["Num", "I", "Interval", "ComplexInterval", "sqrt", "root", "exp", "ln", "log", "sin", "cos", "tan", "sec", "csc",
           "cot", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
           "arg", "conjugate", "real", "imag", "is_real", "is_integer", "pi", "e", "Vector",
           "VectorFunction", "dot", "cross", "Matrix", "det", "solve", "inverse", "Polynomial"]
