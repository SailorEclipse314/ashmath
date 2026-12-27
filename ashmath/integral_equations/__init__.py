"""Integral equations of Fredholm, Volterra and Abel, and Green's functions: exact ones, the method of images, and a table."""

from .kernels import iterated_kernel, resolvent_kernel
from .fredholm import IntegralEquationSolution, solve_fredholm
from .volterra import solve_abel, solve_volterra
from .green import green_function, GreenFunction
from .images import ImageGreenFunction, method_of_images
from .table import known_green_function, known_green_functions, KnownGreenFunction

__all__ = [
    "GreenFunction", "ImageGreenFunction", "IntegralEquationSolution", "KnownGreenFunction", "green_function", "iterated_kernel", "known_green_function",
    "known_green_functions", "method_of_images", "resolvent_kernel", "solve_abel", "solve_fredholm", "solve_volterra",
]
