"""Functions through or close to given points, and Pade approximants."""

from .interpolation import interpolate, spline, Spline
from .curves import curve_fit, CurveFit, polyfit
from .pade import pade, Pade

__all__ = ["interpolate", "spline", "Spline", "polyfit", "curve_fit", "CurveFit", "pade", "Pade"]
