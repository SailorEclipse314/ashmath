"""Differential geometry: curves, surfaces, differential forms and ready-made curved spaces."""

from .curves import Curve
from .surfaces import Surface
from .forms import (
    differentials, DifferentialForm, exterior_derivative, hodge_star, interior_product, volume_form,
    wedge)
from .spaces import flat_space, hyperbolic_space, product_space, sphere

__all__ = ["Curve", "Surface",
           "DifferentialForm", "differentials", "wedge", "exterior_derivative", "interior_product",
           "hodge_star", "volume_form",
           "sphere", "hyperbolic_space", "flat_space", "product_space"]
