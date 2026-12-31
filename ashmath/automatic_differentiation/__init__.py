"""Automatic differentiation: gradients by very many numbers at once, through matrices, loops, integrals and solvers."""

from .backwards import value_and_gradient, reverse_gradient, pullback
from .forwards import pushforward, hessian_times
from .patterns import sparse_jacobian
from .own_rules import with_slopes, checkpointed, check_gradient
from .motions import ode_gradient, ODEGradient

__all__ = ["value_and_gradient", "reverse_gradient", "pullback", "pushforward", "hessian_times", "sparse_jacobian", "with_slopes", "checkpointed", "check_gradient",
           "ode_gradient", "ODEGradient"]
