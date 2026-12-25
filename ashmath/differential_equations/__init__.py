"""Ordinary, fractional and partial differential equations."""

from . import chebyshev
from . import ode_engines
from . import ode_exact
from .ode import ODESolution, solve_ode
from .fde import FDESolution, solve_fde
from .bvp import BVPSolution, solve_bvp
from . import pde_series
from .pde import dirichlet, neumann, PDESolution, periodic, robin, solve_pde

__all__ = ["solve_ode", "ODESolution", "solve_fde", "FDESolution", "solve_bvp", "BVPSolution", "solve_pde", "PDESolution",
           "dirichlet", "neumann", "robin", "periodic"]
