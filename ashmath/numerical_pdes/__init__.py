"""Numerical methods for partial differential equations: grids of triangles for any shape, finite elements that know their error, finite volumes for shocks, and finite difference schemes."""

from .triangles import TriangleMesh
from .finite_elements import FiniteElements, FiniteElementSolution
from .motions import FiniteElementMotion
from .laws import ConservationLaw
from .volumes import FiniteVolumeSolution
from .riemann import RiemannSolution
from .schemes import DifferenceScheme, grid_convergence

__all__ = ["TriangleMesh", "FiniteElements", "FiniteElementSolution", "FiniteElementMotion", "ConservationLaw", "FiniteVolumeSolution", "RiemannSolution",
           "DifferenceScheme", "grid_convergence"]
