"""Physics: numbers with units, and the equations of a first college course, solved for any letter."""

from .quantities import Quantity, units
from .equations import PhysicsEquation, physics_equation, physics_equations
from . import mechanics, matter, heat, electricity, modern      # fills in the equations

__all__ = ["Quantity", "units", "PhysicsEquation", "physics_equation", "physics_equations"]
