"""Physics: numbers with units, equations solved for any letter, fluids, stress and strain, and beams."""

from .quantities import Quantity, units
from .equations import PhysicsEquation, physics_equation, physics_equations
from . import mechanics, matter, heat, electricity, modern      # fills in the equations
from . import fluid_mechanics, elasticity
from .potential_flow import PotentialFlow, JoukowskiAirfoil
from .viscous_flow import material_derivative, navier_stokes_residual, BoundaryLayer
from .stresses import Stress, Strain, strain_field, ElasticMaterial, elastic_material, elastic_materials
from .beams import Beam

__all__ = ["Quantity", "units", "PhysicsEquation", "physics_equation", "physics_equations",
           "PotentialFlow", "JoukowskiAirfoil", "material_derivative", "navier_stokes_residual",
           "BoundaryLayer", "Stress", "Strain", "strain_field", "ElasticMaterial", "elastic_material",
           "elastic_materials", "Beam"]
