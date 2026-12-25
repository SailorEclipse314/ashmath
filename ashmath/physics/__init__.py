"""Physics: numbers with units, and equations solved for any letter, and analytical and celestial mechanics."""

from .quantities import Quantity, units
from .equations import PhysicsEquation, physics_equation, physics_equations
from . import mechanics, analytical, celestial, matter, heat, electricity, modern      # fills in the equations
from .lagrangian import Lagrangian, Motion
from .hamiltonian import Hamiltonian, is_canonical, poisson_bracket
from .central_force import CentralForce
from .rigid_body import RigidBody, SpinMotion, euler_angles, rotation_from_euler
from .orbits import bi_elliptic_transfer, hohmann_transfer, Orbit, solve_kepler, Transfer
from .solar_system import celestial_bodies, celestial_body, CelestialBody, julian_date
from .many_bodies import NBodySystem, RestrictedThreeBody

__all__ = ["Quantity", "units", "PhysicsEquation", "physics_equation", "physics_equations",
           "Lagrangian", "Hamiltonian", "Motion", "poisson_bracket", "is_canonical",
           "CentralForce", "RigidBody", "SpinMotion", "rotation_from_euler", "euler_angles",
           "Orbit", "solve_kepler", "Transfer", "hohmann_transfer", "bi_elliptic_transfer",
           "CelestialBody", "celestial_body", "celestial_bodies", "julian_date",
           "RestrictedThreeBody", "NBodySystem"]
