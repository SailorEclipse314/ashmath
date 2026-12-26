"""Physics: numbers with units, equations solved for any letter, analytical and celestial mechanics,
thermodynamics, statistical mechanics, electromagnetism, optics, waves and sound, fluids, aerodynamics, stress and
strain, beams, continuum mechanics, plasma physics, magnetohydrodynamics, and the equations of relativity."""

from .quantities import Quantity, units
from .equations import PhysicsEquation, physics_equation, physics_equations
from .potentials import (
    ThermodynamicPotential, ThermodynamicState, ideal_gas, van_der_waals_gas)
from .engines import ThermodynamicCycle
from .energy_levels import EnergyLevels, StatisticalSystem
from .quantum_gases import (
    bose_einstein_integral, debye_function, debye_heat_capacity, fermi_dirac_integral, QuantumGas)
from .ising import IsingModel, IsingSample, onsager_energy
from . import (     # fills in the equations
    mechanics, analytical, celestial, matter, heat, thermodynamics, statistical, electricity, modern,
    light_and_sound, fluid_mechanics, elasticity, continuum_mechanics, aerodynamics, plasma_physics,
    magnetohydrodynamics, special_relativity, general_relativity)
from .lagrangian import Lagrangian, Motion
from .hamiltonian import Hamiltonian, is_canonical, poisson_bracket
from .central_force import CentralForce
from .rigid_body import RigidBody, SpinMotion, euler_angles, rotation_from_euler
from .orbits import bi_elliptic_transfer, hohmann_transfer, Orbit, solve_kepler, Transfer
from .solar_system import celestial_bodies, celestial_body, CelestialBody, julian_date
from .many_bodies import NBodySystem, RestrictedThreeBody
from .electromagnetism import *
from .sources import *
from .waveguides import *
from .simulation import *
from .glasses import *
from .optics import *
from .nonlinear_optics import *
from .wave_motion import *
from .acoustics import *
from .potential_flow import PotentialFlow, JoukowskiAirfoil
from .viscous_flow import material_derivative, navier_stokes_residual, BoundaryLayer
from .stresses import Stress, Strain, strain_field, ElasticMaterial, elastic_material, elastic_materials
from .beams import Beam
from .deformations import *
from .gas_flows import *
from .wings import *
from .plasmas import *
from .mhd import *

__all__ = ["Quantity", "units", "PhysicsEquation", "physics_equation", "physics_equations",
           "ThermodynamicPotential", "ThermodynamicState", "ideal_gas", "van_der_waals_gas",
           "ThermodynamicCycle", "EnergyLevels", "StatisticalSystem", "QuantumGas",
           "fermi_dirac_integral", "bose_einstein_integral", "debye_function",
           "debye_heat_capacity", "IsingModel", "IsingSample", "onsager_energy",
           "Lagrangian", "Hamiltonian", "Motion", "poisson_bracket", "is_canonical",
           "CentralForce", "RigidBody", "SpinMotion", "rotation_from_euler", "euler_angles",
           "Orbit", "solve_kepler", "Transfer", "hohmann_transfer", "bi_elliptic_transfer",
           "CelestialBody", "celestial_body", "celestial_bodies", "julian_date",
           "RestrictedThreeBody", "NBodySystem"]
__all__ += electromagnetism.__all__ + sources.__all__ + waveguides.__all__ + simulation.__all__
__all__ += glasses.__all__ + optics.__all__ + nonlinear_optics.__all__
__all__ += wave_motion.__all__ + acoustics.__all__
__all__ += ["PotentialFlow", "JoukowskiAirfoil", "material_derivative", "navier_stokes_residual",
            "BoundaryLayer", "Stress", "Strain", "strain_field", "ElasticMaterial", "elastic_material",
            "elastic_materials", "Beam"]
__all__ += deformations.__all__ + gas_flows.__all__ + wings.__all__ + plasmas.__all__ + mhd.__all__
