"""Physics: numbers with units, and the equations of a first college course, solved for any letter."""

from .quantities import Quantity, units
from .equations import PhysicsEquation, physics_equation, physics_equations
from .potentials import (
    ThermodynamicPotential, ThermodynamicState, ideal_gas, van_der_waals_gas)
from .engines import ThermodynamicCycle
from .energy_levels import EnergyLevels, StatisticalSystem
from .quantum_gases import (
    bose_einstein_integral, debye_function, debye_heat_capacity, fermi_dirac_integral, QuantumGas)
from .ising import IsingModel, IsingSample, onsager_energy
from . import mechanics, matter, heat, thermodynamics, statistical, electricity, modern     # fills in the equations

__all__ = ["Quantity", "units", "PhysicsEquation", "physics_equation", "physics_equations",
           "ThermodynamicPotential", "ThermodynamicState", "ideal_gas", "van_der_waals_gas",
           "ThermodynamicCycle", "EnergyLevels", "StatisticalSystem", "QuantumGas",
           "fermi_dirac_integral", "bose_einstein_integral", "debye_function",
           "debye_heat_capacity", "IsingModel", "IsingSample", "onsager_energy"]
