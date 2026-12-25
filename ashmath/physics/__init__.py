"""Physics: numbers with units, equations solved for any letter, thermodynamics, statistical mechanics,
electromagnetism, optics, waves and sound."""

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
    mechanics, matter, heat, thermodynamics, statistical, electricity, modern, light_and_sound)
from .electromagnetism import *
from .sources import *
from .waveguides import *
from .simulation import *
from .glasses import *
from .optics import *
from .nonlinear_optics import *
from .wave_motion import *
from .acoustics import *

__all__ = ["Quantity", "units", "PhysicsEquation", "physics_equation", "physics_equations",
           "ThermodynamicPotential", "ThermodynamicState", "ideal_gas", "van_der_waals_gas",
           "ThermodynamicCycle", "EnergyLevels", "StatisticalSystem", "QuantumGas",
           "fermi_dirac_integral", "bose_einstein_integral", "debye_function",
           "debye_heat_capacity", "IsingModel", "IsingSample", "onsager_energy"]
__all__ += electromagnetism.__all__ + sources.__all__ + waveguides.__all__ + simulation.__all__
__all__ += glasses.__all__ + optics.__all__ + nonlinear_optics.__all__
__all__ += wave_motion.__all__ + acoustics.__all__
