"""Physics: numbers with units, equations solved for any letter, electromagnetism, optics, waves and sound."""

from .quantities import Quantity, units
from .equations import PhysicsEquation, physics_equation, physics_equations
from . import mechanics, matter, heat, electricity, modern, light_and_sound      # fills in the equations
from .electromagnetism import *
from .sources import *
from .waveguides import *
from .simulation import *
from .glasses import *
from .optics import *
from .nonlinear_optics import *
from .wave_motion import *
from .acoustics import *

__all__ = ["Quantity", "units", "PhysicsEquation", "physics_equation", "physics_equations"]
__all__ += electromagnetism.__all__ + sources.__all__ + waveguides.__all__ + simulation.__all__
__all__ += glasses.__all__ + optics.__all__ + nonlinear_optics.__all__
__all__ += wave_motion.__all__ + acoustics.__all__
