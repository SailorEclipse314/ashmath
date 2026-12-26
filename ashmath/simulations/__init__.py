"""Simulations that run live in the browser: gravity and orbits, pendulums, springs, collisions, spinning bodies,
heat, gases, random walks, flowing air, water, light, charges, magnets, circuits, solids, cloth, atoms, and your own equations."""

from .engine import Simulation
from .forces import ForceSimulation
from .gravity import GravitySimulation
from .pendulums import PendulumSimulation
from .springs import SpringSimulation
from .collisions import CollisionSimulation
from .spinning import SpinSimulation
from .heat import HeatSimulation
from .gases import GasSimulation
from .random_walks import RandomWalkSimulation
from .flow import FlowSimulation
from .water import WaterSimulation
from .splashing import SplashSimulation
from .light import LightSimulation
from .charges import ChargeSimulation
from .magnets import MagnetSimulation
from .circuits import CircuitSimulation
from .breaking import SolidSimulation
from .cloth import ClothSimulation
from .atoms import AtomSimulation
from .custom import CustomSimulation

__all__ = ["Simulation", "ForceSimulation", "GravitySimulation", "PendulumSimulation", "SpringSimulation",
           "CollisionSimulation", "SpinSimulation", "HeatSimulation", "GasSimulation", "RandomWalkSimulation",
           "FlowSimulation", "WaterSimulation", "SplashSimulation",
           "LightSimulation", "ChargeSimulation", "MagnetSimulation", "CircuitSimulation",
           "SolidSimulation", "ClothSimulation", "AtomSimulation", "CustomSimulation"]
