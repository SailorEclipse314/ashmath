"""Simulations that run live in the browser: gravity and orbits, pendulums, springs, collisions, spinning bodies,
heat, gases, random walks, flowing air, water, and your own rules."""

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

__all__ = ["Simulation", "ForceSimulation", "GravitySimulation", "PendulumSimulation", "SpringSimulation",
           "CollisionSimulation", "SpinSimulation", "HeatSimulation", "GasSimulation", "RandomWalkSimulation",
           "FlowSimulation", "WaterSimulation", "SplashSimulation"]
