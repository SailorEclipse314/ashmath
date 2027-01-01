"""Several cores and graphics cards: any function on all cores, long arrays of floats on a graphics card, a choice of both, and a mode with floats."""

from .devices import compute_devices, ComputeDevice, use_cores, use_device
from .arrays import FloatArray
from .float_mode import use_floats
from .many_cores import parallel_map, parallel_sum

__all__ = ["parallel_map", "parallel_sum", "use_cores", "use_floats", "FloatArray", "use_device", "compute_devices", "ComputeDevice"]
