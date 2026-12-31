"""Several cores and graphics cards: any function on all cores, long arrays of floats on a graphics card, and a choice of both."""

from .devices import compute_devices, ComputeDevice, use_cores, use_device
from .arrays import FloatArray
from .many_cores import parallel_map, parallel_sum

__all__ = ["parallel_map", "parallel_sum", "use_cores", "FloatArray", "use_device", "compute_devices", "ComputeDevice"]
