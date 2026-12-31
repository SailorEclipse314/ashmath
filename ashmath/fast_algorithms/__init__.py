"""Fast and structured algorithms: multigrid, the fast multipole method, matrices of low rank and hierarchical ones, tensor trains, Toeplitz matrices, Fourier sums at any points."""

from .multigrid import Multigrid
from .multipole import fast_multipole
from .low_rank import LowRankMatrix, cross_approximation, solve_with_low_rank
from .hierarchical import HierarchicalMatrix
from .tensor_trains import TensorTrain, tensor_train_integral
from .toeplitz import ToeplitzMatrix, CirculantMatrix
from .uneven_fourier import nonuniform_fft, nonuniform_fourier_sum

__all__ = ["Multigrid", "fast_multipole", "LowRankMatrix", "cross_approximation", "solve_with_low_rank", "HierarchicalMatrix", "TensorTrain", "tensor_train_integral",
           "ToeplitzMatrix", "CirculantMatrix", "nonuniform_fft", "nonuniform_fourier_sum"]
