"""Groups of matrices that change smoothly: rotations, unitary, symplectic and Lorentz matrices, ways to split a matrix, and double covers."""

from .classical import MatrixGroup
from .splitting import bruhat_decomposition, cayley_rotation, iwasawa_decomposition
from .double_covers import lorentz_from_sl2, rotation_from_su2, sl2_from_lorentz

__all__ = ["MatrixGroup",
           "iwasawa_decomposition", "bruhat_decomposition", "cayley_rotation",
           "rotation_from_su2", "lorentz_from_sl2", "sl2_from_lorentz"]
