"""Rotations and Lorentz transformations as 2 x 2 matrices, which is how they turn particles with spin."""

from ..core.functions import sqrt
from ..core.matrix import det, Matrix
from ..core.num import I, Num
from ..linear_algebra.linear_maps import _matrix_of
from ..linear_algebra.row_reduction import _guarded

__all__ = ["rotation_from_su2", "lorentz_from_sl2", "sl2_from_lorentz"]

_PAULI = [Matrix([[1, 0], [0, 1]]), Matrix([[0, 1], [1, 0]]), Matrix([[0, -I], [I, 0]]), Matrix([[1, 0], [0, -1]])]


def _off(A, B):
    return max(abs(a - b) for r, s in zip(A.entries, B.entries) for a, b in zip(r, s))


def _allowed(A):
    """How far off a product of two such matrices can be."""
    return max([Num(1)] + [abs(c) for row in A.entries for c in row]) ** 2 * Num(10) ** (28 - Num.precision)


def _two_by_two(A):
    A = _matrix_of(A)
    if A.shape != (2, 2) or abs(det(A) - 1) > _allowed(A):
        raise ValueError("this needs a 2 x 2 matrix with determinant 1")
    return A


@_guarded()
def lorentz_from_sl2(A):
    """The Lorentz transformation that belongs to a complex 2 x 2 matrix.

    Parameters
    ----------
    A : Matrix or list
        A matrix from SL(2, C): 2 x 2, with determinant 1.

    Returns
    -------
    Matrix
        The 4 x 4 matrix that multiplies t, x, y, z. A and -A give the same one.

    Raises
    ------
    ValueError
        If A isn't 2 x 2 or its determinant isn't 1.

    See Also
    --------
    sl2_from_lorentz : The opposite.
    rotation_from_su2 : Only rotations.
    LorentzTransformation : Takes this matrix.

    Notes
    -----
    Write a place in spacetime as the Hermitian matrix X = [[t + z, x - i y], [x + i y, t - z]]. Its determinant is
    ``t**2 - x**2 - y**2 - z**2``, and ``A @ X @ A.H`` doesn't change it.

    Examples
    --------
    A boost along z:

    >>> lorentz_from_sl2([[2, 0], [0, "0.5"]])
    Matrix([[2.125, 0, 0, 1.875],
            [    0, 1, 0,     0],
            [    0, 0, 1,     0],
            [1.875, 0, 0, 2.125]])
    """
    A = _two_by_two(A)
    images = [A @ s @ A.H for s in _PAULI]
    return Matrix([[((s @ X).trace() / 2).real for X in images] for s in _PAULI])


def rotation_from_su2(U):
    """The rotation in space that belongs to a unitary 2 x 2 matrix.

    Parameters
    ----------
    U : Matrix or list
        A matrix from SU(2): unitary, with determinant 1.

    Returns
    -------
    Matrix
        The 3 x 3 rotation. U and -U give the same one.

    Raises
    ------
    ValueError
        If U isn't in SU(2).

    See Also
    --------
    sl2_from_lorentz : The opposite, which takes rotations too.
    rotation_quaternion : A rotation as a quaternion, which has the same four numbers.

    Notes
    -----
    ``expm(-I*t/2*S)`` with S = [[0, 1], [1, 0]], [[0, -i], [i, 0]] or [[1, 0], [0, -1]] is a turn by t around
    x, y or z. After a full turn, t = 2 pi, it is -1 and not 1. The state of an electron changes like that.

    Examples
    --------
    >>> rotation_from_su2([[-I, 0], [0, I]])
    Matrix([[-1,  0, 0],
            [ 0, -1, 0],
            [ 0,  0, 1]])
    """
    U = _two_by_two(U)
    if _off(U.H @ U, Matrix.identity(2)) > _allowed(U):
        raise ValueError("this matrix isn't unitary. lorentz_from_sl2 takes others too")
    L = lorentz_from_sl2(U)
    return Matrix([row[1:] for row in L.entries[1:]])


@_guarded()
def sl2_from_lorentz(L):
    """A complex 2 x 2 matrix for a rotation or a Lorentz transformation.

    Parameters
    ----------
    L : Matrix, LorentzTransformation or list
        A 4 x 4 Lorentz matrix for t, x, y, z, or a 3 x 3 rotation. It must not turn around the direction of time, or
        swap left and right.

    Returns
    -------
    Matrix
        The A in SL(2, C) with ``lorentz_from_sl2(A)`` = L. Minus A fits too. The one that comes out has a trace
        with a positive real part if that isn't 0. For a rotation it is in SU(2).

    Raises
    ------
    ValueError
        If L isn't such a matrix.

    See Also
    --------
    lorentz_from_sl2, rotation_from_su2 : The opposite.

    Examples
    --------
    Half a turn around z:

    >>> sl2_from_lorentz([[-1, 0, 0], [0, -1, 0], [0, 0, 1]])
    Matrix([[i,  0],
            [0, -i]])
    """
    from ..relativity.lorentz import LorentzTransformation
    L = L.matrix if isinstance(L, LorentzTransformation) else _matrix_of(L)
    if L.shape == (3, 3):
        L = Matrix([[1, 0, 0, 0]] + [[0] + list(row) for row in L.entries])
    G = Matrix.diagonal([-1, 1, 1, 1])
    if L.shape != (4, 4) or not all(c.is_real() for row in L.entries for c in row) \
            or _off(L.T @ G @ L, G) > _allowed(L) or L[0, 0] < 0 or det(L) < 0:
        raise ValueError("this needs a rotation, or a Lorentz transformation that keeps the direction of time and "
                         "left and right")
    # The sum of L[m, n] s_m s_n is 2 tr(A.H) A, as the sum of s_n M s_n is 2 tr(M). That can be 0, so do the same for A
    # after half turns around the axes: one of the four isn't small.
    best = None
    for k in range(4):
        signs = [1 if k == 0 or n in (0, k) else -1 for n in range(4)]
        total = Matrix.zeros(2)
        for m in range(4):
            for n in range(4):
                total = total + (_PAULI[m] @ _PAULI[n]) * (L[m, n] * signs[n])
        size = abs(det(total))
        if best is None or size > best[0]:
            best = size, total, k
    _, A, k = best
    A = A / sqrt(det(A))
    if k:
        A = A @ _PAULI[k] * I                  # undo the half turn -i s_k
    trace = A.trace()
    small = Num(10) ** (25 - Num.precision)
    return -A if trace.real < -small or abs(trace.real) <= small and trace.imag < -small else A
