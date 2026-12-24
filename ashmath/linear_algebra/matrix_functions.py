"""Square roots, logarithms and fractional powers of matrices.

All of them work on the Schur form A = Q T Q**H, since f(A) = Q f(T) Q**H.
The square root of a triangular matrix can be found entry by entry. For the
logarithm, square roots are taken until the matrix is close to I, where a
series works well. Powers are A**t = e**(t ln A).

How many digits get lost on the way is hard to say beforehand, so everything
is worked out twice, the second time with more digits, until both agree.
"""

from ..core.num import Num
from ..core.integers import _digits
from ..core.functions import sqrt
from ..core.matrix import inverse, Matrix, _is_singular, _square
from .row_reduction import _null_basis, _round_all
from .linear_maps import _matrix_of
from .orthogonality import norm
from .decompositions import expm, qr
from .schur import _schur_rows, _size

__all__ = ["sqrtm", "logm", "powm"]


def sqrtm(A):
    """The principal square root of a matrix.

    Parameters
    ----------
    A : Matrix or list
        A square matrix.

    Returns
    -------
    Matrix
        The R with R @ R = A whose eigenvalues have a positive real part. If A has negative
        eigenvalues, R has positive multiples of i for those.

    Raises
    ------
    ValueError
        If the matrix isn't square, or has no such root.
    ArithmeticError
        If it loses too many digits, which can happen when eigenvalues are very close.

    See Also
    --------
    powm : Other powers.
    cholesky : Another kind of square root.

    Examples
    --------
    >>> sqrtm(Matrix([[5, 4], [4, 5]]))
    Matrix([[2, 1],
            [1, 2]])
    """
    return _function_of(A, "sqrtm", lambda T, digits: _root(T, digits), Num("0.5"))


def logm(A):
    """The principal logarithm of a matrix.

    Parameters
    ----------
    A : Matrix or list
        A square matrix that has an inverse.

    Returns
    -------
    Matrix
        The L with expm(L) = A whose eigenvalues have imaginary parts above -pi and up to pi.

    Raises
    ------
    ValueError
        If the matrix isn't square, or is singular.
    ArithmeticError
        If it loses too many digits, which can happen when eigenvalues are very close.

    See Also
    --------
    expm : The opposite.

    Examples
    --------
    >>> logm(Matrix([[1, 1], [0, 1]]))
    Matrix([[0, 1],
            [0, 0]])
    """
    return _function_of(A, "logm", _log)


def powm(A, t):
    """A square matrix to any power, whole or not.

    Parameters
    ----------
    A : Matrix or list
        The matrix.
    t : number
        The power, real or complex.

    Returns
    -------
    Matrix
        ``e**(t ln A)``. You can also write ``A ** t``.

    Raises
    ------
    ValueError
        If the matrix isn't square, or has no such root.
    ZeroDivisionError
        If the matrix is singular and t is negative.
    ArithmeticError
        If it loses too many digits, which can happen when eigenvalues are very close.

    See Also
    --------
    sqrtm : The power 1/2.
    expm : Takes the matrix as the power.

    Examples
    --------
    >>> powm(Matrix([[5, 4], [4, 5]]), Num(3) / 2)
    Matrix([[14, 13],
            [13, 14]])
    >>> powm(Matrix([[1, 1], [0, 1]]), Num(1) / 2)
    Matrix([[1, 0.5],
            [0,   1]])
    """
    A = _matrix_of(A, fast=None)
    _square(A, "powm")
    t = Num(t)
    if t.is_integer():
        return A ** int(t)
    if t == Num("0.5"):
        return sqrtm(A)
    return _function_of(A, "powm", lambda T, digits: expm(t * _log(T, digits)), t)


def _function_of(A, name, f, power=None):
    """f(A), where f takes a triangular matrix and the number of digits its
    eigenvalues can be trusted to. power is the t that f(x) = x**t has, or
    None for the logarithm: it decides what happens to an eigenvalue 0."""
    A = _matrix_of(A, fast=None)
    n = _square(A, name)
    old = Num.precision
    known = min(old, 15) if A.is_fast else old
    A = Matrix(A, fast=False)
    errors = _rounding_errors(A, known)
    exact = errors is None
    singular = _singular(A, errors)
    if singular and power is None:
        raise ValueError("the matrix is singular, so it has no logarithm")
    if singular and power.real <= 0:
        raise ZeroDivisionError("a singular matrix can't be raised to that power")

    def attempt():
        digits = Num.precision - 10 if exact else min(Num.precision - 10, known - 5)
        if not singular:
            return _on_schur_form(A, f, digits)
        # With the vectors y that have y**H A = 0 last in Q, Q**H A Q is
        # [[B, C], [0, 0]], and f of that is [[f(B), B**-1 f(B) C], [0, 0]].
        zeros = _null_basis(A.H, (_size(A.entries) or Num(1)) * Num(10) ** -digits)
        k = len(zeros)
        if k == 0:
            return None if exact else _on_schur_form(A, f, digits)
        if k == n:
            return Matrix.zeros(n)
        W = qr(Matrix.from_columns(*zeros))[0]
        last = Matrix([r[:k] for r in W.entries])
        first = Matrix([r[k:] for r in W.entries])
        B, C = first.H @ A @ first, first.H @ A @ last
        noise = _size(A.entries) * Num(10) ** -digits
        if _singular(B, [[noise] * (n - k)] * (n - k)):
            raise ValueError("the matrix has no such root: its eigenvalue 0 has too few "
                             "eigenvectors")
        F = _on_schur_form(B, f, digits)
        return first @ (F @ first.H + inverse(B) @ F @ C @ last.H)

    before = None
    try:
        Num.precision = old + 20 + n // 2
        for _ in range(9):
            result = attempt()
            if None not in (before, result):
                gap = _size((result - before).entries)
                if gap <= _size(result.entries) * Num(10) ** -(old + 3):
                    break
            before = result
            Num.precision += Num.precision // 2
        else:
            raise ArithmeticError(f"{name} lost too many digits")
    finally:
        Num.precision = old
    return _round_all(result)


def _rounding_errors(A, known):
    """How far off each entry of A can be: the ones that fill all known digits
    were probably rounded. None if no entry was, so A is exact."""
    unit = Num(10) ** -(known - 1)
    errors = [[abs(c) * unit if max(_digits(c._re[0]), _digits(c._im[0])) >= known - 2 else Num(0)
               for c in r] for r in A.entries]
    return errors if any(e for r in errors for e in r) else None


def _singular(A, errors):
    """Is A singular, or could it be when its entries have these errors?"""
    if errors is None:
        return _is_singular(A.entries)
    try:
        B = inverse(A)
    except ZeroDivisionError:
        return True
    # A + E = A (I + B E) is invertible if the eigenvalues of |B| |E| are below 1
    M = Matrix([[abs(c) for c in r] for r in B.entries]) @ Matrix(errors)
    return norm(M ** 16, "inf") >= 1


def _on_schur_form(A, f, digits):
    Q, T = _schur_rows(A.entries)
    Q = Matrix(Q)
    return Q @ f(Matrix(T), digits) @ Q.H


def _root(T, digits=None):
    """The square root of a triangular matrix. Without digits, no eigenvalue
    may be negative."""
    n = T.shape[0]
    values = [T[i, i] for i in range(n)]
    R = [[Num(0)] * n for _ in range(n)]
    for j in range(n):
        R[j][j] = sqrt(values[j])
        if digits and _just_below_the_cut(values[j], values, digits):
            R[j][j] = -R[j][j]
        for i in range(j - 1, -1, -1):
            total = sum((R[i][k] * R[k][j] for k in range(i + 1, j)), Num(0))
            top = T[i, j] - total
            R[i][j] = top / (R[i][i] + R[j][j]) if top else Num(0)
    return Matrix(R)


def _just_below_the_cut(z, values, digits):
    """Is z a negative number that rounding errors moved down a little? Then its
    root is the one with +i, as for the others at the same place. An
    eigenvalue that is there k times only has 1/k of the digits."""
    if z.real >= 0 or z.imag >= 0:
        return False
    for k in range(1, len(values) + 1):
        if digits < 8 * k:
            return False
        near = abs(z) * Num(10) ** -(Num(digits) / k)
        if -z.imag <= near and sum(abs(z - w) <= 4 * near for w in values) >= k:
            return True
    return False


def _log(T, digits):
    """The logarithm of an invertible triangular matrix."""
    one = Matrix.identity(T.shape[0])
    close = Num(2) ** -int(sqrt(Num.precision) / 2 + 2)
    T, count = _root(T, digits), 1
    while norm(T - one, "inf") > close:
        T, count = _root(T), count + 1
    # ln T = 2 (Y + Y**3 / 3 + Y**5 / 5 + ...)
    Y = (T - one) @ inverse(T + one)
    square, total, power, k = Y @ Y, Y, Y, 1
    small = _size(Y.entries) * Num(10) ** -Num.precision
    while _size(power.entries) > small:
        power, k = power @ square, k + 2
        total = total + power / k
    return total * 2 ** (count + 1)
