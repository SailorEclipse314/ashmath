"""The Schur form, by the QR algorithm."""

from ..core.num import Num
from ..core.functions import sqrt
from ..core.matrix import Matrix, _mat_mul, _square
from .row_reduction import _round_all
from .linear_maps import _matrix_of

__all__ = ["schur"]


def schur(A):
    """Schur decomposition: write a square matrix as ``A = Q T Q^H``.

    Parameters
    ----------
    A : Matrix or list
        The matrix.

    Returns
    -------
    (Matrix, Matrix)
        Q is unitary, and T is upper triangular with the eigenvalues of A on its diagonal. Both
        are real if A and its eigenvalues are.

    Raises
    ------
    ValueError
        If the matrix isn't square.

    See Also
    --------
    diagonalize, jordan_form : Go further, but don't work as well with rounded numbers.

    Notes
    -----
    Every square matrix has one, also if it can't be diagonalized. Q^H is the conjugate transpose of
    Q.

    Examples
    --------
    >>> Q, T = schur(Matrix([[4, 1], [-1, 2]]))
    >>> Q
    Matrix([[ 0.70710678118654752440084436210484903928483593768847, 0.70710678118654752440084436210484903928483593768847],
            [-0.70710678118654752440084436210484903928483593768847, 0.70710678118654752440084436210484903928483593768847]])
    >>> T
    Matrix([[3, 2],
            [0, 3]])
    """
    A = _matrix_of(A)
    n = _square(A, "schur")
    rows = [list(r) for r in A.entries]
    old = Num.precision
    Num.precision = old + 20 + n // 2
    try:
        Q, T = _schur_rows(rows)
        # An eigenvalue that is there k times comes out with 1/k of the digits.
        k = _largest_cluster([T[i][i] for i in range(n)], _size(rows), Num.precision - 15)
        if k > 1:
            Num.precision = k * (old + 15) + 20 + n // 2
            Q, T = _schur_rows(rows)
        if not all(c.is_real() for r in Q for c in r) and all(c.is_real() for r in rows for c in r):
            # Rounded entries in A can also make real eigenvalues a little complex.
            for digits, dropped in ((old, Num.precision - 10), (old - 2, old - 2)):
                small = _size(rows) * Num(10) ** -digits
                found = all(abs(T[i][i].imag) <= small for i in range(n)) and _schur_rows(rows, dropped)
                if found:
                    Q, T = found
                    break
        _turn_columns(Q, T)
    finally:
        Num.precision = old
    return _round_all(Matrix(Q)), _round_all(Matrix(T))


def _size(rows):
    return max(abs(c) for r in rows for c in r)


def _largest_cluster(values, size, digits):
    """The largest k for which some k values are as close together as
    rounding errors could put a single one that is there k times."""
    for k in range(len(values), 1, -1):
        near = size * 10 * Num(10) ** -(Num(digits) / k)
        if any(sum(abs(v - w) <= near for w in values) >= k for v in values):
            return k
    return 1


def _turn_columns(Q, T):
    """Multiply the columns of Q by numbers of size 1 that make a large entry
    of each positive, and change T to match."""
    n = len(Q)
    for j in range(n):
        sizes = [abs(Q[i][j]) for i in range(n)]
        big = max(sizes)
        i = next(i for i in range(n) if 2 * sizes[i] >= big)
        turn = Q[i][j].conjugate() / sizes[i]
        if turn == 1:
            continue
        back = turn.conjugate()
        for row in Q:
            row[j] = row[j] * turn
        for i in range(j):
            T[i][j] = T[i][j] * turn
        for l in range(j + 1, n):
            T[j][l] = back * T[j][l]


def _schur_rows(rows, real_digits=None):
    """(Q, T) as lists of rows, at the current precision. With real_digits,
    everything stays real, and only that many digits have to be right. That
    needs real eigenvalues; None if it doesn't work."""
    n = len(rows)
    T, Q = _hessenberg(rows)
    small = _size(rows) * Num(10) ** -(real_digits or Num.precision)
    hi, steps = n - 1, 0
    while hi > 0:
        lo = hi                                  # T[lo:hi+1] is the part to work on
        while lo and abs(T[lo][lo - 1]) > small:
            lo -= 1
        if lo:
            T[lo][lo - 1] = Num(0)
        if lo == hi:
            hi, steps = hi - 1, 0
            continue
        steps += 1
        if steps > 30 + 3 * Num.precision:
            if real_digits:
                return None
            raise ArithmeticError("couldn't find the Schur form")
        if steps % 10:
            shift = _shift(T[hi - 1][hi - 1], T[hi - 1][hi], T[hi][hi - 1], T[hi][hi])
            if real_digits:
                shift = shift.real
        else:                                    # get out of a cycle
            shift = T[hi][hi] + abs(T[hi][hi - 1])
        _qr_step(T, Q, lo, hi, shift)
    return Q, T


def _shift(a, b, c, d):
    """The eigenvalue of [[a, b], [c, d]] closest to d."""
    half, bc = (a - d) / 2, b * c
    root = sqrt(half * half + bc)
    plus, minus = half + root, half - root
    larger = plus if abs(plus) >= abs(minus) else minus
    return d - bc / larger if larger else d


def _qr_step(T, Q, lo, hi, shift):
    """One step of the QR algorithm on rows and columns lo to hi of T:
    T - shift = U R becomes R U + shift, and Q becomes Q U."""
    n = len(T)
    for i in range(lo, hi + 1):
        T[i][i] = T[i][i] - shift
    turns = []
    for k in range(lo, hi):
        top, low = T[k], T[k + 1]
        a, b = top[k], low[k]
        size = sqrt((a * a.conjugate() + b * b.conjugate()).real)
        if not size:
            turns.append(None)
            continue
        c, s = a / size, b / size
        c_, s_ = c.conjugate(), s.conjugate()
        turns.append((c, s, c_, s_))
        top[k], low[k] = size, Num(0)
        for j in range(k + 1, n):
            x, y = top[j], low[j]
            top[j], low[j] = c_ * x + s_ * y, c * y - s * x
    for k, turn in zip(range(lo, hi), turns):
        if turn is None:
            continue
        c, s, c_, s_ = turn
        for row in T[:k + 2] + Q:
            x, y = row[k], row[k + 1]
            row[k], row[k + 1] = x * c + y * s, y * c_ - x * s_
    for i in range(lo, hi + 1):
        T[i][i] = T[i][i] + shift


def _hessenberg(rows):
    """(H, Q) with A = Q H Q**H and H zero below the diagonal under the main one."""
    n = len(rows)
    H = [list(r) for r in rows]
    Q = [[Num(1) if i == j else Num(0) for j in range(n)] for i in range(n)]
    for k in range(n - 2):
        if not any(H[i][k] for i in range(k + 2, n)):
            continue
        v = [H[i][k] for i in range(k + 1, n)]
        size = sqrt(sum(((c * c.conjugate()).real for c in v), Num(0)))
        phase = v[0] / abs(v[0]) if v[0] else Num(1)
        v[0] = v[0] + phase * size
        v_ = [c.conjugate() for c in v]
        half = sum(((c * d).real for c, d in zip(v, v_)), Num(0)) / 2
        # H becomes P H P and Q becomes Q P, where P = I - v v**H / half
        f = _mat_mul([v_], H[k + 1:])[0]
        for c, row in zip(v, H[k + 1:]):
            c = c / half
            row[:] = [x - c * y for x, y in zip(row, f)]
        for M in (H, Q):
            f = _mat_mul([row[k + 1:] for row in M], [[c] for c in v])
            for row, (c,) in zip(M, f):
                c = c / half
                row[k + 1:] = [x - c * y for x, y in zip(row[k + 1:], v_)]
        for i in range(k + 2, n):
            H[i][k] = Num(0)
    return H, Q
