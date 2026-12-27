"""A few eigenvalues of a large sparse matrix, by the methods of Lanczos and Arnoldi."""

from ..core.matrix import _from_float, Matrix
from ..core.num import Num
from ..core.precision import _whole_number
from ..core.vector import Vector
from .iterative import _dot, _length, _plus
from .sparse import _as_sparse, _MoreDigits, _numbers, _times, _vector, SparseLU, SparseMatrix

__all__ = ["sparse_eigenvalues", "arnoldi"]


def _start(n, seed, fast):
    """A vector without any pattern, always the same one."""
    x = 12345 + 6789 * seed
    out = []
    for _ in range(n):
        x = (1103515245 * x + 12345) % 2**31
        out.append((x >> 8) % 20001 - 10000 or 1)
    return [float(v) if fast else Num(v) for v in out]


def _clean(w, vectors, zero):
    """w without its parts along orthonormal vectors, and those parts."""
    parts = [zero] * len(vectors)
    for _ in range(2):                                # twice, against rounding errors
        for i, v in enumerate(vectors):
            k = _dot(v, w, zero)
            parts[i] = parts[i] + k
            w = _plus(w, -k, v)
    return w, parts


def _three_diagonals(diag, side, zero, vectors):
    """Eigenvalues of a real symmetric matrix with three diagonals, largest absolute value first: (value, eigenvector), by the
    implicit QL method. Without vectors only the last part of each eigenvector is worked out."""
    n = len(diag)
    half = 0.5 if isinstance(zero, float) else Num("0.5")
    d, e = list(diag), list(side) + [zero]
    one = zero + 1
    Z = [[one if i == j else zero for j in range(n)] for i in (range(n) if vectors else [n - 1])]
    eps = 1e-16 if isinstance(zero, float) else Num(10)**(1 - Num.precision)
    for l in range(n):
        for _ in range(60 if isinstance(zero, float) else 60 + Num.precision):
            m = l
            while m < n - 1 and abs(e[m]) > eps * (abs(d[m]) + abs(d[m + 1])):
                m += 1
            if m == l:
                break
            g = (d[l + 1] - d[l]) / (2 * e[l])
            r = (g * g + 1)**half
            g = d[m] - d[l] + e[l] / (g + (r if g >= 0 else -r))
            s, c, p = one, one, zero
            for i in range(m - 1, l - 1, -1):
                f, b = s * e[i], c * e[i]
                r = (f * f + g * g)**half
                e[i + 1] = r
                if not r:
                    d[i + 1] = d[i + 1] - p
                    e[m] = zero
                    break
                s, c = f / r, g / r
                g = d[i + 1] - p
                r = (d[i] - g) * s + 2 * c * b
                p = s * r
                d[i + 1] = g + p
                g = c * r - b
                for row in Z:
                    f = row[i + 1]
                    row[i + 1] = s * row[i] + c * f
                    row[i] = c * row[i] - s * f
            else:
                d[l] = d[l] - p
                e[l], e[m] = g, zero
    order = sorted(range(n), key=lambda k: -abs(d[k]))
    return [(d[k], [row[k] for row in Z]) for k in order]


def _hermitian_run(apply, n, want, known, seed, zero, goal, most):
    """Up to `want` eigenvalues of largest size, with vectors, orthogonal to the known vectors."""
    v, _ = _clean(_start(n, seed, isinstance(zero, float)), known, zero)
    size = _length(v, zero)
    if n <= len(known) or not size:
        return []
    V, a, b = [[x / size for x in v]], [], []
    check = max(2 * want, 10)
    top = zero.real
    while True:
        w = apply(V[-1])
        before = _length(w, zero)
        top = max(top, before)
        w, parts = _clean(w, known + V, zero)
        a.append(parts[-1].real)
        far = _length(w, zero)
        ended = far <= top * goal / 100 or len(V) >= n - len(known)
        if ended or len(V) >= check:
            found = _three_diagonals(a, b, zero.real, False)[:want]
            if ended or len(V) >= most or all(far * abs(s[0]) <= goal * abs(v) for v, s in found) and len(found) == want:
                if not ended and len(V) >= most:
                    raise ArithmeticError(f"the eigenvalues didn't settle after {most} steps. Use near=, or a lower precision")
                break
            check = len(V) + max(5, len(V) // 4)
        b.append(far)
        V.append([x / far for x in w])
    out = []
    for v, s in _three_diagonals(a, b, zero.real, True)[:want]:
        x = [zero] * n
        for k, u in zip(s, V):
            x = _plus(x, k, u)
        size = _length(x, zero)
        out.append((v, [c / size for c in x]))
    return out


def _small_eigenvalues(H, fast):
    """The eigenvalues of a small matrix, largest first, and how large the last part of each eigenvector is."""
    from ..linear_algebra.eigen import eigenvalues
    n = len(H)
    values = [_native_number(v, fast) for v in eigenvalues(Matrix(H, fast=True if fast else None))]
    out = []
    for v in sorted(values, key=lambda v: -abs(v)):
        x = _null(H, v, fast)
        size = _length(x, 0.0 if fast else Num(0))
        out.append((v, [c / size for c in x]))
    return out[:n]


def _native_number(v, fast):
    v = Num(v)
    if not fast:
        return v
    return float(v) if v.is_real() else complex(v)


def _null(H, v, fast):
    """An eigenvector of a small matrix for an eigenvalue, by solving with something close to singular."""
    n = len(H)
    size = max(abs(c) for row in H for c in row) or 1
    nudge = size * (1e-13 if fast else Num(10)**(8 - Num.precision))
    rows = [[c - (v + nudge if i == j else 0) for j, c in enumerate(row)] for i, row in enumerate(H)]
    order = list(range(n))
    x = [1.0 if fast else Num(1)] * n
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(rows[i][k]))
        rows[k], rows[p] = rows[p], rows[k]
        order[k], order[p] = order[p], order[k]
        if not rows[k][k]:
            rows[k][k] = nudge
        for i in range(k + 1, n):
            f = rows[i][k] = rows[i][k] / rows[k][k]
            if f:
                rows[i][k + 1:] = [a - f * b for a, b in zip(rows[i][k + 1:], rows[k][k + 1:])]
    for _ in range(3):
        y = [x[i] for i in order]
        for i in range(n):
            y[i] = y[i] - sum([rows[i][j] * y[j] for j in range(i)], 0 * y[i])
        for i in range(n - 1, -1, -1):
            y[i] = (y[i] - sum([rows[i][j] * y[j] for j in range(i + 1, n)], 0 * y[i])) / rows[i][i]
        size = max(map(abs, y))
        x = [c / size for c in y]
    return x


def _arnoldi_steps(apply, V, H, steps, zero, tiny):
    """Go on to `steps` vectors. H gets a column for each. True if nothing new comes."""
    while len(H) < steps:
        w = apply(V[-1])
        before = _length(w, zero)
        w, parts = _clean(w, V, zero)
        far = _length(w, zero)
        H.append(parts + [far])
        if far <= before * tiny or len(V) == len(w):
            H[-1][-1] = 0 * far
            return True
        V.append([x / far for x in w])
    return False


def _square_part(H, zero):
    n = len(H)
    return [[H[j][i] if i < len(H[j]) else zero for j in range(n)] for i in range(n)]


def _general_run(apply, n, want, zero, goal, most):
    V, H = [], []
    v = _start(n, 0, isinstance(zero, float))
    size = _length(v, zero)
    V.append([x / size for x in v])
    tiny = 1e-14 if isinstance(zero, float) else Num(10)**(5 - Num.precision)
    check = min(n, max(3 * want, 12))
    while True:
        ended = _arnoldi_steps(apply, V, H, check, zero, tiny)
        found = _small_eigenvalues(_square_part(H, zero), isinstance(zero, float))
        if ended or all(H[-1][-1] * abs(s[-1]) <= goal * abs(v) for v, s in found[:want]):
            break
        if check >= most:
            raise ArithmeticError(f"the eigenvalues didn't settle after {most} steps. Use near=, or a lower precision")
        check = min(n, check + max(5, check // 4))
    out = []
    for v, s in found[:want]:
        x = [zero] * n
        for k, u in zip(s, V):
            x = _plus(x, k, u)
        size = _length(x, zero)
        out.append((v, [c / size for c in x]))
    return out


def sparse_eigenvalues(A, count=1, near=None, vectors=False, precision=15, steps=300):
    """The largest eigenvalues of a sparse matrix, or those closest to a number.

    Parameters
    ----------
    A : SparseMatrix, Matrix or list
        A square matrix.
    count : int, optional
        How many.
    near : number, optional
        Find those closest to this number, such as 0 for the smallest. This takes the matrix apart once, and then needs far
        fewer steps. Without it you get those with the largest absolute value.
    vectors : bool, optional
        Give the eigenvectors too.
    precision : int, optional
        How many digits. For fast matrices 12 is the most.
    steps : int, optional
        The most steps, each of which keeps a vector.

    Returns
    -------
    list
        The eigenvalues, or pairs (eigenvalue, eigenvector of length 1).

    Raises
    ------
    ArithmeticError
        If they didn't settle in time.
    ValueError
        If A isn't square, or there aren't so many.

    See Also
    --------
    eigenvalues : All of them, for ordinary matrices.
    lanczos, arnoldi : The methods behind it.

    Notes
    -----
    A Hermitian matrix gives each eigenvalue as often as it comes. For other matrices, one that comes more than once is given
    once, and there may then be fewer than count.

    Examples
    --------
    A drum made of a grid of 15 x 15 points. The second and third tone are equal:

    >>> A = SparseMatrix.grid_laplacian(15, 15)
    >>> [round(v, 10) for v in sparse_eigenvalues(A, 3, near=0)]
    [Num('0.0768588784'), Num('0.1906703742'), Num('0.1906703742')]
    >>> 4 - 4*cos(pi()/16) - sparse_eigenvalues(A, near=0)[0] < Num("1e-14")
    True
    """
    A = _as_sparse(A)
    if not A.is_square():
        raise ValueError("this needs a square matrix")
    n, fast = A.shape[0], A.is_fast
    count, steps = _whole_number(count, "count"), _whole_number(steps, "steps")
    if not 1 <= count <= n:
        raise ValueError(f"count must be from 1 to {n}")
    precision = _whole_number(precision, "precision")
    if precision < 1 or not fast and precision > Num.precision:
        raise ValueError("precision must be from 1 to Num.precision")
    if fast:
        precision = min(precision, 12)
    zero = 0.0 if fast else Num(0)
    hermitian = A.is_hermitian()
    with _MoreDigits(0 if fast else 10):
        goal = 10.0**-precision if fast else Num(10)**-precision
        if near is None:
            shift = zero

            def apply(x):
                return _times(A._rows, x, zero)
        else:
            shift = _native_number(near, fast)
            hermitian = hermitian and Num(near).is_real()
            moved = A - SparseMatrix.identity(n, fast) * near
            try:
                inside = SparseLU(moved)
            except ZeroDivisionError:              # it is an eigenvalue: go a tiny step aside
                nudge = (abs(shift) or A.norm("inf") or 1) * Num(10)**-(8 if fast else Num.precision // 2)
                shift = _native_number(Num(near) + nudge, fast)
                inside = SparseLU(A - SparseMatrix.identity(n, fast) * (Num(near) + nudge))
            apply = inside._solve
        if hermitian:
            found = []
            for seed in range(count + 5):          # one run finds each eigenvalue only once, so look again without those
                new = _hermitian_run(apply, n, count if not found else min(count, 2), [x for _, x in found], seed, zero, goal, steps)
                last = sorted((abs(v) for v, _ in found), reverse=True)[count - 1] if len(found) >= count else -1
                new = [(v, x) for v, x in new if abs(v) > last * (1 + goal)]
                if not new:
                    break
                found += new
            found.sort(key=lambda t: -abs(t[0]))
        else:
            found = _general_run(apply, n, count, zero, goal, steps)
        if near is not None:
            found = [(shift + 1 / v, x) for v, x in found if v]
        found = found[:count]
        out = []
        for v, x in found:
            v = _from_float(v) if fast else v
            size = abs(v) + A.norm("inf")
            tiny = size * Num(10)**(-12 if fast else -precision - 2)
            v = Num(v.real if abs(v.real) > tiny else 0, v.imag if abs(v.imag) > tiny else 0)
            out.append((v, x))
    out = [(v + 0, _vector(x, fast)) for v, x in out]
    return out if vectors else [v for v, _ in out]


def arnoldi(A, start, steps=None):
    """Orthonormal vectors for x, A x, ``A**2 x`` and so on, and what A does to them.

    Parameters
    ----------
    A : SparseMatrix, Matrix or list
        A square matrix.
    start : Vector or list
        The first vector.
    steps : int, optional
        How many vectors. It ends sooner when nothing new comes.

    Returns
    -------
    (Matrix, Matrix)
        H and Q, where the columns of Q are the vectors and H = Q.H @ A @ Q has zeros below the numbers just under its diagonal.

    Raises
    ------
    ValueError
        If A isn't square, or start is 0.

    See Also
    --------
    lanczos : For Hermitian matrices, where H has three diagonals.
    gmres, sparse_eigenvalues : Use it.

    Notes
    -----
    The eigenvalues of H come close to those of A at the edge first.

    Examples
    --------
    >>> A = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    >>> H, Q = arnoldi(A, [1, 0, 0])
    >>> H
    Matrix([[0, 0, 1],
            [1, 0, 0],
            [0, 1, 0]])
    >>> H, Q = arnoldi([[2, 1], [1, 2]], [1, 1])
    >>> H
    Matrix([[3]])
    """
    A = _as_sparse(A)
    if not A.is_square():
        raise ValueError("this needs a square matrix")
    n, fast = A.shape[0], A.is_fast
    steps = n if steps is None else min(_whole_number(steps, "steps"), n)
    if steps < 1:
        raise ValueError("steps must be 1 or more")
    zero, x = 0.0 if fast else Num(0), _numbers(start, n, fast, "start")
    with _MoreDigits(0 if fast else 10):
        size = _length(x, zero)
        if not size:
            raise ValueError("the first vector must not be 0")
        V, H = [[v / size for v in x]], []
        _arnoldi_steps(lambda v: _times(A._rows, v, zero), V, H, steps, zero, 1e-14 if fast else Num(10)**(15 - Num.precision))
    V, H = V[:len(H)], _square_part(H, zero)
    if fast:
        return Matrix(H, fast=True), Matrix(V, fast=True).T
    size = max((abs(c) for row in H for c in row), default=Num(0))

    def tidy(rows, size):
        tiny = size * Num(10)**-Num.precision
        return Matrix([[Num(c.real if abs(c.real) > tiny else 0, c.imag if abs(c.imag) > tiny else 0) + 0 for c in row] for row in rows])
    return tidy(H, size), tidy(V, Num(1)).T
