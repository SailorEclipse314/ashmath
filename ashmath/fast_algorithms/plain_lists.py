"""Small calculations with lists of floats or Nums, for the other files here."""

from ..core.float_functions import cos, pi, sin
from ..core.functions import sqrt
from ..core.matrix import _from_float, _to_float, Matrix
from ..core.num import Num
from ..core.precision import _whole_number
from ..core.vector import Vector
from ..transforms.fft import _roots, _transform

__all__ = []


def _root(x):
    return x ** 0.5 if isinstance(x, float) else sqrt(x)


def _dot(x, y, zero):
    """The sum of conjugate(x) times y."""
    return sum([a.conjugate() * b for a, b in zip(x, y)], zero)


def _length(x, zero):
    return _root(sum([abs(a) ** 2 for a in x], zero))


def _digits(precision, fast):
    """(precision, fast): floats if they are enough, unless you say otherwise."""
    precision = _whole_number(precision, "precision")
    if precision < 1:
        raise ValueError("precision must be 1 or more")
    if fast is None:
        fast = precision <= 12
    if fast and precision > 14:
        raise ValueError("floats only have 15 digits. Leave out fast=True for a precision of more than 14")
    return precision, bool(fast)


def _tolerance(precision, fast):
    return 10.0 ** -precision if fast else Num(10) ** -precision


def _numbers(v, n, fast, what="the vector"):
    v = [_to_float(x) if fast else Num(x) for x in v]
    if n is not None and len(v) != n:
        raise ValueError(f"{what} has {len(v)} parts, but it needs {n}")
    return v


def _out(x, fast):
    """A float or Num from inside, as a Num."""
    return _from_float(x) if fast else x + 0


def _out_vector(x, fast):
    return Vector([_out(v, fast) for v in x])


def _columns(A, fast):
    """The columns of a matrix, as lists."""
    if A.is_fast and fast:
        return [list(c) for c in zip(*A._floats.rows())]
    return [[_to_float(v) if fast else v for v in c] for c in zip(*A.entries)]


def _matrix(columns, fast):
    return Matrix([list(r) for r in zip(*columns)], fast=fast)


def _orthogonal(columns, zero):
    """(Q, R) with orthonormal columns Q and columns = Q R, where R has rows. A column that depends on those before it gives none in Q."""
    q, r = [], [[zero] * len(columns) for _ in columns]
    for j, c in enumerate(columns):
        size = _length(c, zero)
        for _ in range(2):                                # twice is enough
            for i, u in enumerate(q):
                k = _dot(u, c, zero)
                r[i][j] = r[i][j] + k
                c = [a - k * b for a, b in zip(c, u)]
        left = _length(c, zero)
        if size and left > size * (1e-14 if isinstance(zero, float) else Num(10) ** (3 - Num.precision)):
            r[len(q)][j] = left
            q.append([a / left for a in c])
    return q, r[:len(q)]


def _singular(columns, zero):
    """(U, s, V) with columns = U diag(s) V^H, by Jacobi's rotations. U and V are lists of columns, and s falls."""
    a, n = [list(c) for c in columns], len(columns)
    one = zero + 1
    v = [[one if i == j else zero for i in range(n)] for j in range(n)]
    tiny = 1e-15 if isinstance(zero, float) else Num(10) ** (2 - Num.precision)
    for _ in range(60):
        still = True
        for p in range(n - 1):
            for q in range(p + 1, n):
                x, y, w = _dot(a[p], a[p], zero).real, _dot(a[q], a[q], zero).real, _dot(a[p], a[q], zero)
                size = abs(w)
                if not size or size <= tiny * _root(x * y):
                    continue
                still = False
                turn = w / size                           # makes the product of the two real
                t = (y - x) / (2 * size)
                t = (1 if t >= 0 else -1) / (abs(t) + _root(1 + t * t))
                c = 1 / _root(1 + t * t)
                s = c * t
                for m in (a, v):
                    m[p], m[q] = [c * g - s * turn.conjugate() * h for g, h in zip(m[p], m[q])], [s * turn * g + c * h for g, h in zip(m[p], m[q])]
        if still:
            break
    sizes = [_length(c, zero) for c in a]
    order = sorted(range(n), key=lambda k: -sizes[k])
    return [[x / sizes[k] if sizes[k] else x for x in a[k]] for k in order], [sizes[k] for k in order], [v[k] for k in order]


def _enough(s, goal, zero):
    """How many singular values to keep, so that the root of the sum of the squares of the others is at most goal."""
    k, rest = len(s), zero
    while k and _root(rest + s[k - 1] ** 2) <= goal:
        rest = rest + s[k - 1] ** 2
        k -= 1
    return k


def _fourier(x, fast, back=False):
    """The discrete Fourier transform of a list whose length is a power of 2, or the same with +i and without dividing."""
    n = len(x)
    roots = [_turn(k / n) for k in range(n)] if fast else _roots(n)
    if back:
        roots = [r.conjugate() for r in roots]
    return _transform(x, roots)


def _turn(share):
    return cos(2 * pi * share) - 1j * sin(2 * pi * share)


def _power_of_2(n):
    """The first power of 2 that is at least n."""
    return 1 << max(0, (n - 1).bit_length())
