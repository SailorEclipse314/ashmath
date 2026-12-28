"""Points that stay where they are, and what happens near them."""

from ..calculus.float_code import _slopes_of
from ..core.expressions import _evaluate
from ..core.matrix import Matrix, solve
from ..core.num import Num
from ..core.precision import _round_to
from ..core.vector import Vector
from ..linear_algebra.eigen import eigenvalues, eigenvectors

__all__ = ["FixedPoint"]


class FixedPoint:
    """A point where a system rests, or that a map leaves where it is.

    Parameters
    ----------
    x : Num or Vector
        Where it is.
    matrix : Matrix
        The first derivatives there.
    kind : str
        See Notes.
    stable : bool or None
        Does what starts close to it come back? None if the derivatives don't tell.

    See Also
    --------
    DynamicalSystem.fixed_points, IteratedMap.fixed_points : Find them.

    Notes
    -----
    For a system of differential equations, the kinds are "stable node", "unstable node", "stable spiral", "unstable spiral", "saddle",
    "center", "half-stable" and "undecided". What counts are the signs of the real parts of the eigenvalues.

    For a map they are "stable", "unstable", "saddle", "elliptic", "half-stable" and "undecided". There it counts if the eigenvalues are
    smaller or larger than 1 in size.

    If an eigenvalue lies right between, the next derivatives decide: this looks at up to three of them, for one variable or one pair of complex
    eigenvalues. A "center" and an "elliptic" point turn around it with no decision after that. Then .stable is None.

    Examples
    --------
    >>> system = DynamicalSystem(lambda x, y: [y, -sin(x) - y/2])
    >>> point = system.fixed_point(0, 0)
    >>> point
    <stable spiral at (0, 0)>
    >>> point.stable, point.eigenvalues[0].real
    (True, Num('-0.25'))
    """

    def __init__(self, x, matrix, kind, stable):
        self.x, self.matrix, self.kind, self.stable = x, matrix, kind, stable

    @property
    def eigenvalues(self):
        """The eigenvalues of the first derivatives there."""
        return eigenvalues(self.matrix)

    @property
    def eigenvectors(self):
        """Their directions, as pairs (eigenvalue, Vector)."""
        return [(value, v) for value, _, vectors in eigenvectors(self.matrix) for v in vectors]

    def __repr__(self):
        return f"<{self.kind} at {_place_text(self.x)}>"


def _place_text(x):
    def short(v):
        text = str(v)
        return text if len(text) <= 12 else f"{v:.6}"
    return f"({', '.join(map(short, x))})" if isinstance(x, Vector) else short(x)


class _Bends:
    """The derivatives up to the third of some formulas, for directions."""

    def __init__(self, trees, n):
        self.trees, self.n = trees, n
        self.first = _slopes_of(trees, n)
        self._second = self._third = None

    def second(self):
        if self._second is None:
            self._second = [_slopes_of(row, self.n) for row in self.first]
        return self._second

    def third(self):
        if self._third is None:
            self._third = [[_slopes_of(row, self.n) for row in M] for M in self.second()]
        return self._third

    def matrix(self, x):
        memo = {}
        return [[Num(_evaluate(t, x, memo)) for t in row] for row in self.first]

    def at(self, x):
        """(B, C): functions of directions for the second and third derivatives at x."""
        n, memo = range(self.n), {}

        def numbers(t):
            return [numbers(s) for s in t] if isinstance(t, list) else Num(_evaluate(t, x, memo))
        second, third = numbers(self.second()), numbers(self.third())

        def B(u, v):
            return [sum((M[i][j] * u[i] * v[j] for i in n for j in n if M[i][j]), Num(0)) for M in second]

        def C(u, v, w):
            return [sum((T[i][j][k] * u[i] * v[j] * w[k] for i in n for j in n for k in n if T[i][j][k]), Num(0)) for T in third]
        return B, C


def _null_vector(rows, small):
    """A vector v with rows v = 0, for a square matrix that has one: the last one left after elimination with full pivoting."""
    n = len(rows)
    A, order = [list(r) for r in rows], list(range(n))
    size = max([abs(v) for r in A for v in r] + [Num(0)])
    k = 0
    while k < n - 1:
        i, j = max(((i, j) for i in range(k, n) for j in range(k, n)), key=lambda p: abs(A[p[0]][p[1]]))
        if abs(A[i][j]) <= small * size:
            break
        A[k], A[i] = A[i], A[k]
        for r in A:
            r[k], r[j] = r[j], r[k]
        order[k], order[j] = order[j], order[k]
        for i in range(k + 1, n):
            f = A[i][k] / A[k][k]
            A[i] = [a - f * b for a, b in zip(A[i], A[k])]
        k += 1
    v = [Num(0)] * n
    v[k] = Num(1)
    for i in range(k - 1, -1, -1):
        v[i] = -sum((A[i][j] * v[j] for j in range(i + 1, n)), Num(0)) / A[i][i]
    out = [Num(0)] * n
    for i, j in enumerate(order):
        out[j] = v[i]
    length = sum((abs(c) ** 2 for c in out), Num(0)).sqrt()
    return [c / length for c in out]


def _paired(p, q):
    """The sum of conjugate(p) times q."""
    return sum((a.conjugate() * b for a, b in zip(p, q)), Num(0))


def _pair_of_vectors(J, value, small):
    """(q, p) with J q = value q, p a left eigenvector, and p q = 1."""
    n = range(len(J))
    q = _null_vector([[J[i][j] - (value if i == j else 0) for j in n] for i in n], small)
    p = _null_vector([[J[j][i] - (value.conjugate() if i == j else 0) for j in n] for i in n], small)
    c = _paired(p, q)
    if abs(c) <= small:
        raise ZeroDivisionError("the eigenvalue counts double")
    return q, [v / c.conjugate() for v in p]


def _solved_with(J, shift, right):
    """(shift - J)^-1 right"""
    n = range(len(J))
    return list(solve(Matrix([[(shift if i == j else 0) - J[i][j] for j in n] for i in n]), Vector(right)))


def _hopf_number(bends, x, J, omega, small):
    """The c in z' = i omega z + c z |z|^2, for the size of the vibration around a point with eigenvalues +- i omega."""
    value = Num(0, omega)
    q, p = _pair_of_vectors(J, value, small)
    B, C = bends.at(x)
    r = [v.conjugate() for v in q]
    zero = _solved_with(J, Num(0), B(q, r))
    twice = _solved_with(J, 2 * value, B(q, q))
    parts = [C(q, q, r), B(q, zero), B(r, twice)]
    return (_paired(p, parts[0]) + 2 * _paired(p, parts[1]) + _paired(p, parts[2])) / 2


def _turning_number(bends, x, J, value, small):
    """The c in z -> value z (1 + c |z|^2), for a map with the eigenvalues value and its conjugate, of size 1."""
    q, p = _pair_of_vectors(J, value, small)
    B, C = bends.at(x)
    r = [v.conjugate() for v in q]
    zero = _solved_with(J, Num(1), B(q, r))
    twice = _solved_with(J, value * value, B(q, q))
    parts = [C(q, q, r), B(q, zero), B(r, twice)]
    return value.conjugate() * (_paired(p, parts[0]) + 2 * _paired(p, parts[1]) + _paired(p, parts[2])) / 2


def _described(bends, x, one, p, is_map, at=None):
    """The FixedPoint at x, a list of Nums with p digits."""
    old = Num.precision
    try:
        Num.precision = p + 10
        small, n = Num(10) ** -(p // 2), len(x)
        J = bends.matrix(x)
        kind, stable = _map_kind(bends, x, J, small, n) if is_map else _flow_kind(bends, x, J, small, n)
    finally:
        Num.precision = old
    size = max([abs(v) for v in x] + [Num(1)])
    J = Matrix([[_round_to(v, max(abs(v), size * small), p) for v in row] for row in J])
    place = [_round_to(v, max(abs(v), size * small), p) for v in x]
    return FixedPoint(place[0] if one else Vector(place), J, kind, stable)


def _flow_kind(bends, x, J, small, n):
    values = eigenvalues(Matrix(J))
    size = max([abs(v) for v in values] + [Num("1e-6")])
    up = [v for v in values if v.real > small * size]
    down = [v for v in values if v.real < -small * size]
    between = [v for v in values if abs(v.real) <= small * size]
    turns = any(abs(v.imag) > small * size for v in values)
    if up and down:
        return "saddle", False
    if not between:
        return ("unstable " if up else "stable ") + ("spiral" if turns else "node"), not up
    if len(between) == 1 and n == 1:                   # x' = a x^2 or a x^3
        B, C = bends.at(x)
        a, b = B([1], [1])[0], C([1], [1], [1])[0]
        if abs(a) > small:
            return "half-stable", False
        if abs(b) > small:
            return ("unstable node" if b > 0 else "stable node"), b < 0
        return "undecided", None
    if len(between) == 2 and turns and abs(between[0].imag) > small * size:
        try:
            c = _hopf_number(bends, x, J, abs(between[0].imag), small).real
        except ZeroDivisionError:
            return "undecided", None
        if up:
            return "unstable spiral", False
        if abs(c) > small:
            return ("unstable spiral" if c > 0 else "stable spiral"), c < 0
        return ("center" if n == 2 else "undecided"), None
    return ("undecided", None) if not up else ("undecided", False)


def _map_kind(bends, x, J, small, n):
    values = eigenvalues(Matrix(J))
    out = [v for v in values if abs(v) > 1 + small]
    into = [v for v in values if abs(v) < 1 - small]
    between = [v for v in values if abs(abs(v) - 1) <= small]
    if out and into:
        return "saddle", False
    if not between:
        return ("unstable" if out else "stable"), not out
    if out:
        return "undecided", False
    if n == 1:
        B, C = bends.at(x)
        a, b = B([1], [1])[0] / 2, C([1], [1], [1])[0] / 6
        if values[0].real > 0:                         # x -> x + a x^2 + b x^3
            if abs(a) > small:
                return "half-stable", False
            c = b
        else:                                          # after two steps: x -> x - 2 (a^2 + b) x^3
            c = -(a * a + b)
        return ("undecided", None) if abs(c) <= small else ("unstable" if c > 0 else "stable", c < 0)
    if len(between) == 2 and abs(between[0].imag) > small:
        z = between[0]
        if min(abs(z ** k - 1) for k in (1, 2, 3, 4)) > small:
            c = _turning_number(bends, x, J, z, small).real
            if abs(c) > small:
                return ("unstable" if c > 0 else "stable"), c < 0
        return ("elliptic" if n == 2 else "undecided"), None
    return "undecided", None
