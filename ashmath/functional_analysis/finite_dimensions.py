"""R^n with other norms, the theorem of Hahn and Banach, and convex sets.

For norms whose unit ball is a polytope, all of this is linear programming, so there is a small exact simplex method.
"""

from ..calculus.series import inf
from ..core.functions import sqrt
from ..core.matrix import inverse, Matrix, solve
from ..core.num import Num
from ..core.vector import Vector
from ..measure_theory.integrating import _all_with_more_digits, _more_digits, _real
from .spaces import _conjugate_exponent, _exponent, NormedSpace

__all__ = ["FiniteNormedSpace", "hahn_banach_extension", "minkowski_functional", "separating_hyperplane", "extreme_points"]


def _linear_program(cost, rows, right):
    """The x of numbers from 0 on with rows*x = right and the smallest cost*x, as (cost, x). None if there is no such
    x. The simplex method in two phases, with Bland's rule so that it always ends."""
    m, n = len(rows), len(cost)
    tiny = Num(10) ** (15 - Num.precision)
    table = []
    for i, (row, b) in enumerate(zip(rows, right)):
        s = -1 if b < 0 else 1
        table.append([s * c for c in row] + [Num(int(i == j)) for j in range(m)] + [s * b])
    held = list(range(n, n + m))

    def improve(prices, allowed):
        """Walk to the best corner. The last row has the savings."""
        last = list(prices) + [Num(0)]
        for i, h in enumerate(held):
            if last[h]:
                k = last[h]
                last = [a - k * b for a, b in zip(last, table[i])]
        while True:
            j = next((j for j in range(allowed) if last[j] < -tiny), None)
            if j is None:
                return -last[-1]
            options = [(table[i][-1] / table[i][j], held[i], i) for i in range(m) if table[i][j] > tiny]
            if not options:
                raise ArithmeticError("this goes down without an end")
            low = min(o[0] for o in options)
            i = min((o for o in options if o[0] <= low + tiny), key=lambda o: o[1])[2]
            k = table[i][j]
            table[i] = [a / k for a in table[i]]
            for r in range(m):
                if r != i and table[r][j]:
                    k = table[r][j]
                    table[r] = [a - k * b for a, b in zip(table[r], table[i])]
            k = last[j]
            last = [a - k * b for a, b in zip(last, table[i])]
            held[i] = j
    if improve([Num(0)] * n + [Num(1)] * m, n + m) > tiny * 1000:
        return None
    for i, h in enumerate(held):                          # swap out the helpers that are still there, at 0
        if h >= n:
            j = next((j for j in range(n) if abs(table[i][j]) > tiny), None)
            if j is not None:
                k = table[i][j]
                table[i] = [a / k for a in table[i]]
                for r in range(m):
                    if r != i:
                        k = table[r][j]
                        table[r] = [a - k * b for a, b in zip(table[r], table[i])]
                held[i] = j
    best = improve(list(cost) + [Num(0)] * m, n)
    x = [Num(0)] * n
    for i, h in enumerate(held):
        if h < n:
            x[h] = table[i][-1]
    return best, x


def _vector(v):
    v = v if isinstance(v, Vector) else Vector(v)
    if any(not c.is_real() for c in v):
        raise ValueError("this only works for real vectors")
    return v


@_all_with_more_digits
class FiniteNormedSpace(NormedSpace):
    """R^n with any norm.

    Parameters
    ----------
    norm : number, inf, Matrix or list
        p for the p-norm, a positive definite matrix G for ``sqrt(x . (G x))``, or a list of points whose convex hull,
        together with the opposite points, is the unit ball.
    n : int, optional
        The dimension. It's only needed for the p-norm.

    Raises
    ------
    ValueError
        If this isn't a norm.

    See Also
    --------
    norm : The usual norms of vectors and matrices.
    minkowski_functional : The norm of a convex set.
    hahn_banach_extension : Functionals that don't get larger.
    operator_norm : The norm of a matrix between two such spaces.

    Examples
    --------
    >>> X = FiniteNormedSpace(1, 2)
    >>> X.norm(Vector(3, -4)), X.dual_norm(Vector(3, -4)), X.dual()
    (Num('7'), Num('4'), <R^2 with the inf-norm>)
    >>> X.norming_functional(Vector(3, -4))
    Vector(1, -1)

    A hexagon as the unit ball:

    >>> H = FiniteNormedSpace([(1, 0), (1, 1), (0, 1)])
    >>> H.norm(Vector(2, 1)), H.norm(Vector(2, -1)), H.dual_norm(Vector(2, 1))
    (Num('2'), Num('3'), Num('3'))
    """

    _is_reflexive = True
    _is_separable = True

    def __init__(self, norm=2, n=None):
        self._p = self._G = self._corners = None
        if isinstance(norm, Matrix):
            if not norm.is_symmetric() or not norm.is_positive_definite():
                raise ValueError("the matrix must be symmetric and positive definite")
            self._G, self.n, self._is_hilbert = norm, norm.shape[0], True
            self.name = f"R^{self.n} with the norm of a matrix"
        elif isinstance(norm, (list, tuple)):
            self._corners = [_vector(v) for v in norm]
            self.n = len(self._corners[0])
            if any(len(v) != self.n for v in self._corners) or Matrix([list(v) for v in self._corners]).rank() < self.n:
                raise ValueError("the points must have the same number of coordinates and not lie on a plane through 0")
            self.name = f"R^{self.n} with a polytope as the unit ball"
        else:
            self._p = _exponent(norm)
            if self._p is not inf and self._p < 1:
                raise ValueError("this isn't a norm for p below 1")
            if not isinstance(n, int) or n < 1:
                raise ValueError("this needs the dimension, like FiniteNormedSpace(1, 3)")
            self.n, self._is_hilbert = n, self._p is not inf and self._p == 2
            self.name = f"R^{n} with the {self._p}-norm"

    def _fits(self, x):
        x = x if isinstance(x, Vector) else Vector(x)
        if len(x) != self.n:
            raise ValueError(f"this needs vectors with {self.n} numbers")
        return x

    def norm(self, x):
        """The size of x."""
        x = self._fits(x)
        if self._p is not None:
            return _p_norm(x, self._p)
        if self._G is not None:
            return sqrt(sum((a.conjugate() * b for a, b in zip(x, self._G @ x)), Num(0)).real)
        return _gauge(_vector(x), self._corners + [-v for v in self._corners])[0]

    def dual_norm(self, y):
        """The largest y . x for x with norm 1: the size of y as a functional."""
        y = self._fits(y)
        if self._p is not None:
            return _p_norm(y, _conjugate_exponent(self._p))
        if self._G is not None:
            return FiniteNormedSpace(inverse(self._G)).norm(y)
        return max(abs(y.dot(v)) for v in self._corners)

    def dual(self):
        """The space of functionals, with their norm."""
        if self._p is not None:
            return FiniteNormedSpace(_conjugate_exponent(self._p), self.n)
        if self._G is not None:
            return FiniteNormedSpace(inverse(self._G))
        return NormedSpace(self.dual_norm, f"R^{self.n} with the dual norm")

    def norming_functional(self, x):
        """A y with dual_norm(y) = 1 and y . x = norm(x). By Hahn and Banach there always is one."""
        x = _vector(self._fits(x))
        size = self.norm(x)
        if not size:
            raise ValueError("this needs a vector that isn't 0")
        if self._G is not None:
            return (self._G @ x) / size
        if self._p is None:
            return Vector(_gauge(x, self._corners + [-v for v in self._corners])[1])
        if self._p is inf:
            k = max(range(self.n), key=lambda k: abs(x[k]))
            return Vector([_sign(x[k]) if i == k else 0 for i in range(self.n)])
        return Vector([_sign(c) * abs(c / size) ** (self._p - 1) if c else Num(0) for c in x])

    def is_strictly_convex(self):
        """Has the unit sphere no straight pieces? Then the closest point of a convex set is the only one."""
        return self.n == 1 or self._G is not None or self._p is not None and self._p is not inf and self._p > 1

    def distance_to_euclidean(self):
        """The Banach-Mazur distance to the ordinary R^n: how much the unit ball must be stretched to have an ellipsoid between
        it and the ball. It is known for the p-norms, as ``n**|1/p - 1/2|``."""
        if self._G is not None:
            return Num(1)
        if self._p is None:
            raise ValueError("this is only known for the p-norms")
        return Num(self.n) ** abs((Num(0) if self._p is inf else 1 / self._p) - Num(1) / 2)


def _sign(c):
    return Num(1) if c > 0 else Num(-1) if c < 0 else Num(0)


def _p_norm(x, p):
    sizes = [abs(c) for c in x]
    if p is inf:
        return max(sizes)
    if p == 1:
        return sum(sizes, Num(0))
    if p == 2:
        return sqrt(sum((s * s for s in sizes), Num(0)))
    return sum((s ** p for s in sizes), Num(0)) ** (1 / p)


def _gauge(x, corners):
    """(the smallest t with x in t times the hull of 0 and the corners, a y with y . x = t and y . v <= 1 for all corners)."""
    n = len(x)
    found = _linear_program([Num(1)] * len(corners), [[v[i] for v in corners] for i in range(n)], list(x))
    if found is None:
        return inf, None
    # The other side of the same problem gives y: the largest y . x with y . v <= 1, y = a - b.
    m = len(corners)
    rows = [list(v) + [-c for c in v] + [Num(int(i == j)) for j in range(m)] for i, v in enumerate(corners)]
    y = _linear_program([-c for c in x] + list(x) + [Num(0)] * m, rows, [Num(1)] * m)[1]
    return found[0], [y[i] - y[n + i] for i in range(n)]


@_more_digits
def minkowski_functional(points, x):
    """The Minkowski functional of a convex set, also called its gauge: how much the set must grow to reach x.

    Parameters
    ----------
    points : list
        The set is the convex hull of these points and 0.
    x : Vector, tuple or list
        Where to work it out.

    Returns
    -------
    Num or inf
        The smallest t from 0 on with x in t times the set. It's inf if there is none.

    See Also
    --------
    FiniteNormedSpace : If the set is the same on both sides of 0, this is a norm.
    convex_hull : The hull as a polygon.

    Examples
    --------
    >>> triangle = [(2, 0), (0, 1), (-1, -1)]
    >>> minkowski_functional(triangle, (1, 0)), minkowski_functional(triangle, (-1, 0))
    (Num('0.5'), Num('2'))
    """
    points, x = [_vector(p) for p in points], _vector(x)
    if not points or any(len(p) != len(x) for p in points):
        raise ValueError("this needs points with as many coordinates as x")
    return _gauge(x, points)[0]


@_more_digits
def hahn_banach_extension(vectors, values, norm=2):
    """Extend a linear functional from a subspace to the whole space without making it larger.

    Parameters
    ----------
    vectors : list
        Vectors that span the subspace of R^n, and don't depend on each other.
    values : list
        The value of the functional for each of them.
    norm : 1, 2, inf or FiniteNormedSpace, optional
        The norm of the space.

    Returns
    -------
    (Vector, Num)
        The y with ``y . v`` = value for each vector, and its size as a functional, which is that on the subspace. There can be
        other extensions of the same size.

    Raises
    ------
    ValueError
        If the vectors depend on each other, or the norm is another one.

    See Also
    --------
    FiniteNormedSpace.norming_functional : From a line.
    separating_hyperplane : The geometric form of the same theorem.

    Examples
    --------
    >>> hahn_banach_extension([(1, 1, 0)], [2], norm=1)
    (Vector(1, 1, -1), Num('1'))
    >>> hahn_banach_extension([(1, 1, 0)], [2], norm=2)
    (Vector(1, 1, 0), Num('1.4142135623730950488016887242096980785696718753769'))
    >>> hahn_banach_extension([(1, 1, 0)], [2], norm=inf)
    (Vector(2, 0, 0), Num('2'))
    """
    vectors, values = [_vector(v) for v in vectors], [_real(c, "a value") for c in values]
    if not vectors or len(vectors) != len(values):
        raise ValueError("this needs one value for each vector")
    n, k = len(vectors[0]), len(vectors)
    X = norm if isinstance(norm, FiniteNormedSpace) else FiniteNormedSpace(norm, n)
    if X.n != n or any(len(v) != n for v in vectors):
        raise ValueError("the vectors must have as many numbers as the dimension of the space")
    A = Matrix([list(v) for v in vectors])
    if A.rank() < k:
        raise ValueError("these vectors depend on each other")
    if X._is_hilbert:                                      # y = H A^T c, with H the inverse of the matrix of the norm
        AH = A if X._G is None else A @ inverse(X._G)
        y = AH.T @ solve(AH @ A.T, Vector(values))
        return y, X.dual_norm(y)
    if X._p is inf:                                       # the smallest sum of sizes
        _, z = _linear_program([Num(1)] * (2 * n), [list(v) + [-c for c in v] for v in vectors], values)
        y = Vector([z[i] - z[n + i] for i in range(n)])
        return y, X.dual_norm(y)
    corners = X._corners if X._corners is not None else \
        [Vector([int(i == j) for i in range(n)]) for j in range(n)] if X._p == 1 else None
    if corners is None:
        raise ValueError("this works for the norms 1, 2 and inf, those of a matrix, and those with a polytope as unit ball")
    # The smallest t with |y . v| <= t for all corners v: unknowns y = a - b, t, and the room that is left.
    m, rows, right = 2 * len(corners), [], []
    for i, v in enumerate(corners + [-v for v in corners]):
        rows.append(list(v) + [-c for c in v] + [Num(-1)] + [Num(int(i == j)) for j in range(m)])
        right.append(Num(0))
    for v, value in zip(vectors, values):
        rows.append(list(v) + [-c for c in v] + [Num(0)] * (m + 1))
        right.append(value)
    _, z = _linear_program([Num(0)] * (2 * n) + [Num(1)] + [Num(0)] * m, rows, right)
    y = Vector([z[i] - z[n + i] for i in range(n)])
    return y, X.dual_norm(y)


@_more_digits
def separating_hyperplane(first, second):
    """A plane between two convex sets, by the theorem of Hahn and Banach.

    Parameters
    ----------
    first, second : list
        The points whose convex hulls are the two sets.

    Returns
    -------
    (Vector, Num) or None
        A direction c and a number d with ``c . x > d`` for all x in the first set, and ``c . x < d`` in the second. None if the
        two sets touch.

    See Also
    --------
    hahn_banach_extension : The same theorem for functionals.
    convex_hull : The hull of points in the plane.

    Examples
    --------
    >>> separating_hyperplane([(2, 0), (3, 1)], [(0, 0), (0, 1), (-1, 5)])
    (Vector(1, 0), Num('1'))
    >>> separating_hyperplane([(0, 0), (2, 2)], [(0, 2), (2, 0)]) is None
    True
    """
    first, second = [_vector(p) for p in first], [_vector(p) for p in second]
    if not first or not second or len({len(p) for p in first + second}) != 1:
        raise ValueError("both sets need points, all with the same number of coordinates")
    n, m = len(first[0]), len(first) + len(second)
    # The largest t with c . p >= d + t, c . q <= d - t and -1 <= c_i <= 1. Unknowns: c + 1, d = d1 - d2, t, and room.
    rows, right = [], []
    for i, (p, s) in enumerate([(p, 1) for p in first] + [(q, -1) for q in second]):
        rows.append([s * a for a in p] + [Num(-s), Num(s), Num(-1)] + [Num(-int(i == j)) for j in range(m + n)])
        right.append(sum((s * a for a in p), Num(0)))
    for i in range(n):
        rows.append([Num(int(i == j)) for j in range(n)] + [Num(0)] * 3 + [Num(int(m + i == j)) for j in range(m + n)])
        right.append(Num(2))
    best, x = _linear_program([Num(0)] * (n + 2) + [Num(-1)] + [Num(0)] * (m + n), rows, right)
    if -best <= Num(10) ** (25 - Num.precision):
        return None
    return Vector([c - 1 for c in x[:n]]), x[n] - x[n + 1]


@_more_digits
def extreme_points(points):
    """The corners of a convex hull: the points that aren't between others.

    By the theorem of Krein and Milman, a convex set that is closed and bounded is the hull of its extreme points.

    Parameters
    ----------
    points : list
        Points with any number of coordinates.

    Returns
    -------
    list of Vector
        Those that aren't in the hull of the others.

    See Also
    --------
    convex_hull : For the plane, in order around it.

    Examples
    --------
    >>> extreme_points([(0, 0), (2, 0), (0, 2), (1, 1), (0.5, 0.5)])
    [Vector(0, 0), Vector(2, 0), Vector(0, 2)]
    """
    points = [_vector(p) for p in points]
    left = [p for k, p in enumerate(points) if p not in points[:k]]
    for p in list(left):
        others = [q for q in left if q is not p]
        if others and _linear_program([Num(0)] * len(others), [[q[i] for q in others] for i in range(len(p))] +
                                      [[Num(1)] * len(others)], list(p) + [Num(1)]) is not None:
            left = others
    return left
