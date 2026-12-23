"""Multilinear algebra: exterior and symmetric powers, and products of vectors."""

from itertools import combinations, combinations_with_replacement, permutations

from ..core.num import Num
from ..core.matrix import Matrix
from ..core.vector import Vector
from ..linear_algebra.linear_maps import _matrix_of
from ..linear_algebra.row_reduction import _guarded, _round_all
from .tensor import _as_tensor, _indices, _sorted_sign, _wedged, Tensor, tensor_product

__all__ = ["exterior_power", "symmetric_power", "symmetric_product", "wedge_factors", "polarization"]


def _power_of(k):
    if isinstance(k, bool) or not isinstance(k, int) or k < 0:
        raise ValueError("the power must be a whole number, 0 or more")
    return k


def exterior_power(A, k):
    """The k-th exterior power of a matrix, also called its compound matrix: what A
    does to wedge products of k vectors. Its entries are the k by k minors of A.

        exterior_power(A, 1) == A
        exterior_power(A, n)[0, 0] == det(A)          # for an n by n matrix
        exterior_power(A * B, k) == exterior_power(A, k) * exterior_power(B, k)

    Rows and columns go through the choices of k different indices in order:
    (0, 1), (0, 2), (1, 2) for k = 2 in 3 dimensions. Its eigenvalues are the
    products of k different eigenvalues of A.
    """
    A, k = _matrix_of(A), _power_of(k)
    m, n = A.shape
    if k > min(m, n):
        raise ValueError(f"a {m} x {n} matrix has no minors of size {k}: that power is 0")
    zero = Num(0)
    minors = {((), ()): Num(1)}
    for size in range(1, k + 1):                       # each one by its first row
        smaller, minors = minors, {}
        for rows in combinations(range(m), size):
            for columns in combinations(range(n), size):
                total = zero
                for place, j in enumerate(columns):
                    a, rest = A[rows[0], j], smaller[rows[1:], columns[:place] + columns[place + 1:]]
                    total = total - a * rest if place % 2 else total + a * rest
                minors[rows, columns] = total
    return Matrix([[minors[rows, columns] for columns in combinations(range(n), k)]
                   for rows in combinations(range(m), k)])


def symmetric_power(A, k):
    """The k-th symmetric power of a matrix: what A does to products of k vectors
    whose order doesn't matter, such as the powers x**2, x*y, y**2.

        symmetric_power(A, 1) == A
        symmetric_power(A * B, k) == symmetric_power(A, k) * symmetric_power(B, k)

    Rows and columns go through the choices of k indices in order, where one may
    come back: (0, 0), (0, 1), (1, 1) for k = 2 in 2 dimensions. Column (0, 1)
    holds the numbers in front of x**2, x*y and y**2 in the product of
    A[0, 0]*x + A[1, 0]*y and A[0, 1]*x + A[1, 1]*y. Its eigenvalues are the
    products of k eigenvalues of A.
    """
    A, k = _matrix_of(A), _power_of(k)
    m, n = A.shape
    products = {(): {(): Num(1)}}                      # {columns: {rows: number}}
    for size in range(1, k + 1):
        smaller, products = products, {}
        for columns in combinations_with_replacement(range(n), size):
            out = {}
            for rows, c in smaller[columns[:-1]].items():
                for i in range(m):
                    key, term = tuple(sorted(rows + (i,))), c * A[i, columns[-1]]
                    out[key] = out[key] + term if key in out else term
            products[columns] = out
    columns = list(products.values())
    return Matrix([[c.get(rows, 0) for c in columns] for rows in combinations_with_replacement(range(m), k)])


def symmetric_product(*tensors):
    """The product of vectors, or symmetric tensors, whose order doesn't matter: the
    average of tensor_product over every order of the indices.

        symmetric_product(Vector(1, 0), Vector(0, 1))      # Tensor([[0, 0.5], [0.5, 0]])
        symmetric_product(v, v) == tensor_product(v, v)
    """
    return tensor_product(*tensors).symmetric()


def _wedge_of_tensors(tensors):
    """The wedge product of Vectors, antisymmetric Tensors and numbers."""
    parts, rank, size = {(): Num(1)}, 0, None
    for T in tensors:
        T = _as_tensor(T)
        if T.rank:
            if len(set(T.shape)) > 1 or size not in (None, T.shape[0]):
                raise ValueError("a wedge product needs vectors of the same size")
            size = T.shape[0]
        parts = _wedged(parts, _rising(T))
        rank += T.rank
    return _from_rising(parts, rank, size)


def _rising(T, tolerance=0):
    """The entries of an antisymmetric tensor whose indices go up."""
    parts = T._parts()
    for index, c in parts.items():
        key, sign = _sorted_sign(index)
        if abs(c - (0 if key is None else parts.get(key, 0) * sign)) > tolerance:
            raise ValueError("this tensor must change sign when two indices are swapped")
    return {index: c for index, c in parts.items() if _sorted_sign(index) == (index, 1)}


def _from_rising(parts, rank, size):
    out = {}
    for index, c in parts.items():
        for order in permutations(range(rank)):
            out[tuple(index[i] for i in order)] = c * _sorted_sign(order)[1]
    return Tensor._from_parts((size,) * rank, out)


def wedge_factors(T):
    """Vectors whose wedge product is the antisymmetric tensor T.

        u, v = wedge_factors(wedge(Vector(1, 2, 0), Vector(0, 1, 1)))

    They span the plane (or line, or space) that T stands for. Not every
    antisymmetric tensor is one wedge product: in 4 dimensions e0*e1 + e2*e3 isn't.
    Then you get a ValueError.
    """
    T = _as_tensor(T)
    if not T.rank or len(set(T.shape)) > 1:
        raise ValueError("wedge_factors needs a tensor whose indices all have the same size")
    size = max(abs(c) for c in T._entries)
    tolerance = size * Num(10) ** (8 - Num.precision)
    parts = _rising(T, tolerance)
    if not size:
        return [Vector([0] * T.shape[0])] * T.rank
    return _factors(T, max(parts, key=lambda i: abs(parts[i])), tolerance)


@_guarded()
def _factors(T, best, tolerance):
    vectors = []
    for place in range(T.rank):
        row = Vector([T[best[:place] + (j,) + best[place + 1:]] for j in range(T.shape[0])])
        vectors.append(row / T[best] if place else row)
    off = _wedge_of_tensors(vectors) - T
    if any(abs(c) > tolerance for c in off._entries):
        raise ValueError("this tensor isn't the wedge product of single vectors")
    return vectors


def polarization(f):
    """The symmetric tensor of a homogeneous polynomial, one whose terms all have the
    same degree, such as x**2 + 3*x*y.

        T = polarization(lambda x, y: x**2 + 3*x*y)       # Tensor([[1, 1.5], [1.5, 0]])
        T(v, v)                                           # f at v = (x, y) again

    For degree k the tensor has k indices.
    """
    from ..core.expressions import _arity
    n = _arity(f)
    old = Num.precision
    Num.precision = old + 20
    try:
        T = _polarized(f, n, Num(10) ** (8 - old))
    finally:
        Num.precision = old
    return Tensor._make(T.shape, [_round_all(c) for c in T._entries])


def _polarized(f, n, tolerance):
    points = [[Num((7 * i * i + 3 * i * s + s) % 13 + 1) for i in range(n)] for s in (1, 2, 4, 7)]
    values = [Num(f(*x)) for x in points]
    at = max(range(len(points)), key=lambda i: abs(values[i]))
    if not values[at]:
        raise ValueError("this polynomial seems to be 0, so it has no degree")
    ratio = Num(f(*[2 * c for c in points[at]])) / values[at]
    degree = next((k for k in range(1, 13) if abs(ratio - 2 ** k) < tolerance * 2 ** k), None)
    if degree is None:
        raise ValueError("polarization needs a polynomial whose terms all have the same degree, "
                         "from 1 to 12")
    known = {}

    def value(x):
        if x not in known:
            known[x] = Num(f(*map(Num, x)))
        return known[x]
    parts, count = {}, 1
    for k in range(2, degree + 1):
        count *= k
    for index in combinations_with_replacement(range(n), degree):
        total = Num(0)
        for size in range(1, degree + 1):
            for chosen in combinations(index, size):
                x = value(tuple(chosen.count(i) for i in range(n)))
                total = total - x if (degree - size) % 2 else total + x
        parts[index] = total / count
    T = Tensor._from_parts((n,) * degree, {i: parts[tuple(sorted(i))] for i in _indices((n,) * degree)})
    for x, right in zip(points, values):
        if abs(T(*[x] * degree) - right) > tolerance * max(abs(right), Num(1)):
            raise ValueError("polarization needs a polynomial whose terms all have the same degree")
    return T
