"""Integrals over Grassmann numbers, Pfaffians, and operators that make and remove electrons."""

from ..core.matrix import inverse, Matrix, _square
from ..core.num import Num
from ..core.precision import _whole_number
from ..linear_algebra.linear_maps import _matrix_of
from ..linear_algebra.row_reduction import _guarded
from .anticommuting import _ones, GrassmannNumber

__all__ = ["berezin_integral", "pfaffian", "wick_average", "fermion_operators"]


def berezin_integral(x, *generators):
    """The integral of a Grassmann number over some of its generators.

    Parameters
    ----------
    x : GrassmannNumber
        What to integrate.
    *generators : GrassmannNumber or str
        The generators, or their names. Without them it goes over all, and gives the coefficient of their product in the usual order.

    Returns
    -------
    GrassmannNumber or number
        What is left. If you leave out the generators it is an ordinary number.

    Raises
    ------
    ValueError
        If something isn't a generator.
    TypeError
        If x isn't a Grassmann number.

    See Also
    --------
    pfaffian : The integral of e^(x A x/2).
    GrassmannNumber.derivative : The same thing.

    Notes
    -----
    The integral of 1 da is 0 and that of a da is 1. These rules follow if a shift, a -> a + b, may not change an integral. For
    ``berezin_integral(x, a, b)``, the one over b is done first. So the order in which you write the generators matters, and
    a*b gives -1.

    If you stretch a generator, a = 2*b, the integral becomes half as large and not twice.

    Examples
    --------
    >>> a, b = GrassmannAlgebra("a b").generators()
    >>> berezin_integral(3 + 4*a + 5*a*b, a)
    4 + 5*b
    >>> berezin_integral(a*b, a, b), berezin_integral(a*b, b, a), berezin_integral(a*b)
    (-1, 1, Num('1'))

    An integral that gives a determinant:

    >>> G = GrassmannAlgebra("x1 x2 y1 y2")
    >>> x1, x2, y1, y2 = G.generators()
    >>> f = (-(x1*(2*y1 + 3*y2) + x2*(4*y1 + 7*y2))).exp()
    >>> berezin_integral(f, y1, x1, y2, x2), det([[2, 3], [4, 7]])
    (2, Num('2'))
    """
    if not isinstance(x, GrassmannNumber):
        raise TypeError("this needs a GrassmannNumber")
    if generators:
        return x.integral(*generators)
    return x[tuple(x.algebra.names)]


def _antisymmetric(A, name):
    A = _matrix_of(A)
    n = _square(A, name)
    size = max(abs(c) for row in A.entries for c in row)
    if any(abs(A[i, j] + A[j, i]) > size * Num(10) ** (28 - Num.precision) for i in range(n) for j in range(i + 1)):
        raise ValueError(f"{name} needs an antisymmetric matrix, where A.T is -A")
    return A


@_guarded()
def pfaffian(A):
    """The Pfaffian of an antisymmetric matrix, whose square is the determinant.

    Parameters
    ----------
    A : Matrix or list
        The matrix, with A.T = -A.

    Returns
    -------
    Num
        The sum over all ways to put the rows into pairs, of the products of the entries of the pairs, with signs. It is 0 for an odd number of rows.

    Raises
    ------
    ValueError
        If the matrix isn't antisymmetric.

    See Also
    --------
    det : Its square.
    berezin_integral : The Pfaffian is the integral of e^(x A x/2).
    wick_average : Averages with the same weight.

    Notes
    -----
    For 4 rows it is a12 a34 - a13 a24 + a14 a23. With the right signs in the matrix of a flat graph, it counts the ways to put all its nodes
    into pairs of neighbors.

    Examples
    --------
    >>> pfaffian([[0, 1, 2, 3], [-1, 0, 4, 5], [-2, -4, 0, 6], [-3, -5, -6, 0]])
    Num('8')

    The same as an integral:

    >>> G = GrassmannAlgebra(4)
    >>> e1, e2, e3, e4 = G.generators()
    >>> berezin_integral((e1*e2 + 2*e1*e3 + 3*e1*e4 + 4*e2*e3 + 5*e2*e4 + 6*e3*e4).exp())
    Num('8')
    """
    A = _antisymmetric(A, "pfaffian")
    n = A.shape[0]
    if n % 2:
        return Num(0)
    M = [list(row) for row in A.entries]
    out = Num(1)
    for k in range(0, n, 2):                       # clear rows and columns k, k + 1 with the pair in the corner
        p = max(range(k + 1, n), key=lambda j: abs(M[k][j]))
        if not M[k][p]:
            return Num(0)
        if p != k + 1:
            M[p], M[k + 1] = M[k + 1], M[p]
            for row in M:
                row[p], row[k + 1] = row[k + 1], row[p]
            out = -out
        pivot = M[k][k + 1]
        out *= pivot
        first, second = [c / pivot for c in M[k]], M[k + 1]
        for i in range(k + 2, n):
            for j in range(i + 1, n):
                c = M[i][j] - first[i] * second[j] + first[j] * second[i]
                M[i][j], M[j][i] = c, -c
    return out


def wick_average(A, *indices):
    """The average of a product of Grassmann numbers x_i with the weight e^(x A x/2).

    Parameters
    ----------
    A : Matrix or list
        An antisymmetric matrix that has an inverse.
    *indices : int
        Which of the numbers are in the product, in this order. They count from 0.

    Returns
    -------
    Num
        The integral of x_i x_j ... e^(x A x/2), divided by that without the product.

    Raises
    ------
    ValueError
        If the matrix isn't antisymmetric or has no inverse, or there is no such number.

    See Also
    --------
    pfaffian : The integral that it is divided by.

    Notes
    -----
    The average of x_i x_j is ``-inverse(A)[i, j]``. Wick's theorem gives all others: take the average of each pair, for all ways to make pairs,
    with a minus sign for each time that two pairs cross. That is the Pfaffian of a small matrix.

    Examples
    --------
    >>> A = [[0, 2, 0, 0], [-2, 0, 1, 0], [0, -1, 0, 4], [0, 0, -4, 0]]
    >>> wick_average(A, 0, 1)
    Num('0.5')
    >>> wick_average(A, 0, 1, 2, 3)
    Num('0.125')
    """
    A = _antisymmetric(A, "wick_average")
    n = A.shape[0]
    indices = [_whole_number(i, "an index") for i in indices]
    if any(not 0 <= i < n for i in indices):
        raise ValueError(f"the numbers are called 0 to {n - 1}")
    if not A.is_invertible():
        raise ValueError("this matrix has no inverse, so the weight has the integral 0")
    if len(indices) % 2 or len(set(indices)) < len(indices):
        return Num(0)
    if not indices:
        return Num(1)

    @_guarded()
    def work():
        B = inverse(A)
        return pfaffian([[(B[j, i] - B[i, j]) / 2 for j in indices] for i in indices])
    return work()


def fermion_operators(n):
    """Matrices that remove one electron from one of n states.

    Parameters
    ----------
    n : int
        How many states there are, from 1 to 10.

    Returns
    -------
    list of Matrix
        a_1, ..., a_n with 2^n rows. Their transposes a_k.T put an electron into the state.

    Raises
    ------
    ValueError
        If n isn't from 1 to 10.

    See Also
    --------
    GrassmannNumber.derivative : What a_k does.
    commutator : Here the sums a b + b a are simple instead.

    Notes
    -----
    A state can be empty or have one electron, so there are 2^n ways to fill them. They are the products of generators in ``GrassmannAlgebra(n).basis()``, in the same order.
    a_k is the derivative by generator k, and a_k.T multiplies by it from the left. The rules are a_j a_k + a_k a_j = 0, and a_j a_k.T + a_k.T a_j is 1 if j = k and
    0 otherwise.

    Examples
    --------
    >>> a, b = fermion_operators(2)
    >>> a @ b + b @ a == Matrix.zeros(4), a @ a.T + a.T @ a == Matrix.identity(4)
    (True, True)

    How many electrons there are in each way to fill the states:

    >>> a.T @ a + b.T @ b
    Matrix([[0, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 2]])
    """
    n = _whole_number(n, "fermion_operators")
    if not 1 <= n <= 10:
        raise ValueError("fermion_operators needs n from 1 to 10, as the matrices have 2^n rows")
    sets = sorted(range(2 ** n), key=lambda s: (_ones(s), [i for i in range(n) if s >> i & 1]))
    places = {s: i for i, s in enumerate(sets)}
    out = []
    for k in range(n):
        rows = [[0] * 2 ** n for _ in sets]
        for s in sets:
            if s >> k & 1:
                rows[places[s ^ 1 << k]][places[s]] = -1 if _ones(s & (1 << k) - 1) % 2 else 1
        out.append(Matrix(rows))
    return out
