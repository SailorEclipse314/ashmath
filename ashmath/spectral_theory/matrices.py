"""Spectra of matrices: the spectral theorem, functions of a matrix, resolvents, pseudospectra and how eigenvalues move."""

from ..calculus.derivatives import derivative
from ..core.functions import sqrt
from ..core.matrix import inverse, Matrix
from ..core.num import I, Num
from ..core.precision import _round_to
from ..core.vector import Vector
from ..linear_algebra.eigen import eigenvalues
from ..linear_algebra.row_reduction import _round_all
from ..linear_algebra.schur import schur
from ..measure_theory.integrating import _all_with_more_digits, _more_digits, _real
from ..measure_theory.measures import Measure
from ..operator_theory.finite_operators import (
    _hermitian_eigen, _is_normal, _outer, _size, _square_matrix, singular_values)

__all__ = ["spectral_decomposition", "SpectralDecomposition", "functional_calculus", "resolvent", "resolvent_norm", "Pseudospectrum",
           "pseudospectrum", "riesz_projection", "gershgorin_disks", "rayleigh_quotient", "joint_spectrum", "perturbation_series",
           "spectral_distance", "lanczos"]


def _inner(x, y):
    return sum((a.conjugate() * b for a, b in zip(x, y)), Num(0))


def _whole(v, size, digits):
    """v, but a whole number or fraction with few digits if it's that up to rounding errors."""
    small = Num(10) ** -digits * max(size, Num(1))
    parts = []
    for c in (v.real, v.imag):
        near = round(c, 12)
        parts.append(near if abs(c - near) <= small else c)
    return Num(*parts) if parts[1] else parts[0]


@_all_with_more_digits
class SpectralDecomposition:
    """A normal matrix as a sum of its eigenvalues times projections, as spectral_decomposition() gives it.

    Parameters
    ----------
    A : Matrix
        A normal matrix: A A^H = A^H A.

    See Also
    --------
    spectral_decomposition : Makes it.
    Measure : What .measure(v) gives.

    Examples
    --------
    >>> D = SpectralDecomposition(Matrix([[2, 1], [1, 2]]))
    >>> D.values
    [Num('3'), Num('1')]
    >>> D.projections[0]
    Matrix([[0.5, 0.5],
            [0.5, 0.5]])
    >>> D.function(lambda x: 1/x)                          # the inverse, by the functional calculus
    Matrix([[ 0.66666666666666666666666666666666666666666666666667, -0.33333333333333333333333333333333333333333333333333],
            [-0.33333333333333333333333333333333333333333333333333,  0.66666666666666666666666666666666666666666666666667]])
    """

    def __init__(self, A):
        A = _square_matrix(A)
        if not _is_normal(A):
            raise ValueError("this needs a normal matrix: A @ A.H must be A.H @ A. functional_calculus() works for all matrices")
        n, size = A.shape[0], max(_size(A), Num(10) ** -Num.precision)
        if A.is_hermitian():
            pairs = _hermitian_eigen(A)
        else:
            Q, T = schur(A)
            pairs = sorted(((T[k, k], Q.column(k)) for k in range(n)), key=lambda p: (-p[0].real, -p[0].imag))
        digits = Num.precision - 25
        groups = []
        for v, x in pairs:
            for group in groups:
                if abs(group[0] - v) <= size * Num(10) ** -digits:
                    group[1].append(x)
                    break
            else:
                groups.append((v, [x]))
        self.matrix = A
        self._values = [_whole(v, size, digits) for v, _ in groups]
        self._spaces = [xs for _, xs in groups]
        self._projections = [_round_all(sum((_outer(x, x) for x in xs), Matrix.zeros(n))) for xs in self._spaces]

    def __repr__(self):
        return f"<spectral decomposition with {len(self._values)} different eigenvalues>"

    @property
    def values(self):
        """The different eigenvalues, the largest real part first."""
        return list(self._values)

    @property
    def multiplicities(self):
        """How often each of them is there."""
        return [len(xs) for xs in self._spaces]

    @property
    def projections(self):
        """The orthogonal projection onto each eigenspace. They add up to 1, and any two have the product 0."""
        return list(self._projections)

    def function(self, f):
        """f(A): the sum of f(eigenvalue) times projection. f can be any function on the eigenvalues."""
        out = Matrix.zeros(self.matrix.shape[0])
        for v, P in zip(self._values, self._projections):
            out = out + P * Num(f(v))
        return _round_all(out)

    def projection(self, test):
        """The spectral projection of a set: the sum of the projections whose eigenvalue passes a test, given as a function
        or as a set like "[0, 1]"."""
        if not callable(test):
            from ..measure_theory.integrating import _as_set
            S = _as_set(test)
            test = lambda v: v.is_real() and v in S                               # noqa: E731
        return self.function(lambda v: 1 if test(v) else 0)

    def measure(self, x):
        """The spectral measure of a vector, for a Hermitian matrix: each eigenvalue has the weight ``|P x|**2``. Its moments
        are inner(x, A**n x)."""
        if not self.matrix.is_hermitian():
            raise ValueError("this needs a Hermitian matrix, whose eigenvalues are real")
        x = Vector(list(x))
        digits = Num.precision - 20                         # as many as it had before this method
        return Measure(atoms={v: _round_to(_inner(x, P @ x).real, _inner(x, x).real, digits) for v, P in zip(self._values, self._projections)})

    def is_cyclic(self, x):
        """Do x, A x, A**2 x and so on span all of the space?"""
        x = Vector(list(x))
        small = Num(10) ** (30 - Num.precision) * _inner(x, x).real
        return max(self.multiplicities) == 1 and all(_inner(x, P @ x).real > small for P in self._projections)


def spectral_decomposition(A):
    """The spectral theorem for a matrix: write a normal A as a sum of eigenvalues times projections.

    Parameters
    ----------
    A : Matrix or list
        A normal matrix, which means ``A @ A.H == A.H @ A``. Hermitian and unitary ones are.

    Returns
    -------
    SpectralDecomposition
        With .values, .projections, .function(f), .projection(set) and .measure(vector).

    Raises
    ------
    ValueError
        If A isn't normal.

    See Also
    --------
    diagonalize, schur : Other ways to write a matrix.
    functional_calculus : f(A) for all matrices.

    Examples
    --------
    >>> D = spectral_decomposition([[0, 1], [1, 0]])
    >>> D.values, D.function(abs)
    ([Num('1'), Num('-1')], Matrix([[1, 0],
            [0, 1]]))
    >>> D.measure([1, 0])
    <measure: weight 0.5 at -1, weight 0.5 at 1>
    """
    return SpectralDecomposition(A)


def functional_calculus(A, f):
    """Put a matrix into a function.

    Parameters
    ----------
    A : Matrix or list
        A square matrix.
    f : function
        The function. For a normal A only its values at the eigenvalues count. Otherwise it must also have derivatives where an
        eigenvalue is there more than once.

    Returns
    -------
    Matrix
        f(A). By the spectral mapping theorem its eigenvalues are f(eigenvalue).

    See Also
    --------
    expm, logm, sqrtm, sinm, cosm : Some functions with ways of their own.
    SpectralDecomposition.function : For normal matrices.

    Examples
    --------
    >>> functional_calculus([[2, 1], [0, 2]], lambda x: x**3)
    Matrix([[8, 12],
            [0,  8]])
    >>> functional_calculus([[0, -1], [1, 0]], exp) == expm([[0, -1], [1, 0]])
    True
    """
    A = _square_matrix(A)
    old = Num.precision
    Num.precision = old + 20
    try:
        if _is_normal(A):
            return _shown_matrix(SpectralDecomposition(A).function(f), old)
        n = A.shape[0]
        Num.precision = 2 * old + 20
        size = max(_size(A), Num(1))
        points = []
        for v in eigenvalues(A):                          # the same number for those that are there several times
            v = _whole(v, size, old)
            same = [p for p in points if abs(p - v) <= size * Num(10) ** -(old // 2)]
            points.append(same[0] if same else v)
        points.sort(key=lambda v: (v.real, v.imag))
        # Newton's divided differences. Equal points take derivatives.
        table = [Num(f(p)) for p in points]
        factors, factorial = [table[0]], Num(1)
        for k in range(1, n):
            factorial = factorial * k
            new = []
            for i in range(n - k):
                gap = points[i + k] - points[i]
                new.append((table[i + 1] - table[i]) / gap if gap else Num(derivative(f, k)(points[i])) / factorial)
            table = new
            factors.append(table[0])
        one = Matrix.identity(n)
        out = one * factors[-1]
        for k in range(n - 2, -1, -1):
            out = out @ (A - one * points[k]) + one * factors[k]
        return _shown_matrix(out, old)
    finally:
        Num.precision = old


def _shown_matrix(A, digits):
    size = _size(A)
    return Matrix([[_round_to(c, max(size, abs(c)), digits) if c else c for c in r] for r in A.entries]) if size else A


@_more_digits
def resolvent(A, z):
    """The resolvent (A - z)**-1 of a matrix.

    Parameters
    ----------
    A : Matrix or list
        A square matrix.
    z : number
        A number that isn't an eigenvalue.

    Returns
    -------
    Matrix
        The resolvent R(z). It fits R(z) - R(w) = (z - w) R(z) R(w).

    Raises
    ------
    ZeroDivisionError
        If z is an eigenvalue.

    See Also
    --------
    resolvent_norm : How large it is.
    riesz_projection : An integral of it.

    Examples
    --------
    >>> resolvent([[1, 0], [0, 3]], 2)
    Matrix([[-1, 0],
            [ 0, 1]])
    """
    A = _square_matrix(A)
    return _round_all(inverse(A - Matrix.identity(A.shape[0]) * Num(z)))


@_more_digits
def resolvent_norm(A, z):
    """The norm of the resolvent (A - z)**-1.

    Parameters
    ----------
    A : Matrix or list
        A square matrix.
    z : number
        Any number.

    Returns
    -------
    Num
        The norm, or inf at an eigenvalue. For normal matrices it's 1 / (distance to the nearest eigenvalue). For others it can
        be much larger.

    See Also
    --------
    pseudospectrum : Where it's large.

    Examples
    --------
    >>> resolvent_norm([[1, 0], [0, 3]], 0.5), resolvent_norm([[1, 100], [0, 3]], 0.5) > 80
    (Num('2'), True)
    """
    from ..calculus.series import inf
    A = _square_matrix(A)
    smallest = singular_values(A - Matrix.identity(A.shape[0]) * Num(z))[-1]
    return 1 / smallest if smallest else inf


class Pseudospectrum:
    """The pseudospectrum of a matrix, as pseudospectrum() makes it.

    Parameters
    ----------
    A : Matrix
        A square matrix.
    epsilon : number
        How far the matrix can be changed.

    See Also
    --------
    pseudospectrum : Makes it.
    resolvent_norm : Is above 1/epsilon in it.

    Examples
    --------
    >>> P = Pseudospectrum(Matrix([[0, 1], [0, 0]]), 0.01)
    >>> 0.1 in P, 0.2 in P
    (True, False)
    """

    def __init__(self, A, epsilon):
        self.matrix, self.epsilon = _square_matrix(A), _real(epsilon, "epsilon")
        if self.epsilon <= 0:
            raise ValueError("epsilon must be above 0")
        self._eigenvalues = eigenvalues(self.matrix)

    def __repr__(self):
        return f"<pseudospectrum of a {self.matrix.shape[0]}x{self.matrix.shape[0]} matrix for epsilon {self.epsilon}>"

    def __contains__(self, z):
        old = Num.precision
        Num.precision = 2 * max(0, len(str(int(1 / self.epsilon)))) + 24       # enough for its square
        try:
            M = self.matrix - Matrix.identity(self.matrix.shape[0]) * Num(z)
            return _hermitian_eigen(M.H @ M)[-1][0] < self.epsilon ** 2
        finally:
            Num.precision = old

    def abscissa(self):
        """The largest real part in it, to 8 digits. If it's above epsilon, solutions of x' = A x can grow for a while even if they
        all go to 0."""
        A, turned = self.matrix, self.matrix * I
        heights, best = [v.imag for v in self._eigenvalues], max(v.real for v in self._eigenvalues)
        for _ in range(40):                               # go right along horizontal lines, then find where the edge is at that place
            right = max([best] + [x for y in heights for x in _crossings(turned, -y, self.epsilon)])
            done = right - best <= Num("1e-10") * (1 + abs(right))
            best = right
            places = _crossings(A, best, self.epsilon)
            heights = [(a + b) / 2 for a, b in zip(places, places[1:])]
            if done or not heights:
                break
        return _round_to(best, abs(best), 8)


def _crossings(A, x, epsilon):
    """The y, in order, for which epsilon is a singular value of A - (x + i*y): eigenvalues i*y of a larger matrix."""
    n, H = A.shape[0], A.H
    rows = [[(x if i == j else 0) - H[i, j] for j in range(n)] + [-epsilon if i == j else 0 for j in range(n)] for i in range(n)]
    rows += [[epsilon if i == j else 0 for j in range(n)] + [A[i, j] - (x if i == j else 0) for j in range(n)] for i in range(n)]
    values = eigenvalues(Matrix(rows, fast=True))
    size = max(abs(v) for v in values)
    return sorted(v.imag for v in values if abs(v.real) <= Num("1e-7") * size)


def pseudospectrum(A, epsilon):
    """The pseudospectrum of a matrix: all eigenvalues of A + E for all E with a norm below epsilon.

    Parameters
    ----------
    A : Matrix or list
        A square matrix.
    epsilon : number
        How large the change can be.

    Returns
    -------
    Pseudospectrum
        A set of complex numbers, for ``z in P``, with .abscissa(). To draw it, use the contours of resolvent_norm.

    See Also
    --------
    numerical_range : Another set around the eigenvalues.
    gershgorin_disks : Discs that have all eigenvalues in them.

    Notes
    -----
    For a normal matrix these are just the discs with radius epsilon around the eigenvalues. For others they can be far larger, and
    then the eigenvalues don't say much about what the matrix does.

    Examples
    --------
    >>> P = pseudospectrum([[-1, 100], [0, -2]], 0.1)
    >>> 0 in P, 3 in P, P.abscissa() > 1.6
    (True, False, True)
    """
    return Pseudospectrum(A, epsilon)


@_more_digits
def riesz_projection(A, center, radius=None):
    """The Riesz projection of a matrix for the eigenvalues inside a circle.

    Parameters
    ----------
    A : Matrix or list
        A square matrix, which doesn't have to be normal.
    center : number
        The middle of the circle.
    radius : number, optional
        The radius. If you leave it out, it's half of the way to the next eigenvalue.

    Returns
    -------
    Matrix
        The projection P onto all generalized eigenvectors of those eigenvalues, along the others. It's the
        integral of (z - A)**-1 around the circle divided by 2*pi*i, and commutes with A.

    Raises
    ------
    ValueError
        If an eigenvalue is on the circle.

    See Also
    --------
    SpectralDecomposition.projection : For normal matrices.
    drazin_inverse : Inverts the rest.

    Examples
    --------
    >>> P = riesz_projection([[1, 1, 0], [0, 1, 0], [0, 1, 5]], 1)
    >>> P
    Matrix([[1,     0, 0],
            [0,     1, 0],
            [0, -0.25, 0]])
    """
    A, center = _square_matrix(A), Num(center)
    values, n = eigenvalues(A), A.shape[0]
    size = max(_size(A), Num(1))
    distances = [abs(v - center) for v in values]
    if radius is None:
        near = Num(10) ** -(Num.precision // 3) * size
        far = [d for d in distances if d > near]
        radius = min(far) / 2 if far else Num(1)
    radius = _real(radius, "radius")
    if any(abs(d - radius) <= Num(10) ** -(Num.precision // 3) * size for d in distances):
        raise ValueError("an eigenvalue is on the circle")
    inside = [v for v, d in zip(values, distances) if d < radius]
    outside = [v for v, d in zip(values, distances) if d > radius]
    one = Matrix.identity(n)
    if not inside:
        return Matrix.zeros(n)
    if not outside:
        return one
    # the null space of the product of (A - v) inside, along that of the ones outside
    first, second = one, one
    for v in inside:
        first = first @ (A - one * v)
    for v in outside:
        second = second @ (A - one * v)
    old = Num.precision
    basis = []
    for M, count in ((first, len(inside)), (second, len(outside))):
        # its null space is where M^H M is 0: the last vectors of a Hermitian matrix
        try:
            Num.precision = 2 * old
            basis += [x for _, x in _hermitian_eigen(M.H @ M)[n - count:]]
        finally:
            Num.precision = old
    V = Matrix([list(x) for x in basis]).T
    keep = Matrix([[Num(1) if i == j < len(inside) else Num(0) for j in range(n)] for i in range(n)])
    return _round_all(V @ keep @ inverse(V))


def gershgorin_disks(A):
    """Gershgorin's discs, which have all eigenvalues of a matrix in them.

    Parameters
    ----------
    A : Matrix or list
        A square matrix.

    Returns
    -------
    list of (Num, Num)
        The center and radius of each disc: the number on the diagonal, and the sum of the sizes of the others in its row. If some
        discs don't touch the rest, they have just as many eigenvalues as they are discs.

    See Also
    --------
    eigenvalues : The eigenvalues themselves.
    numerical_range : A smaller set, but more work.

    Examples
    --------
    >>> gershgorin_disks([[10, 1, 0], [1, 5, 0.5], [0, 0.5, 1]])
    [(Num('10'), Num('1')), (Num('5'), Num('1.5')), (Num('1'), Num('0.5'))]
    """
    A = _square_matrix(A)
    n = A.shape[0]
    return [(A[i, i], sum((abs(A[i, j]) for j in range(n) if j != i), Num(0))) for i in range(n)]


def rayleigh_quotient(A, x):
    """The Rayleigh quotient inner(x, A x) / inner(x, x).

    Parameters
    ----------
    A : Matrix or list
        A square matrix.
    x : Vector or list
        A vector that isn't 0.

    Returns
    -------
    Num
        The quotient. For a Hermitian matrix it's between the smallest and the largest eigenvalue, and reaches both (the
        principle of Rayleigh and Ritz, and of Courant and Fischer for those in between).

    See Also
    --------
    numerical_range : All values it has.
    SturmLiouvilleOperator.rayleigh_quotient : For functions.

    Examples
    --------
    >>> rayleigh_quotient([[2, 1], [1, 2]], [1, 1])
    Num('3')
    """
    A, x = _square_matrix(A), Vector(list(x))
    size = _inner(x, x)
    if not size:
        raise ZeroDivisionError("x must not be 0")
    return _inner(x, A @ x) / size


@_more_digits
def joint_spectrum(*matrices):
    """The joint spectrum of normal matrices that commute: which eigenvalues belong to the same vector.

    Parameters
    ----------
    *matrices : Matrix
        Normal matrices with A B = B A for each two of them.

    Returns
    -------
    list of tuple
        For each vector of an orthonormal basis that fits all matrices, its eigenvalues.

    Raises
    ------
    ValueError
        If they aren't normal or don't commute.

    See Also
    --------
    MatrixAlgebra.characters : The same thing for an algebra.
    CharacterTable : Comes from this for groups.

    Examples
    --------
    >>> joint_spectrum(Matrix([[1, 0], [0, -1]]), Matrix([[5, 0], [0, 6]]))
    [(Num('1'), Num('5')), (Num('-1'), Num('6'))]
    """
    matrices = [_square_matrix(A) for A in matrices]
    if not matrices or len({A.shape for A in matrices}) != 1:
        raise ValueError("this needs square matrices of the same size")
    for i, A in enumerate(matrices):
        if not _is_normal(A) or any(_size(A @ B - B @ A) > Num(10) ** (20 - Num.precision) * (1 + _size(A) * _size(B))
                                    for B in matrices[:i]):
            raise ValueError("this needs normal matrices that commute")
    parts = [Matrix.identity(matrices[0].shape[0])]       # columns that span each space found so far
    for A in matrices:
        new = []
        for V in parts:
            D = SpectralDecomposition(V.H @ A @ V)
            for xs in D._spaces:
                new.append(V @ Matrix([list(x) for x in xs]).T)
        parts = new
    out = []
    for V in parts:
        x = V.column(0)
        out += [tuple(_whole(_inner(x, A @ x), _size(A), Num.precision - 25) for A in matrices)] * V.shape[1]
    return out


@_more_digits
def perturbation_series(A, B, order=2):
    """How the eigenvalues of A + t*B begin, as power series in t: Rayleigh-Schrodinger perturbation theory.

    Parameters
    ----------
    A, B : Matrix or list
        Hermitian matrices. The eigenvalues of A must all be different.
    order : int, optional
        The highest power of t.

    Returns
    -------
    list of list
        For each eigenvalue of A, the largest first, the coefficients of 1, t, t**2 and so on. The one of t is inner(x, B x).

    Raises
    ------
    ValueError
        If A or B isn't Hermitian, or an eigenvalue of A is there more than once.

    See Also
    --------
    spectral_distance : Bounds for how far they can move.

    Examples
    --------
    The eigenvalues of [[1, t], [t, -1]] are sqrt(1 + t**2) = 1 + t**2/2 - ... and minus that:

    >>> perturbation_series([[1, 0], [0, -1]], [[0, 1], [1, 0]], 4)
    [[Num('1'), Num('0'), Num('0.5'), Num('0'), Num('-0.125')], [Num('-1'), Num('0'), Num('-0.5'), Num('0'), Num('0.125')]]
    """
    A, B = _square_matrix(A), _square_matrix(B)
    if not A.is_hermitian() or not B.is_hermitian() or A.shape != B.shape:
        raise ValueError("this needs two Hermitian matrices of the same size")
    pairs, n = _hermitian_eigen(A), A.shape[0]
    size = max(_size(A), Num(1))
    if any(pairs[k][0] - pairs[k + 1][0] <= Num(10) ** (25 - Num.precision) * size for k in range(n - 1)):
        raise ValueError("this needs an A whose eigenvalues are all different")
    V = Matrix([list(x) for _, x in pairs]).T
    W, E = V.H @ B @ V, [v for v, _ in pairs]             # B as it looks from the eigenvectors of A
    out = []
    for k in range(n):
        energies = [E[k]]
        states = [[Num(int(i == k)) for i in range(n)]]   # with component 1 along the eigenvector
        for m in range(1, order + 1):
            moved = [sum((W[i, j] * states[m - 1][j] for j in range(n)), Num(0)) for i in range(n)]
            energies.append(moved[k].real)
            states.append([Num(0) if i == k else
                           (moved[i] - sum((energies[r] * states[m - r][i] for r in range(1, m + 1)), Num(0))) / (E[k] - E[i])
                           for i in range(n)])
        out.append([_whole(e, size, Num.precision - 25) for e in energies])
    return out


@_more_digits
def spectral_distance(A, B):
    """How far apart the eigenvalues of two Hermitian matrices are, the largest with the largest and so on.

    Parameters
    ----------
    A, B : Matrix or list
        Hermitian matrices of the same size.

    Returns
    -------
    Num
        The largest distance. By Weyl's inequality it's at most operator_norm(A - B).

    See Also
    --------
    perturbation_series : Where they go for a small change.

    Examples
    --------
    >>> A, B = Matrix([[1, 0], [0, 2]]), Matrix([[1, 1], [1, 2]])
    >>> spectral_distance(A, B) <= operator_norm(A - B)
    True
    """
    A, B = _square_matrix(A), _square_matrix(B)
    if not A.is_hermitian() or not B.is_hermitian() or A.shape != B.shape:
        raise ValueError("this needs two Hermitian matrices of the same size")
    return max(abs(a[0] - b[0]) for a, b in zip(_hermitian_eigen(A), _hermitian_eigen(B)))


@_more_digits
def lanczos(A, start, steps=None):
    """Turn a Hermitian matrix into one with three diagonals, starting at a vector.

    Parameters
    ----------
    A : Matrix or list
        A Hermitian matrix.
    start : Vector or list
        The first vector.
    steps : int, optional
        How many vectors. As many as there are if you leave it out: it ends when x, A x, A**2 x and so on bring nothing new.

    Returns
    -------
    (list, list, Matrix)
        The numbers on the diagonal, those next to it, and the orthonormal vectors as columns.

    See Also
    --------
    JacobiOperator : The endless ones.
    SpectralDecomposition.measure : Has these numbers as the recurrence of its orthogonal polynomials.

    Examples
    --------
    >>> diagonal, side, Q = lanczos([[2, 0, 0], [0, 3, 4], [0, 4, 9]], [0, 1, 0])
    >>> diagonal, side
    ([Num('3'), Num('9')], [Num('4')])
    """
    A, x = _square_matrix(A), Vector(list(start))
    if not A.is_hermitian():
        raise ValueError("this needs a Hermitian matrix")
    steps = A.shape[0] if steps is None else min(steps, A.shape[0])
    length = sqrt(_inner(x, x).real)
    if not length:
        raise ValueError("the first vector must not be 0")
    vectors, a, b = [x / length], [], []
    size = max(_size(A), Num(10) ** -Num.precision)
    while True:
        y = A @ vectors[-1]
        a.append(_inner(vectors[-1], y).real)
        for _ in range(2):                                # twice, against rounding errors
            for v in vectors:
                y = y - v * _inner(v, y)
        length = sqrt(_inner(y, y).real)
        if len(vectors) == steps or length <= Num(10) ** (20 - Num.precision) * size:
            break
        b.append(length)
        vectors.append(y / length)
    return a, b, _round_all(Matrix([list(v) for v in vectors]).T)
