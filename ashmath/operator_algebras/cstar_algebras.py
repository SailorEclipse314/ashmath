"""C*-algebras of matrices, their states and representations, and the completely positive maps between them."""

from ..core.functions import exp, ln, sqrt
from ..core.matrix import Matrix
from ..core.num import I, Num
from ..core.vector import Vector
from ..linear_algebra.row_reduction import _round_all
from ..measure_theory.integrating import _all_with_more_digits, _more_digits, _real
from ..operator_theory.finite_operators import _hermitian_eigen, _is_zero, _outer, _size, _square_matrix
from .banach_algebras import _clear, MatrixAlgebra

__all__ = ["CStarAlgebra", "State", "gibbs_state", "GNSRepresentation", "CompletelyPositiveMap", "choi_matrix", "partial_trace",
           "projection_equivalence", "depolarizing_map", "dephasing_map", "amplitude_damping_map"]


def _trace(A):
    return sum((A[k, k] for k in range(A.shape[0])), Num(0))


def _function(A, f, digits=30):
    """f(A) for a Hermitian A, with f(eigenvalue), where eigenvalues that are only rounding errors count as 0."""
    size, out = max(_size(A), Num(10) ** -Num.precision), Matrix.zeros(A.shape[0])
    for v, x in _hermitian_eigen(A):
        out = out + _outer(x, x) * f(v if abs(v) > Num(10) ** (digits - Num.precision) * size else Num(0))
    return out


@_all_with_more_digits
class CStarAlgebra(MatrixAlgebra):
    """The C*-algebra that some matrices generate: all sums of products of them and their adjoints, and the unit matrix.

    Parameters
    ----------
    *generators : Matrix
        Square matrices of the same size.

    See Also
    --------
    MatrixAlgebra : Without the adjoints.
    State : The functionals on it.
    GroupAlgebra, RotationAlgebra, CuntzAlgebra : Others.
    BratteliDiagram : Limits of these.

    Notes
    -----
    Each is a sum of blocks M_n(C), where a block can be there several times along the diagonal. By von Neumann's theorem it's its own
    bicommutant, so in finitely many dimensions these are also the von Neumann algebras.

    Examples
    --------
    >>> A = CStarAlgebra(Matrix([[0, 1, 0], [0, 0, 0], [0, 0, 5]]))
    >>> A
    <C*-algebra M_2(C) + C>
    >>> A.dimension, A.is_factor(), len(A.center())
    (5, False, 2)
    >>> A.bicommutant().dimension
    5
    >>> CStarAlgebra.from_blocks([2, 1], [1, 3])            # M_2(C) once and C three times
    <C*-algebra M_2(C) + C in 5x5 matrices>
    """

    def __init__(self, *generators):
        generators = [_square_matrix(A) for A in generators]
        super().__init__(*generators, *[A.H for A in generators if not A.is_hermitian()])

    @classmethod
    def from_blocks(cls, sizes, multiplicities=None):
        """The algebra with these blocks along the diagonal, each as often as its multiplicity says."""
        times = [1] * len(sizes) if multiplicities is None else list(multiplicities)
        if len(times) != len(sizes) or not sizes or any(not isinstance(k, int) or k < 1 for k in [*sizes, *times]):
            raise ValueError("sizes and multiplicities must be lists of whole numbers above 0, equally long")
        n, start, generators = sum(a * b for a, b in zip(sizes, times)), 0, []
        for size, count in zip(sizes, times):
            for i, j in [(k, k + 1) for k in range(size - 1)] or [(0, 0)]:
                rows = [[0] * n for _ in range(n)]
                for c in range(count):
                    rows[start + c * size + i][start + c * size + j] = 1
                generators.append(Matrix(rows))
            start += size * count
        return cls(*generators)

    def __repr__(self):
        return f"<C*-algebra {self.describe()}>"

    def _blocks(self):
        """[(central projection, size, multiplicity)], the largest blocks first."""
        if not hasattr(self, "_found"):
            center = MatrixAlgebra(*self.center())
            found = []
            for P in center._pieces():
                P = _round_all((P + P.H) * (Num(1) / 2))
                inside = MatrixAlgebra(*[P @ B for B in self._basis])
                # with the unit of the whole space added, unless P is that already
                extra = 0 if _is_zero(P - Matrix.identity(self._n), Num(1), 30) else 1
                size = round((inside.dimension - extra) ** 0.5)
                found.append((P, size, int(round(_trace(P).real, 0)) // size))
            found.sort(key=lambda b: (-b[1], -b[2]))
            self._found = found
        return self._found

    def blocks(self):
        """[(size, multiplicity)] of each block, the largest first."""
        return [(size, count) for _, size, count in self._blocks()]

    def central_projections(self):
        """The projection onto the space of each block: the smallest projections in the center."""
        return [P for P, _, _ in self._blocks()]

    def describe(self):
        """What it is up to isomorphism, like "M_2(C) + C"."""
        blocks = self.blocks()
        text = " + ".join("C" if n == 1 else f"M_{n}(C)" for n, _ in blocks)
        simple = all(count == 1 for _, count in blocks)
        return text if simple else f"{text} in {self._n}x{self._n} matrices"

    def is_factor(self):
        """Is the center only the numbers? Then it's one block, and simple."""
        return len(self._blocks()) == 1

    def commutant(self):
        """The C*-algebra of all matrices that commute with each element."""
        from ..operator_theory.finite_operators import commutant
        return CStarAlgebra(*commutant(*self.generators))

    def bicommutant(self):
        """The commutant of the commutant. By von Neumann's theorem it's the algebra itself."""
        return self.commutant().commutant()

    def is_isomorphic(self, other):
        """Have both the same blocks? How often a block is there doesn't count."""
        return sorted(n for n, _ in self.blocks()) == sorted(n for n, _ in other.blocks())

    def k_theory(self):
        """(rank of K_0, class of the unit in it, rank of K_1). K_0 is Z**r with one Z for each block, and K_1 is 0."""
        sizes = [n for n, _ in self.blocks()]
        return len(sizes), sizes, 0

    def rank_vector(self, projection):
        """The class of a projection in K_0: its rank in each block. Two projections are equivalent exactly if these agree."""
        P = _square_matrix(projection)
        if P not in self or not _is_zero(P @ P - P, Num(1), 30) or not _is_zero(P - P.H, Num(1), 30):
            raise ValueError("this needs a projection in the algebra")
        return [int(round(_trace(Z @ P).real, 0)) // count for Z, _, count in self._blocks()]

    def conditional_expectation(self, X):
        """The projection of any matrix onto the algebra that keeps the trace: E(a X b) = a E(X) b for a and b in the algebra."""
        X = _square_matrix(X)
        v, out = [c for r in X.entries for c in r], [Num(0)] * (self._n ** 2)
        for b in self._flat_basis:
            c = sum((x.conjugate() * y for x, y in zip(b, v)), Num(0))
            out = [y + c * x for x, y in zip(b, out)]
        return _round_all(Matrix([out[k * self._n:(k + 1) * self._n] for k in range(self._n)]))


@_all_with_more_digits
class State:
    """A state on matrices: the functional A -> trace(density A), which is positive and takes 1 to 1.

    Parameters
    ----------
    density : Matrix or Vector
        A positive matrix with trace 1, or a vector for the pure state inner(x, A x). A vector is made to have length 1.

    Raises
    ------
    ValueError
        If the matrix isn't positive or its trace isn't 1.

    See Also
    --------
    gibbs_state : At a temperature.
    GNSRepresentation : The representation that belongs to a state.
    CompletelyPositiveMap : Takes states to states.

    Examples
    --------
    >>> s = State([[0.75, 0], [0, 0.25]])
    >>> s(Matrix([[1, 0], [0, -1]])), s.is_pure(), s.is_faithful()
    (Num('0.5'), False, True)
    >>> State(Vector(1, 1)).density
    Matrix([[0.5, 0.5],
            [0.5, 0.5]])
    >>> State([[0.5, 0], [0, 0.5]]).entropy() == ln(2)
    True
    """

    def __init__(self, density):
        if isinstance(density, Vector) or not isinstance(density, Matrix) and not isinstance(density[0], (list, tuple, Vector)):
            x = Vector(list(density))
            size = sum((abs(c) ** 2 for c in x), Num(0))
            if not size:
                raise ValueError("the vector must not be 0")
            density = _round_all(_outer(x, x) * (1 / size))
        D = _square_matrix(density)
        if not _is_zero(D - D.H, _size(D), 30) or _hermitian_eigen(D)[-1][0] < -Num(10) ** (30 - Num.precision):
            raise ValueError("the density must be a positive matrix")
        if abs(_trace(D) - 1) > Num(10) ** (30 - Num.precision):
            raise ValueError("the density must have trace 1")
        self._density = D

    def __repr__(self):
        return f"<{'pure' if self.is_pure() else 'mixed'} state on {self._density.shape[0]}x{self._density.shape[0]} matrices>"

    @property
    def density(self):
        """The matrix D with state(A) = trace(D A)."""
        return self._density

    def __call__(self, A):
        return _clear(_trace(self._density @ _square_matrix(A)), _size(_square_matrix(A)))

    def _weights(self):
        small = Num(10) ** (30 - Num.precision)
        return [v if v > small else Num(0) for v, _ in _hermitian_eigen(self._density)]

    def purity(self):
        """trace(D**2), which is 1 for pure states and 1/n for the one with trace."""
        return _clear(_trace(self._density @ self._density))

    def is_pure(self):
        """Is it no mixture of others? Then the density is a projection onto one vector."""
        return sum(1 for v in self._weights() if v) == 1

    def is_faithful(self):
        """Is state(A^H A) above 0 for all A other than 0?"""
        return all(self._weights())

    def is_tracial(self, algebra=None):
        """Is state(A B) = state(B A), for all matrices or for those of an algebra?"""
        n = self._density.shape[0]
        if algebra is None:
            return _is_zero(self._density - Matrix.identity(n) * (Num(1) / n), Num(1), 30)
        basis = algebra._basis
        return all(abs(_trace(self._density @ (A @ B - B @ A))) <= Num(10) ** (30 - Num.precision) for i, A in enumerate(basis)
                   for B in basis[:i])

    def entropy(self):
        """Von Neumann's entropy -trace(D ln(D))."""
        return -sum((v * ln(v) for v in self._weights() if v), Num(0)) + 0

    def relative_entropy(self, other):
        """trace(D (ln(D) - ln(E))) for the density E of another state. It's 0 or more, and inf if E is 0 where D isn't."""
        from ..calculus.series import inf
        total = -self.entropy()
        for v, x in _hermitian_eigen(other._density):
            weight = sum((a.conjugate() * b for a, b in zip(x, self._density @ x)), Num(0)).real
            if v <= Num(10) ** (30 - Num.precision):
                if weight > Num(10) ** (30 - Num.precision):
                    return inf
            else:
                total -= weight * ln(v)
        return _clear(total)

    def distance(self, other):
        """Half of the trace norm of the difference: how well they can be told apart by one measurement."""
        return _clear(sum((abs(v) for v, _ in _hermitian_eigen(self._density - other._density)), Num(0)) / 2)

    def fidelity(self, other):
        """trace(sqrt(sqrt(D) E sqrt(D))), which is 1 exactly for the same state."""
        R = _function(self._density, sqrt)
        small = Num(10) ** (30 - Num.precision)
        return _clear(sum((sqrt(v) for v, _ in _hermitian_eigen(R @ other._density @ R) if v > small), Num(0)))

    def variance(self, A):
        """state((A - state(A))**2) for a Hermitian A."""
        A = _square_matrix(A)
        return _clear(self(A @ A) - self(A) ** 2, _size(A) ** 2)

    def modular_flow(self, A, t):
        """D**(i*t) A D**(-i*t): the modular automorphisms of Tomita and Takesaki, for a faithful state."""
        if not self.is_faithful():
            raise ValueError("this needs a faithful state")
        t = _real(t, "t")
        U = _function(self._density, lambda v: exp(I * t * ln(v)))
        return _round_all(U @ _square_matrix(A) @ U.H)

    def gns(self, algebra=None):
        """The representation of Gelfand, Naimark and Segal that belongs to it, on all matrices or on an algebra."""
        return GNSRepresentation(self, algebra)

    def reduced(self, dims, keep):
        """The state on one part of a tensor product. dims has the sizes of the parts, and keep is the number of the part."""
        return State(partial_trace(self._density, dims, keep))


@_more_digits
def _gibbs(H, beta):
    pairs = _hermitian_eigen(H)
    low = pairs[-1][0]
    weights = [exp(-beta * (v - low)) if beta >= 0 else exp(-beta * (v - pairs[0][0])) for v, _ in pairs]
    total = sum(weights, Num(0))
    out = Matrix.zeros(H.shape[0])
    for w, (_, x) in zip(weights, pairs):
        out = out + _outer(x, x) * (w / total)
    return _round_all(out)


def gibbs_state(H, beta=1):
    """The Gibbs state exp(-beta*H)/trace(exp(-beta*H)) of an energy.

    Parameters
    ----------
    H : Matrix or list
        A Hermitian matrix, the energy.
    beta : number, optional
        One over the temperature.

    Returns
    -------
    State
        The state. It has the smallest state(H) - entropy/beta of all, and is the only one with the condition of Kubo, Martin and
        Schwinger: state(A B) = state(B e**(-beta H) A e**(beta H)).

    See Also
    --------
    heat_trace : The partition function.

    Examples
    --------
    >>> s = gibbs_state([[0, 0], [0, ln(3)]])
    >>> round(s.density[0, 0], 40), round(s.density[1, 1], 40)
    (Num('0.75'), Num('0.25'))
    """
    H = _square_matrix(H)
    if not H.is_hermitian():
        raise ValueError("H must be Hermitian")
    return State(_gibbs(H, _real(beta, "beta")))


@_all_with_more_digits
class GNSRepresentation:
    """The representation that a state makes, after Gelfand, Naimark and Segal.

    Parameters
    ----------
    state : State
        The state.
    algebra : MatrixAlgebra, optional
        A C*-algebra. All matrices if you leave it out.

    See Also
    --------
    State.gns : Makes it.

    Notes
    -----
    The algebra itself becomes the space, with inner(A, B) = state(A^H B), after dividing by the A with length 0. An element works by
    multiplying from the left. The class of 1 is the cyclic vector v, and state(A) = inner(v, pi(A) v).

    Examples
    --------
    A pure state gives the matrices back, and one that isn't pure a sum of several:

    >>> r = State(Vector(1, 0)).gns()
    >>> r.dimension, r.is_irreducible()
    (2, True)
    >>> q = State([[0.5, 0], [0, 0.5]]).gns()
    >>> q.dimension, q.is_irreducible()
    (4, False)
    >>> X, v = Matrix([[1, 2], [3, 4]]), q.cyclic_vector
    >>> round(v.dot(q(X) @ v), 40)                           # the state at X: the mean of 1 and 4
    Num('2.5')
    """

    def __init__(self, state, algebra=None):
        n = state._density.shape[0]
        if algebra is None:
            basis = [Matrix([[Num(int((i, j) == (r, s))) for s in range(n)] for r in range(n)]) for i in range(n) for j in range(n)]
        else:
            basis = algebra._basis
        self.state, self._basis = state, basis
        G = Matrix([[_trace(state._density @ (A.H @ B)) for B in basis] for A in basis])
        size = _size(G)
        # columns: the numbers of an orthonormal basis of the space
        self._columns = [x / sqrt(v) for v, x in _hermitian_eigen(G) if v > Num(10) ** (30 - Num.precision) * size]
        self._vectors = [sum((B * c for B, c in zip(basis, x)), Matrix.zeros(n)) for x in self._columns]

    def __repr__(self):
        return f"<GNS representation of dimension {self.dimension}>"

    @property
    def dimension(self):
        """The dimension of its space."""
        return len(self._vectors)

    def _inner(self, A, B):
        return _trace(self.state._density @ (A.H @ B))

    def __call__(self, A):
        A = _square_matrix(A)
        return _round_all(Matrix([[self._inner(X, A @ Y) for Y in self._vectors] for X in self._vectors]))

    @property
    def cyclic_vector(self):
        """The vector v with state(A) = inner(v, pi(A) v)."""
        one = Matrix.identity(self.state._density.shape[0])
        return Vector([self._inner(X, one) for X in self._vectors])

    def is_irreducible(self):
        """Has its space no smaller part that all elements keep? That's so exactly if the state is pure on the algebra."""
        from ..operator_theory.finite_operators import commutant
        return len(commutant(*[self(B) for B in self._basis])) == 1


@_all_with_more_digits
class CompletelyPositiveMap:
    """A completely positive map between matrices: X -> sum of K X K^H.

    Parameters
    ----------
    kraus : list of Matrix
        The matrices K, all of the same shape.

    See Also
    --------
    choi_matrix : Says if a map is completely positive.
    depolarizing_map, dephasing_map, amplitude_damping_map : Ready-made ones.
    State : What they work on.

    Notes
    -----
    Maps that keep the trace are the quantum channels. Those with map(1) = 1 are their adjoints. ``f @ g`` is first g and then f.

    Examples
    --------
    >>> f = CompletelyPositiveMap([Matrix([[1, 0], [0, 0]]), Matrix([[0, 0], [0, 1]])])
    >>> f(Matrix([[1, 2], [3, 4]]))
    Matrix([[1, 0],
            [0, 4]])
    >>> f.is_trace_preserving(), f.is_unital(), f.choi_rank()
    (True, True, 2)
    >>> V = f.stinespring()                                 # f(X) is a part of V X V^H
    >>> V.shape, (V.H @ V) == Matrix.identity(2)
    ((4, 2), True)
    """

    def __init__(self, kraus):
        kraus = [Matrix(K) if not isinstance(K, Matrix) else K for K in kraus]
        if not kraus or len({K.shape for K in kraus}) != 1:
            raise ValueError("this needs a list of matrices of the same shape")
        self._kraus = kraus

    @classmethod
    def from_choi(cls, C, size_in):
        """The map with this Choi matrix. ``size_in`` is the size of the matrices it takes."""
        C = _square_matrix(C)
        n, m = size_in, C.shape[0] // size_in
        if n * m != C.shape[0]:
            raise ValueError("that size doesn't fit the matrix")
        size, out = _size(C), []
        for v, x in _hermitian_eigen(C):
            if not _is_zero(C - C.H, size, 30) or v < -Num(10) ** (30 - Num.precision) * size:
                raise ValueError("the Choi matrix isn't positive, so the map isn't completely positive")
            if v > Num(10) ** (30 - Num.precision) * size:
                out.append(_round_all(Matrix([[x[j * m + i] * sqrt(v) for j in range(n)] for i in range(m)])))
        return cls(out)

    @classmethod
    def from_function(cls, f, size_in):
        """The map as this class, from a function of a matrix."""
        return cls.from_choi(choi_matrix(f, size_in), size_in)

    def __repr__(self):
        m, n = self._kraus[0].shape
        return f"<completely positive map from {n}x{n} to {m}x{m} matrices>"

    @property
    def kraus(self):
        """The matrices K."""
        return list(self._kraus)

    def __call__(self, X):
        if isinstance(X, State):
            return State(self(X._density))
        X = _square_matrix(X)
        return _round_all(sum((K @ X @ K.H for K in self._kraus), Matrix.zeros(self._kraus[0].shape[0])))

    def __matmul__(self, other):
        if not isinstance(other, CompletelyPositiveMap):
            return NotImplemented
        return CompletelyPositiveMap([K @ L for K in self._kraus for L in other._kraus])

    @property
    def H(self):
        """The adjoint: trace(A^H f(B)) = trace(f.H(A)^H B). It says what happens to observables."""
        return CompletelyPositiveMap([K.H for K in self._kraus])

    def choi(self):
        """Its Choi matrix: the block in row i and column j is what it does to the matrix with one 1 there."""
        return choi_matrix(self, self._kraus[0].shape[1])

    def choi_rank(self):
        """The smallest number of matrices K that are enough."""
        values = [v for v, _ in _hermitian_eigen(self.choi())]
        return sum(1 for v in values if v > Num(10) ** (30 - Num.precision) * values[0])

    def is_trace_preserving(self):
        """Is trace(f(X)) = trace(X)? Then it's a quantum channel."""
        n = self._kraus[0].shape[1]
        return _is_zero(sum((K.H @ K for K in self._kraus), Matrix.zeros(n)) - Matrix.identity(n), Num(1), 30)

    def is_unital(self):
        """Is f(1) = 1?"""
        m = self._kraus[0].shape[0]
        return _is_zero(sum((K @ K.H for K in self._kraus), Matrix.zeros(m)) - Matrix.identity(m), Num(1), 30)

    def stinespring(self):
        """The matrix V with f(X) = the partial trace of V X V^H, over a space with one dimension for each K (Stinespring's
        theorem). The matrices K are stacked in it. V^H V = 1 if f keeps the trace."""
        return Matrix([list(r) for K in self._kraus for r in K.entries])

    def matrix(self):
        """The matrix of the map on the entries of X, row after row."""
        (m, n), K = self._kraus[0].shape, self._kraus
        return Matrix([[sum((A[i, k] * A[j, l].conjugate() for A in K), Num(0)) for k in range(n) for l in range(n)]
                       for i in range(m) for j in range(m)])

    def invariant_state(self):
        """A state that it doesn't change, for a channel from matrices to matrices of the same size."""
        n = self._kraus[0].shape[1]
        if self._kraus[0].shape[0] != n or not self.is_trace_preserving():
            raise ValueError("this needs a channel that keeps the size and the trace")
        M = self.matrix() - Matrix.identity(n * n)
        for size, v in reversed(_hermitian_eigen(M.H @ M)):
            if size > Num(10) ** (30 - Num.precision):
                break
            X = Matrix([list(v)[k * n:(k + 1) * n] for k in range(n)])
            for Y in (X + X.H, -X - X.H, (X - X.H) * I, (X.H - X) * I):
                P = _function(Y, lambda v: max(v, Num(0)))
                size = _trace(P).real
                if size > Num(10) ** -20 * max(_size(Y), Num(1)) and _is_zero(self(P) - P, _size(P), 35):
                    return State(P * (1 / size))
        raise ArithmeticError("couldn't find one")


@_more_digits
def choi_matrix(f, size_in):
    """The Choi matrix of a linear map between matrices.

    Parameters
    ----------
    f : function or CompletelyPositiveMap
        Takes a square matrix and gives one.
    size_in : int
        The size of the matrices it takes.

    Returns
    -------
    Matrix
        The matrix made of the blocks f(E_ij), where E_ij has one 1 in row i and column j. By Choi's theorem f is completely positive
        exactly if this is a positive matrix.

    See Also
    --------
    CompletelyPositiveMap.from_choi : Goes back.
    operator_properties : Says if a matrix is positive.

    Examples
    --------
    Transposing takes positive matrices to positive ones, but isn't completely positive:

    >>> C = choi_matrix(lambda X: X.T, 2)
    >>> C
    Matrix([[1, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 1, 0, 0],
            [0, 0, 0, 1]])
    >>> "positive" in operator_properties(C)
    False
    """
    n = size_in
    images = [[f(Matrix([[int((r, s) == (i, j)) for s in range(n)] for r in range(n)])) for j in range(n)] for i in range(n)]
    m = images[0][0].shape[0]
    return _round_all(Matrix([[images[i][j][r, s] for j in range(n) for s in range(m)] for i in range(n) for r in range(m)]))


def partial_trace(A, dims, keep):
    """The partial trace of a matrix on a tensor product.

    Parameters
    ----------
    A : Matrix or list
        A square matrix, as kron() orders it.
    dims : list of int
        The size of each part. Their product is the size of A.
    keep : int or list of int
        The numbers of the parts to keep, from 0 on. The others are summed over.

    Returns
    -------
    Matrix
        The matrix on the parts that are left.

    See Also
    --------
    kron : The tensor product. partial_trace(kron(A, B), ..., 0) is A times the trace of B.
    State.reduced : For states.

    Examples
    --------
    >>> partial_trace(kron([[1, 2], [3, 4]], [[5, 0], [0, 6]]), [2, 2], 0)
    Matrix([[11, 22],
            [33, 44]])

    Each half of an entangled pair looks like a coin:

    >>> partial_trace(State(Vector(1, 0, 0, 1)).density, [2, 2], 1)
    Matrix([[0.5,   0],
            [  0, 0.5]])
    """
    from itertools import product
    A = _square_matrix(A)
    keep = [keep] if isinstance(keep, int) else list(keep)
    total = 1
    for d in dims:
        total *= d
    if total != A.shape[0]:
        raise ValueError("the product of dims must be the size of the matrix")
    if any(not 0 <= k < len(dims) for k in keep) or len(set(keep)) != len(keep):
        raise ValueError("keep must have numbers of parts, from 0 on")
    rest = [k for k in range(len(dims)) if k not in keep]

    def place(kept, summed):
        parts, out = dict(zip(keep, kept)), 0
        parts.update(zip(rest, summed))
        for k, d in enumerate(dims):
            out = out * d + parts[k]
        return out
    kept = list(product(*[range(dims[k]) for k in keep]))
    summed = list(product(*[range(dims[k]) for k in rest]))
    return Matrix([[sum((A[place(a, s), place(b, s)] for s in summed), Num(0)) for b in kept] for a in kept])


@_more_digits
def projection_equivalence(p, q, algebra=None):
    """Find out if two projections are equivalent in the sense of Murray and von Neumann.

    Parameters
    ----------
    p, q : Matrix or list
        Orthogonal projections.
    algebra : CStarAlgebra, optional
        Where the answer must be. All matrices if you leave it out.

    Returns
    -------
    Matrix or None
        A partial isometry v in the algebra with v^H v = p and v v^H = q, or None if there is none.

    Raises
    ------
    ValueError
        If p or q isn't a projection.

    See Also
    --------
    CStarAlgebra.rank_vector : Equivalent projections have the same.
    polar_decomposition : Used for it.

    Examples
    --------
    >>> v = projection_equivalence([[1, 0], [0, 0]], [[0, 0], [0, 1]])
    >>> v.H @ v, v @ v.H
    (Matrix([[1, 0],
            [0, 0]]), Matrix([[0, 0],
            [0, 1]]))
    >>> diagonal = CStarAlgebra(Matrix([[1, 0], [0, 2]]))
    >>> projection_equivalence([[1, 0], [0, 0]], [[0, 0], [0, 1]], diagonal) is None
    True
    """
    p, q = _square_matrix(p), _square_matrix(q)
    if p.shape != q.shape or any(not _is_zero(x @ x - x, Num(1), 30) or not _is_zero(x - x.H, Num(1), 30) for x in (p, q)):
        raise ValueError("this needs two orthogonal projections of the same size")
    n = p.shape[0]
    if algebra is None:
        algebra = CStarAlgebra.from_blocks([n])
    if algebra.rank_vector(p) != algebra.rank_vector(q):
        return None
    # q X p for an X in the algebra that isn't special has full rank from p to q. Its polar part is v.
    from ..operator_theory.finite_operators import polar_decomposition
    X = Matrix.zeros(n)
    for k, B in enumerate(algebra._basis):
        X = X + B * (Num(1) + sqrt(Num(2 * k + 3)) / 7)
    return polar_decomposition(q @ X @ p)[0]


def _probability(p):
    p = _real(p, "p")
    if not 0 <= p <= 1:
        raise ValueError("p must be from 0 to 1")
    return p


def depolarizing_map(p, n=2):
    """The channel that replaces a state by the one with trace, with probability p.

    Parameters
    ----------
    p : number
        The probability, from 0 to 1.
    n : int, optional
        The size of the matrices.

    Returns
    -------
    CompletelyPositiveMap
        X -> (1 - p)*X + p*trace(X)/n.

    See Also
    --------
    dephasing_map, amplitude_damping_map : Other kinds of noise.

    Examples
    --------
    >>> s = depolarizing_map(0.5)(State([[1, 0], [0, 0]]))
    >>> round(s.density[0, 0], 40), round(s.density[1, 1], 40)
    (Num('0.75'), Num('0.25'))
    """
    p = _probability(p)
    units = [Matrix([[Num(int((i, j) == (r, s))) for s in range(n)] for r in range(n)]) for i in range(n) for j in range(n)]
    return CompletelyPositiveMap([Matrix.identity(n) * sqrt(1 - p)] + [E * sqrt(p / n) for E in units])


def dephasing_map(p, n=2):
    """The channel that sets all numbers off the diagonal to 0, with probability p.

    Parameters
    ----------
    p : number
        The probability, from 0 to 1.
    n : int, optional
        The size of the matrices.

    Returns
    -------
    CompletelyPositiveMap
        The channel.

    See Also
    --------
    depolarizing_map, amplitude_damping_map : Other kinds of noise.

    Examples
    --------
    >>> dephasing_map(0.75)(Matrix([[0.5, 0.5], [0.5, 0.5]]))
    Matrix([[  0.5, 0.125],
            [0.125,   0.5]])
    """
    p = _probability(p)
    units = [Matrix([[Num(int(i == r == s)) for s in range(n)] for r in range(n)]) for i in range(n)]
    return CompletelyPositiveMap([Matrix.identity(n) * sqrt(1 - p)] + [E * sqrt(p) for E in units])


def amplitude_damping_map(p):
    """The channel on 2x2 matrices that takes the second state to the first one with probability p, like an atom that sends out light.

    Parameters
    ----------
    p : number
        The probability, from 0 to 1.

    Returns
    -------
    CompletelyPositiveMap
        The channel.

    See Also
    --------
    depolarizing_map, dephasing_map : Other kinds of noise.

    Examples
    --------
    >>> f = amplitude_damping_map(0.25)
    >>> f(Matrix([[0, 0], [0, 1]]))
    Matrix([[0.25,    0],
            [   0, 0.75]])
    >>> f.invariant_state().density
    Matrix([[1, 0],
            [0, 0]])
    """
    p = _probability(p)
    return CompletelyPositiveMap([Matrix([[1, 0], [0, sqrt(1 - p)]]), Matrix([[0, sqrt(p)], [0, 0]])])
