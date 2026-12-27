"""Hermitian and sesquilinear forms: lengths and angles that you choose, also with minus signs."""

from ..core.num import I, Num
from ..core.functions import sqrt
from ..core.matrix import inverse, Matrix
from ..core.vector import Vector
from .linear_maps import _matrix_of, LinearMap
from .row_reduction import _guarded, null_space, _vectors
from .subspaces import Subspace

__all__ = ["SesquilinearForm", "takagi"]


def _as_vector(v):
    return v if isinstance(v, Vector) else Vector(v)


def _size(A):
    return max(abs(c) for row in A.entries for c in row)


def _sign(v):
    return (v > 0) - (v < 0)


def _tidy(A, size):
    """A without what is only rounding noise next to size."""
    tiny = size * Num(10) ** -(Num.precision - 12)
    return Matrix([[Num(c.real if abs(c.real) > tiny else 0, c.imag if abs(c.imag) > tiny else 0)
                    for c in row] for row in A.entries])


class SesquilinearForm:
    """A form B(x, y) on complex vectors: linear in y, and conjugate linear in x.

    Parameters
    ----------
    G : Matrix, list or function
        The matrix of the form, so that B(x, y) = ``x^H G y``, or a function of two Vectors.
    n : int, optional
        How many parts the vectors have. You need it if G is a function.

    Raises
    ------
    ValueError
        If the matrix isn't square, you leave out n for a function, or the function isn't sesquilinear.

    See Also
    --------
    inner : The usual inner product, whose matrix is the identity.
    LinearMap : A matrix as a map instead of a form.
    ComplexStructure : Gives a Hermitian form for each real inner product that fits it.

    Notes
    -----
    Sesquilinear means "one and a half times linear": ``B(a*x, b*y) = conjugate(a)*b*B(x, y)``, as for
    `inner`. ``B(x)`` is short for B(x, x), and .matrix is G. Forms can be added and multiplied by numbers.

    The form is Hermitian if B(y, x) is the conjugate of B(x, y), and then B(x, x) is real. If it is above 0
    for every x but 0, it is an inner product. The others are used too: the one with signature (1, 3, 0)
    measures spacetime.

    Examples
    --------
    >>> B = SesquilinearForm([[2, I], [-I, 2]])
    >>> B(Vector(1, 0), Vector(0, 1)), B(Vector(0, 1), Vector(1, 0))
    (Num('i'), Num('-i'))
    >>> B.is_hermitian(), B.is_positive_definite()
    (True, True)

    One that is 0 for some vectors:

    >>> M = SesquilinearForm([[1, 0], [0, -1]])
    >>> M(Vector(1, I)), M.signature()
    (Num('0'), (1, 1, 0))

    A Hermitian form is known when you only know B(x, x):

    >>> SesquilinearForm.from_quadratic(lambda x: abs(x[0] + I*x[1])**2, 2)
    SesquilinearForm([[1, i], [-i, 1]])
    """

    def __init__(self, G, n=None):
        if isinstance(G, SesquilinearForm):
            G = G.matrix
        if callable(G) and not isinstance(G, (Matrix, LinearMap)):
            if n is None:
                raise ValueError("for a function, give the size of the vectors: SesquilinearForm(f, n)")
            units = _units(n)
            f, G = G, Matrix([[G(u, v) for v in units] for u in units])
            x = Vector([Num(j + 2) / 3 + I * (j + 1) for j in range(n)])
            y = Vector([Num(5 - j) / 7 - I * j / 3 for j in range(n)])
            right = _value(G, x, y)
            if abs(f(x, y) - right) > Num(10) ** -(Num.precision - 5) * (1 + abs(right)):
                raise ValueError("that function isn't sesquilinear: it must be linear in the second vector "
                                 "and conjugate linear in the first")
        self.matrix = _matrix_of(G, fast=None)
        if not self.matrix.is_square():
            raise ValueError("a form needs a square matrix")

    @classmethod
    def from_quadratic(cls, q, n):
        """The Hermitian form with B(x, x) = q(x).

        It uses the polarization identity, which gets B(x, y) from q at x + y, x - y, x + iy and x - iy.
        A ValueError if q doesn't come from such a form, such as when it is not real."""
        units = _units(n)

        def entry(x, y):
            return (Num(q(x + y)) - q(x - y) - I * (Num(q(x + I * y)) - q(x - I * y))) / 4
        B = cls(Matrix([[entry(x, y) for y in units] for x in units]))
        x = Vector([Num(j + 2) / 3 + I * (j * j - 1) for j in range(n)])
        size = _size(B.matrix) * abs(x) ** 2 + 1
        if not B.is_hermitian() or abs(B(x) - q(x)) > size * Num(10) ** -(Num.precision - 8):
            raise ValueError("no Hermitian form gives that function")
        return B

    @classmethod
    def standard(cls, plus, minus=0, zero=0):
        """The form with this signature that is 1, -1 or 0 on each unit vector, and has nothing else."""
        return cls(Matrix.diagonal([1] * plus + [-1] * minus + [0] * zero))

    @property
    def n(self):
        """How many parts the vectors have."""
        return self.matrix.shape[0]

    def __call__(self, x, y=None):
        x = _as_vector(x)
        return _value(self.matrix, x, x if y is None else _as_vector(y))

    def __repr__(self):
        rows = ", ".join(f"[{', '.join(map(str, row))}]" for row in self.matrix.entries)
        return f"SesquilinearForm([{rows}])"

    def __eq__(self, other):
        return self.matrix == other.matrix if isinstance(other, SesquilinearForm) else NotImplemented

    __hash__ = None

    def __add__(self, other):
        return SesquilinearForm(self.matrix + other.matrix) if isinstance(other, SesquilinearForm) else NotImplemented

    def __sub__(self, other):
        return SesquilinearForm(self.matrix - other.matrix) if isinstance(other, SesquilinearForm) else NotImplemented

    def __neg__(self):
        return SesquilinearForm(-self.matrix)

    def __mul__(self, k):
        return SesquilinearForm(self.matrix * Num(k))

    __rmul__ = __mul__

    def __truediv__(self, k):
        return SesquilinearForm(self.matrix / Num(k))

    # ---- what kind it is ----

    def is_hermitian(self):
        """Is B(y, x) always the conjugate of B(x, y)?"""
        return self.matrix.is_hermitian()

    def is_skew_hermitian(self):
        """Is B(y, x) always minus the conjugate of B(x, y)? Then B(x, x) is imaginary."""
        return (I * self.matrix).is_hermitian()

    def is_positive_definite(self):
        """Is it an inner product: Hermitian, and above 0 for every x but 0?"""
        return self.matrix.is_positive_definite()

    def is_nondegenerate(self):
        """Is 0 the only vector that gives 0 with every other one?"""
        return self.radical().dim == 0

    def _need_hermitian(self):
        if not self.is_hermitian():
            raise ValueError("this needs a Hermitian form")

    def signature(self):
        """How many plus signs, minus signs and zeros the form has, when it is written with nothing else.

        Sylvester's law of inertia says that these three numbers are the same in every basis. A ValueError if
        the form isn't Hermitian."""
        signs = [_sign(v) for v in self._diagonal()[1]]
        return signs.count(1), signs.count(-1), signs.count(0)

    @_guarded()
    def _eigen(self):
        from ..operator_theory.finite_operators import _hermitian_eigen
        pairs = _hermitian_eigen(Matrix(self.matrix, fast=False))
        tiny = max(abs(v) for v, _ in pairs) * Num(10) ** -(12 if self.matrix.is_fast else Num.precision - 30)
        return [(v if abs(v) > tiny else Num(0), x) for v, x in pairs]

    def _diagonal(self):
        self._need_hermitian()
        pairs = self._eigen()
        return [x for _, x in pairs], [v for v, _ in pairs]

    # ---- its parts ----

    def hermitian_parts(self):
        """The two Hermitian forms H and K with B = H + i K, like the real and imaginary part of a number."""
        G = self.matrix
        return SesquilinearForm((G + G.H) / 2), SesquilinearForm((G - G.H) / (2 * I))

    def radical(self):
        """Every y with B(x, y) = 0 for all x, as a Subspace. It is only 0 if the form is nondegenerate."""
        return null_space(self.matrix)

    def orthogonal_complement(self, *vectors):
        """Every y with B(x, y) = 0 for all x in a Subspace, or for all of these vectors.

        With minus signs in the form, it can share vectors with the subspace itself."""
        S = vectors[0] if len(vectors) == 1 and isinstance(vectors[0], Subspace) else Subspace(vectors)
        if not S.basis:
            return Subspace(_units(self.n))
        return null_space(S.matrix().H @ self.matrix)

    # ---- bases ----

    def gram_matrix(self, *vectors):
        """The Matrix of B(v, w) for every two of these vectors."""
        vectors = _vectors(vectors)
        return Matrix([[self(v, w) for w in vectors] for v in vectors])

    def in_basis(self, *vectors):
        """The form in the coordinates of another basis. Its matrix is ``P^H G P``, with the basis as the
        columns of P. (For a LinearMap it would be ``P^-1 G P``.)"""
        P = Matrix.from_columns(*_vectors(vectors))
        return SesquilinearForm(P.H @ self.matrix @ P)

    def orthogonal_basis(self):
        """A basis in which the form is only signs: a list of Vectors with B(v, v) = 1, then those with -1,
        then those with 0, and B(v, w) = 0 for two different ones. The form must be Hermitian."""
        vectors, values = self._diagonal()

        @_guarded()
        def scaled():
            return [(_sign(v), x / sqrt(abs(v)) if v else x) for v, x in zip(values, vectors)]
        found = scaled()
        return [x for sign in (1, -1, 0) for s, x in found if s == sign]

    def gram_schmidt(self, *vectors):
        """Turn vectors into orthonormal ones for this inner product, with the same span. Those that are made
        of the ones before them are left out. The form must be positive definite."""
        if not self.is_positive_definite():
            raise ValueError("this needs a positive definite form. orthogonal_basis works for any Hermitian one")
        vectors = _vectors(vectors)

        @_guarded()
        def work():
            out = []
            tiny = Num(10) ** -(Num.precision - 30) * max(sqrt(self(v).real) for v in vectors)
            for w in vectors:
                for _ in range(2):
                    for q in out:
                        w = w - q * self(q, w)
                size = sqrt(self(w).real)
                if size > tiny:
                    out.append(w / size)
            return out
        return work()

    # ---- maps ----

    @_guarded()
    def _adjoint(self, T):
        G = self.matrix
        return inverse(G) @ T.H @ G

    def adjoint(self, T):
        """The adjoint of a map for this form: the LinearMap with B(T* x, y) = B(x, T y).

        For the usual inner product it is the conjugate transpose. The form must be Hermitian and
        nondegenerate."""
        self._need_hermitian()
        return LinearMap(self._adjoint(_matrix_of(T)))

    def is_isometry(self, T):
        """Does T keep the form: B(T x, T y) = B(x, y)? For the usual inner product those are the unitary maps,
        and for the signature (1, 3, 0) the Lorentz transformations."""
        T, G = _matrix_of(T), self.matrix
        size = max(_size(T), Num(1)) ** 2 * _size(G)
        return _size(T.H @ G @ T - G) <= size * Num(10) ** -(Num.precision - 6)


def _units(n):
    return [Vector([int(i == j) for i in range(n)]) for j in range(n)]


def _value(G, x, y):
    if len(x) != G.shape[0] or len(y) != G.shape[0]:
        raise ValueError(f"this form is for vectors with {G.shape[0]} parts")
    image = G @ y
    return sum((a.conjugate() * b for a, b in zip(x, image)), Num(0))


@_guarded()
def takagi(A):
    """Takagi's factorization of a complex symmetric matrix: A = U D U^T, with U unitary.

    Parameters
    ----------
    A : Matrix
        A symmetric matrix, the same as its transpose without a conjugate. It can be complex.

    Returns
    -------
    tuple
        ``(U, values)``: a unitary Matrix, and the list of numbers on the diagonal of D. They are the singular
        values of A, so they are 0 or more, the largest first.

    Raises
    ------
    ValueError
        If A isn't symmetric.

    See Also
    --------
    svd : For any matrix, with two different unitary matrices.
    diagonalize : With an inverse in place of the transpose.
    SesquilinearForm.orthogonal_basis : The same for Hermitian matrices, with the conjugate transpose.

    Notes
    -----
    A complex symmetric matrix can't always be diagonalized, but this always works. It turns a quadratic
    form ``x^T A x`` into a sum of squares, for example for the masses of neutrinos.

    Examples
    --------
    >>> A = Matrix([[1, I], [I, -1]])
    >>> is_diagonalizable(A)
    False
    >>> U, values = takagi(A)
    >>> values
    [Num('2'), Num('0')]
    >>> norm(U @ Matrix.diagonal(values) @ U.T - A) < 1e-45
    True
    """
    from ..operator_theory.finite_operators import _hermitian_eigen
    A = _matrix_of(A)
    if not A.is_symmetric():
        raise ValueError("takagi needs a symmetric matrix: the same as its transpose, without a conjugate")
    n, size = A.shape[0], _size(A)
    # A conjugate(u) = s u is a real equation for the parts of u = x + iy, with a real symmetric matrix
    parts = [[c.real for c in row] + [c.imag for c in row] for row in A.entries] + \
            [[c.imag for c in row] + [-c.real for c in row] for row in A.entries]
    pairs = [(v, Vector([Num(x[k], x[n + k]) for k in range(n)])) for v, x in _hermitian_eigen(Matrix(parts))[:n]]
    tiny = size * Num(10) ** -(Num.precision - 30)
    columns, values = [x for v, x in pairs if v > tiny], [v for v, _ in pairs if v > tiny]
    if len(columns) < n:                       # any orthonormal basis of the rest will do
        from .orthogonality import gram_schmidt
        rest = Subspace(columns, n).complement() if columns else Subspace(_units(n))
        columns += gram_schmidt(rest.basis)
        values += [Num(0)] * (n - len(values))
    return _tidy(Matrix.from_columns(*columns), Num(1)), values
