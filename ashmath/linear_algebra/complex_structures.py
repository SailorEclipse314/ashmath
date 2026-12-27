"""Real vectors as complex ones and back: complex structures, and maps that are linear up to a conjugate."""

from ..core.num import I, Num
from ..core.matrix import inverse, Matrix
from ..core.vector import Vector
from .forms import _as_vector, SesquilinearForm, _size, _units
from .linear_maps import _matrix_of, LinearMap
from .row_reduction import _guarded, null_space
from .subspaces import _independent_subset, Subspace

__all__ = ["ComplexStructure", "AntilinearMap", "realify", "complexify"]


def _same(A, B, size=None):
    size = max(_size(A), _size(B), Num(1)) if size is None else size
    return _size(A - B) <= size * Num(10) ** -(Num.precision - 8)


def _blocks(A, B, C, D):
    return Matrix([list(r) + list(s) for r, s in zip(A.entries, B.entries)] +
                  [list(r) + list(s) for r, s in zip(C.entries, D.entries)])


def realify(x):
    """A complex vector or matrix as a real one that is twice as large.

    Parameters
    ----------
    x : Vector, Matrix or LinearMap
        The complex one.

    Returns
    -------
    Vector or Matrix
        For a vector, all real parts and then all imaginary parts. For a matrix A + i B it is
        ``[[A, -B], [B, A]]``, which does the same to those vectors.

    See Also
    --------
    complexify : The opposite.
    ComplexStructure : Other ways to see real vectors as complex ones.

    Notes
    -----
    Sums and products of matrices stay sums and products, and the conjugate transpose becomes the transpose.
    So Hermitian matrices become symmetric and unitary ones orthogonal. The determinant becomes
    ``|det|**2``.

    Examples
    --------
    >>> realify(Vector(1 + 2*I, 3))
    Vector(1, 3, 2, 0)
    >>> realify(Matrix([[I]]))
    Matrix([[0, -1],
            [1,  0]])
    """
    if isinstance(x, (Matrix, LinearMap)):
        A = _matrix_of(x)
        real, imag = (Matrix([[getattr(c, part) for c in row] for row in A.entries]) for part in ("real", "imag"))
        return _blocks(real, -imag, imag, real)
    x = _as_vector(x)
    return Vector([c.real for c in x] + [c.imag for c in x])


def complexify(x):
    """A real vector or matrix as a complex one that is half as large.

    Parameters
    ----------
    x : Vector, Matrix or LinearMap
        The real one, with an even number of rows and columns.

    Returns
    -------
    Vector or Matrix
        For a vector, the first half as real parts and the second half as imaginary parts. A matrix must
        look like ``[[A, -B], [B, A]]`` and gives A + i B.

    Raises
    ------
    ValueError
        If the size is odd, x isn't real, or the matrix has another shape. Then it is no complex linear map.

    See Also
    --------
    realify : The opposite.
    ComplexStructure.split : The complex linear part of any real matrix.

    Examples
    --------
    >>> complexify(Matrix([[0, -1], [1, 0]]))
    Matrix([[i]])
    >>> complexify(Vector(1, 3, 2, 0))
    Vector(1 + 2i, 3)
    """
    if isinstance(x, (Matrix, LinearMap)):
        A = _matrix_of(x)
        if A.shape[0] % 2 or A.shape[1] % 2:
            raise ValueError("complexify needs an even number of rows and of columns")
        m, n = A.shape[0] // 2, A.shape[1] // 2
        if not all(c.is_real() for row in A.entries for c in row):
            raise ValueError("complexify needs real numbers")
        found = Matrix([[Num(A[i, j], A[m + i, j]) for j in range(n)] for i in range(m)])
        if not _same(realify(found), A):
            raise ValueError("this matrix isn't complex linear: it must look like [[A, -B], [B, A]]")
        return found
    x = _as_vector(x)
    if len(x) % 2 or not all(c.is_real() for c in x):
        raise ValueError("complexify needs an even number of real numbers")
    n = len(x) // 2
    return Vector([Num(x[k], x[n + k]) for k in range(n)])


class ComplexStructure:
    """A complex structure on real vectors: a real matrix J with J**2 = -1, which plays the part of i.

    Parameters
    ----------
    J : Matrix, LinearMap or list
        The matrix. It must be real, and its square must be minus the identity.

    Raises
    ------
    ValueError
        If it isn't real or its square is something else. In an odd number of dimensions there are none.

    See Also
    --------
    realify, complexify : For the usual structure, with the real parts first.
    AntilinearMap : Maps that turn i into -i.
    SesquilinearForm : The form that a structure and an inner product make together.

    Notes
    -----
    With J, a real space of dimension 2n is a complex one of dimension n: (a + b i) v means a v + b J v.
    .matrix is J, and .basis has n real vectors that are a complex basis.

    A real inner product g fits J if turning with J keeps it. Then ω(u, v) = g(J u, v) is a symplectic form,
    and g + i ω is a Hermitian one. Any two of g, J and ω give the third.

    Examples
    --------
    >>> J = ComplexStructure.standard(1)
    >>> J.multiply(1 + 2*I, Vector(1, 0))
    Vector(1, 2)

    A rotation of the plane is a complex number, and a reflection isn't one:

    >>> J.complex_matrix(Matrix([[3, -4], [4, 3]]))
    Matrix([[3 + 4i]])
    >>> J.is_complex_linear(Matrix([[1, 0], [0, -1]]))
    False

    Every real matrix is a complex linear map plus an antilinear one:

    >>> linear, antilinear = J.split(Matrix([[1, 2], [3, 4]]))
    >>> linear
    Matrix([[2.5, -0.5],
            [0.5,  2.5]])
    >>> antilinear
    Matrix([[-1.5, 2.5],
            [ 2.5, 1.5]])
    """

    def __init__(self, J):
        self.matrix = J = _matrix_of(J)
        if not J.is_square() or not all(c.is_real() for row in J.entries for c in row):
            raise ValueError("a complex structure needs a real square matrix")
        if not _same(J @ J, -Matrix.identity(J.shape[0]), max(_size(J), Num(1)) ** 2):
            raise ValueError("the square of a complex structure must be minus the identity")
        chosen, together = [], []
        for e in _units(J.shape[0]):           # a vector is new if neither it nor J of it is made of the others
            if len(_independent_subset(together + [e])) > len(together):
                chosen.append(e)
                together += [e, J @ e]
        self.basis = chosen

    @classmethod
    def standard(cls, n):
        """The usual one in dimension 2n: the first n numbers are real parts, the others imaginary parts."""
        one, zero = Matrix.identity(n), Matrix.zeros(n)
        return cls(_blocks(zero, -one, one, zero))

    @classmethod
    def from_symplectic(cls, omega):
        """A structure that fits a symplectic form, which is a real antisymmetric matrix with an inverse.

        For the J that comes out, ω(u, J v) is an inner product. There are many, and this is the one closest to
        the usual inner product: ω in units of its own size."""
        W = _matrix_of(omega)
        if not all(c.is_real() for row in W.entries for c in row) or not _same(W.T, -W):
            raise ValueError("a symplectic form needs a real antisymmetric matrix")
        if not W.is_invertible():
            raise ValueError("a symplectic form needs a matrix with an inverse")

        @_guarded()
        def work():
            from .matrix_functions import sqrtm
            J = -inverse(sqrtm(W.T @ W)) @ W
            return Matrix([[c.real for c in row] for row in J.entries])
        return cls(work())

    @property
    def dim(self):
        """The complex dimension, half of the real one."""
        return self.matrix.shape[0] // 2

    def __repr__(self):
        rows = ", ".join(f"[{', '.join(map(str, row))}]" for row in self.matrix.entries)
        return f"ComplexStructure([{rows}])"

    def __eq__(self, other):
        return self.matrix == other.matrix if isinstance(other, ComplexStructure) else NotImplemented

    __hash__ = None

    def __call__(self, v):
        """i times v."""
        return self.matrix @ _as_vector(v)

    def __neg__(self):
        """The conjugate structure, where i goes the other way around."""
        return ComplexStructure(-self.matrix)

    def multiply(self, z, v):
        """The complex number z times the real vector v."""
        z, v = Num(z), _as_vector(v)
        return v * z.real + self(v) * z.imag

    # ---- to complex vectors and back ----

    def _frame(self):
        """The complex basis and then J of it, as columns: from the usual structure to this one."""
        return Matrix.from_columns(*self.basis, *[self(v) for v in self.basis])

    @_guarded()
    def to_complex(self, v):
        """The complex coordinates of a real vector in .basis, as a Vector that is half as long."""
        return complexify(inverse(self._frame()) @ _as_vector(v))

    def to_real(self, w):
        """The real vector with these complex coordinates."""
        return self._frame() @ realify(_as_vector(w))

    def is_complex_linear(self, T):
        """Does the real matrix T commute with J, so that T(i v) = i T(v)?"""
        T = _matrix_of(T)
        return _same(T @ self.matrix, self.matrix @ T, max(_size(T) * _size(self.matrix), Num(1)))

    @_guarded()
    def complex_matrix(self, T):
        """A real matrix that is complex linear as a complex one, in .basis. A ValueError if it isn't."""
        T = _matrix_of(T)
        if not self.is_complex_linear(T):
            raise ValueError("this map isn't complex linear: it doesn't commute with J")
        P = self._frame()
        return complexify(inverse(P) @ T @ P)

    def split(self, T):
        """The two parts of a real matrix: ``(linear, antilinear)``. They add up to T, the first commutes with J,
        and the second turns J into -J. For the derivative of a function, the second is 0 where the function is
        holomorphic (the Cauchy-Riemann equations)."""
        T, J = _matrix_of(T), self.matrix
        turned = J @ T @ J
        return (T - turned) / 2, (T + turned) / 2

    def eigenspaces(self):
        """The complex vectors with J v = i v and those with J v = -i v, as two Subspaces. Each has dimension n,
        and together they are everything. In geometry they are called the types (1, 0) and (0, 1)."""
        one = Matrix.identity(self.matrix.shape[0])
        return null_space(self.matrix - one * I), null_space(self.matrix + one * I)

    # ---- inner products ----

    def _metric(self, g, fit=True):
        n = self.matrix.shape[0]
        g = Matrix.identity(n) if g is None else _matrix_of(g)
        if g.shape != (n, n) or not all(c.is_real() for row in g.entries for c in row) or not g.is_symmetric():
            raise ValueError(f"an inner product here is a real symmetric {n} x {n} matrix")
        if fit and not self.is_compatible(g):
            raise ValueError("this inner product changes when you turn with J. compatible_metric(g) is one that doesn't")
        return g

    def is_compatible(self, g=None):
        """Does J keep the inner product with the matrix g: g(J u, J v) = g(u, v)? The usual one without g."""
        g, J = self._metric(g, fit=False), self.matrix
        return _same(J.T @ g @ J, g, max(_size(J), Num(1)) ** 2 * _size(g))

    def compatible_metric(self, g=None):
        """The matrix of an inner product that J keeps: the average of g and g after a turn with J."""
        g, J = self._metric(g, fit=False), self.matrix
        return (g + J.T @ g @ J) / 2

    def fundamental_form(self, g=None):
        """The antisymmetric matrix of ω(u, v) = g(J u, v), for an inner product that J keeps."""
        return self.matrix.T @ self._metric(g)

    def hermitian_form(self, g=None):
        """The SesquilinearForm h = g + i ω on the complex coordinates, for an inner product that J keeps. Its real
        part is g."""
        g = self._metric(g)
        omega = self.fundamental_form(g)
        return SesquilinearForm(Matrix([[Num((u @ g).dot(v), (u @ omega).dot(v)) for v in self.basis]
                                        for u in self.basis]))


class AntilinearMap:
    """An antilinear map: T(a x + b y) = conjugate(a) T(x) + conjugate(b) T(y).

    Parameters
    ----------
    f : Matrix or function
        The matrix M, for T(v) = M times the conjugate of v, or a function that takes a Vector and returns
        one.
    n : int, optional
        How many parts the input has. You need it if f is a function.

    Raises
    ------
    ValueError
        If f is a function and you leave out n, or the function isn't antilinear.

    See Also
    --------
    LinearMap : Without the conjugates.
    SesquilinearForm : Antilinear in its first vector.
    takagi : For symmetric matrices, finds vectors that such a map only makes longer.

    Notes
    -----
    ``T(v)`` applies the map and .matrix is M. ``T @ R`` does R and then T: for two antilinear maps that is a
    LinearMap, and for one of each an AntilinearMap.

    If T does nothing when you do it twice, it is a real structure, a kind of conjugation, and the vectors
    that it keeps are a real form of the space. If twice is -1, it is a quaternionic structure. Turning back
    time does that to an electron, which is why its states come in pairs.

    Examples
    --------
    >>> T = AntilinearMap(lambda v: Vector(-conjugate(v[1]), conjugate(v[0])), 2)
    >>> T(Vector(I, 1))
    Vector(-1, -i)
    >>> T @ T
    <linear map from 2-space to 2-space, matrix Matrix([[-1,  0],
            [ 0, -1]])>
    >>> T.is_quaternionic_structure(), T.is_real_structure()
    (True, False)

    A conjugation that also swaps the parts, and the vectors that it keeps:

    >>> C = AntilinearMap([[0, 1], [1, 0]])
    >>> C.fixed_vectors()
    [Vector(1, 1), Vector(-i, i)]
    """

    def __init__(self, f, n=None):
        if callable(f) and not isinstance(f, (Matrix, LinearMap, AntilinearMap)):
            if n is None:
                raise ValueError("for a function, give the input dimension: AntilinearMap(f, n)")

            def image(v):
                out = f(v)
                return out if isinstance(out, Vector) else Vector([out])
            self.matrix = Matrix.from_columns(*[image(e) for e in _units(n)])
            v = Vector([Num(j + 2) / 3 + I * (j + 1) for j in range(n)])
            right = self(v)
            if any(abs(a - b) > Num(10) ** -(Num.precision - 5) * (1 + abs(b)) for a, b in zip(image(v), right)):
                raise ValueError("that function isn't antilinear")
        else:
            self.matrix = f.matrix if isinstance(f, AntilinearMap) else _matrix_of(f, fast=None)

    @property
    def shape(self):
        """How many parts the output has, and how many the input has."""
        return self.matrix.shape

    def __call__(self, v):
        return self.matrix @ _as_vector(v).conjugate()

    def __repr__(self):
        m, n = self.shape
        return f"<antilinear map from {n}-space to {m}-space, matrix {self.matrix}>"

    def __eq__(self, other):
        return self.matrix == other.matrix if isinstance(other, AntilinearMap) else NotImplemented

    __hash__ = None

    def __matmul__(self, other):
        if isinstance(other, AntilinearMap):
            return LinearMap(self.matrix @ other.matrix.conjugate())
        if isinstance(other, (Matrix, LinearMap)):
            return AntilinearMap(self.matrix @ _matrix_of(other).conjugate())
        return NotImplemented

    def __rmatmul__(self, other):
        return AntilinearMap(_matrix_of(other) @ self.matrix)

    def __add__(self, other):
        return AntilinearMap(self.matrix + other.matrix) if isinstance(other, AntilinearMap) else NotImplemented

    def __sub__(self, other):
        return AntilinearMap(self.matrix - other.matrix) if isinstance(other, AntilinearMap) else NotImplemented

    def __neg__(self):
        return AntilinearMap(-self.matrix)

    def __rmul__(self, k):
        """k times the map: first T, then times k."""
        return AntilinearMap(Num(k) * self.matrix)

    @_guarded()
    def _inverse(self):
        return inverse(self.matrix).conjugate()

    def inverse(self):
        """The AntilinearMap that undoes this one. A ZeroDivisionError if there is none."""
        return AntilinearMap(self._inverse())

    def adjoint(self):
        """The AntilinearMap with inner(T* x, y) = inner(T y, x)."""
        return AntilinearMap(self.matrix.T)

    def is_antiunitary(self):
        """Does it keep all lengths? By Wigner's theorem, every symmetry of quantum mechanics is a unitary
        map or an antiunitary one."""
        return self.matrix.is_unitary()

    def _twice(self, sign):
        m, n = self.shape
        return m == n and _same((self @ self).matrix, sign * Matrix.identity(n), max(_size(self.matrix), Num(1)) ** 2)

    def is_real_structure(self):
        """Does doing it twice do nothing, as for a conjugate?"""
        return self._twice(1)

    def is_quaternionic_structure(self):
        """Is doing it twice the same as times -1? Then it is the j of quaternions, next to i."""
        return self._twice(-1)

    def fixed_vectors(self):
        """A basis of the vectors with T(v) = v, as a list. Only sums with real coefficients are fixed too. For a
        real structure there are as many as the complex dimension."""
        m, n = self.shape
        if m != n:
            raise ValueError("only a map from a space to itself has fixed vectors")
        # T as a real matrix: first the conjugate, then M
        flip = Matrix.diagonal([1] * n + [-1] * n)
        return [complexify(v) for v in null_space(realify(self.matrix) @ flip - Matrix.identity(2 * n)).basis]
