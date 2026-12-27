"""Linear transformations."""

from ..core.num import I, Num
from ..core.vector import Vector
from ..core.matrix import det, inverse, Matrix, solve
from .row_reduction import column_space, null_space, nullity, rank, _as_matrix, _vectors
from .subspaces import Subspace

__all__ = ["LinearMap"]


class LinearMap:
    """A linear map, from a matrix or from a function on Vectors.

    Parameters
    ----------
    f : Matrix or function
        The matrix, or a function that takes a Vector and returns one.
    n : int, optional
        How many parts the input has. You need it if f is a function.

    Raises
    ------
    ValueError
        If f is a function and you leave out n, or the function isn't linear.

    See Also
    --------
    Matrix : Has the same information, as a table.
    AntilinearMap : Takes i to -i, like a conjugate.
    rref, eigenvalues, det : These and other functions for matrices take a LinearMap too.

    Notes
    -----
    .matrix is the matrix. ``T(v)`` applies the map. ``T @ R`` or ``T * R`` does R and then T. ``T +
    R``, ``2*T`` and ``T**3`` work as well.

    If f is a function, it is tried on a couple of vectors to see that it is linear. That catches
    most mistakes, but it isn't a proof.

    Examples
    --------
    >>> R = LinearMap(lambda v: Vector(-v[1], v[0]), 2)
    >>> R
    <linear map from 2-space to 2-space, matrix Matrix([[0, -1],
            [1,  0]])>
    >>> R(Vector(1, 0))
    Vector(0, 1)
    >>> (R @ R).matrix
    Matrix([[-1,  0],
            [ 0, -1]])
    >>> R.is_bijective()
    True

    Complex numbers work everywhere:

    >>> S = LinearMap([[0, 1 - I], [1 + I, 0]])
    >>> S.is_self_adjoint(), S.is_unitary()
    (True, False)
    >>> S.eigenspaces()[0]
    (Num('-1.4142135623730950488016887242096980785696718753769'), <1-dimensional subspace of 2-space, spanned by Vector(-0.70710678118654752440084436210484903928483593768847 + 0.70710678118654752440084436210484903928483593768847i, 1)>)
    """

    def __init__(self, f, n=None):
        if isinstance(f, Matrix):
            self.matrix = f
        elif isinstance(f, LinearMap):
            self.matrix = f.matrix
        elif callable(f):
            if n is None:
                raise ValueError("for a function, give the input dimension: LinearMap(f, n)")
            columns = []
            for j in range(n):
                e = Vector([1 if i == j else 0 for i in range(n)])
                out = f(e)
                columns.append(out if isinstance(out, Vector) else Vector([out]))
            self.matrix = Matrix.from_columns(*columns)
            # check that f really is linear, on a couple of vectors
            u = Vector([Num(j + 2) / 3 for j in range(n)])
            w = Vector([Num(5 - j) / 7 for j in range(n)])

            def fits(v, expect):
                out = f(v)
                out = out if isinstance(out, Vector) else Vector([out])
                return all(abs(a - b) <= Num(10) ** -(Num.precision - 5) * (1 + abs(b))
                           for a, b in zip(out, expect))
            if not fits(2 * u - w, 2 * (self.matrix @ u) - self.matrix @ w):
                raise ValueError("that function isn't linear")
            if not fits(u + I * w, self.matrix @ u + I * (self.matrix @ w)):
                raise ValueError("that function is only linear for real numbers: it does something else to I times "
                                 "a vector. If it takes conjugates, use AntilinearMap")
        else:
            self.matrix = _as_matrix(f)

    @property
    def shape(self):
        """How many parts the output has, and how many the input has."""
        return self.matrix.shape

    def __call__(self, v):
        return self.matrix @ (v if isinstance(v, Vector) else Vector(v))

    def __repr__(self):
        m, n = self.shape
        return f"<linear map from {n}-space to {m}-space, matrix {self.matrix}>"

    def kernel(self):
        """Everything the map sends to 0, as a Subspace."""
        return null_space(self.matrix)

    def image(self):
        """Everything the map can give, as a Subspace."""
        return column_space(self.matrix)

    @property
    def rank(self):
        """The dimension of the image."""
        return rank(self.matrix)

    @property
    def nullity(self):
        """The dimension of the kernel."""
        return nullity(self.matrix)

    def is_injective(self):
        """Whether different inputs always give different outputs."""
        return self.nullity == 0

    def is_surjective(self):
        """Whether the map can give every vector."""
        return self.rank == self.shape[0]

    def is_bijective(self):
        """Whether the map is injective and surjective, so that it has an inverse."""
        return self.is_injective() and self.is_surjective()

    def inverse(self):
        """The LinearMap that undoes this one. A ZeroDivisionError if there is none."""
        return LinearMap(inverse(self.matrix))

    def adjoint(self, output_form=None, input_form=None):
        """The adjoint T*: the LinearMap with inner(T* w, v) = inner(w, T v). Its matrix is the conjugate transpose.

        For other inner products, give the SesquilinearForm of the output, and that of the input if it is another
        one."""
        if output_form is None and input_form is None:
            return LinearMap(self.matrix.H)
        from .forms import SesquilinearForm
        if input_form is None and self.shape[0] == self.shape[1]:
            input_form = output_form
        G, K = (SesquilinearForm(Matrix.identity(n) if form is None else form)
                for form, n in zip((output_form, input_form), self.shape))
        return LinearMap(solve(K.matrix.H, self.matrix.H @ G.matrix.H))

    def conjugate(self):
        """The map whose matrix has the conjugate of each number."""
        return LinearMap(self.matrix.conjugate())

    def trace(self):
        """The sum of the diagonal, which is the same in every basis. Also the sum of all eigenvalues."""
        return self.matrix.trace()

    def determinant(self):
        """How many times larger the map makes volumes. For complex numbers, volumes grow by ``|det|**2``."""
        return det(self.matrix)

    def is_self_adjoint(self):
        """Is it its own adjoint? Then all eigenvalues are real."""
        return self.matrix.is_hermitian()

    def is_unitary(self):
        """Does it keep all lengths, and have an inverse? Then the adjoint is the inverse."""
        return self.matrix.is_unitary()

    def is_normal(self):
        """Does it commute with its adjoint? Exactly then there is an orthonormal basis of eigenvectors."""
        A = self.matrix
        return A.is_square() and (A @ A.H)._close(A.H @ A)

    def eigenspaces(self):
        """A list of each eigenvalue with its Subspace of eigenvectors, also for complex eigenvalues."""
        from .eigen import eigenvectors
        return [(value, Subspace(vectors)) for value, _, vectors in eigenvectors(self.matrix)]

    def is_invariant(self, S):
        """Does the map keep every vector of a Subspace inside it?"""
        return all(self(v) in S for v in S.basis)

    def __eq__(self, other):
        return self.matrix == other.matrix if isinstance(other, LinearMap) else NotImplemented

    __hash__ = None

    def __matmul__(self, other):
        from .complex_structures import AntilinearMap
        if isinstance(other, AntilinearMap):
            return NotImplemented
        other = other if isinstance(other, LinearMap) else LinearMap(other)
        return LinearMap(self.matrix @ other.matrix)

    def __mul__(self, other):
        if isinstance(other, (LinearMap, Matrix)):
            return self @ other
        if isinstance(other, Vector):
            return self(other)
        return LinearMap(self.matrix * other)

    def __rmul__(self, k):
        return LinearMap(k * self.matrix)

    def __add__(self, other):
        return LinearMap(self.matrix + LinearMap(other).matrix)

    def __sub__(self, other):
        return LinearMap(self.matrix - LinearMap(other).matrix)

    def __neg__(self):
        return LinearMap(-self.matrix)

    def __pow__(self, k):
        return LinearMap(self.matrix ** k)

    def in_basis(self, basis_vectors, output_basis=None):
        """The matrix of the map in another basis.

        Parameters
        ----------
        basis_vectors : list of Vector
            The basis for the input.
        output_basis : list of Vector, optional
            The basis for the output. The same one if left out.

        Returns
        -------
        Matrix
            It takes coordinates in the first basis and gives coordinates in the second.

        Examples
        --------
        >>> T = LinearMap(Matrix([[2, 1], [1, 2]]))
        >>> T.in_basis([Vector(1, 1), Vector(1, -1)])
        Matrix([[3, 0],
                [0, 1]])
        """
        B = Matrix.from_columns(*_vectors([basis_vectors]))
        C = B if output_basis is None else Matrix.from_columns(*_vectors([output_basis]))
        return solve(C, self.matrix @ B)


def _matrix_of(A, fast=False):
    """The Matrix behind A. A fast one is turned into an ordinary one unless
    fast is None, because most methods need every step to be accurate."""
    return Matrix(A.matrix if isinstance(A, LinearMap) else _as_matrix(A), fast=fast)
