"""Linear transformations."""

from ..core.num import Num
from ..core.vector import Vector
from ..core.matrix import inverse, Matrix, solve
from .row_reduction import column_space, null_space, nullity, rank, _as_matrix, _vectors

__all__ = ["LinearMap"]


class LinearMap:
    """A linear transformation, from a matrix or a function on Vectors.

        T = LinearMap(Matrix([[1, 2], [3, 4]]))
        R = LinearMap(lambda v: Vector(-v[1], v[0]), 2)   # rotate by 90 degrees
        T(Vector(1, 1)), T.matrix
        T.kernel(), T.image(), T.rank, T.nullity
        T.is_injective(), T.is_surjective(), T.is_bijective()
        T @ R  (or T * R)     # do R, then T
        T.inverse(), T + R, 2 * T
        T.in_basis([b1, b2])  # its matrix in another basis
        eigenvalues(T), eigenvectors(T), det(T) work too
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
            out = f(2 * u - w)
            expect = 2 * (self.matrix @ u) - self.matrix @ w
            out = out if isinstance(out, Vector) else Vector([out])
            if any(abs(a - b) > Num(10) ** -(Num.precision - 5) * (1 + abs(b))
                   for a, b in zip(out, expect)):
                raise ValueError("that function isn't linear")
        else:
            self.matrix = _as_matrix(f)

    @property
    def shape(self):
        """(output dimension, input dimension)."""
        return self.matrix.shape

    def __call__(self, v):
        return self.matrix @ (v if isinstance(v, Vector) else Vector(v))

    def __repr__(self):
        m, n = self.shape
        return f"<linear map from {n}-space to {m}-space, matrix {self.matrix}>"

    def kernel(self):
        return null_space(self.matrix)

    def image(self):
        return column_space(self.matrix)

    @property
    def rank(self):
        return rank(self.matrix)

    @property
    def nullity(self):
        return nullity(self.matrix)

    def is_injective(self):
        return self.nullity == 0

    def is_surjective(self):
        return self.rank == self.shape[0]

    def is_bijective(self):
        return self.is_injective() and self.is_surjective()

    def inverse(self):
        return LinearMap(inverse(self.matrix))

    def __matmul__(self, other):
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
        """The matrix of the map with respect to other bases."""
        B = Matrix.from_columns(*_vectors([basis_vectors]))
        C = B if output_basis is None else Matrix.from_columns(*_vectors([output_basis]))
        return solve(C, self.matrix @ B)


def _matrix_of(A, fast=False):
    """The Matrix behind A. A fast one is turned into an ordinary one unless
    fast is None, because most methods need every step to be accurate."""
    return Matrix(A.matrix if isinstance(A, LinearMap) else _as_matrix(A), fast=fast)
