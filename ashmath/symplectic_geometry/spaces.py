"""Vector spaces with a symplectic form, and quadratic forms on them."""

from ..core.functions import sqrt
from ..core.matrix import Matrix
from ..core.num import I, Num
from ..core.precision import _round_to
from ..core.vector import Vector
from ..linear_algebra.forms import _as_vector, _size, _tidy
from ..linear_algebra.linear_maps import _matrix_of
from ..linear_algebra.row_reduction import _guarded, _vectors, null_space
from ..linear_algebra.subspaces import _independent_subset, Subspace

__all__ = ["gromov_width", "symplectic_eigenvalues", "SymplecticSpace", "williamson"]


def _standard(n):
    """The matrix of dq1*dp1 + ... + dqn*dpn, for coordinates in the order q1, ..., qn, p1, ..., pn."""
    return Matrix([[Num(int(j == i + n) - int(i == j + n)) for j in range(2 * n)] for i in range(2 * n)])


def _tiny(*sizes):
    out = Num(10) ** -(Num.precision - 12)
    for v in sizes:
        out = out * max(v, Num(1))
    return out


class SymplecticSpace:
    """A real vector space with a symplectic form ω, which measures the area between two vectors.

    Parameters
    ----------
    form : int, Matrix or list
        Half of the dimension, for the standard form. Or the matrix W of the form, so that ω(u, v) = ``u^T W v``.

    Raises
    ------
    ValueError
        If the matrix isn't real and antisymmetric, or has no inverse. In an odd number of dimensions there is no such form.

    See Also
    --------
    SymplecticManifold : A form that changes from place to place.
    SesquilinearForm : Forms with lengths and angles.
    ComplexStructure : ω together with a rotation J gives an inner product.
    MatrixGroup : ``MatrixGroup("Sp(4)")`` has the matrices that keep the standard form.

    Notes
    -----
    In the standard space the coordinates q1, ..., qn come first and then their momenta p1, ..., pn, and ω(u, v) is the sum of q_i(u)*p_i(v) - p_i(u)*q_i(v).
    Every vector has ω(v, v) = 0. Each symplectic space is the same as the standard one in the right basis, which `SymplecticSpace.darboux_basis` finds.

    Examples
    --------
    >>> V = SymplecticSpace(2)
    >>> q1, q2, p1, p2 = V.basis
    >>> V(q1, p1), V(p1, q1), V(q1, q2)
    (Num('1'), Num('-1'), Num('0'))
    >>> V.kind(q1, q2), V.kind(q1, p1), V.kind(q1)
    ('Lagrangian', 'symplectic', 'isotropic')

    A squeeze keeps the area, and a stretch in all directions doesn't:

    >>> SymplecticSpace(1).keeps([[2, 0], [0, 0.5]]), SymplecticSpace(1).keeps([[2, 0], [0, 2]])
    (True, False)
    """

    def __init__(self, form):
        if isinstance(form, int):
            if form < 1:
                raise ValueError("the dimension must be 2 or more")
            form = _standard(form)
        self.matrix = W = _matrix_of(form)
        if not W.is_square() or not all(c.is_real() for row in W.entries for c in row):
            raise ValueError("a symplectic form needs a real square matrix")
        if _size(W.T + W) > _tiny(_size(W)):
            raise ValueError("a symplectic form needs an antisymmetric matrix")
        if W.shape[0] % 2 or not W.is_invertible():
            raise ValueError("a symplectic form needs a matrix with an inverse, so the number of dimensions must be even")

    def __repr__(self):
        rows = ", ".join(f"[{', '.join(map(str, row))}]" for row in self.matrix.entries)
        return f"SymplecticSpace([{rows}])"

    def __eq__(self, other):
        return self.matrix == other.matrix if isinstance(other, SymplecticSpace) else NotImplemented

    __hash__ = None

    @property
    def dimension(self):
        """How many parts the vectors have. It is even."""
        return self.matrix.shape[0]

    @property
    def basis(self):
        """The unit vectors."""
        return [Vector([Num(int(i == j)) for j in range(self.dimension)]) for i in range(self.dimension)]

    def __call__(self, u, v):
        """ω(u, v)."""
        u, v = _as_vector(u), _as_vector(v)
        if not len(u) == len(v) == self.dimension:
            raise ValueError(f"the vectors must have {self.dimension} parts")
        w = self.matrix @ v
        return sum((a * b for a, b in zip(u, w)), Num(0))

    # ---- subspaces ----

    def _span(self, vectors):
        S = vectors[0] if len(vectors) == 1 and isinstance(vectors[0], Subspace) else Subspace([_as_vector(v) for v in vectors], self.dimension)
        if any(len(v) != self.dimension for v in S.basis):
            raise ValueError(f"the vectors must have {self.dimension} parts")
        return S

    def complement(self, *vectors):
        """Every v with ω(u, v) = 0 for all these u, as a Subspace. You can also give a Subspace. It can share vectors with it."""
        S = self._span(vectors)
        return null_space(S.matrix().T @ self.matrix) if S.basis else Subspace(self.basis)

    def kind(self, *vectors):
        """What the span of these vectors is, compared to its complement: a str.

        - "isotropic": inside its complement, so ω is 0 on it
        - "coisotropic": its complement is inside it
        - "Lagrangian": both, so it is its own complement, and has half of the dimension
        - "symplectic": the two share only 0, so it is a symplectic space itself
        - "mixed": nothing of these"""
        S = self._span(vectors)
        if not S.basis:
            return "isotropic"
        C = self.complement(S)
        together = len(_independent_subset(list(S.basis) + list(C.basis)))
        inside, outside = together == len(C.basis), together == len(S.basis)
        if inside:
            return "Lagrangian" if outside else "isotropic"
        return "coisotropic" if outside else "symplectic" if together == self.dimension else "mixed"

    @_guarded()
    def darboux_basis(self, *vectors):
        """A basis u1, ..., un, v1, ..., vn in which ω is the standard form: ω(u_i, v_i) = 1, and all others are 0.

        It goes through the unit vectors, or first through those that you give, and takes the parts away that don't fit (as Gram and Schmidt do for lengths)."""
        left, us, vs = _vectors(vectors) + self.basis, [], []
        size = _size(self.matrix)
        while len(us) < self.dimension // 2:
            u = left.pop(0)
            if abs(u) <= _tiny(size):
                continue
            pairs = [(abs(self(u, v)) / max(abs(v), _tiny(size)), k) for k, v in enumerate(left)]
            best = max(p for p, _ in pairs)
            if best <= _tiny(size):
                continue
            k = next(k for p, k in pairs if p >= best / 2)
            v = left.pop(k)
            v = v / self(u, v)
            us.append(u)
            vs.append(v)
            left = [w - u * self(w, v) + v * self(w, u) for w in left]
        return us + vs

    def in_basis(self, *vectors):
        """The space in the coordinates of another basis: its matrix is ``P^T W P``, with these vectors as the columns of P."""
        P = Matrix.from_columns(*_vectors(vectors))
        return SymplecticSpace(P.T @ self.matrix @ P)

    @_guarded()
    def reduced(self, *vectors):
        """The space that is left if you keep to a coisotropic subspace C and don't tell points apart that differ by its complement.

        Returns ``(space, vectors)``: these vectors in C are a basis of the new space. A ValueError if the subspace isn't coisotropic."""
        S = self._span(vectors)
        C = self.complement(S)
        if len(_independent_subset(list(S.basis) + list(C.basis))) != len(S.basis):
            raise ValueError("only a coisotropic subspace can be reduced: its complement must be inside it")
        if len(C.basis) == len(S.basis):
            raise ValueError("this subspace is Lagrangian, so only a point is left")
        chosen = _independent_subset(list(C.basis) + list(S.basis))[len(C.basis):]
        G = Matrix([[self(u, v) for v in chosen] for u in chosen])
        return SymplecticSpace(_tidy(G, _size(G))), chosen

    # ---- maps ----

    def keeps(self, M):
        """Is this matrix symplectic: is ω(M u, M v) = ω(u, v) for all u and v?"""
        M = _matrix_of(M)
        if M.shape != self.matrix.shape:
            raise ValueError(f"this needs a {self.dimension} by {self.dimension} matrix")
        return _size(M.T @ self.matrix @ M - self.matrix) <= _tiny(_size(M), _size(M), _size(self.matrix))

    def transvection(self, v, k=1):
        """The symplectic matrix that adds k*ω(x, v)*v to each x. All symplectic matrices are products of these."""
        v = _as_vector(v)
        row = -(self.matrix @ v)                          # ω(x, v) = x^T W v
        return Matrix([[Num(int(i == j)) - Num(k) * a * b for j, b in enumerate(row)] for i, a in enumerate(v)])

    def quadratic_moment(self, A):
        """The matrix Q for which the flow of H(x) = ``x^T Q x / 2`` is x' = A x. That is the moment map of these motions.

        A ValueError if the flow doesn't keep ω, which means that W A isn't symmetric."""
        A = _matrix_of(A)
        Q = -(self.matrix @ A)
        if _size(Q - Q.T) > _tiny(_size(A), _size(self.matrix)):
            raise ValueError("the flow of this matrix doesn't keep the form, so it has no moment map")
        return (Q + Q.T) / 2

    def complex_structure(self):
        """A ComplexStructure J that fits: ω(u, J v) is an inner product. The Lagrangian subspaces are then those that J turns by a right angle."""
        from ..linear_algebra.complex_structures import ComplexStructure
        return ComplexStructure.from_symplectic(self.matrix)


def _positive(A):
    A = _matrix_of(A)
    if not A.is_square() or A.shape[0] % 2 or not all(c.is_real() for row in A.entries for c in row):
        raise ValueError("this needs a real matrix with an even number of rows and as many columns")
    if _size(A - A.T) > _tiny(_size(A)):
        raise ValueError("the matrix must be symmetric")
    from ..operator_theory.finite_operators import _hermitian_eigen
    pairs = _hermitian_eigen(A)
    if min(v for v, _ in pairs) <= _tiny(_size(A)):
        raise ValueError("the matrix must be positive definite")
    return A, pairs


def _finished(M, digits):
    size = _size(M)
    return Matrix([[_round_to(c, max(abs(c), size), digits) + 0 for c in row] for row in M.entries])


def williamson(A):
    """Williamson's normal form: a symplectic S for which ``S^T A S`` is diagonal, with the same numbers twice.

    Parameters
    ----------
    A : Matrix or list
        A real symmetric matrix that is positive definite, for coordinates in the order q1, ..., qn, p1, ..., pn.

    Returns
    -------
    (Matrix, list of Num)
        S, and the symplectic eigenvalues d1, ..., dn from the smallest on. The diagonal is d1, ..., dn, d1, ..., dn.

    Raises
    ------
    ValueError
        If the matrix isn't of this kind.

    See Also
    --------
    symplectic_eigenvalues : Only the numbers.
    diagonalize : With any basis instead of a symplectic one.
    gromov_width : What the largest of these numbers says about an ellipsoid.

    Notes
    -----
    If ``x^T A x / 2`` is an energy, S gives coordinates in which it is a sum of separate springs, and the d are their frequencies. For the covariance matrix of
    a quantum state in units with ħ = 1, the uncertainty principle says that all d are at least 1/2.

    Examples
    --------
    >>> S, d = williamson([[4, 0], [0, 1]])
    >>> d
    [Num('2')]
    >>> [[f"{v:.3f}" for v in row] for row in (S.T @ Matrix([[4, 0], [0, 1]]) @ S).entries]
    [['2.000', '0.000'], ['0.000', '2.000']]

    Two springs that pull on each other:

    >>> S, d = williamson([[2, -1, 0, 0], [-1, 2, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
    >>> d == [1, sqrt(3)], SymplecticSpace(2).keeps(S)
    (True, True)
    """
    old = Num.precision
    Num.precision = old + 25
    try:
        A, pairs = _positive(A)
        n = A.shape[0] // 2
        from ..operator_theory.finite_operators import _hermitian_eigen
        P = Matrix.from_columns(*[x / abs(x) for _, x in pairs])
        root = P @ Matrix.diagonal([1 / sqrt(v) for v, _ in pairs]) @ P.H                    # A**(-1/2)
        root = Matrix([[c.real for c in row] for row in root.entries])
        K = root @ _standard(n) @ root
        K = (K - K.T) / 2
        # i*K has the eigenvalues 1/d and -1/d. If a + ib belongs to -1/d, then K a = -b/d and K b = a/d
        found = sorted(((-1 / v, x / abs(x)) for v, x in _hermitian_eigen(K * I) if v < 0), key=lambda pair: pair[0])
        firsts = [Vector([c.real * sqrt(Num(2)) for c in x]) for _, x in found]
        seconds = [Vector([c.imag * sqrt(Num(2)) for c in x]) for _, x in found]
        d = [v for v, _ in found]
        S = root @ Matrix.from_columns(*firsts, *seconds) @ Matrix.diagonal([sqrt(v) for v in d + d])
    finally:
        Num.precision = old
    return _finished(S, old), [_round_to(v, v, old) for v in d]


def symplectic_eigenvalues(A):
    """The symplectic eigenvalues of a positive definite matrix: the numbers in Williamson's normal form.

    Parameters
    ----------
    A : Matrix or list
        A real symmetric matrix that is positive definite, for coordinates in the order q1, ..., qn, p1, ..., pn.

    Returns
    -------
    list of Num
        n numbers above 0, from the smallest on. Symplectic matrices don't change them, but other matrices do.

    Raises
    ------
    ValueError
        If the matrix isn't of this kind.

    See Also
    --------
    williamson : Also the change of coordinates.
    eigenvalues : The ordinary ones.

    Examples
    --------
    >>> symplectic_eigenvalues([[9, 0], [0, 1]])
    [Num('3')]
    >>> symplectic_eigenvalues([[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 2, 0], [0, 0, 0, 9]])
    [Num('2'), Num('3')]
    """
    return williamson(A)[1]


def gromov_width(A):
    """The area of the largest ball that a symplectic map can put into an ellipsoid.

    Parameters
    ----------
    A : Matrix or list
        The ellipsoid is where ``x^T A x <= 1``. A is a positive definite matrix, for coordinates in the order q1, ..., qn, p1, ..., pn.

    Returns
    -------
    Num
        pi*r**2 for the radius r of that ball.

    Raises
    ------
    ValueError
        If the matrix isn't of this kind.

    See Also
    --------
    symplectic_eigenvalues : The width is pi divided by the largest of them.

    Notes
    -----
    Gromov showed that symplectic maps are much stiffer than maps that only keep the volume: a ball doesn't fit into a thinner cylinder around the plane of q1
    and p1, however long the cylinder is.

    Examples
    --------
    A long ellipsoid that is thin in q1 and p1. A ball of the same volume would have a much larger area:

    >>> A = Matrix.diagonal([4, 0.01, 4, 0.01])
    >>> gromov_width(A) == pi()/4
    True

    Thin in q1 and q2 is no problem, because it can be squeezed into another shape:

    >>> gromov_width(Matrix.diagonal([4, 4, 0.25, 0.25])) == pi()
    True
    """
    return Num.pi() / max(symplectic_eigenvalues(A))
