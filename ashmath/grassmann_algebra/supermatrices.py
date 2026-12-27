"""Matrices whose blocks are even and odd Grassmann numbers."""

from .anticommuting import GrassmannAlgebra, GrassmannNumber

__all__ = ["Supermatrix"]


def _product(A, B, G):
    zero = G(0)
    return [[sum((a * row[j] for a, row in zip(line, B)), zero) for j in range(len(B[0]) if B else 0)] for line in A]


def _combine(A, B, sign):
    return [[a + b if sign > 0 else a - b for a, b in zip(r, s)] for r, s in zip(A, B)]


def _inverse_and_det(A, G):
    """For a square matrix of even numbers, which all commute."""
    n = len(A)
    M = [list(r) + [G(int(i == j)) for j in range(n)] for i, r in enumerate(A)]
    d = G(1)
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(M[i][k].body)) if G.over is None else next((i for i in range(k, n) if M[i][k].body), k)
        if not M[p][k].body:
            return None, None
        if p != k:
            M[k], M[p] = M[p], M[k]
            d = -d
        d = d * M[k][k]
        back = M[k][k].inverse()
        M[k] = [back * x for x in M[k]]
        for i in range(n):
            if i != k and M[i][k]:
                c = M[i][k]
                M[i] = [x - c * y for x, y in zip(M[i], M[k])]
    return [r[n:] for r in M], d


class Supermatrix:
    """A matrix [[A, B], [C, D]] where A and D hold even Grassmann numbers, and B and C odd ones.

    Parameters
    ----------
    A, B, C, D : list of lists or Matrix
        The four blocks. A and D are square. Ordinary numbers are even.
    algebra : GrassmannAlgebra, optional
        Where the numbers are from. You need it if there are only ordinary numbers.

    Raises
    ------
    ValueError
        If the sizes don't fit, or an entry isn't even or odd as it should be.

    See Also
    --------
    GrassmannAlgebra : The numbers in it.
    berezin_integral : The Berezinian replaces the determinant when you change variables.

    Notes
    -----
    Such matrices mix ordinary coordinates with Grassmann numbers, as supersymmetry does. The usual trace and determinant don't work for them. The ones that do are
    .supertrace(), which is tr A - tr D, and .berezinian(), which is det(A - B D^-1 C)/det(D). Then str(M N) = str(N M) and Ber(M N) = Ber(M) Ber(N).

    ``M @ N``, + and - work, and M[i, j] is an entry. .blocks has A, B, C and D as lists.

    Examples
    --------
    >>> a, b = GrassmannAlgebra("a b").generators()
    >>> M = Supermatrix([[2]], [[a]], [[b]], [[4]])
    >>> M.supertrace(), M.berezinian()
    (-2, 0.5 - 0.0625*a*b)
    >>> M @ M.inverse()
    Supermatrix([[1]], [[0]], [[0]], [[1]])
    """

    def __init__(self, A, B, C, D, algebra=None):
        blocks = [[list(row) for row in block] for block in (A, B, C, D)]
        for x in (x for block in blocks for row in block for x in row):
            if algebra is None and isinstance(x, GrassmannNumber):
                algebra = x.algebra
        if not isinstance(algebra, GrassmannAlgebra):
            raise ValueError("this needs Grassmann numbers, or the algebra: Supermatrix(A, B, C, D, algebra=G)")
        p, q = len(blocks[0]), len(blocks[3])
        if not p or not q:
            raise ValueError("A and D can't be empty")
        for block, (rows, columns), even in zip(blocks, ((p, p), (p, q), (q, p), (q, q)), (True, False, False, True)):
            if len(block) != rows or any(len(row) != columns for row in block):
                raise ValueError("the blocks don't fit: A is p x p, B is p x q, C is q x p and D is q x q")
            for row in block:
                row[:] = [algebra(x) for x in row]
                if not all(x.is_even() if even else x.is_odd() for x in row):
                    raise ValueError("A and D need even numbers, and B and C odd ones")
        self.algebra, self.blocks = algebra, tuple(blocks)

    @property
    def shape(self):
        """(p, q): the sizes of A and D."""
        return len(self.blocks[0]), len(self.blocks[3])

    def __getitem__(self, place):
        i, j = place
        p, q = self.shape
        if not (0 <= i < p + q and 0 <= j < p + q):
            raise IndexError(f"the rows and columns are 0 to {p + q - 1}")
        return self.blocks[2 * (i >= p) + (j >= p)][i - p * (i >= p)][j - p * (j >= p)]

    def _same(self, other):
        if not isinstance(other, Supermatrix):
            return False
        if other.algebra != self.algebra or other.shape != self.shape:
            raise ValueError("these supermatrices don't fit together")
        return True

    def _make(self, A, B, C, D):
        return Supermatrix(A, B, C, D, algebra=self.algebra)

    def __add__(self, other):
        if not self._same(other):
            return NotImplemented
        return self._make(*[_combine(X, Y, 1) for X, Y in zip(self.blocks, other.blocks)])

    def __sub__(self, other):
        if not self._same(other):
            return NotImplemented
        return self._make(*[_combine(X, Y, -1) for X, Y in zip(self.blocks, other.blocks)])

    def __matmul__(self, other):
        if not self._same(other):
            return NotImplemented
        (A, B, C, D), (E, F, H, K), G = self.blocks, other.blocks, self.algebra
        return self._make(*[_combine(_product(X, Y, G), _product(Z, W, G), 1)
                            for X, Y, Z, W in ((A, E, B, H), (A, F, B, K), (C, E, D, H), (C, F, D, K))])

    def __eq__(self, other):
        if not isinstance(other, Supermatrix):
            return NotImplemented
        return self.algebra == other.algebra and self.blocks == other.blocks

    __hash__ = None

    def __repr__(self):
        return "Supermatrix(" + ", ".join(map(repr, self.blocks)) + ")"

    def supertrace(self):
        """The trace of A minus that of D."""
        A, _, _, D = self.blocks
        zero = self.algebra(0)
        return sum((A[i][i] for i in range(len(A))), zero) - sum((D[i][i] for i in range(len(D))), zero)

    def _parts(self):
        """D^-1, S = A - B D^-1 C, S^-1, and the determinants of S and D."""
        A, B, C, D = self.blocks
        G = self.algebra
        back, d = _inverse_and_det(D, G)
        if back is None:
            raise ZeroDivisionError("the block D has no inverse")
        S = _combine(A, _product(_product(B, back, G), C, G), -1)
        return (back, S) + _inverse_and_det(S, G) + (d,)

    def berezinian(self):
        """The superdeterminant det(A - B D^-1 C)/det(D). A ZeroDivisionError if D has no inverse, or A has none."""
        _, _, inverse, s, d = self._parts()
        if inverse is None:
            raise ZeroDivisionError("the block A has no inverse")
        return s / d

    def inverse(self):
        """The inverse. A ZeroDivisionError if A or D has none."""
        _, B, C, _ = self.blocks
        G = self.algebra
        back, _, first, _, _ = self._parts()
        if first is None:
            raise ZeroDivisionError("the block A has no inverse")
        right = _product(_product(first, B, G), back, G)
        left = _product(_product(back, C, G), first, G)
        last = _combine(back, _product(_product(_product(back, C, G), first, G), _product(B, back, G), G), 1)
        zero = [[G(0)] * len(row) for row in right]
        other = [[G(0)] * len(row) for row in left]
        return self._make(first, _combine(zero, right, -1), _combine(other, left, -1), last)
