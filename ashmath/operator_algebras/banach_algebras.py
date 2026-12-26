"""Banach algebras: Wiener's algebra of absolutely convergent Fourier series, group algebras and algebras of matrices."""

from ..core.functions import exp, pi, sqrt
from ..core.matrix import Matrix
from ..core.num import I, Num
from ..linear_algebra.eigen import eigenvalues
from ..linear_algebra.row_reduction import _round_all, null_space, rref
from ..measure_theory.integrating import _all_with_more_digits, _rounded
from ..operator_theory.finite_operators import _size, _square_matrix, commutant, operator_norm
from ..operator_theory.sequence_operators import LaurentOperator, ToeplitzOperator
from ..transforms.fft import fft

__all__ = ["WienerFunction", "GroupAlgebra", "GroupAlgebraElement", "MatrixAlgebra", "neumann_series"]


class WienerFunction:
    """A function on the unit circle with an absolutely convergent Fourier series, as an element of Wiener's algebra.

    Parameters
    ----------
    coefficients : dict
        {k: a_k} for the function sum of a_k*z**k with ``|z|`` = 1.

    See Also
    --------
    LaurentOperator, ToeplitzOperator : Operators with such a symbol.
    GroupAlgebra : The same for finite groups.
    fourier_coefficients : Finds the a_k of a function.

    Notes
    -----
    The norm is the sum of all ``|a_k|``, and ``|f*g| <= |f|*|g|``, so it's a commutative Banach algebra. It's the same as the sequences in l^1
    with convolution. Its characters are the evaluations at the points of the circle, so the Gelfand transform of an element is
    the function itself: ``f(z)``. Wiener's lemma: if f(z) is nowhere 0 on the circle, 1/f has an absolutely convergent series too.

    Examples
    --------
    >>> f = WienerFunction({0: 2.5, 1: 1, -1: 1})
    >>> f.norm(), f(-1)
    (Num('4.5'), Num('0.5'))
    >>> g = f.inverse()
    >>> round(g[0], 20), round(g[1], 20)
    (Num('0.66666666666666666667'), Num('-0.33333333333333333333'))
    >>> (f*g - 1).norm() < Num("1e-30")
    True

    The spectral radius can be smaller than the norm:

    >>> h = WienerFunction({0: 1, 1: 1, 2: -1})
    >>> h.norm(), round(h.spectral_radius(), 10) == round(sqrt(5), 10)
    (Num('3'), True)
    """

    def __init__(self, coefficients):
        self.coefficients = {int(k): Num(c) for k, c in sorted(dict(coefficients).items()) if Num(c)}

    def __repr__(self):
        shown = ", ".join(f"{k}: {c}" for k, c in list(self.coefficients.items())[:6])
        return f"<Wiener function {{{shown}{', ...' if len(self.coefficients) > 6 else ''}}}>"

    def __getitem__(self, k):
        return self.coefficients.get(k, Num(0))

    def __call__(self, z):
        z = Num(z)
        return sum((c * z ** k for k, c in self.coefficients.items()), Num(0))

    def _other(self, other):
        if isinstance(other, WienerFunction):
            return other
        try:
            return WienerFunction({0: other})
        except (TypeError, ValueError):
            return None

    def __eq__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self.coefficients == other.coefficients

    def __hash__(self):
        return hash(tuple(self.coefficients.items()))

    def __add__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        return WienerFunction({k: self[k] + other[k] for k in {**self.coefficients, **other.coefficients}})

    __radd__ = __add__

    def __neg__(self):
        return WienerFunction({k: -c for k, c in self.coefficients.items()})

    def __sub__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self + -other

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        out = {}
        for j, a in self.coefficients.items():
            for k, b in other.coefficients.items():
                out[j + k] = out.get(j + k, Num(0)) + a * b
        return WienerFunction(out)

    __rmul__ = __mul__

    def __pow__(self, n):
        if not isinstance(n, int):
            raise ValueError("the power must be a whole number")
        base, out = self if n >= 0 else self.inverse(), WienerFunction({0: 1})
        for _ in range(abs(n)):
            out = out * base
        return out

    @property
    def H(self):
        """The conjugate function, which has the coefficients conjugate(a_(-k))."""
        return WienerFunction({-k: c.conjugate() for k, c in self.coefficients.items()})

    def norm(self):
        """The sum of all ``|a_k|``."""
        return sum((abs(c) for c in self.coefficients.values()), Num(0))

    def spectral_radius(self):
        """The largest ``|f(z)|`` on the circle, which is the limit of ``norm(f**n)**(1/n)``."""
        return LaurentOperator(self.coefficients).norm()

    def in_spectrum(self, value):
        """Is f - value without an inverse? The spectrum is the set of all values f(z) on the circle."""
        return LaurentOperator(self.coefficients).in_spectrum(value)

    def is_invertible(self):
        """Has it an inverse? By Wiener's lemma that's so if it's nowhere 0 on the circle."""
        return not self.in_spectrum(0)

    def function(self, f):
        """f of it, for a function f that is analytic near the spectrum, like exp. The coefficients are right to about 40 digits
        if they go down fast enough, and those below 1e-40 are left out."""
        old = Num.precision
        try:
            Num.precision = old + 15
            n, small = 64, Num(10) ** (10 - old)
            while True:
                values = [Num(f(self(exp(2 * pi() * I * j / n)))) / n for j in range(n)]
                c = fft(values)
                middle = max(abs(c[k]) for k in range(n // 2 - 3, n // 2 + 4))
                if middle < small * max(abs(v) for v in c):
                    break
                n *= 2
                if n > 4096:
                    raise ArithmeticError("the coefficients go down too slowly: the function is close to a value where f isn't analytic")
            out = {k if k < n // 2 else k - n: v for k, v in enumerate(c)}
            if all(v.is_real() for v in self.coefficients.values()) and all(abs(v.imag) < small for v in out.values()):
                out = {k: v.real for k, v in out.items()}
        finally:
            Num.precision = old
        return WienerFunction({k: v + 0 for k, v in out.items() if abs(v) > small})

    def inverse(self):
        """The function 1/f, by Wiener's lemma."""
        if not self.is_invertible():
            raise ZeroDivisionError("f is 0 somewhere on the unit circle, so it has no inverse")
        return self.function(lambda v: 1 / v)

    def winding_number(self):
        """How often f(z) goes around 0 while z goes around the circle once. f is exp of another function of the algebra exactly if
        this is 0 and f is nowhere 0."""
        return ToeplitzOperator(self.coefficients).winding_number()


class GroupAlgebra:
    """The algebra of a finite group: sums of group elements with numbers in front.

    Parameters
    ----------
    group : Group
        The group.

    See Also
    --------
    WienerFunction : The same for the group of whole numbers.
    CStarAlgebra : What it is as an algebra of matrices.
    CharacterTable : Has the sizes of the blocks.

    Notes
    -----
    ``A[g]`` is the element of g, and A({g: 2, h: -1}) a sum. They multiply like the group (convolution), and x.H is the adjoint,
    which takes g to its inverse. There are two norms: the sum of sizes, and the one as an operator, which makes it a C*-algebra.

    Examples
    --------
    >>> G = symmetric_group(3)
    >>> A = GroupAlgebra(G)
    >>> A.dimension, A.blocks()                            # C + C + M_2(C)
    (6, [1, 1, 2])
    >>> s = Permutation((1, 2))
    >>> p = (1 + A[s])/2                                   # a projection
    >>> p*p == p, p.trace(), p.norm(), p.operator_norm()
    (True, Num('0.5'), Num('1'), Num('1'))
    >>> [round(6*e.trace(), 40) for e in A.central_projections()]       # degree**2
    [Num('1'), Num('1'), Num('4')]
    """

    def __init__(self, group):
        if not hasattr(group, "conjugacy_classes"):
            raise TypeError("this needs a finite group")
        self.group = group
        self._elements = list(group.elements())
        self._number = {g: k for k, g in enumerate(self._elements)}

    def __repr__(self):
        return f"<group algebra of a group with {len(self._elements)} elements>"

    @property
    def dimension(self):
        """The number of elements of the group."""
        return len(self._elements)

    def __getitem__(self, g):
        return self({g: 1})

    def __call__(self, coefficients):
        """An element from {g: number}, a function on the group, or a number."""
        if callable(coefficients):
            coefficients = {g: coefficients(g) for g in self._elements}
        elif not isinstance(coefficients, dict):
            coefficients = {self._elements[self._one()]: coefficients}
        for g in coefficients:
            if g not in self._number:
                raise ValueError(f"{g} isn't in the group")
        return GroupAlgebraElement(self, coefficients)

    def _one(self):
        return next(k for k, g in enumerate(self._elements) if g * g == g)

    def is_commutative(self):
        """Is it commutative? That's so if the group is."""
        return self.group.is_abelian()

    def blocks(self):
        """The sizes n of the blocks M_n(C) that it's the sum of: the degrees of the irreducible characters."""
        return sorted(int(d) for d in self.group.character_table().degrees())

    def central_projections(self):
        """The smallest projections in the center, one for each block: degree/order * the sum of conjugate(character(g))*g."""
        n, out = Num(len(self._elements)), []
        for c in self.group.character_table().characters:
            d = Num(c.degree)
            out.append(self({g: d / n * Num(c(g)).conjugate() for g in self._elements}))
        return out


class GroupAlgebraElement:
    """An element of a GroupAlgebra. Get it with A[g] and A({g: number}), and by adding and multiplying.

    Parameters
    ----------
    algebra : GroupAlgebra
        The algebra.
    coefficients : dict
        The number of each element of the group.

    See Also
    --------
    GroupAlgebra : The algebra.

    Examples
    --------
    >>> A = GroupAlgebra(cyclic_group(4))
    >>> g = list(A.group)[1]
    >>> x = A[g] + A[g].H
    >>> x[g], x.norm(), x.operator_norm()
    (Num('1'), Num('2'), Num('2'))
    >>> x.spectrum()
    [Num('2'), Num('0'), Num('0'), Num('-2')]
    """

    def __init__(self, algebra, coefficients):
        self.algebra = algebra
        self.coefficients = {g: Num(c) for g, c in coefficients.items() if Num(c)}

    def __repr__(self):
        return " + ".join(f"{c}*[{g}]" for g, c in self.coefficients.items()) or "0"

    def __getitem__(self, g):
        return self.coefficients.get(g, Num(0))

    def _other(self, other):
        if isinstance(other, GroupAlgebraElement):
            return other
        try:
            return self.algebra(Num(other))
        except (TypeError, ValueError):
            return None

    def __eq__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else (self - other).norm() <= Num(10) ** (8 - Num.precision) * (1 + self.norm())

    __hash__ = None

    def __add__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        return GroupAlgebraElement(self.algebra, {g: self[g] + other[g] for g in {**self.coefficients, **other.coefficients}})

    __radd__ = __add__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self + -other

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        out = {}
        for g, a in self.coefficients.items():
            for h, b in other.coefficients.items():
                k = g * h
                out[k] = out.get(k, Num(0)) + a * b
        return GroupAlgebraElement(self.algebra, out)

    def __rmul__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other * self

    def __truediv__(self, number):
        return self * (1 / Num(number))

    def __pow__(self, n):
        if not isinstance(n, int) or n < 0:
            raise ValueError("the power must be a whole number, 0 or more")
        out = self.algebra(1)
        for _ in range(n):
            out = out * self
        return out

    @property
    def H(self):
        """The adjoint, which takes c*g to conjugate(c) * inverse of g."""
        inverse = {g: h for g in self.coefficients for h in self.algebra._elements if g * h == self.algebra._elements[self.algebra._one()]}
        return GroupAlgebraElement(self.algebra, {inverse[g]: c.conjugate() for g, c in self.coefficients.items()})

    def trace(self):
        """The number of the group's 1. It's the trace with trace(1) = 1."""
        return self[self.algebra._elements[self.algebra._one()]]

    def norm(self):
        """The norm in l^1: the sum of the sizes of the numbers."""
        return sum((abs(c) for c in self.coefficients.values()), Num(0))

    def matrix(self):
        """What it does to the group algebra by multiplying from the left: the regular representation."""
        elements, number = self.algebra._elements, self.algebra._number
        rows = [[Num(0)] * len(elements) for _ in elements]
        for g, c in self.coefficients.items():
            for j, h in enumerate(elements):
                rows[number[g * h]][j] += c
        return Matrix(rows)

    def operator_norm(self):
        """The norm in the C*-algebra of the group."""
        return operator_norm(self.matrix())

    def spectrum(self):
        """The eigenvalues in the regular representation, the largest real part first."""
        values = eigenvalues(self.matrix())
        size = max(self.norm(), Num(1))
        return sorted((Num(*(_rounded(p, Num.precision - 8, size) if abs(p) > Num(10) ** (10 - Num.precision) * size else Num(0)
                             for p in (v.real, v.imag))) for v in values), key=lambda v: (-v.real, -v.imag))


def _flat(A):
    return [c for r in A.entries for c in r]


@_all_with_more_digits
class MatrixAlgebra:
    """The algebra that some matrices generate: all sums of products of them, and the unit matrix.

    Parameters
    ----------
    *generators : Matrix
        Square matrices of the same size.

    See Also
    --------
    CStarAlgebra : Has the adjoints too.
    commutant : All matrices that commute with some.
    joint_spectrum : For normal matrices that commute.

    Examples
    --------
    The upper triangular matrices of size 2, which have the radical [[0, 1], [0, 0]]:

    >>> A = MatrixAlgebra(Matrix([[1, 0], [0, 0]]), Matrix([[0, 1], [0, 0]]))
    >>> A.dimension, A.is_commutative(), A.is_semisimple()
    (3, False, False)
    >>> A.radical()
    [Matrix([[0, 1],
            [0, 0]])]

    A commutative one has characters, which are its homomorphisms to numbers. Together they are the Gelfand transform:

    >>> B = MatrixAlgebra(Matrix([[0, 1, 0], [0, 0, 1], [1, 0, 0]]))
    >>> len(B.characters())
    3
    >>> B.gelfand_transform(Matrix([[5, 0, 0], [0, 5, 0], [0, 0, 5]]))
    [Num('5'), Num('5'), Num('5')]
    """

    def __init__(self, *generators):
        generators = [_square_matrix(A) for A in generators]
        if not generators or len({A.shape for A in generators}) != 1:
            raise ValueError("this needs square matrices of the same size")
        self.generators = generators
        self._make()

    def _make(self):
        n = self.generators[0].shape[0]
        self._n, self._flat_basis, self._basis = n, [], []
        new = [Matrix.identity(n)]
        for M in new:                                     # products with one more generator, as long as they bring something new
            if self._add(M):
                new += [M @ G for G in self.generators]

    def _rest(self, M):
        """What M has that the basis found so far can't make."""
        v = _flat(M)
        for _ in range(2):
            for b in self._flat_basis:
                c = sum((x.conjugate() * y for x, y in zip(b, v) if x and y), Num(0))
                if c:
                    v = [y - c * x for x, y in zip(b, v)]
        return v

    def _add(self, M):
        size = _size(M)
        if not size:
            return False
        M = M * (1 / size)                                # so that long products don't grow
        v = self._rest(M)
        length = sqrt(sum((abs(c) ** 2 for c in v), Num(0)))
        if length <= Num(10) ** (30 - Num.precision):
            return False
        self._flat_basis.append([c / length for c in v])
        self._basis.append(M)
        return True

    def __repr__(self):
        return f"<{'commutative ' if self.is_commutative() else ''}algebra of dimension {self.dimension} in {self._n}x{self._n} matrices>"

    @property
    def dimension(self):
        """The dimension as a vector space."""
        return len(self._basis)

    def basis(self):
        """Matrices that each element is a sum of, in one way: those with a 1 where the others have a 0."""
        R = rref(Matrix(self._flat_basis))
        R = R[0] if isinstance(R, tuple) else R
        n = self._n
        return [Matrix([list(r)[k * n:(k + 1) * n] for k in range(n)]) for r in R.entries if any(r)]

    def __contains__(self, A):
        A = _square_matrix(A)
        if A.shape[0] != self._n:
            return False
        return max(abs(c) for c in self._rest(A)) <= Num(10) ** (30 - Num.precision) * max(_size(A), Num(1))

    def _commutes(self, A, B):
        return _size(A @ B - B @ A) <= Num(10) ** (30 - Num.precision) * max(_size(A) * _size(B), Num(1))

    def is_commutative(self):
        """Do all elements commute?"""
        g = self.generators
        return all(self._commutes(A, B) for i, A in enumerate(g) for B in g[:i])

    def _combined(self, rows):
        """The elements whose numbers x in the basis have rows * x = 0."""
        if not rows:
            return list(self._basis)
        out = []
        for v in null_space(Matrix(rows)).basis:
            M = sum((B * c for B, c in zip(self._basis, v)), Matrix.zeros(self._n))
            out.append(M * (1 / _size(M)))
        return out

    def radical(self):
        """A basis of the Jacobson radical: the x for which all products x*y are nilpotent. It's what the Gelfand transform
        doesn't see."""
        rows = [[sum((X[i, k] * Y[k, i] for i in range(self._n) for k in range(self._n)), Num(0)) for X in self._basis]
                for Y in self._basis]
        size = max(abs(c) for r in rows for c in r)
        rows = [[c if abs(c) > Num(10) ** (30 - Num.precision) * size else Num(0) for c in r] for r in rows]
        return [_round_all(M) for M in self._combined(rows)]

    def is_semisimple(self):
        """Is the radical 0? Then it's a sum of blocks M_n(C)."""
        return not self.radical()

    def center(self):
        """A basis of the elements that commute with all others."""
        rows = []
        for G in self.generators:
            columns = [_flat(X @ G - G @ X) for X in self._basis]
            rows += [list(r) for r in zip(*columns) if any(abs(c) > Num(10) ** (30 - Num.precision) for c in r)]
        return [_round_all(M) for M in self._combined(rows)]

    def commutant(self):
        """The algebra of all matrices that commute with each element."""
        return MatrixAlgebra(*commutant(*self.generators))

    def _pieces(self):
        """The projections onto the joint generalized eigenspaces of a commutative algebra."""
        from ..spectral_theory.matrices import riesz_projection
        if not self.is_commutative():
            raise ValueError("only a commutative algebra has enough characters")
        # one element that takes different values at different characters: numbers that nothing in the matrices knows
        X = Matrix.zeros(self._n)
        for k, B in enumerate(self._basis):
            X = X + B * (Num(1) + sqrt(Num(2 * k + 3)) / 7)
        found = []
        for v in eigenvalues(X):
            if all(abs(v - w) > Num(10) ** -12 for w in found):
                found.append(v)
        found.sort(key=lambda v: (-v.real, -v.imag))
        return [riesz_projection(X, v, Num(1) / 2 * min([abs(v - w) for w in found if w is not v] + [Num(1)])) for v in found]

    def characters(self):
        """The homomorphisms to numbers, other than 0, of a commutative algebra: a list of functions of a matrix."""
        def character(P):
            size = sum((P[i, i] for i in range(self._n)), Num(0))

            def value(A):
                A = _square_matrix(A)
                if A not in self:
                    raise ValueError("this matrix isn't in the algebra")
                return _clear(sum((P[i, k] * A[k, i] for i in range(self._n) for k in range(self._n)), Num(0)) / size, _size(A))
            return value
        return [character(P) for P in self._pieces()]

    def gelfand_transform(self, A):
        """The values of all characters at an element: its spectrum, as a function on the characters."""
        return [c(A) for c in self.characters()]


def _clear(v, size=1):
    """v without parts that are only rounding errors."""
    small = Num(10) ** (12 - Num.precision) * max(size, Num(1))
    parts = [round(p, 0) if abs(p - round(p, 0)) < small else p + 0 for p in (v.real, v.imag)]
    return Num(*parts) if parts[1] else parts[0]


def neumann_series(A, terms=None):
    """The inverse of 1 - A as the series 1 + A + A**2 + ...

    Parameters
    ----------
    A : Matrix or list
        A square matrix with a spectral radius below 1.
    terms : int, optional
        How many terms. Until nothing changes any more if you leave it out.

    Returns
    -------
    Matrix
        The sum.

    Raises
    ------
    ArithmeticError
        If the series doesn't converge, as the spectral radius is 1 or more.

    See Also
    --------
    spectral_radius : Must be below 1.
    fixed_point : The same idea for functions.
    IntegralOperator.solve : For integral equations.

    Examples
    --------
    >>> neumann_series([[0.5, 0.25], [0, 0.5]])
    Matrix([[2, 1],
            [0, 2]])
    >>> neumann_series([[0.5, 0.25], [0, 0.5]], 2)          # 1 + A
    Matrix([[1.5, 0.25],
            [  0,  1.5]])
    """
    A = _square_matrix(A)
    old = Num.precision
    Num.precision = old + 10
    try:
        total = term = Matrix.identity(A.shape[0])
        if terms is not None:
            for _ in range(terms - 1):
                term = term @ A
                total = total + term
        else:
            power = A                                     # (1 + A)(1 + A**2)(1 + A**4)... has all powers of A
            for _ in range(60):
                size = _size(power)
                if size > Num(10) ** 30:
                    break
                total = total + total @ power
                if size < Num(10) ** (-old - 8):
                    break
                power = power @ power
            else:
                size = Num(10) ** 31
            if size > 1:
                raise ArithmeticError("the series doesn't converge: the spectral radius isn't below 1")
    finally:
        Num.precision = old
    return _round_all(total)
