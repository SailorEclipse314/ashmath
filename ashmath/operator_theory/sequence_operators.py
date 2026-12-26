"""Operators on sequences: shifts, diagonal, Toeplitz and Laurent operators, and all with finitely many diagonals."""

from ..calculus.series import inf
from ..core.functions import exp, pi, sqrt
from ..core.matrix import det, Matrix
from ..core.num import I, Num
from ..functional_analysis.sequence_spaces import SequenceSpace
from ..measure_theory.integrating import _all_with_more_digits, _rounded
from .finite_operators import operator_norm

__all__ = ["SequenceOperator", "ToeplitzOperator", "LaurentOperator", "shift_operator", "weighted_shift", "diagonal_operator",
           "toeplitz_operator", "laurent_operator", "annihilation_operator", "toeplitz_matrix", "hankel_matrix"]


class SequenceOperator:
    """An operator on sequences with finitely many diagonals.

    Parameters
    ----------
    bands : dict
        {k: numbers} for each diagonal that isn't 0. The numbers are a function of n, or one number for all n. The operator
        takes the unit vector e_n to the sum of ``numbers(n) * e_(n + k)``. So k = 1 is the diagonal below the main one.
    two_sided : bool, optional
        True if n goes over all whole numbers, and not only 0, 1, 2 and so on.

    See Also
    --------
    shift_operator, diagonal_operator, toeplitz_operator, annihilation_operator : Ready-made ones.
    JacobiOperator : Self-adjoint ones with three diagonals.
    SequenceSpace : The spaces.

    Notes
    -----
    They can be added, multiplied with ``*`` (or ``@``), and raised to powers. ``T.H`` is the adjoint. ``T(x)`` works on a list,
    whose first number is x_0, or on a function of n. commutator(S, T) works too.

    Examples
    --------
    >>> S = SequenceOperator({1: 1})                    # the shift
    >>> S([1, 2, 3])
    [Num('0'), Num('1'), Num('2'), Num('3')]
    >>> (S.H*S).matrix(3)
    Matrix([[1, 0, 0],
            [0, 1, 0],
            [0, 0, 1]])
    >>> (S*S.H).matrix(3)
    Matrix([[0, 0, 0],
            [0, 1, 0],
            [0, 0, 1]])
    """

    def __init__(self, bands, two_sided=False):
        self.two_sided = bool(two_sided)
        self._bands = {}
        for k, f in dict(bands).items():
            if not isinstance(k, int):
                raise TypeError("the diagonals are numbered with whole numbers")
            if callable(f):
                self._bands[k] = f
            elif Num(f):
                self._bands[k] = lambda n, c=Num(f): c

    def __repr__(self):
        where = "l^2(Z)" if self.two_sided else "l^2"
        return f"<operator on {where} with diagonals {sorted(self._bands)}>"

    @property
    def diagonals(self):
        """The numbers k of the diagonals that can be other than 0."""
        return sorted(self._bands)

    def _number(self, k, n):
        """What e_n has at e_(n + k) after the operator."""
        if k not in self._bands or not self.two_sided and (n < 0 or n + k < 0):
            return Num(0)
        return Num(self._bands[k](Num(n)))

    def entry(self, m, n):
        """The number in row m and column n: inner(e_m, T e_n)."""
        return self._number(m - n, n)

    def matrix(self, size, start=0):
        """The rows and columns from start on, as many as size: a finite section of it."""
        return Matrix([[self.entry(start + i, start + j) for j in range(size)] for i in range(size)])

    def __call__(self, x):
        if callable(x):
            def y(m):
                m = int(Num(m))
                return sum((self._number(k, m - k) * Num(x(Num(m - k))) for k in self._bands
                            if self.two_sided or m - k >= 0), Num(0))
            return y
        if self.two_sided:
            raise TypeError("for sequences over all whole numbers, give a function of n")
        x = [Num(c) for c in x]
        out = [Num(0)] * max(0, len(x) + max(self._bands, default=0))
        for n, c in enumerate(x):
            for k in self._bands:
                if n + k >= 0:
                    out[n + k] += c * self._number(k, n)
        return out

    @property
    def H(self):
        """The adjoint: inner(x, T y) = inner(T.H x, y)."""
        return SequenceOperator({-k: lambda n, k=k: self._number(k, int(n) - k).conjugate() for k in self._bands}, self.two_sided)

    def _other(self, other):
        if isinstance(other, SequenceOperator):
            if other.two_sided != self.two_sided:
                raise ValueError("one is on sequences from 0 on, and the other on sequences over all whole numbers")
            return other
        try:
            return SequenceOperator({0: Num(other)}, self.two_sided)
        except (TypeError, ValueError):
            return None

    def __add__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        return SequenceOperator({k: lambda n, k=k: self._number(k, int(n)) + other._number(k, int(n))
                                 for k in {**self._bands, **other._bands}}, self.two_sided)

    __radd__ = __add__

    def __neg__(self):
        return SequenceOperator({k: lambda n, k=k: -self._number(k, int(n)) for k in self._bands}, self.two_sided)

    def __sub__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self + -other

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        pairs = {}
        for j in other._bands:
            for k in self._bands:
                pairs.setdefault(j + k, []).append((j, k))
        return SequenceOperator({d: lambda n, p=p: sum((other._number(j, int(n)) * self._number(k, int(n) + j) for j, k in p
                                                        if self.two_sided or n + j >= 0), Num(0))
                                 for d, p in pairs.items()}, self.two_sided)

    __matmul__ = __mul__

    def __rmul__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other * self

    def __truediv__(self, number):
        return self * (1 / Num(number))

    def __pow__(self, n):
        if not isinstance(n, int) or n < 0:
            raise ValueError("the power must be a whole number, 0 or more")
        out = self._other(1)
        for _ in range(n):
            out = out * self
        return out

    def agrees_with(self, other, count=50):
        """Do two operators do the same to the first ``count`` unit vectors? Differences of rounding size don't count."""
        other = self._other(other)
        for n in range(-count if self.two_sided else 0, count):
            for k in {**self._bands, **other._bands}:
                a, b = self._number(k, n), other._number(k, n)
                if abs(a - b) > Num(10) ** (8 - Num.precision) * max(abs(a), abs(b), Num(1)):
                    return False
        return True

    def is_self_adjoint(self, count=50):
        """Is it its own adjoint, as far as agrees_with() looks?"""
        return self.agrees_with(self.H, count)

    def is_normal(self, count=50):
        """Does it commute with its adjoint, as far as agrees_with() looks?"""
        return (self * self.H).agrees_with(self.H * self, count)

    def norm(self, size=40):
        """The norm on l^2. With one diagonal it's the largest size of its numbers. With more it's the norm of a finite section,
        which is a bit too small, and grows to the norm as size does."""
        if not self._bands:
            return Num(0)
        if len(self._bands) == 1:
            k, = self._bands
            sides = [lambda n: self._number(k, int(n))] + ([lambda n: self._number(k, -int(n))] if self.two_sided else [])
            return max((SequenceSpace(inf, start=0).norm(f) for f in sides), key=lambda v: (v is inf, 0 if v is inf else v))
        return operator_norm(self.matrix(size, -(size // 2) if self.two_sided else 0))

    def norm_bound(self, size=300):
        """A number the norm can't be above, by Schur's test: sqrt(largest sum of a row * largest sum of a column). It looks at the
        first rows and columns, as many as size."""
        places = range(-size if self.two_sided else 0, size)
        rows = max(sum((abs(self._number(k, m - k)) for k in self._bands), Num(0)) for m in places)
        columns = max(sum((abs(self._number(k, n)) for k in self._bands), Num(0)) for n in places)
        return sqrt(rows * columns)

    def hilbert_schmidt_norm(self):
        """The square root of the sum of all entries squared. It's inf if that has no end."""
        total = Num(0)
        for k in self._bands:
            for side in ((1, -1) if self.two_sided else (1,)):
                part = SequenceSpace(2, start=0 if side == 1 else 1).norm(lambda n: self._number(k, side * int(n)))
                if part is inf:
                    return inf
                total += part ** 2
        return sqrt(total)


def shift_operator(two_sided=False):
    """The shift, which moves each sequence one place on: (x_0, x_1, ...) to (0, x_0, x_1, ...).

    Parameters
    ----------
    two_sided : bool, optional
        True for sequences over all whole numbers. There the shift is unitary.

    Returns
    -------
    ToeplitzOperator or LaurentOperator
        The shift. Its adjoint moves the other way, and drops x_0.

    See Also
    --------
    weighted_shift : With numbers to multiply with.
    fredholm_index : -1 for the shift.

    Notes
    -----
    It keeps all lengths and isn't unitary, which can't happen in finitely many dimensions. Its spectrum is the whole
    closed unit disc, but it has no eigenvalues.

    Examples
    --------
    >>> S = shift_operator()
    >>> S([1, 2]), S.H([1, 2])
    ([Num('0'), Num('1'), Num('2')], [Num('2')])
    >>> S.index(), S.in_spectrum(0.5), S.norm()
    (-1, True, Num('1'))
    """
    return LaurentOperator({1: 1}) if two_sided else ToeplitzOperator({1: 1})


def weighted_shift(weights):
    """A shift that also multiplies: e_n goes to weights(n)*e_(n + 1).

    Parameters
    ----------
    weights : function
        The number for each n from 0 on.

    Returns
    -------
    SequenceOperator
        The operator.

    See Also
    --------
    shift_operator : All weights 1.
    annihilation_operator : The adjoint of the one with sqrt(n + 1).

    Examples
    --------
    A shift whose spectrum is only {0}, as the norms of its powers go down so fast:

    >>> T = weighted_shift(lambda n: 1/(n + 1))
    >>> [round((T**k).norm(), 6) for k in (1, 2, 3, 4)]
    [Num('1'), Num('0.5'), Num('0.166667'), Num('0.041667')]
    """
    return SequenceOperator({1: weights})


def diagonal_operator(numbers):
    """The operator that multiplies the n-th term with a number.

    Parameters
    ----------
    numbers : function
        The number for each n from 0 on.

    Returns
    -------
    SequenceOperator
        The operator. It's bounded if the numbers are, and compact if they go to 0. Its spectrum is their closure.

    See Also
    --------
    multiplication_operator : The same for functions.

    Examples
    --------
    >>> D = diagonal_operator(lambda n: 1/2**n)
    >>> D([1, 1, 1]), D.norm()
    ([Num('1'), Num('0.5'), Num('0.25')], Num('1'))
    >>> round(D.hilbert_schmidt_norm()**2, 20)
    Num('1.33333333333333333333')
    """
    return SequenceOperator({0: numbers})


def annihilation_operator():
    """The annihilation operator of the harmonic oscillator: e_n goes to sqrt(n)*e_(n - 1).

    Returns
    -------
    SequenceOperator
        The operator a. Its adjoint creates, and ``a.H*a`` counts: e_n goes to n*e_n.

    See Also
    --------
    commutator : a and a.H have the commutator 1.
    FockSpace : There a is the derivative, and a.H multiplies with z.
    SchrodingerOperator : The oscillator as a differential operator.

    Examples
    --------
    >>> a = annihilation_operator()
    >>> commutator(a, a.H).agrees_with(1)
    True
    >>> position = (a + a.H)/sqrt(2)
    >>> energy = a.H*a + 0.5
    >>> [round(energy.entry(n, n), 40) for n in range(4)]
    [Num('0.5'), Num('1.5'), Num('2.5'), Num('3.5')]
    >>> commutator(energy, a).agrees_with(-a)
    True
    """
    return SequenceOperator({-1: sqrt})


class _Symbol:
    """The function a(z) = sum of a_k*z**k behind an operator with the same number along each diagonal."""

    def __init__(self, coefficients):
        self.coefficients = {k: Num(c) for k, c in sorted(dict(coefficients).items()) if Num(c)}
        super().__init__(self.coefficients, self._two_sided)

    def symbol(self, z):
        """The function a(z) at a number z."""
        z = Num(z)
        return sum((c * z ** k for k, c in self.coefficients.items()), Num(0))

    def curve(self, count=200):
        """Points of the curve a(exp(i*t)), as t goes around once. It's the essential spectrum."""
        return [self.symbol(exp(2 * pi() * I * k / count)) for k in range(count)]

    def _fits(self, other):
        return type(other) is type(self)

    def __add__(self, other):
        try:
            other = other if isinstance(other, SequenceOperator) else type(self)({0: other})
        except (TypeError, ValueError):
            return NotImplemented
        if not self._fits(other):
            return super().__add__(other)
        c = dict(self.coefficients)
        for k, v in other.coefficients.items():
            c[k] = c.get(k, Num(0)) + v
        return type(self)(c)

    __radd__ = __add__

    def __mul__(self, other):
        try:
            other = other if isinstance(other, SequenceOperator) else type(self)({0: other})
        except (TypeError, ValueError):
            return NotImplemented
        if not self._fits(other) or not (self._two_sided or max(self.coefficients, default=0) <= 0
                                         or min(other.coefficients, default=0) >= 0):
            return super().__mul__(other)
        c = {}                                            # here the product belongs to the product of the symbols
        for j, a in self.coefficients.items():
            for k, b in other.coefficients.items():
                c[j + k] = c.get(j + k, Num(0)) + a * b
        return type(self)(c)

    __matmul__ = __mul__

    def __pow__(self, n):
        if not isinstance(n, int) or n < 0:
            raise ValueError("the power must be a whole number, 0 or more")
        out = type(self)({0: 1})
        for _ in range(n):
            out = out * self
        return out

    def __neg__(self):
        return type(self)({k: -c for k, c in self.coefficients.items()})

    @property
    def H(self):
        """The adjoint. Its symbol is the conjugate."""
        return type(self)({-k: c.conjugate() for k, c in self.coefficients.items()})

    def _roots(self, value):
        """(number of zeros of a - value inside the unit circle, minus the order of the pole at 0) or None if one is on the circle."""
        from ..calculus.roots import polyroots
        c = dict(self.coefficients)
        c[0] = c.get(0, Num(0)) - value
        c = {k: v for k, v in c.items() if v}
        if not c:
            return None
        low, high = min(c), max(c)
        if low == high:
            return low
        sizes = [abs(r) for r in polyroots([c.get(k, Num(0)) for k in range(high, low - 1, -1)])]
        if any(abs(s - 1) < Num(10) ** -(Num.precision // 3) for s in sizes):
            return None
        return sum(1 for s in sizes if s < 1) + low

    def norm(self, count=None):
        """The norm on l^2: the largest ``|a(z)|`` for z on the unit circle."""
        def size(t):
            return abs(self.symbol(exp(I * t)))
        if len(self.coefficients) < 2:
            return size(Num(0))
        n = 32 * (max(self.coefficients) - min(self.coefficients))
        step = 2 * pi() / n
        values = [size(step * k) for k in range(n)]
        best = max(values)
        for k in sorted(range(n), key=lambda k: -values[k])[:4]:
            low, high = step * (k - 1), step * (k + 1)
            for _ in range(int(Num.precision * 1.3) + 15):       # half of the digits of t is enough at a top
                a, b = low + (high - low) * Num("0.382"), low + (high - low) * Num("0.618")
                u, v = size(a), size(b)
                best = max(best, u, v)
                low, high = (a, high) if u < v else (low, b)
        return _rounded(best, Num.precision - 25)


@_all_with_more_digits
class ToeplitzOperator(_Symbol, SequenceOperator):
    """An operator on sequences from 0 on whose matrix has the same number along each diagonal, as toeplitz_operator() makes it.

    Parameters
    ----------
    coefficients : dict
        {k: number} with the k-th coefficient of the symbol, which is the number k rows below the main diagonal.

    See Also
    --------
    toeplitz_operator : Makes it.
    LaurentOperator : On sequences over all whole numbers.

    Notes
    -----
    By the theorem of Gohberg and Krein it's a Fredholm operator if its symbol is nowhere 0 on the unit circle. The index is
    then minus the winding number of the symbol around 0, and it's invertible exactly if that is 0.

    Examples
    --------
    >>> T = ToeplitzOperator({1: 1, -1: 1})
    >>> T.norm(), T.in_spectrum(1.5), T.in_spectrum(2.5)
    (Num('2'), True, False)
    >>> T.matrix(3)
    Matrix([[0, 1, 0],
            [1, 0, 1],
            [0, 1, 0]])
    """

    _two_sided = False

    def winding_number(self, around=0):
        """How often the curve of the symbol goes around a number."""
        winds = self._roots(Num(around))
        if winds is None:
            raise ValueError("the curve goes through that number")
        return winds

    def index(self):
        """The Fredholm index: the dimension of the null space minus that of what the operator misses."""
        winds = self._roots(Num(0))
        if winds is None:
            raise ValueError("it isn't a Fredholm operator, as its symbol is 0 somewhere on the unit circle")
        return -winds

    def is_invertible(self):
        """Is there a bounded inverse? That's so if the curve of the symbol misses 0 and doesn't go around it."""
        return self._roots(Num(0)) == 0

    def in_spectrum(self, value):
        """Is this number in the spectrum? It has the curve of the symbol, and everything that the curve goes around."""
        return self._roots(Num(value)) != 0

    def determinant(self, n):
        """The determinant of the first n rows and columns."""
        return det(self.matrix(n))

    def szego_limit(self):
        """(G, E) so that determinant(n) is about E*G**n for large n, by the strong limit theorem of Szego.

        G is exp of the mean of log(a) on the unit circle. The symbol must not be 0 there or wind around 0."""
        if not self.is_invertible():
            raise ValueError("this needs a symbol that isn't 0 on the unit circle and doesn't wind around 0")
        from ..calculus.roots import polyroots
        low, high = min(self.coefficients), max(self.coefficients)
        if low == high:
            return self.coefficients[0], Num(1)
        # a(z) = G * product of (1 - r/z) for zeros r inside * product of (1 - z/s) for zeros s outside
        roots = polyroots([self.coefficients.get(k, Num(0)) for k in range(high, low - 1, -1)])
        inside, outside = [r for r in roots if abs(r) < 1], [s for s in roots if abs(s) > 1]
        G = self.coefficients[high]
        for s in outside:
            G *= -s
        E = Num(1)
        for r in inside:
            for s in outside:
                E /= 1 - r / s
        size = max(abs(c) for c in self.coefficients.values())
        return tuple(x.real if abs(x.imag) < Num(10) ** -(Num.precision - 15) * size else x for x in (G, E))


@_all_with_more_digits
class LaurentOperator(_Symbol, SequenceOperator):
    """An operator on sequences over all whole numbers whose matrix has the same number along each diagonal.

    Parameters
    ----------
    coefficients : dict
        {k: number} with the coefficients of the symbol.

    See Also
    --------
    laurent_operator : Makes it.
    ToeplitzOperator : On sequences from 0 on.
    convolution : What it does to a sequence.

    Notes
    -----
    A Fourier series turns it into multiplication with its symbol. So it's always normal, and its spectrum is just the
    curve of the symbol.

    Examples
    --------
    >>> L = LaurentOperator({1: 1})
    >>> L.is_normal(), L.in_spectrum(I), L.in_spectrum(0)
    (True, True, False)
    """

    _two_sided = True

    def is_invertible(self):
        """Is there a bounded inverse? That's so if the symbol isn't 0 on the unit circle."""
        return self._roots(Num(0)) is not None

    def in_spectrum(self, value):
        """Is this number in the spectrum, which is the curve of the symbol?"""
        return self._roots(Num(value)) is None


def toeplitz_operator(coefficients):
    """The Toeplitz operator of a symbol: multiply a function on the unit circle with the symbol, and drop negative powers.

    Parameters
    ----------
    coefficients : dict
        {k: a_k} for the symbol a(z), the sum of a_k*z**k.

    Returns
    -------
    ToeplitzOperator
        The operator on l^2, with .norm(), .index(), .in_spectrum(), .curve(), .determinant(n) and .szego_limit().

    See Also
    --------
    toeplitz_matrix : Finite ones.
    HardySpace : Where it acts.
    fourier_coefficients : Finds the a_k of a function.

    Examples
    --------
    >>> T = toeplitz_operator({-1: 1, 0: -2.5, 1: 1})
    >>> T.index(), T.is_invertible(), T.norm()
    (0, True, Num('4.5'))
    >>> G, E = T.szego_limit()
    >>> G, E, T.determinant(20)/(E*G**20) - 1 < Num("1e-12")
    (Num('-2'), Num('1.3333333333333333333333333333333333333333333333333'), True)
    """
    return ToeplitzOperator(coefficients)


def laurent_operator(coefficients):
    """The Laurent operator of a symbol: multiply a function on the unit circle with the symbol.

    Parameters
    ----------
    coefficients : dict
        {k: a_k} for the symbol a(z), the sum of a_k*z**k.

    Returns
    -------
    LaurentOperator
        The operator on sequences over all whole numbers.

    See Also
    --------
    toeplitz_operator : On sequences from 0 on.

    Examples
    --------
    The Laplacian of an endless chain, whose spectrum goes from 0 to 4:

    >>> L = laurent_operator({-1: -1, 0: 2, 1: -1})
    >>> L.norm(), L.in_spectrum(3), L.in_spectrum(5)
    (Num('4'), True, False)
    """
    return LaurentOperator(coefficients)


def toeplitz_matrix(column, row=None):
    """A matrix with the same number along each diagonal.

    Parameters
    ----------
    column : list
        The first column.
    row : list, optional
        The first row. Its first number is not used. If you leave it out, it's the conjugate of the column.

    Returns
    -------
    Matrix
        The matrix.

    See Also
    --------
    hankel_matrix : The same number along each diagonal that goes up.
    toeplitz_operator : Endless ones.

    Examples
    --------
    >>> toeplitz_matrix([1, 2, 3], [1, 7, 8])
    Matrix([[1, 7, 8],
            [2, 1, 7],
            [3, 2, 1]])
    """
    column = [Num(c) for c in column]
    row = [c.conjugate() for c in column] if row is None else [Num(c) for c in row]
    return Matrix([[column[i - j] if i >= j else row[j - i] for j in range(len(row))] for i in range(len(column))])


def hankel_matrix(numbers, size=None):
    """A matrix whose entry in row i and column j is the number i + j of a list or a sequence.

    Parameters
    ----------
    numbers : list or function
        The numbers, from 0 on.
    size : int, optional
        How many rows and columns. For a list you can leave it out. Numbers after the end of the list are 0.

    Returns
    -------
    Matrix
        The matrix.

    See Also
    --------
    toeplitz_matrix : The same number along each diagonal that goes down.
    Measure.moment : For the moments of a measure this matrix is positive, and by Hamburger's theorem only for those.

    Examples
    --------
    The Hilbert matrix, whose norm stays below pi:

    >>> H = hankel_matrix(lambda n: 1/(n + 1), 8)
    >>> H[1, 2], operator_norm(H) < pi()
    (Num('0.25'), True)
    """
    if callable(numbers):
        if size is None:
            raise ValueError("say how large the matrix must be, with size")
        return Matrix([[Num(numbers(Num(i + j))) for j in range(size)] for i in range(size)])
    numbers = [Num(c) for c in numbers]
    size = (len(numbers) + 1) // 2 if size is None else size
    return Matrix([[numbers[i + j] if i + j < len(numbers) else Num(0) for j in range(size)] for i in range(size)])
