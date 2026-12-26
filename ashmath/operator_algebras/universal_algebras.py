"""C*-algebras given by generators and relations, or as limits: Cuntz algebras, rotation algebras and AF algebras."""

from itertools import product

from ..core.functions import cos, exp, pi
from ..core.matrix import Matrix
from ..core.num import I, Num
from ..linear_algebra.eigen import eigenvalues
from ..measure_theory.integrating import _real, _rounded
from ..spectral_theory.bands import _floquet, _ordered

__all__ = ["CuntzAlgebra", "CuntzElement", "RotationAlgebra", "RotationElement", "BratteliDiagram", "car_algebra"]


class _Element:
    """A sum of words with numbers in front. The algebra says how words multiply."""

    def __init__(self, algebra, coefficients):
        self.algebra = algebra
        self.coefficients = {w: Num(c) for w, c in coefficients.items() if Num(c)}

    def __getitem__(self, word):
        return self.coefficients.get(word, Num(0))

    def _other(self, other):
        if isinstance(other, _Element):
            if type(other) is not type(self) or other.algebra != self.algebra:
                raise ValueError("these are from different algebras")
            return other
        try:
            return self.algebra(Num(other))
        except (TypeError, ValueError):
            return None

    def __add__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        return type(self)(self.algebra, {w: self[w] + other[w] for w in {**self.coefficients, **other.coefficients}})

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
        for v, a in self.coefficients.items():
            for w, b in other.coefficients.items():
                found = self.algebra._times(v, w)
                if found is not None:
                    word, c = found
                    out[word] = out.get(word, Num(0)) + a * b * c
        return type(self)(self.algebra, out)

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

    def __repr__(self):
        parts = []
        for w, c in self.coefficients.items():
            name = self.algebra._name(w)
            if name == "1":
                parts.append(str(c) if c.is_real() or not c.real else f"({c})")
            else:
                parts.append(name if c == 1 else "-" + name if c == -1 else f"{c}*{name}" if c.is_real() else f"({c})*{name}")
        return " + ".join(parts).replace("+ -", "- ") or "0"

    __hash__ = None

    def _is_zero(self):
        return all(abs(c) <= Num(10) ** (10 - Num.precision) for c in self.coefficients.values())

    def __eq__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else (self - other)._reduced()._is_zero()

    def _reduced(self):
        return self


class CuntzElement(_Element):
    """An element of a CuntzAlgebra. Get it from the generators, by adding and multiplying.

    Parameters
    ----------
    algebra : CuntzAlgebra
        The algebra.
    coefficients : dict
        The number of each word S_a S_b*, given as a pair of tuples (a, b).

    See Also
    --------
    CuntzAlgebra : The algebra.

    Examples
    --------
    >>> S1, S2 = CuntzAlgebra(2).generators()
    >>> S1*S2*S1.H, (S1*S2.H).H
    (S1 S2 S1*, S2 S1*)
    """

    @property
    def H(self):
        """The adjoint."""
        return CuntzElement(self.algebra, {(b, a): c.conjugate() for (a, b), c in self.coefficients.items()})

    def _reduced(self):
        """All words with the same length on the right for each degree, by 1 = the sum of S_i S_i*. Then they are independent."""
        longest = {}
        for a, b in self.coefficients:
            d = len(a) - len(b)
            longest[d] = max(longest.get(d, 0), len(b))
        out = {}
        for (a, b), c in self.coefficients.items():
            for more in product(range(1, self.algebra.n + 1), repeat=longest[len(a) - len(b)] - len(b)):
                word = a + more, b + more
                out[word] = out.get(word, Num(0)) + c
        return CuntzElement(self.algebra, out)

    def gauge(self, t):
        """The gauge automorphism, which multiplies each S_i with exp(i*t)."""
        t = _real(t, "t")
        return CuntzElement(self.algebra, {(a, b): c * exp(I * t * (len(a) - len(b))) for (a, b), c in self.coefficients.items()})

    def core_part(self):
        """The mean of all gauge(t): only the words with as many S_i as S_i*. They are a limit of matrix algebras."""
        return CuntzElement(self.algebra, {(a, b): c for (a, b), c in self.coefficients.items() if len(a) == len(b)})

    def state(self):
        """The value of the only state that is a trace on the core and doesn't change under the gauge automorphisms."""
        return sum((c / self.algebra.n ** len(a) for (a, b), c in self.coefficients.items() if a == b), Num(0))


class CuntzAlgebra:
    """The Cuntz algebra O_n: n isometries S_1, ..., S_n with S_1 S_1* + ... + S_n S_n* = 1.

    Parameters
    ----------
    n : int
        How many, 2 or more.

    See Also
    --------
    RotationAlgebra : Another simple algebra.
    shift_operator : One isometry.

    Notes
    -----
    It's simple, and has no trace: 1 = S_i* S_i has the same size as S_i S_i*, but n of those make 1. Elements are sums of words S_a S_b*, which
    it multiplies exactly.

    Examples
    --------
    >>> O2 = CuntzAlgebra(2)
    >>> S1, S2 = O2.generators()
    >>> S1.H*S1, S1.H*S2, S1*S1.H + S2*S2.H == 1
    (1, 0, True)
    >>> u = S1*S2.H + S2*S1.H                            # a unitary
    >>> u*u == 1
    True
    >>> O2.k_theory(), CuntzAlgebra(4).k_theory()
    (('0', '0'), ('Z/3', '0'))
    """

    def __init__(self, n):
        if not isinstance(n, int) or n < 2:
            raise ValueError("n must be a whole number, 2 or more")
        self.n = n

    def __repr__(self):
        return f"<Cuntz algebra O_{self.n}>"

    def __eq__(self, other):
        return isinstance(other, CuntzAlgebra) and other.n == self.n

    def __hash__(self):
        return hash(("Cuntz", self.n))

    def __call__(self, number):
        """A number times 1."""
        return CuntzElement(self, {((), ()): number})

    def generators(self):
        """[S_1, ..., S_n]"""
        return [CuntzElement(self, {((k,), ()): 1}) for k in range(1, self.n + 1)]

    def _times(self, v, w):
        (a, b), (c, d) = v, w                             # S_a S_b* S_c S_d*
        k = min(len(b), len(c))
        if b[:k] != c[:k]:
            return None
        return ((a + c[k:], d) if len(c) >= len(b) else (a, d + b[k:])), 1

    def _name(self, word):
        return " ".join([f"S{k}" for k in word[0]] + [f"S{k}*" for k in reversed(word[1])]) or "1"

    def k_theory(self):
        """(K_0, K_1) as texts. K_0 = Z/(n - 1) tells these algebras apart."""
        return "0" if self.n == 2 else f"Z/{self.n - 1}", "0"


class RotationElement(_Element):
    """An element of a RotationAlgebra. Get it from U and V, by adding and multiplying.

    Parameters
    ----------
    algebra : RotationAlgebra
        The algebra.
    coefficients : dict
        The number of each word U**m V**n, given as (m, n).

    See Also
    --------
    RotationAlgebra : The algebra.

    Examples
    --------
    >>> U, V = RotationAlgebra("1/4").generators()
    >>> V*U, (U*V).trace(), (2 + U).trace()
    ((-i)*U V, Num('0'), Num('2'))
    """

    @property
    def H(self):
        """The adjoint."""
        A = self.algebra
        return RotationElement(A, {(-m, -n): c.conjugate() * A._phase(-m * n) for (m, n), c in self.coefficients.items()})

    def trace(self):
        """The trace with trace(1) = 1: the number of the word 1. For an irrational angle it's the only one."""
        return self[0, 0]

    def derivative(self, k):
        """One of the two derivations: it multiplies the word U**m V**n with i*m for k = 1, and with i*n for k = 2."""
        if k not in (1, 2):
            raise ValueError("k must be 1 or 2")
        return RotationElement(self.algebra, {w: c * I * w[k - 1] for w, c in self.coefficients.items()})

    def matrix(self, s=0, t=0):
        """What it is as a matrix, for a rational angle p/q: U and V are matrices of size q, times exp(i*s) and exp(i*t)."""
        p, q = self.algebra._fraction()
        s, t = _real(s, "s"), _real(t, "t")
        rows = [[Num(0)] * q for _ in range(q)]
        for (m, n), c in self.coefficients.items():       # V moves e_j to e_(j+1), and U multiplies e_j with exp(2*pi*i*j*p/q)
            for j in range(q):
                rows[(j + n) % q][j] += c * exp(I * (m * s + n * t)) * self.algebra._phase(m * (j + n))
        return Matrix(rows)

    def norm(self, count=12):
        """The norm, for a rational angle: the largest norm of all its matrices. It looks at count**2 of them, and then closer at the best."""
        from ..operator_theory.finite_operators import operator_norm
        q = self.algebra._fraction()[1]
        turn = 2 * pi() / q                               # after that they repeat, up to a change of basis
        old = Num.precision
        Num.precision = 22
        try:
            def size(s, t):
                return operator_norm(self.matrix(s, t))
            best, s, t = max(((size(turn * i / count, turn * j / count), turn * i / count, turn * j / count)
                              for i in range(count) for j in range(count)), key=lambda b: b[0])
            step = turn / count
            while step > Num("1e-8") * turn:
                around = [(size(s + a * step, t + b * step), s + a * step, t + b * step) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1))]
                top = max(around, key=lambda b: b[0])
                if top[0] > best:
                    best, s, t = top
                else:
                    step = step / 2
        finally:
            Num.precision = old
        return _rounded(best, 12)


class RotationAlgebra:
    """The rotation algebra, or noncommutative torus: two unitaries with U V = exp(2*pi*i*theta) V U.

    Parameters
    ----------
    theta : number, str or Fraction
        The angle, as a part of a full turn. Give rational ones as a text like "1/3".

    See Also
    --------
    translation_operator, modulation_operator : Make one on the line.
    band_spectrum : Of periodic chains.
    CuntzAlgebra : Another algebra with relations.

    Notes
    -----
    For an irrational theta it's simple with only one trace, and the traces of its projections are the numbers m + n*theta from 0
    to 1. For theta = p/q it's made of functions on a torus with matrices of size q as values.

    Examples
    --------
    >>> A = RotationAlgebra("1/3")
    >>> U, V = A.generators()
    >>> U*V == exp(2*pi()*I/3)*V*U, U.H*U == 1
    (True, True)

    The energy of an electron on a lattice in a magnetic field, whose bands for all theta are Hofstadter's butterfly:

    >>> H = A.harper()
    >>> H
    V + V* + U + U*
    >>> [(round(a, 6), round(b, 6)) for a, b in A.bands()]
    [(Num('-2.732051'), Num('-2')), (Num('-0.732051'), Num('0.732051')), (Num('2'), Num('2.732051'))]
    """

    def __init__(self, theta):
        from fractions import Fraction
        self._exact = None
        if isinstance(theta, (int, Fraction)) or isinstance(theta, str) and "." not in theta:
            self._exact = Fraction(theta)
            theta = Num(self._exact.numerator) / self._exact.denominator
        self.theta = _real(theta, "theta")

    def __repr__(self):
        return f"<rotation algebra with theta = {self._exact if self._exact is not None else self.theta}>"

    def __eq__(self, other):
        return isinstance(other, RotationAlgebra) and other.theta == self.theta

    def __hash__(self):
        return hash(("rotation", self.theta))

    def __call__(self, number):
        """A number times 1."""
        return RotationElement(self, {(0, 0): number})

    def _fraction(self):
        if self._exact is None:
            raise ValueError('this needs a rational theta, given as a text like "1/3"')
        return self._exact.numerator, self._exact.denominator

    def _phase(self, k):
        """exp(2*pi*i*theta*k)"""
        if self._exact is not None:
            p, q = self._fraction()
            quarter = 4 * (k * p % q)
            if quarter % q == 0:
                return [Num(1), I, Num(-1), -I][quarter // q]
            return exp(2 * pi() * I * (k * p % q) / q)
        return exp(2 * pi() * I * self.theta * k)

    def _times(self, v, w):
        (a, b), (c, d) = v, w                             # U**a V**b U**c V**d, and V U = exp(-2*pi*i*theta) U V
        return (a + c, b + d), self._phase(-b * c)

    def _name(self, word):
        parts = []
        for name, k in zip("UV", word):
            if k:
                parts.append(name + ("*" if k < 0 else "") + (f"^{abs(k)}" if abs(k) > 1 else ""))
        return " ".join(parts) or "1"

    def generators(self):
        """(U, V)"""
        return RotationElement(self, {(1, 0): 1}), RotationElement(self, {(0, 1): 1})

    def harper(self, coupling=1):
        """The Harper operator V + V* + coupling*(U + U*), also called almost Mathieu operator."""
        c = _real(coupling, "coupling")
        return RotationElement(self, {(0, 1): 1, (0, -1): 1, (1, 0): c, (-1, 0): c})

    def bands(self, coupling=1):
        """The spectrum of the Harper operator, for a rational angle p/q: q bands, as (start, end)."""
        p, q = self._fraction()
        c = _real(coupling, "coupling")
        old = Num.precision
        Num.precision = old + 10
        try:
            found = []
            for phase in (Num(0), pi() / q):              # the ends of the bands are at these (Chambers' formula)
                b = [2 * c * cos(2 * pi() * j * p / q + phase) for j in range(q)]
                found += [_ordered(_floquet([Num(1)] * q, b, angle)) for angle in (Num(0), pi())]
        finally:
            Num.precision = old
        size = 2 + 2 * abs(c)
        return [(_rounded(min(v), old - 5, size), _rounded(max(v), old - 5, size)) for v in zip(*found)]

    def k_theory(self):
        """(K_0, K_1) as texts."""
        return "Z^2", "Z^2"

    def projection_traces(self, reach=3):
        """The numbers m + n*theta from 0 to 1, for n from -reach to reach. Each is the trace of a projection (Rieffel)."""
        found = set()
        for n in range(-reach, reach + 1):
            v = n * self.theta
            found.add(v - Num(int(v) - (1 if v < 0 and v != int(v) else 0)))
        return sorted(found | {Num(1)})


class BratteliDiagram:
    """A Bratteli diagram: a sequence of sums of matrix algebras, each inside the next. Its limit is an AF algebra.

    Parameters
    ----------
    *steps : Matrix or list
        The numbers of arrows of each step: row i and column j says how often block j of one level is in block i of the next. The last
        step goes on forever.
    start : list of int, optional
        The sizes of the blocks on level 0. All 1 if you leave it out.

    See Also
    --------
    car_algebra : The most famous one.
    CStarAlgebra : The levels.

    Notes
    -----
    The limit is simple if all entries of some power of the last step are above 0. Its traces come from the largest eigenvalue then. For
    the Fibonacci diagram that's the golden ratio.

    Examples
    --------
    >>> F = BratteliDiagram([[1, 1], [1, 0]])
    >>> [F.sizes(n) for n in range(5)]
    [[1, 1], [2, 1], [3, 2], [5, 3], [8, 5]]
    >>> F.is_simple(), round(F.growth(), 10)
    (True, Num('1.6180339887'))
    >>> F.algebra(1)
    <C*-algebra M_2(C) + C>
    """

    def __init__(self, *steps, start=None):
        if not steps:
            raise ValueError("this needs at least one step")
        self.steps = []
        for A in steps:
            rows = [[int(Num(c)) for c in r] for r in (A.entries if isinstance(A, Matrix) else A)]
            if any(len(r) != len(rows[0]) or any(c < 0 for c in r) for r in rows):
                raise ValueError("a step must be a matrix of whole numbers, 0 or more")
            self.steps.append(rows)
        for a, b in zip(self.steps, self.steps[1:]):
            if len(b[0]) != len(a):
                raise ValueError("the steps don't fit together")
        if len(self.steps[-1]) != len(self.steps[-1][0]):
            raise ValueError("the last step goes on forever, so it must be square")
        self.start = [1] * len(self.steps[0][0]) if start is None else [int(k) for k in start]
        if len(self.start) != len(self.steps[0][0]) or any(k < 1 for k in self.start):
            raise ValueError("start must have the size of each block on level 0")

    def __repr__(self):
        return f"<Bratteli diagram with levels {self.sizes(0)}, {self.sizes(1)}, {self.sizes(2)}, ...>"

    def step(self, n):
        """The matrix from level n to level n + 1, as lists."""
        return [list(r) for r in self.steps[min(n, len(self.steps) - 1)]]

    def sizes(self, n):
        """The sizes of the blocks on level n."""
        v = self.start
        for k in range(n):
            v = [sum(a * b for a, b in zip(r, v)) for r in self.step(k)]
        return list(v)

    def algebra(self, n):
        """Level n as a CStarAlgebra."""
        from .cstar_algebras import CStarAlgebra
        return CStarAlgebra.from_blocks(self.sizes(n))

    def paths(self, n):
        """The number of paths down to each block of level n, if each block starts with size 1. With sizes that is the dimension
        of the space each block works on."""
        return BratteliDiagram(*self.steps).sizes(n)

    def is_simple(self):
        """Has the limit no ideals? That's so if each block is in all blocks of some later level."""
        A = self.steps[-1]
        n = len(A)
        now = [[c > 0 for c in r] for r in A]
        for _ in range(n * n - 2 * n + 2):                # Wielandt: more steps never help
            if all(all(r) for r in now):
                return True
            now = [[any(now[i][k] and A[k][j] for k in range(n)) for j in range(n)] for i in range(n)]
        return all(all(r) for r in now)

    def growth(self):
        """The largest eigenvalue of the last step: how fast the sizes grow."""
        return max(abs(v) for v in eigenvalues(Matrix(self.steps[-1])))

    def trace(self, n):
        """The trace of a smallest projection in each block of level n, for the only trace with trace(1) = 1 of a simple limit."""
        if not self.is_simple():
            raise ValueError("this needs a simple limit, which has only one trace")
        A, r = Matrix(self.steps[-1]).T, self.growth()
        from ..linear_algebra.row_reduction import null_space
        v, = null_space(A - Matrix.identity(A.shape[0]) * r).basis
        v = [c / r ** max(0, n - len(self.steps) + 1) for c in v]
        for k in range(len(self.steps) - 2, n - 1, -1):
            v = [sum((Num(row[j]) * c for row, c in zip(self.steps[k], v)), Num(0)) for j in range(len(self.steps[k][0]))]
        total = sum((c * s for c, s in zip(v, self.sizes(n))), Num(0))
        return [(c / total).real for c in v]


def car_algebra(n=2):
    """The algebra M_n(C) inside M_n**2(C) inside M_n**3(C) and so on. For n = 2 it's the CAR algebra of fermions.

    Parameters
    ----------
    n : int, optional
        How many times each level is in the next.

    Returns
    -------
    BratteliDiagram
        The diagram. Its limit is simple with one trace, and the traces of projections are the fractions k/n**m.

    See Also
    --------
    BratteliDiagram : All such limits.
    CuntzAlgebra : Has this as its core.

    Examples
    --------
    >>> A = car_algebra()
    >>> [A.sizes(k) for k in range(5)], A.trace(3)
    ([[1], [2], [4], [8], [16]], [Num('0.125')])
    """
    if not isinstance(n, int) or n < 2:
        raise ValueError("n must be a whole number, 2 or more")
    return BratteliDiagram([[n]])
