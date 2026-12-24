"""Umbral calculus: Sheffer, Appell and binomial sequences, and operators made of derivatives."""

from ..core.integers import _product
from ..core.num import Num
from ..core.polynomial import _Q, Polynomial
from ..core.precision import _whole_number
from ..core.vector import _is_function
from .differences import _polynomial_in
from .power_series import PowerSeries, _as_fraction, _times, power_series

__all__ = ["ShefferSequence", "appell_sequence", "binomial_sequence", "umbral_sequence",
           "ShiftInvariantOperator", "umbral"]


# ---------------------------------------------------------------------------
# The Sheffer sequence of the series g and f (Roman's notation) has the generating function
#     A(t)*exp(x*B(t)) = the sum of s_n(x)*t**n/n!,   B the reverse of f and A = 1/g(B).
# So the coefficient of x**k in s_n is n!/k! times that of t**n in A*B**k, and these products
# are kept as columns. The other way round, x**n = the sum of c_k*s_k(x) has c_k from g*f**k, which
# belongs to the inverse sequence. Umbral composition multiplies the triangles of coefficients.
# ---------------------------------------------------------------------------

def _series(x, what):
    if isinstance(x, ShiftInvariantOperator):
        return x.series
    if isinstance(x, PowerSeries):
        return x
    if isinstance(x, (list, tuple, Polynomial)):
        return PowerSeries(x)
    if _is_function(x):
        return power_series(x)
    try:
        return PowerSeries([_as_fraction(x, what)])
    except TypeError:
        raise TypeError(f"{what} must be a power series, a function such as exp, or a list of "
                        f"coefficients") from None


def _checked(s, start, what):
    """The series s, which has to start at x**start."""
    if s.start != start:
        raise ValueError(f"{what} has to start at power {start}, but {s} doesn't")
    return s._from_zero(what)


def _factorial(n):
    return _product(range(2, n + 1))


class _Columns:
    """The coefficients of a*b**k for k = 0, 1, 2, ..."""

    def __init__(self, a, b):
        self.a, self.b, self.size, self.columns = a, b, 0, []

    def at(self, n, k):
        """The coefficient of t**n in a*b**k."""
        if n >= self.size:
            self.size = size = max(8, min(2 * n, n + 50))
            column, b = self.a._first(size), self.b._first(size)
            self.columns = [column]
            for _ in range(size - 1):
                column = _times(column, b, size)
                self.columns.append(column)
        c, d = self.columns[k]
        return _Q(c[n], d)


class ShefferSequence:
    """A Sheffer sequence: polynomials s_0, s_1, s_2, ... that follow from two power series.

    Parameters
    ----------
    g : function, PowerSeries or list, optional
        A power series that doesn't start with 0. Leave it out for 1.
    f : function, PowerSeries or list, optional
        A power series that starts at ``t**1``. Leave it out for t.

    Raises
    ------
    ValueError
        If g or f starts with the wrong power, or has coefficients that aren't fractions.
    TypeError
        If g or f isn't something that gives a power series.

    See Also
    --------
    umbral_sequence : Well-known ones by name.
    appell_sequence : Those where f is t.
    binomial_sequence : Those where g is 1.
    umbral : Puts a sequence in place of powers.

    Notes
    -----
    S[n] is the polynomial s_n, which has degree n. With D for the derivative, the sequence is the one
    where

    * f(D) takes s_n to n s_(n-1), the way D takes ``x**n`` to ``n x**(n-1)``
    * g(D) s_n is 0 at x = 0 for n > 0, and 1 for n = 0, and so is ``g(D) f(D)**k s_n`` unless k = n.

    The sum of all ``s_n(x) t**n / n!`` is ``A(t) exp(x B(t))``, where B is the reverse of f and A is
    1/g(B). If you know A and B, use ShefferSequence.from_generating(A, B).

    The polynomials are exact.

    Examples
    --------
    With f(D) = exp(D) - 1, which is the difference p(x + 1) - p(x), you get the falling factorials:

    >>> S = ShefferSequence(f=lambda t: exp(t) - 1)
    >>> S[3]
    x**3 - 3*x**2 + 2*x
    >>> S.expand(lambda x: x**3)
    [0, 1, 3, 1]

    The Bernoulli polynomials:

    >>> B = ShefferSequence(g=lambda t: (exp(t) - 1)/t)
    >>> B
    <Appell sequence 1, (2*x - 1)/2, (6*x**2 - 6*x + 1)/6, (2*x**3 - 3*x**2 + x)/2, ...>
    >>> B[4] == bernpoly(4)
    True
    """

    def __init__(self, g=1, f=(0, 1)):
        self._g = _checked(_series(g, "g"), 0, "g")
        self._f = _checked(_series(f, "f"), 1, "f")
        self._a = self._b = None
        self._start()

    def _start(self):
        self._forward = self._backward = None

    @staticmethod
    def _of(g=None, f=None, a=None, b=None):
        """From g and f or from A and B, or both. Those that are None are worked out when needed."""
        s = object.__new__(ShefferSequence)
        s._g, s._f, s._a, s._b = g, f, a, b
        s._start()
        return s

    @staticmethod
    def from_generating(A=1, B=(0, 1)):
        """The sequence whose generating function is ``A(t) exp(x B(t))``.

        A must not start with 0, and B must start at ``t**1``.
        """
        return ShefferSequence._of(a=_checked(_series(A, "A"), 0, "A"), b=_checked(_series(B, "B"), 1, "B"))

    @property
    def f(self):
        """The series f. f(D) takes s_n to n s_(n-1)."""
        if self._f is None:
            self._f = self._b.reverse()
        return self._f

    @property
    def g(self):
        """The series g."""
        if self._g is None:
            self._g = 1 / self._a(self.f)
        return self._g

    @property
    def B(self):
        """The series B of the generating function ``A(t) exp(x B(t))``. It is the reverse of f."""
        if self._b is None:
            self._b = self._f.reverse()
        return self._b

    @property
    def A(self):
        """The series A of the generating function ``A(t) exp(x B(t))``."""
        if self._a is None:
            self._a = 1 / self._g(self.B)
        return self._a

    # ---- the polynomials ----

    def _coefficients(self, n):
        if self._forward is None:
            self._forward = _Columns(self.A, self.B)
        out, size = [], _factorial(n)
        for k in range(n + 1):
            out.append(self._forward.at(n, k) * size)
            size //= k + 1
        return out

    def __getitem__(self, n):
        if isinstance(n, slice):
            raise TypeError("use [S[n] for n in range(5)] for several polynomials")
        n = _whole_number(n, "S[n]")
        if n < 0:
            raise ValueError("S[n] needs n >= 0")
        return Polynomial(self._coefficients(n))

    __iter__ = None                                        # it would never end

    def matrix(self, size):
        """The coefficients of the first polynomials as a Matrix. Row n has those of s_n, lowest power
        first. Fractions such as 1/3 are rounded there, but not in S[n]."""
        from ..core.matrix import Matrix
        size = _whole_number(size, "size")
        if size < 1:
            raise ValueError("size must be 1 or more")
        return Matrix([[c.num() for c in self._coefficients(n)] + [0] * (size - n - 1) for n in range(size)])

    def expand(self, p):
        """The numbers c for which the polynomial p is c[0]*s_0 + c[1]*s_1 + ... + c[n]*s_n.
        They are exact fractions, from QQ."""
        from ..abstract_algebra.rings import QQ
        p = _polynomial_in(p, "expand")
        if self._backward is None:
            self._backward = _Columns(self.g, self.f)
        out, below = [], 1
        for k in range(len(p)):
            total, size = _Q(0), below
            for j in range(k, len(p)):                     # j!/k! times what t**j has in g*f**k
                if j > k:
                    size *= j
                total = total + self._backward.at(j, k) * p[j] * _Q(size, below)
            out.append(QQ(total.p) / total.q)
            below *= k + 1
        return out or [QQ(0)]

    def __eq__(self, other):
        raise TypeError("two sequences can't be compared fully, because they never end. "
                        "S.agrees(T, 20) compares the first 20 polynomials")

    __hash__ = None

    def agrees(self, other, terms=20):
        """Are the first ``terms`` polynomials the same as those of the other sequence?"""
        return all(self[n] == other[n] for n in range(_whole_number(terms, "terms")))

    # ---- what kind it is ----

    def is_appell(self):
        """Is the derivative of s_n equal to n s_(n-1)? This looks at the first 100 terms of f."""
        s = self._f if self._f is not None else self._b
        return s.agrees(PowerSeries([0, 1]))

    def is_binomial(self):
        """Is s_n(x + y) the sum of all ``binomial(n, k) s_k(x) s_(n-k)(y)``, like ``(x + y)**n``? This
        looks at the first 100 terms of g."""
        s = self._g if self._g is not None else self._a
        return s.agrees(PowerSeries([1]))

    @property
    def associated(self):
        """The binomial sequence p with the same f. s_n(x + y) is the sum of all
        ``binomial(n, k) s_k(x) p_(n-k)(y)``."""
        one = PowerSeries([1])
        return ShefferSequence._of(one, self._f, one, self._b)

    def __repr__(self):
        kind = "Appell" if self.is_appell() else "binomial" if self.is_binomial() else "Sheffer"
        return f"<{kind} sequence {', '.join(str(self[n]) for n in range(4))}, ...>"

    __str__ = __repr__

    # ---- operators ----

    def lowering(self, p):
        """f(D) applied to the polynomial p. It takes s_n to n s_(n-1)."""
        return ShiftInvariantOperator(self.f)(p)

    def raising(self, p):
        """The operator that takes s_n to s_(n+1), applied to the polynomial p."""
        q = ShiftInvariantOperator(1 / self.f.derivative())(p)
        return q * Polynomial([0, 1]) - ShiftInvariantOperator(self.g.derivative() / self.g)(q)

    def compose(self, other):
        """The umbral composition: the polynomials of this sequence with t_k(x) in place of ``x**k``,
        where t is the other sequence. The answer is a Sheffer sequence again.
        """
        if not isinstance(other, ShefferSequence):
            raise TypeError("compose() needs another ShefferSequence")
        return ShefferSequence._of(a=self.A * other.A(self.B), b=other.B(self.B))

    def inverse(self):
        """The sequence that gives the powers ``1, x, x**2, ...`` when composed with this one."""
        return ShefferSequence._of(self.A, self.B, self.g, self.f)


def appell_sequence(g):
    """The Appell sequence of g: polynomials where the derivative of s_n is n s_(n-1).

    Parameters
    ----------
    g : function, PowerSeries or list
        A power series that doesn't start with 0. The generating function of the sequence is
        ``exp(x t) / g(t)``.

    Returns
    -------
    ShefferSequence
        The sequence. S[n] is the n-th polynomial.

    Raises
    ------
    ValueError
        If g starts with 0 or has coefficients that aren't fractions.

    See Also
    --------
    ShefferSequence : What you can do with it.
    binomial_sequence : The other special kind.
    bernpoly, eulerpoly : Two Appell sequences.

    Notes
    -----
    s_n is also ``x**n`` with the operator 1/g(D) applied to it.

    Examples
    --------
    >>> E = appell_sequence(lambda t: (exp(t) + 1)/2)
    >>> E[3]
    (4*x**3 - 6*x**2 + 1)/4
    >>> E[3] == eulerpoly(3)
    True
    >>> E[3].derivative() == 3*E[2]
    True
    """
    return ShefferSequence(g)


def binomial_sequence(f):
    """The sequence of binomial type of f: polynomials that f(D) takes to n p_(n-1).

    Parameters
    ----------
    f : function, PowerSeries, list or ShiftInvariantOperator
        A power series that starts at ``t**1``.

    Returns
    -------
    ShefferSequence
        The sequence. S[n] is the n-th polynomial, and all but the first are 0 at 0.

    Raises
    ------
    ValueError
        If f doesn't start at ``t**1`` or has coefficients that aren't fractions.

    See Also
    --------
    ShefferSequence : What you can do with it.
    appell_sequence : The other special kind.
    ShiftInvariantOperator : f(D) as an operator.

    Notes
    -----
    p_n(x + y) is the sum of all ``binomial(n, k) p_k(x) p_(n-k)(y)``, just like ``(x + y)**n``. The
    generating function is exp(x B(t)), where B is the reverse of f.

    Examples
    --------
    The Touchard polynomials, with the Stirling numbers in them:

    >>> T = binomial_sequence(lambda t: ln(1 + t))
    >>> T[4]
    x**4 + 6*x**3 + 7*x**2 + x
    >>> [stirling2(4, k) for k in range(5)]
    [0, 1, 7, 6, 1]
    """
    return ShefferSequence(1, f)


def _named():
    """{name: (g and f from the parameter a, the usual a)}. None: there is no a."""
    t = PowerSeries([0, 1])
    e = PowerSeries([0, 1]).exp()
    one = PowerSeries([1])
    return {
        "powers": (lambda a: (one, t), None),
        "falling": (lambda a: (one, e - 1), None),
        "rising": (lambda a: (one, 1 - 1 / e), None),
        "central": (lambda a: (one, (t * _Q(1, 2)).exp() - (t * _Q(-1, 2)).exp()), None),
        "abel": (lambda a: (one, t * (t * a).exp()), 1),
        "touchard": (lambda a: (one, (1 + t).ln()), None),
        "bessel": (lambda a: (one, t - t * t * _Q(1, 2)), None),
        "mittag_leffler": (lambda a: (one, (e - 1) / (e + 1)), None),
        "laguerre": (lambda a: ((1 - t) ** (-a - 1), t / (t - 1)), 0),
        "bernoulli": (lambda a: (((e - 1) / t) ** a, t), 1),
        "euler": (lambda a: (((e + 1) * _Q(1, 2)) ** a, t), 1),
        "bernoulli_second": (lambda a: (t / (e - 1), e - 1), None),
        "hermite": (lambda a: ((t * t * _Q(1, 4)).exp(), t * _Q(1, 2)), None),
        "hermite_e": (lambda a: ((t * t * _Q(1, 2)).exp(), t), None),
    }


def umbral_sequence(name, a=None):
    """A well-known Sheffer sequence by its name.

    Parameters
    ----------
    name : str
        One of the names below.
    a : number, optional
        The parameter, for those that have one. It must be a fraction.

    Returns
    -------
    ShefferSequence
        The sequence. S[n] is the n-th polynomial.

    Raises
    ------
    ValueError
        If there is no sequence of that name, or you give a for one that has no parameter.

    See Also
    --------
    ShefferSequence : Makes one from two power series, and says what you can do with it.
    falling_factorial, rising_factorial : The values of two of them.
    bernpoly, eulerpoly, hermite, laguerre : Quicker for one polynomial of a high degree.

    Notes
    -----
    Of binomial type:

    * "powers": ``x**n``
    * "falling" and "rising": x (x - 1) (x - 2) ... and x (x + 1) (x + 2) ...
    * "central": x (x + n/2 - 1) (x + n/2 - 2) ... (x - n/2 + 1), for central differences
    * "abel": ``x (x - a n)**(n-1)``. a is 1 if you leave it out
    * "touchard": the coefficients are Stirling numbers, and the value at 1 is a Bell number
    * "bessel" (Carlitz's form) and "mittag_leffler"

    Appell sequences:

    * "bernoulli" and "euler": of order a, which is 1 if you leave it out
    * "hermite_e": the Hermite polynomials that start with ``x**n``

    Others:

    * "hermite": those of hermite(n), which start with ``(2 x)**n``
    * "laguerre": n! times laguerre(n, a). a is 0 if you leave it out
    * "bernoulli_second": the Bernoulli polynomials of the second kind

    Examples
    --------
    >>> umbral_sequence("abel")[3]
    x**3 - 6*x**2 + 9*x
    >>> umbral_sequence("hermite")[3]
    8*x**3 - 12*x
    >>> umbral_sequence("falling").compose(umbral_sequence("touchard"))
    <Appell sequence 1, x, x**2, x**3, ...>
    """
    known = _named()
    if name not in known:
        raise ValueError(f"there is no sequence {name!r}, only {', '.join(known)}")
    make, usual = known[name]
    if a is not None and usual is None:
        raise ValueError(f"the sequence {name!r} has no parameter a")
    return ShefferSequence(*make(None if usual is None else _as_fraction(usual if a is None else a, "a")))


class ShiftInvariantOperator:
    """An operator on polynomials that is a power series in the derivative D.

    Parameters
    ----------
    series : function, PowerSeries or list
        The series. lambda D: exp(D) - 1 is ``D + D**2/2 + D**3/6 + ...``, and a list has the
        coefficients.

    Raises
    ------
    ValueError
        If the series has negative powers, or coefficients that aren't fractions.
    TypeError
        If it isn't something that gives a power series.

    See Also
    --------
    binomial_sequence : The polynomials that belong to one that starts at D.
    difference : Works on any function.
    PowerSeries : What it is made of.

    Notes
    -----
    exp(a*D) is the shift p(x + a), because that is Taylor's formula. So exp(D) - 1 is the difference
    p(x + 1) - p(x). These are all the operators that don't mind if you shift first or later.

    Call it with a polynomial. For operators P and Q, P*Q is first Q and then P, and P + Q, P - Q, 1/P and
    ``P**n`` work too.

    Examples
    --------
    >>> delta = ShiftInvariantOperator(lambda D: exp(D) - 1)
    >>> delta(lambda x: x**3)
    3*x**2 + 3*x + 1

    The Bernoulli polynomials are what this one makes of powers:

    >>> J = ShiftInvariantOperator(lambda D: D/(exp(D) - 1))
    >>> J(lambda x: x**3)
    (2*x**3 - 3*x**2 + x)/2

    The derivative, written with differences. P stands for delta:

    >>> delta.expand(lambda D: D)
    P - P**2/2 + P**3/3 - P**4/4 + P**5/5 - P**6/6 + ...
    """

    def __init__(self, series):
        s = _series(series, "the operator")
        if s.start is not None and s.start < 0:
            raise ValueError(f"{s} has negative powers of the derivative, which would be integrals")
        self._series = s._from_zero("the operator")

    @property
    def series(self):
        """The power series in D."""
        return self._series

    def __call__(self, p):
        var = p.var if isinstance(p, Polynomial) else "x"
        p = _polynomial_in(p, "the operator")
        if not p:
            return Polynomial([0], var)
        c, d = self._series._first(len(p))
        out = []
        for k in range(len(p)):                            # D**j takes x**(k+j) to (k+j)!/k! x**k
            total, size = _Q(0), 1
            for j in range(len(p) - k):
                size = size * (k + j) if j else 1
                if c[j]:
                    total = total + p[k + j] * (c[j] * size)
            out.append(total / d)
        return Polynomial(out, var)

    def is_delta(self):
        """Does the series start at ``D**1``? Then every polynomial loses one degree, and there is a
        binomial sequence for it.
        """
        return self._series.start == 1

    def sequence(self):
        """The binomial sequence: the polynomials p_n that this operator takes to n p_(n-1). The series
        has to start at ``D**1``.
        """
        return ShefferSequence(1, self._series)

    def expand(self, other):
        """The other operator as a power series in this one, which has to start at ``D**1``. In the answer,
        P stands for this operator.
        """
        other = other if isinstance(other, ShiftInvariantOperator) else ShiftInvariantOperator(other)
        inside = _checked(self._series, 1, "the operator").reverse()
        inside.var = "P"
        return other._series(inside)

    def agrees(self, other, terms=100):
        """Are the first ``terms`` coefficients the same as those of the other operator?"""
        other = other if isinstance(other, ShiftInvariantOperator) else ShiftInvariantOperator(other)
        return self._series.agrees(other._series, terms)

    def __eq__(self, other):
        raise TypeError("two operators can't be compared fully, because their series never end. "
                        "P.agrees(Q, 100) compares the first 100 terms")

    __hash__ = None

    def _with(self, other, rule):
        if isinstance(other, ShiftInvariantOperator):
            other = other._series
        elif not isinstance(other, (int, float, str, Num, _Q)):
            return NotImplemented
        out = rule(self._series, other)
        return NotImplemented if out is NotImplemented else ShiftInvariantOperator(out)

    def __add__(self, other):
        return self._with(other, lambda a, b: a + b)

    __radd__ = __add__

    def __sub__(self, other):
        return self._with(other, lambda a, b: a - b)

    def __rsub__(self, other):
        return self._with(other, lambda a, b: b - a)

    def __mul__(self, other):
        return self._with(other, lambda a, b: a * b)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self._with(other, lambda a, b: a / b)

    def __rtruediv__(self, other):
        return self._with(other, lambda a, b: b / a)

    def __neg__(self):
        return ShiftInvariantOperator(-self._series)

    def __pow__(self, n):
        return ShiftInvariantOperator(self._series ** n)

    def __repr__(self):
        s = self._series
        named = PowerSeries._of(s._low, s._make, "D", s._size)
        return f"<operator {named}>"

    __str__ = __repr__


def umbral(p, sequence):
    """Put the terms of a sequence in place of powers: ``x**k`` becomes a_k.

    Parameters
    ----------
    p : function or Polynomial
        A polynomial with fractions as coefficients.
    sequence : function, list or ShefferSequence
        What to put in place of ``x**k``: a function of k, a list that starts with a_0, or a
        ShefferSequence. The terms are exact numbers, pairs like (1, 6) for 1/6, or Polynomials.

    Returns
    -------
    Num or Polynomial
        The sum of c_k a_k, where c_k are the coefficients of p. It's a Polynomial if the terms are.

    Raises
    ------
    ValueError
        If p isn't such a polynomial, a term isn't an exact fraction, or the list is too short.

    See Also
    --------
    ShefferSequence.compose : Does this with all polynomials of a sequence.
    bernfrac, eulernum, bell : Sequences to try it with.

    Notes
    -----
    This is the trick that umbral calculus began with. Many formulas for a sequence look like formulas for
    powers when the index is written as a power. For the Bernoulli numbers, for example,
    ``(B + 1)**n - B**n`` is 0 for every n above 1.

    Multiply p out in full first: the product of umbral(p, a) and umbral(q, a) isn't umbral(p*q, a).

    Examples
    --------
    >>> umbral(lambda B: (B + 1)**5 - B**5, bernfrac)
    Num('0')

    The Bell numbers follow the rule that ``(B + 1)**n`` is ``B**(n + 1)``:

    >>> umbral(lambda B: (B + 1)**6, bell), bell(7)
    (Num('877'), 877)

    With polynomials, ``x**k`` becomes the k-th Hermite polynomial here:

    >>> umbral(lambda x: x**2 - 1, hermite)
    4*x**2 - 3
    """
    p = _polynomial_in(p, "umbral")
    if isinstance(sequence, (list, tuple)):
        if len(sequence) < len(p):
            raise ValueError(f"the polynomial has degree {len(p) - 1}, so the list needs {len(p)} terms "
                             f"or more, not {len(sequence)}")
        term = sequence.__getitem__
    elif isinstance(sequence, ShefferSequence):
        term = sequence.__getitem__
    elif callable(sequence) and not isinstance(sequence, Num):
        term = sequence
    else:
        raise TypeError("the sequence must be a function of k, a list or a ShefferSequence")
    total, polynomial = _Q(0), None
    for k, c in enumerate(p):
        if not c:
            continue
        a = term(k)
        if isinstance(a, Polynomial):
            polynomial = a * c if polynomial is None else polynomial + a * c
        else:
            total = total + _as_fraction(a, f"term {k} of the sequence") * c
    if polynomial is not None:
        return polynomial + total
    return Polynomial([0]) if isinstance(sequence, ShefferSequence) else total.num()
