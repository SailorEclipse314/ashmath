"""Recurrences: rules that give each number of a sequence from the ones before, and formulas for them."""

from ..calculus.exact_sums import _formula_of, _parts, _PROBLEMS, exact_sum
from ..calculus.antiderivatives import _recognized
from ..calculus.fractions import _is_free
from ..core.float_functions import gcd, isqrt
from ..core.fraction import Fraction
from ..core.expressions import (
    _as_expr, _build_sum, _call, _CantWrite, _diff, _evaluate, _Formula, _is_c, _K, _put, _simplify, _trace, _unknown_names, Expr)
from ..core.functions import arg, log
from ..core.num import Num
from ..core.polynomial import _Q, Polynomial
from ..core.precision import _whole_number

__all__ = ["Recurrence", "solve_recurrence", "master_theorem"]


# ---------------------------------------------------------------------------
# A rule such as lambda a, n: a(n - 1) + a(n - 2) is called once with stand-ins, and becomes a formula in
# which variable 0 is n and variable k is a(n - k). If that doesn't work, as for a(n//2), the rule is called
# for each n with real numbers, and there is no formula.
#
# Numbers are Python's exact fractions as long as possible.
# ---------------------------------------------------------------------------

def _exact(v, what="a number"):
    """A number as a Fraction, or as a Num if it isn't rational."""
    if isinstance(v, (int, Fraction)) and not isinstance(v, bool):
        return Fraction(v)
    if hasattr(v, "p") and hasattr(v, "q"):
        return Fraction(v.p, v.q)
    if type(v).__name__ == "RingElement":
        from ..calculus.power_series import _as_fraction
        q = _as_fraction(v, what)
        return Fraction(q.p, q.q)
    if isinstance(v, (float, str)):
        if isinstance(v, str) and "/" in v:
            return Fraction(v)
        v = Num(v)
    if isinstance(v, Num):
        if v.is_real() and v.is_integer():
            return Fraction(int(v))
        if v.is_real() and len(str(v)) < Num.precision - 5:
            return Fraction(str(v))
        return v
    return Num(v)


def _shown(v):
    """The number as an int, an element of QQ or a Num."""
    if not isinstance(v, Fraction):
        return v
    if v.denominator == 1:
        return v.numerator
    from ..abstract_algebra.rings import QQ
    return QQ(v.numerator) / v.denominator


def _both(a, b):
    """Two numbers of the same kind."""
    if isinstance(a, Fraction) and isinstance(b, Fraction):
        return a, b
    return _num(a), _num(b)


def _num(v):
    return Num(v.numerator) / v.denominator if isinstance(v, Fraction) else Num(v)


def _value(t, x, memo):
    """The value of a formula, exactly if it is a fraction. x has the values of the variables."""
    if id(t) in memo:
        return memo[id(t)][1]
    op, args = t.op, t.args
    if op == "x":
        v = x[args[0]]
    elif op == "c":
        v = _exact(args[0])
    elif op == "neg":
        v = -_value(args[0], x, memo)
    elif op in ("+", "-", "*", "/"):
        a, b = _both(_value(args[0], x, memo), _value(args[1], x, memo))
        v = a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a / b
    elif op == "**":
        a, b = _value(args[0], x, memo), _value(args[1], x, memo)
        if isinstance(a, Fraction) and isinstance(b, Fraction) and b.denominator == 1:
            v = a ** b.numerator
        else:
            v = _exact(_num(a) ** _num(b))
    elif op == "f":
        from ..number_theory.combinatorics import factorial
        a = _value(args[1], x, memo)
        if args[0] == "gamma" and isinstance(a, Fraction) and a.denominator == 1 and a > 0:
            v = Fraction(factorial(int(a) - 1))
        elif args[0] == "abs":
            v = abs(a)
        else:
            v = _exact(Num(_evaluate(Expr("f", args[0], _K(_num(a))), [], {})))
    else:
        v = _exact(Num(_evaluate(t, [_num(w) for w in x], {})))
    memo[id(t)] = t, v
    return v


class _Before:
    """The stand-in for a in the rule, while it is written out."""

    def __init__(self):
        self.most = 0

    def __call__(self, place):
        place = _as_expr(place)
        gap = _simplify(Expr("x", 0) - place)
        if not (_is_c(gap) and gap.args[0].is_integer()):
            raise _CantWrite("a must be taken at n - 1, n - 2 and so on")
        k = int(gap.args[0])
        if k < 1:
            raise ValueError("a(n) must come from earlier numbers: use a(n - 1), a(n - 2) and so on")
        self.most = max(self.most, k)
        return Expr("x", k)


class Recurrence:
    """A sequence in which each number follows from the ones before.

    Parameters
    ----------
    rule : function
        a(n) as a function of a and n, such as ``lambda a, n: a(n-1) + a(n-2)``.
    start : list of numbers
        The first numbers, at least as many as the rule goes back.
    first : int, optional
        The n of the first number in start.

    Raises
    ------
    ValueError
        If there are too few numbers to start with, or the rule uses a(n) itself.

    See Also
    --------
    solve_recurrence : Goes straight to the formula.
    conjecture_formula : Guesses a rule from numbers.
    generating_function : The function whose power series has these numbers.

    Notes
    -----
    r[n] is a(n), r.terms(10) are the first ten numbers and r.formula() is a formula for a(n), if one is found. All numbers are exact as
    long as they are fractions.

    A rule can be anything that Python can work out, such as ``a(n//2) + a(n-1)**2``. Formulas are only for linear ones.

    Examples
    --------
    >>> r = Recurrence(lambda a, n: 2*a(n-1) + a(n-2), [0, 1])
    >>> r
    <recurrence a(n) = 2*a(n - 1) + a(n - 2), a(0) = 0, a(1) = 1>
    >>> r.terms(8)
    [0, 1, 2, 5, 12, 29, 70, 169]
    >>> r.formula()
    lambda n: sqrt(2)*((1 + sqrt(2))**n - (1 - sqrt(2))**n)/4

    The number of comparisons when n names are sorted by merging:

    >>> Recurrence(lambda a, n: a(n//2) + a(n - n//2) + n - 1, [0], first=1).terms(9)
    [0, 1, 3, 5, 8, 11, 14, 17, 21]
    """

    def __init__(self, rule, start, first=0):
        if not callable(rule):
            raise TypeError("the rule must be a function like lambda a, n: a(n-1) + a(n-2)")
        self.rule, self.first = rule, _whole_number(first, "first")
        self._known = [_exact(v) for v in start]
        self.start = [_shown(v) for v in self._known]
        self._tree, self.order = None, None
        before = _Before()

        def written(n):
            return rule(before, n)
        tree, _ = _trace(written)
        if tree is None and "must come from earlier" in str(_trace.why):
            raise ValueError("a(n) must come from earlier numbers: use a(n - 1), a(n - 2) and so on")
        if tree is not None and not _unknown_names([tree]):
            self._tree, self.order = tree, before.most
            if len(self._known) < before.most:
                raise ValueError(f"the rule goes back {before.most} places, so start needs {before.most} numbers")
        elif not self._known:
            raise ValueError("start needs at least one number")

    def _text(self):
        names = ["n"] + [f"a(n - {k})" for k in range(1, self.order + 1)]
        from ..core.expressions import _text
        return _text(self._tree, names)[0]

    def __repr__(self):
        starts = "".join(f", a({n}) = {v}" for n, v in enumerate(self.start, self.first))
        return f"<recurrence a(n) = {self._text() if self._tree is not None else '...'}{starts}>"

    # -- the numbers --
    def _at(self, n):
        if n < self.first:
            raise ValueError(f"the sequence begins at n = {self.first}")
        while len(self._known) <= n - self.first:
            m = self.first + len(self._known)
            if self._tree is not None:
                x = [Fraction(m)] + [self._known[-k] for k in range(1, self.order + 1)]
                v = _value(self._tree, x, {})
            else:
                def before(k):
                    k = _whole_number(int(k) if isinstance(k, Fraction) and k.denominator == 1 else k, "a(...)")
                    if not self.first <= k < m:
                        raise ValueError(f"the rule needs a({k}) for a({m})")
                    return self._known[k - self.first]
                v = _exact(self.rule(before, Fraction(m)))
            self._known.append(v)
        return self._known[n - self.first]

    def __getitem__(self, n):
        return _shown(self._at(_whole_number(n, "n")))

    __iter__ = None                              # it would never end

    def terms(self, count):
        """The first numbers, as a list."""
        return [self[n] for n in range(self.first, self.first + _whole_number(count, "count"))]

    def at(self, n, modulo=None):
        """a(n), also for a very large n if the rule is linear with fixed numbers. It doesn't need the numbers in between. With
        modulo you get the remainder, for whole numbers.

        >>> Recurrence(lambda a, n: a(n-1) + a(n-2), [0, 1]).at(10**18, modulo=10**9 + 7)
        209783453
        """
        n = _whole_number(n, "n")
        found = self._fixed()
        if found is None or n < self.first + len(self._known) or modulo is None and n < 500:
            v = self[n]
            return v if modulo is None else v % modulo
        c, start = found                          # x**k = c[0]*x**(k-1) + ... + c[k-1]
        begin = start - self.first
        first = [self._at(start + i) for i in range(len(c))]
        if not c or n < start + len(c):
            v = self[n]
            return v if modulo is None else v % modulo
        if modulo is not None:
            modulo = _whole_number(modulo, "modulo")
            if any(isinstance(v, Num) or v.denominator != 1 for v in c + first):
                raise ValueError("modulo needs whole numbers")
            c, first = [int(v) % modulo for v in c], [int(v) % modulo for v in first]
        k = len(c)

        def times(a, b):
            out = [0] * (len(a) + len(b) - 1)
            for i, u in enumerate(a):
                if u:
                    for j, v in enumerate(b):
                        out[i + j] += u * v
            for i in range(len(out) - 1, k - 1, -1):
                top = out.pop() if modulo is None else out.pop() % modulo
                if top:
                    for j, v in enumerate(c, 1):
                        out[i - j] += top * v
            return out if modulo is None else [v % modulo for v in out]
        power, square, m = [1], [0, 1], n - self.first - begin
        while m:                                  # x**m, without the multiples of the rule
            if m & 1:
                power = times(power, square)
            m >>= 1
            if m:
                square = times(square, square)
        v = sum((u * w for u, w in zip(power, first)), 0 * first[0])
        return _shown(Fraction(v)) if modulo is None else v % modulo

    # -- what kind of rule it is --
    def _linear(self):
        """(formulas for the numbers in front of a(n - 1), a(n - 2), ..., the rest), or None."""
        if self._tree is None:
            return None
        try:
            slopes = [_simplify(_diff(self._tree, {}, k)) for k in range(1, self.order + 1)]
        except _CantWrite:
            return None
        if any(_uses(t, k) for t in slopes for k in range(1, self.order + 1)):
            return None
        rest = _put(self._tree, [Expr("x", 0)] + [_K(0)] * self.order, {})
        return slopes, _simplify(rest)

    def is_linear(self):
        """Is a(n) a sum of earlier numbers times something that depends only on n?"""
        return self._linear() is not None

    def _fixed(self):
        """(c, s) with a(n) = c[0]*a(n - 1) + c[1]*a(n - 2) + ... for n >= s + len(c), all fractions. That exists if the rule
        has fixed numbers, and the rest is made of polynomials and powers. None if not."""
        found = self._linear()
        if found is None:
            return None
        c = []
        for t in found[0]:
            if not _is_c(t) and not (t.op in ("/", "neg") and _is_free(t)):
                return None
            v = _value(t, [], {}) if _is_free(t) else None
            if not isinstance(v, Fraction):
                return None
            c.append(v)
        while c and not c[-1]:
            c.pop()
        q = [Fraction(1)] + [-v for v in c]       # 1 - c1 x - c2 x**2: this times the generating function is short
        if not _is_c(found[1], 0):
            for g, degree in _exponentials(found[1]) or [(None, 0)]:
                if g is None:
                    return None
                for _ in range(degree + 1):       # P(n) g**n goes away with (1 - g x)**(degree + 1)
                    q = [u - g * v for u, v in zip(q + [Fraction(0)], [Fraction(0)] + q)]
        # a rule that holds from n = first + len(start) on
        return [-v for v in q[1:]], self.first + len(self.start) - len(c)

    def characteristic_polynomial(self):
        """The polynomial whose roots r give the solutions ``r**n``, for a linear rule with fixed numbers. If the rule adds
        something that depends on n, this is for the longer rule without that.

        >>> Recurrence(lambda a, n: a(n-1) + 6*a(n-2), [1, 1]).characteristic_polynomial()
        x**2 - x - 6
        >>> Recurrence(lambda a, n: 2*a(n-1) + n, [1]).characteristic_polynomial()
        x**3 - 4*x**2 + 5*x - 2
        """
        found = self._fixed()
        if found is None:
            raise ValueError("this needs a linear rule with fixed numbers, and at most polynomials and powers of n beside them")
        return Polynomial([_Q(-v.numerator, v.denominator) for v in reversed(found[0])] + [_Q(1)])

    # -- formulas --
    def formula(self):
        """A formula for a(n), as solve_recurrence finds it."""
        found = self._linear()
        if found is None:
            raise ValueError("there are only formulas for linear rules, such as a(n) = 3*a(n - 1) + n")
        fixed = self._fixed()
        tree = None
        if fixed is not None and all(isinstance(v, Fraction) for v in self._known):
            c, start = fixed
            tree = _from_roots(c, start, [self._at(start + i) for i in range(len(c))])
        elif len(found[0]) == 1:
            tree = self._first_order(*found[0], found[1])
        if tree is None:
            raise ValueError("couldn't find a formula for this rule. r[n] still gives the numbers")
        for n in range(self.first, self.first + 12):
            try:
                have = Num(_evaluate(tree, [Num(n)], {}))
            except (ArithmeticError, ValueError):
                have = None
            want = _num(self._at(n))
            if have is None or abs(have - want) > Num(10)**-(Num.precision * 6 // 10) * max(abs(want), Num(1)):
                if n < self.first + len(self.start):
                    raise ValueError("the numbers at the start don't follow the rule, so there is no single formula. Give fewer of them")
                raise ValueError("couldn't find a formula for this rule. r[n] still gives the numbers")
        return _Formula(tree, ["n"])

    def _first_order(self, factor, rest):
        """a(n) = p(n) a(n - 1) + g(n): a(n) = h(n) (c + the sum of g/h), where h(n) is the product of all p."""
        n, s = Expr("x", 0), self.first + len(self.start) - 1
        try:
            part, = _parts(_recognized(factor))
            if part.wave or part.special or part.gammas or part.powers:
                return None
            from ..calculus.exact_sums import _factors
            h, at_start = _K(1), _K(1)
            (a, above), (b, below) = _factors(part.r.n), _factors(part.r.d)
            ratio = a / b * part.g if part.g == 1 else None
            if ratio is None:                     # p(n) has something like 2**n in it
                return None
            for factors, sign in ((above, 1), (below, -1)):
                for f, power in factors:
                    if len(f) != 2:
                        return None
                    for _ in range(power):
                        ratio = ratio * _Q(f[1]) if sign > 0 else ratio / _Q(f[1])
                    move = _Q(f[0], f[1])         # the product of k + move for k = s + 1 .. n
                    low = move + s + 1
                    if low.p <= 0 and low.q == 1:
                        return None
                    for _ in range(power):
                        up = _call("gamma", _simplify(n + _K(move.p) / move.q + 1))
                        down = _written_gamma(Fraction(low.p, low.q))
                        h, at_start = (h * up, at_start * down) if sign > 0 else (h / up, at_start / down)
            c = _simplify(part.c)
            if ratio != _Q(1) or not _is_c(c, 1):
                base = _K(ratio.p) / ratio.q * c
                h, at_start = h * _simplify(base) ** n, at_start * _simplify(base) ** _K(s)
            h = h / at_start
            total = _written_exact(self._known[len(self.start) - 1])
            if not _is_c(rest, 0):
                inside = _simplify(rest / h)
                total = total + exact_sum(_Formula(inside, ["n"]), s + 1).tree
            whole = _simplify(h * total)
            try:
                return _formula_of(_parts(_recognized(whole)), n)
            except _PROBLEMS:
                return whole
        except _PROBLEMS:
            return None

    def generating_function(self):
        """The function whose power series has the coefficients a(0), a(1), a(2) and so on, for a linear rule with fixed
        numbers.

        >>> Recurrence(lambda a, n: a(n-1) + a(n-2), [0, 1]).generating_function()
        lambda x: x/(1 - x - x**2)
        """
        top, bottom = self._fraction()
        return _written_fraction(top, bottom)

    def _fraction(self):
        found = self._fixed()
        if found is None or self.first < 0:
            raise ValueError("this needs a linear rule with fixed numbers, that begins at n = 0 or later")
        c, start = found
        if any(isinstance(v, Num) for v in self._known):
            raise ValueError("this needs exact fractions to start with")
        bottom = [Fraction(1)] + [-v for v in c]
        size = start + len(c)
        a = [Fraction(0)] * self.first + [self._at(n) for n in range(self.first, size)]
        top = [sum((bottom[j] * a[i - j] for j in range(min(i, len(c)) + 1)), Fraction(0)) for i in range(size)]
        return _shortened(top, bottom)


def _written_gamma(v):
    """gamma(v) as a formula, with a root of pi for halves."""
    if v.denominator != 2 or abs(v) > 50:
        return _call("gamma", _written_exact(v))
    out = Fraction(1)
    while v > Fraction(1, 2):
        v -= 1
        out *= v
    while v < Fraction(1, 2):
        out /= v
        v += 1
    return _written_exact(out) * _call("sqrt", Expr("pi"))


def _uses(t, k):
    """Is variable k in the formula?"""
    if t.op == "x":
        return t.args[0] == k
    return any(_uses(a, k) for a in t.args if isinstance(a, Expr))


def _exponentials(t):
    """[(g, degree)] if the formula is a sum of polynomials times ``g**n`` with fractions, else None."""
    try:
        parts = _parts(_recognized(t))
    except _PROBLEMS:
        return None
    degrees = {}
    for p in parts:
        if p.powers or p.wave or p.gammas or p.special or len(p.r.d) > 1 or not _is_c(p.c, 1):
            return None
        g = Fraction(p.g.p, p.g.q)
        degrees[g] = max(degrees.get(g, 0), len(p.r.n) - 1)
    return list(degrees.items())


def _written_exact(v):
    if isinstance(v, Fraction):
        return _K(v.numerator) / v.denominator
    return _as_expr(v)


def _divided(a, b):
    """(quotient, remainder) of two polynomials with Fractions, lowest power first."""
    a, out = list(a), []
    while len(a) >= len(b):
        k = a[-1] / b[-1]
        out.append(k)
        for i, v in enumerate(b):
            a[len(a) - len(b) + i] -= k * v
        a.pop()
    while a and not a[-1]:
        a.pop()
    return out[::-1], a


def _shortened(top, bottom):
    """The fraction without common factors, and with 1 as the lowest number at the bottom."""
    top, bottom = list(top), list(bottom)
    for p in (top, bottom):
        while p and not p[-1]:
            p.pop()
    if not top:
        return [], [Fraction(1)]
    a, b = bottom, top
    while b:
        a, b = b, _divided(a, b)[1]
    top, bottom = _divided(top, a)[0], _divided(bottom, a)[0]
    first = next(v for v in bottom if v)
    return [v / first for v in top], [v / first for v in bottom]


def _written_fraction(top, bottom, var="x"):
    """A fraction of polynomials as a formula, lowest power first, as is usual for power series."""
    x = Expr("x", 0)

    def written(p):
        parts = []
        for i, v in enumerate(p):
            if v:
                term = _written_exact(abs(v)) * x**i
                parts.append(Expr("neg", term) if v < 0 else term)
        return _build_sum(parts) if parts else _K(0)

    def in_factors(p):
        """(1 - x)**3 instead of what it is when multiplied out."""
        from ..calculus.exact_sums import _factors
        c, factors = _factors([_Q(v.numerator, v.denominator) for v in p])
        c = Fraction(c.p, c.q)
        out = None
        for f, power in factors:
            f = [Fraction(v) for v in f]
            first = next(v for v in f if v)
            if first < 0:
                f, c = [-v for v in f], c * (-1)**power
            part = written(f) ** power
            out = part if out is None else Expr("*", out, part)
        return c, out if out is not None else _K(1)
    if not top:
        return _Formula(_K(0), [var])
    size = 1
    for v in top + bottom:
        size = _lcm(size, v.denominator)
    c, below = in_factors([v * size for v in bottom])
    top = [v * size / c for v in top]
    more = 1
    for v in top:
        more = _lcm(more, v.denominator)
    above = written([v * more for v in top])
    return _Formula(above / (_written_exact(more) * below), [var])


def _lcm(a, b):
    return a * b // gcd(a, b)


# ---------------------------------------------------------------------------
# The formula from the roots of the characteristic polynomial. For a root r that comes m times there are the solutions
# r**n, n*r**n, ..., n**(m-1)*r**n. A pair of roots p + q*sqrt(d) and p - q*sqrt(d) gives two with fractions only: U and V,
# where (p + q*sqrt(d))**n = U + V*sqrt(d). So the numbers in front of them come from equations with fractions.
# ---------------------------------------------------------------------------

def _solved(rows, right):
    """The solution of linear equations with Fractions or Nums."""
    rows = [list(r) + [v] for r, v in zip(rows, right)]
    n = len(rows)
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(rows[i][k]))
        rows[k], rows[p] = rows[p], rows[k]
        head = rows[k][k]
        rows[k] = [v / head for v in rows[k]]
        for i in range(n):
            if i != k and rows[i][k]:
                f = rows[i][k]
                rows[i] = [v - f * w for v, w in zip(rows[i], rows[k])]
    return [r[-1] for r in rows]


def _polynomial_in_n(c):
    """The formula c[0] + c[1]*n + ..., the highest power first."""
    n = Expr("x", 0)
    parts = []
    for i in range(len(c) - 1, -1, -1):
        if c[i]:
            term = _written_exact(abs(c[i])) * n**i
            parts.append(Expr("neg", term) if c[i] < 0 else term)
    return _simplify(_build_sum(parts)) if parts else _K(0)


def _from_roots(c, start, first):
    """The formula for a(n) = c[0]*a(n - 1) + ... with a(start), a(start + 1), ... given, or None."""
    from ..calculus.exact_sums import _factors
    if not c:
        return _K(0)
    q = [_Q(-v.numerator, v.denominator) for v in reversed(c)] + [_Q(1)]
    _, factors = _factors(q)
    if any(len(f) > 3 for f, _ in factors):
        return _from_near_roots(factors, start, first)
    kinds = []                                    # (kind, root, power of n)
    for f, power in factors:
        if len(f) == 2:
            root = Fraction(-f[0], f[1])
            if not root:
                return None
            kinds += [("one", root, j) for j in range(power)]
        else:
            p, below = Fraction(-f[1], 2 * f[2]), 2 * f[2]
            inside = f[1]**2 - 4 * f[0] * f[2]
            d, out = inside, 1
            k = 2
            while k * k <= abs(d) and k < 10000:
                while d % (k * k) == 0:
                    d, out = d // (k * k), out * k
                k += 1
            if isqrt(abs(d))**2 == abs(d):
                d, out = (1 if d > 0 else -1), out * isqrt(abs(d))
            kinds += [(sort, (p, Fraction(out, abs(below)), d), j) for j in range(power) for sort in ("even", "odd")]
    size = len(first)
    columns = []
    for sort, root, j in kinds:
        column = []
        if sort == "one":
            v = root**start
            for n in range(start, start + size):
                column.append(v * n**j)
                v *= root
        else:
            p, q, d = root
            u, w = _pair_power(p, q, d, start)
            for n in range(start, start + size):
                column.append((u if sort == "even" else w) * n**j)
                u, w = u * p + w * q * d, u * q + w * p
        columns.append(column)
    answer = _solved([[column[i] for column in columns] for i in range(size)], first)
    n, terms, plain = Expr("x", 0), [], {}
    for root in dict.fromkeys(r for sort, r, _ in kinds if sort == "one"):
        plain[root] = [v for v, (sort, r, _) in zip(answer, kinds) if sort == "one" and r == root]
    if plain:
        total = _K(0)
        for root, numbers in plain.items():
            total = total + _polynomial_in_n(numbers) * _written_exact(root)**n
        try:                                      # 3*2**n is nicer than 6*2**(n - 1)
            terms.append(_formula_of(_parts(total), n))
        except _PROBLEMS:
            terms.append(total)
    for root in dict.fromkeys(r for sort, r, _ in kinds if sort != "one"):
        even = [v for v, (sort, r, _) in zip(answer, kinds) if sort == "even" and r == root]
        odd = [v for v, (sort, r, _) in zip(answer, kinds) if sort == "odd" and r == root]
        terms.append(_written_pair(root, even, odd))
    terms = [t for t in terms if not _is_c(t, 0)]
    if not terms:
        return _K(0)
    out = terms[0]
    for t in terms[1:]:
        out = Expr("-", out, t.args[0]) if t.op == "neg" else Expr("+", out, t)
    return out


def _pair_power(p, q, d, n):
    """(U, V) with (p + q*sqrt(d))**n = U + V*sqrt(d)."""
    if n < 0:
        size = p * p - q * q * d
        p, q, n = p / size, -q / size, -n
    u, w = Fraction(1), Fraction(0)
    while n:
        if n & 1:
            u, w = u * p + w * q * d, u * q + w * p
        p, q = p * p + q * q * d, 2 * p * q
        n >>= 1
    return u, w


def _written_pair(root, even, odd):
    """even(n)*U + odd(n)*V as a formula."""
    n, (p, q, d) = Expr("x", 0), root
    if d < 0:                                     # size**n * (even*cos(n t) + odd*sin(n t)/sqrt(-d))
        size = p * p - q * q * d
        turn = _angle(p, size)
        wave = _simplify(turn * n)
        parts = [_simplify(_polynomial_in_n(even) * _call("cos", wave))] if any(even) else []
        if any(odd):
            parts.append(_simplify(_polynomial_in_n(odd) * _call("sin", wave) / _written_root(-d)))
        inside = parts[0]
        for t in parts[1:]:
            inside = Expr("-", inside, t.args[0]) if t.op == "neg" else Expr("+", inside, t)
        if size == 1:
            return inside
        whole = isqrt(size.numerator)**2 == size.numerator and isqrt(size.denominator)**2 == size.denominator
        power = _written_exact(Fraction(isqrt(size.numerator), isqrt(size.denominator)))**n if whole else _written_exact(size)**(n / 2)
        return Expr("*", power, inside) if not _is_c(inside, 1) else power
    root_d = _written_root(d)
    up, down = _simplify(_written_exact(p) + _written_exact(q) * root_d), _simplify(_written_exact(p) - _written_exact(q) * root_d)
    if not any(even):
        return _simplify_front(_polynomial_in_n(odd) * root_d / (2 * d), Expr("-", up**n, down**n))
    if not any(odd):
        return _simplify_front(_polynomial_in_n(even) / 2, Expr("+", up**n, down**n))
    e, o = _polynomial_in_n(even), _polynomial_in_n(odd)
    a = _simplify(e / 2 + o * root_d / (2 * d))
    b = _simplify(e / 2 - o * root_d / (2 * d))
    a, b = _simplify_front(a, up**n), _simplify_front(b, down**n)
    return Expr("-", a, b.args[0]) if b.op == "neg" else Expr("+", a, b)


def _simplify_front(front, rest):
    """front*rest, with a fraction written under both."""
    front = _simplify(front)
    sign = front.op == "neg"
    if sign:
        front = front.args[0]
    if front.op == "/":
        top, bottom = front.args
        if top.op == "f" and top.args[0] == "Num":           # how 1/2 is written so that Python doesn't make it a float
            top = top.args[1]
        out = Expr("/", rest if _is_c(top, 1) else Expr("*", top, rest), bottom)
    else:
        out = rest if _is_c(front, 1) else Expr("*", front, rest)
    return Expr("neg", out) if sign else out


def _written_root(d):
    return _call("sqrt", _K(d))


def _angle(p, size):
    """The angle of a root with real part p and absolute value sqrt(size), as a formula."""
    square = p * p / size                         # cos(t)**2
    for turn in (Fraction(1, 2), Fraction(1, 3), Fraction(1, 4), Fraction(1, 6)):
        if square == {2: Fraction(0), 3: Fraction(1, 4), 4: Fraction(1, 2), 6: Fraction(3, 4)}[turn.denominator]:
            turn = turn if p >= 0 else 1 - turn
            return _written_exact(Fraction(turn.numerator)) * Expr("pi") / turn.denominator
    return _call("acos", _simplify(_written_exact(p) / _call("sqrt", _written_exact(size))))


def _from_near_roots(factors, start, first):
    """The same with roots that are only known as decimal numbers."""
    from ..calculus.roots import polyroots
    old = Num.precision
    Num.precision = old + 20
    try:
        roots = [(r, j) for f, power in factors for r in polyroots([Num(v) for v in reversed(f)]) for j in range(power)]
        size = len(first)
        answer = _solved([[r**n * n**j for r, j in roots] for n in range(start, start + size)], [_num(v) for v in first])
    finally:
        Num.precision = old
    n, terms = Expr("x", 0), []
    for (r, j), c in zip(roots, answer):
        if r.imag < 0 or abs(c) < Num(10)**(-old):
            continue
        r, c = r + 0, c + 0
        if r.is_real():
            terms.append(_K(c.real) * n**j * _K(r)**n)
        else:                                     # with its conjugate: 2 |c| |r|**n cos(n t + s)
            terms.append(_K(2 * abs(c)) * n**j * _K(abs(r))**n * _call("cos", _K(arg(r)) * n + _K(arg(c))))
    out = _K(0)
    for t in terms:
        out = out + t
    return out


def solve_recurrence(rule, start, first=0):
    """A formula for a sequence in which each number follows from the ones before.

    Parameters
    ----------
    rule : function
        a(n) as a function of a and n, such as ``lambda a, n: a(n-1) + a(n-2)``.
    start : list of numbers
        The first numbers, as many as the rule goes back.
    first : int, optional
        The n of the first one.

    Returns
    -------
    function
        A function of n that prints as a formula.

    Raises
    ------
    ValueError
        If no formula is found. Recurrence(rule, start) still gives the numbers.

    See Also
    --------
    Recurrence : The numbers themselves, also for rules without a formula.
    exact_sum : Sums as formulas.
    solve_ode : The same for functions and their derivatives.

    Notes
    -----
    It solves all linear rules with fixed numbers in front of a(n - 1), a(n - 2) and so on, also with polynomials and powers of n
    added. If the characteristic polynomial has a factor of degree 3 or more, the formula has rounded numbers in it.

    With a(n - 1) alone, the number in front can be a polynomial or a fraction of polynomials in n, if the sum that comes up
    has a formula.

    Each formula is compared with the first 12 numbers.

    Examples
    --------
    The towers of Hanoi: move n - 1 disks, then the largest, then the n - 1 disks again.

    >>> solve_recurrence(lambda a, n: 2*a(n-1) + 1, [0])
    lambda n: 2**n - 1

    Binet's formula for the Fibonacci numbers:

    >>> solve_recurrence(lambda a, n: a(n-1) + a(n-2), [0, 1])
    lambda n: sqrt(5)*(((1 + sqrt(5))/2)**n - ((1 - sqrt(5))/2)**n)/5

    >>> solve_recurrence(lambda a, n: 6*a(n-1) - 9*a(n-2), [1, 6])
    lambda n: (n + 1)*3**n
    >>> solve_recurrence(lambda a, n: n*a(n-1), [1])
    lambda n: gamma(n + 1)
    >>> solve_recurrence(lambda a, n: a(n-1) - a(n-2), [1, 1])
    lambda n: cos(pi()*n/3) + sin(pi()*n/3)/sqrt(3)
    """
    return Recurrence(rule, start, first).formula()


# ---------------------------------------------------------------------------
# Divide and conquer
# ---------------------------------------------------------------------------

def _growth(t):
    """(d, k) if the formula is a number times ``n**d * ln(n)**k``."""
    if _is_free(t):
        return Fraction(0), Fraction(0)
    if t.op == "x":
        return Fraction(1), Fraction(0)
    if t.op == "neg":
        return _growth(t.args[0])
    if t.op == "f" and t.args[0] == "ln" and _growth(t.args[1])[0] > 0:
        return Fraction(0), Fraction(1)
    if t.op == "f" and t.args[0] == "sqrt":
        d, k = _growth(t.args[1])
        return d / 2, k / 2
    if t.op in "*/":
        (d, k), (e, m) = map(_growth, t.args)
        return (d + e, k + m) if t.op == "*" else (d - e, k - m)
    if t.op == "**" and _is_free(t.args[1]):
        power = _exact(Num(_evaluate(t.args[1], [], {})))
        if isinstance(power, Fraction):
            d, k = _growth(t.args[0])
            return d * power, k * power
    if t.op in "+-":                              # the larger one counts
        return max(map(_growth, t.args))
    raise ValueError("f must be made of powers of n and ln(n), such as n*ln(n)")


def master_theorem(parts, shrink, work):
    """How the time of a divide and conquer method grows: T(n) = parts*T(n/shrink) + work(n).

    Parameters
    ----------
    parts : number
        How many smaller problems there are, 1 or more.
    shrink : number
        How many times smaller each one is, more than 1.
    work : function or number
        The time for everything else, made of powers of n and ln(n).

    Returns
    -------
    function
        A formula g(n) such that T(n) stays between two multiples of g(n) for large n.

    Raises
    ------
    ValueError
        If parts or shrink make no sense, or work is something else.

    See Also
    --------
    Recurrence : The exact numbers.

    Notes
    -----
    With ``c = log(parts)/log(shrink)``, the smallest problems together take ``n**c``. If the work grows faster than that, the first step
    decides. If it grows slower, the last ones do. If both grow alike, each of the ln(n) levels counts.

    Examples
    --------
    Sorting by merging, looking something up in a sorted list, and Karatsuba's multiplication:

    >>> master_theorem(2, 2, lambda n: n)
    lambda n: n*ln(n)
    >>> master_theorem(1, 2, 1)
    lambda n: ln(n)
    >>> master_theorem(3, 2, lambda n: n)
    lambda n: n**(ln(3)/ln(2))
    """
    a, b = _exact(parts), _exact(shrink)
    if not _num(a).is_real() or not _num(b).is_real() or a < 1 or b <= 1:
        raise ValueError("parts must be 1 or more, and shrink must be more than 1")
    n = Expr("x", 0)
    if callable(work) and not isinstance(work, Num):
        tree, _ = _trace(work)
        if tree is None:
            raise ValueError(f"work can't be written as a formula: {_trace.why}")
    else:
        tree = _K(work)
    d, k = _growth(_simplify(tree))
    c = log(_num(a), _num(b))
    exact = next((Fraction(p, q) for q in range(1, 13) for p in [int(round(c * q))]
                  if isinstance(a, Fraction) and isinstance(b, Fraction) and a**q == b**p), None)
    alike = exact is not None and exact == d
    if alike:
        if k > -1:
            tree = n**_written_exact(d) * _call("ln", n)**_written_exact(k + 1)
        elif k == -1:
            tree = n**_written_exact(d) * _call("ln", _call("ln", n))
        else:
            tree = n**_written_exact(d)
    elif _num(d) > c:
        tree = n**_written_exact(d) * _call("ln", n)**_written_exact(k)
    else:
        power = _written_exact(exact) if exact is not None else _call("ln", _written_exact(a)) / _call("ln", _written_exact(b))
        tree = n**power
    return _Formula(tree, ["n"])
