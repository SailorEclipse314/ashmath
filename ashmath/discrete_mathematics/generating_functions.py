"""Generating functions: a whole sequence as one function, whose power series has the numbers of the sequence."""

from fractions import Fraction

from ..calculus.antiderivatives import _recognized
from ..calculus.exact_sums import _parts, _PROBLEMS
from ..calculus.fractions import _as_ratio, _NoFormula
from ..core.expressions import _build_sum, _call, _Formula, _is_c, _K, _simplify, _trace, Expr
from ..core.functions import _SLOPES
from ..core.num import Num
from ..core.polynomial import _Q
from ..core.state import LIBRARY
from .recurrences import (
    _divided, _exact, _from_roots, _shortened, _value, _written_exact, _written_fraction, Recurrence)

__all__ = ["generating_function", "coefficient_formula"]


# ---------------------------------------------------------------------------
# f(n) is split into parts r(n) g**n, perhaps with factorials. With y = g x:
#
#   - polynomials: n**j turns into (y d/dy)**j of 1/(1 - y). All of these together are one fraction
#   - 1/(n + b): the sum of y**n/(n + b) is -ln(1 - y)/y**b without the first terms
#   - r(n)/n!: falling powers n (n - 1) ... (n - j + 1) turn into y**j exp(y)
#   - a part whose next number is g (n + a)/(n + 1) times the last one: (1 - g x)**(-a). With n + 2 and so on it is the same, moved
#
# The first numbers of the answer's power series are then compared with f.
# ---------------------------------------------------------------------------

_KNOWN = {                      # what isn't made of such parts: (ordinary, exponential)
    "fibonacci": (lambda x, f: x / (1 - x - x**2), None),
    "lucas": (lambda x, f: (2 - x) / (1 - x - x**2), None),
    "catalan": (lambda x, f: (1 - f("sqrt", 1 - 4*x)) / (2*x), None),
    "harmonic": (lambda x, f: -f("ln", 1 - x) / (1 - x), None),
    "bell": (None, lambda x, f: f("exp", f("exp", x) - 1)),
    "bernoulli": (None, lambda x, f: x / (f("exp", x) - 1)),
    "derangements": (None, lambda x, f: f("exp", -x) / (1 - x)),
    "eulernum": (None, lambda x, f: f("sech", x) if "sech" in _SLOPES else 1 / f("cosh", x)),
}


def _of_polynomial(p, g):
    """(top, bottom) of the sum of p(n) (g x)**n, from the rule for its coefficients."""
    size = len(p)
    bottom = [Fraction(1)]
    for _ in range(size):
        bottom = [a - g * b for a, b in zip(bottom + [Fraction(0)], [Fraction(0)] + bottom)]
    a = [_at(p, n) * g**n for n in range(size)]
    top = [sum((bottom[j] * a[i - j] for j in range(i + 1)), Fraction(0)) for i in range(size)]
    return top, bottom


def _at(p, n):
    v = Fraction(0)
    for c in reversed(p):
        v = v * n + c
    return v


def _times(a, b):
    out = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, u in enumerate(a):
        for j, v in enumerate(b):
            out[i + j] += u * v
    return out


def _added(some, other):
    (a, b), (c, d) = some, other
    x, y = _times(a, d), _times(c, b)
    size = max(len(x), len(y))
    return _shortened([u + v for u, v in zip(x + [Fraction(0)] * (size - len(x)), y + [Fraction(0)] * (size - len(y)))], _times(b, d))


def _signed_sum(c, y):
    """c[0] + c[1]*y + ... as a formula, the lowest power first."""
    parts = []
    for i, v in enumerate(c):
        if v:
            term = _written_exact(abs(v)) * y**i
            parts.append(Expr("neg", term) if v < 0 else term)
    return _build_sum(parts) if parts else _K(0)


def _falling(p):
    """[c0, c1, ...] with p(n) = c0 + c1 n + c2 n (n - 1) + ..."""
    p, out, k = list(p), [], 0
    while p:
        quotient, rest = _divided(p, [Fraction(-k), Fraction(1)]) if len(p) > 1 else ([], p)
        out.append(rest[0] if rest else Fraction(0))
        p, k = quotient, k + 1
    return out


def _of_factorials(part, x):
    """A formula for the generating function of a part with gammas."""
    top, bottom = ([Fraction(v.p, v.q) for v in p] for p in (part.r.n, part.r.d))
    g = Fraction(part.g.p, part.g.q)
    if any(a <= 0 for a, _ in part.gammas):
        raise _NoFormula
    if {(a, b.p, b.q): p for (a, b), p in part.gammas.items()} == {(1, 1, 1): -1}:       # r(n) g**n/n!
        y, extra = _written_exact(g) * x, []
        while len(bottom) > 1:                    # 1/((n + 1) n!) is 1/(n + 1)!, and that shifts the series
            step = len(extra) + 1
            bottom, rest = _divided(bottom, [Fraction(step), Fraction(1)])
            if rest:
                raise _NoFormula
            extra.append(step)
        s = len(extra)
        # with m = n + s: the sum of top(m - s) y**(m - s)/m! without the first s terms
        moved = [Fraction(0)]
        for c in reversed(top):
            moved = _times(moved, [Fraction(-s), Fraction(1)])
            moved[0] += c
        while moved and not moved[-1]:
            moved.pop()
        whole = _signed_sum([c / bottom[0] for c in _falling(moved)], y) * _call("exp", y)
        first, below = [], 1
        for m in range(s):
            below *= max(m, 1)
            first.append(_at(moved, m) / bottom[0] / below)
        whole = _simplify(whole)
        if any(first):
            whole = whole - _signed_sum(first, y)
        return whole / y**s if s else whole
    # the quotient of one number and the last one
    a_top, a_bottom = [Fraction(1)], [Fraction(1)]
    for (a, b), power in part.gammas.items():
        for j in range(a):                        # gamma(a n + a + b)/gamma(a n + b)
            line = [Fraction(b.p, b.q) + j, Fraction(a)]
            for _ in range(abs(power)):
                if power > 0:
                    a_top = _times(a_top, line)
                else:
                    a_bottom = _times(a_bottom, line)

    def next_one(p):                              # p(n + 1)
        out = [Fraction(0)]
        for c in reversed(p):
            out = _times(out, [Fraction(1), Fraction(1)])
            out[0] += c
        while len(out) > 1 and not out[-1]:
            out.pop()
        return out
    a_top, a_bottom = _times(_times(a_top, next_one(top)), bottom), _times(_times(a_bottom, next_one(bottom)), top)
    a_top, a_bottom = _shortened([g * v for v in a_top], a_bottom)
    if len(a_top) != 2 or len(a_bottom) != 2:
        raise _NoFormula                          # it must be c (n + a)/(n + m)
    c, a, m = a_top[1] / a_bottom[1], a_top[0] / a_top[1], a_bottom[0] / a_bottom[1]
    if m.denominator != 1 or m < 1:
        raise _NoFormula
    start, skipped = _value_at_0(part), int(m) - 1
    a -= skipped                                  # with N = n + m - 1 it is c (N + a)/(N + 1), and the first m - 1 numbers must go
    base = _simplify(1 - _written_exact(c) * x)
    if a.denominator == 2:                        # roots instead of the power -1/2
        k = abs(a.numerator) // 2
        whole = _call("sqrt", base) * base**k if k else _call("sqrt", base)
        whole = 1 / whole if a > 0 else whole
    else:
        whole = base**_written_exact(-a)
    if not skipped:
        return start / _call("sqrt", base) if a == Fraction(1, 2) else start * whole
    first, v = [], Fraction(1)
    for i in range(skipped):
        first.append(v)
        v = v * c * (a + i) / (i + 1)
    if not v:
        raise _NoFormula
    rest = whole - _signed_sum(first, x) if v > 0 else _signed_sum(first, x) - whole
    return start * rest / (_written_exact(abs(v)) * x**skipped)


def _value_at_0(part):
    out = _written_exact(Fraction(part.r.n[0].p, part.r.n[0].q) / Fraction(part.r.d[0].p, part.r.d[0].q)) if part.r.n[0] else _K(0)
    for (_, b), power in part.gammas.items():
        out = out * _call("gamma", _written_exact(Fraction(b.p, b.q)))**power
    return _simplify(out)


def _of_fractions(part, x):
    """Formulas for the parts c/(n + b)**1 of a fraction of polynomials times g**n, and the polynomial that is left over."""
    top, bottom = ([Fraction(v.p, v.q) for v in p] for p in (part.r.n, part.r.d))
    g = Fraction(part.g.p, part.g.q)
    whole, rest = _divided(top, bottom)
    from ..calculus.exact_sums import _factors
    _, factors = _factors([_Q(v.numerator, v.denominator) for v in bottom])
    out, y = _K(0), _simplify(_written_exact(g) * x)
    slope = [k * v for k, v in enumerate(bottom)][1:]
    for f, power in factors:
        if len(f) != 2 or power > 1:
            raise _NoFormula
        b = Fraction(f[0], f[1])
        if b.denominator != 1 or b < 0:
            raise _NoFormula
        if b == 0:
            raise ZeroDivisionError("f has no value at 0. Give first=1 if the sequence begins at 1")
        c = _at(rest, -b) / _at(slope, -b)
        first = _signed_sum([Fraction(0)] + [Fraction(1, k) for k in range(1, int(b))], y)
        logs = -_call("ln", _simplify(1 - y))
        out = out + _written_exact(c) * ((logs - first) / y**int(b))
    return whole, out


def generating_function(f, exponential=False, first=0):
    """The generating function of a sequence: f(0) + f(1)*x + ``f(2)*x**2`` + ... as a formula.

    Parameters
    ----------
    f : function, Recurrence or list
        f(n) as a function of n, a Recurrence, or a list of numbers, after which there are only zeros.
    exponential : bool, optional
        Divide each f(n) by n! first, which is usual for counting things with labels.
    first : int, optional
        Where a function begins to count. All numbers before that are 0.

    Returns
    -------
    function
        A function of x that prints as a formula.

    Raises
    ------
    ValueError
        If no formula is found.

    See Also
    --------
    coefficient_formula : The way back.
    power_series : The numbers of a function.
    PowerSeries : Works with the numbers alone, also if there is no formula.
    q_series : For partitions.

    Notes
    -----
    It can do sums of polynomials times powers, also divided by n!, by n + 1, n + 2 and so on, and sequences where each number is
    c (n + a)/(n + 1) times the last one, or c (n + a)/(n + 2) and so on. It also knows fibonacci, lucas, catalan, harmonic, bell,
    bernoulli, eulernum and derangements, the last four with exponential=True.

    The first 12 numbers of the answer are compared with f.

    Examples
    --------
    >>> generating_function(lambda n: n**2)
    lambda x: (x + x**2)/(1 - x)**3
    >>> generating_function(lambda n: 2**n + 1)
    lambda x: (2 - 3*x)/((1 - x)*(1 - 2*x))
    >>> generating_function(lambda n: 1/n, first=1)
    lambda x: -ln(1 - x)
    >>> generating_function(lambda n: factorial(2*n)/factorial(n)**2)
    lambda x: 1/sqrt(1 - 4*x)
    >>> generating_function(catalan)
    lambda x: (1 - sqrt(1 - 4*x))/(2*x)

    How many ways there are to put things into groups:

    >>> generating_function(bell, exponential=True)
    lambda x: exp(exp(x) - 1)
    """
    from ..core.precision import _whole_number
    first = _whole_number(first, "first")
    if first < 0:
        raise ValueError("first must be 0 or more")
    if isinstance(f, Recurrence):
        if exponential:
            f = f.formula()
        else:
            return f.generating_function()
    if isinstance(f, (list, tuple)):
        c, below = [], 1
        for n, v in enumerate(f):
            below *= max(n, 1) if exponential else 1
            c.append(Fraction(_exact(v)) / below)
        return _Formula(_signed_sum(c, Expr("x", 0)), ["x"])
    if not callable(f) or isinstance(f, Num):
        raise TypeError("give a function of n, a Recurrence or a list")
    x, name = Expr("x", 0), getattr(f, "__name__", None)
    known = _KNOWN.get(name)
    if known and LIBRARY.get(name) is f and known[exponential] and first == 0:
        return _Formula(known[exponential](x, _call), ["x"])
    tree, names = _trace(f)
    if tree is None or len(names) != 1:
        raise ValueError(f"couldn't find a formula for this generating function. PowerSeries({name or 'f'}) works with the numbers")
    try:
        whole = _simplify(tree / _call("gamma", Expr("x", 0) + 1)) if exponential else tree
        if first:
            whole = _moved(whole, first)
        out = _gathered(_parts(_recognized(whole)), x)
        if first:
            out = _simplify(x**first * out)
    except _PROBLEMS as problem:
        if "first=1" in str(problem):
            raise ValueError(str(problem)) from None
        out = None
    if out is None or not _agrees(out, tree, exponential, first):
        raise ValueError("couldn't find a formula for this generating function. PowerSeries(f) works with the numbers")
    return _Formula(out, ["x"])


def _moved(t, k):
    from ..core.expressions import _put
    return _simplify(_put(t, [Expr("x", 0) + k], {}))


def _gathered(parts, x):
    """The sum of the generating functions of all parts."""
    fraction, others = ([], [Fraction(1)]), []
    for part in parts:
        if part.wave or part.special or part.powers:
            raise _NoFormula
        if part.gammas:
            others.append(part.c * _of_factorials(part, x))
            continue
        if not _is_c(part.c, 1):
            raise _NoFormula
        if len(part.r.d) == 1:
            whole = [Fraction(v.p, v.q) / Fraction(part.r.d[0].p, part.r.d[0].q) for v in part.r.n]
        else:
            whole, logs = _of_fractions(part, x)
            others.append(logs)
        if whole:
            new = _of_polynomial(whole, Fraction(part.g.p, part.g.q))
            fraction = _added(fraction, new) if fraction[0] else _shortened(*new)
    out = _written_fraction(*fraction).tree if fraction[0] or not others else _K(0)
    for t in others:
        t = _tidy(t)
        out = t if _is_c(out, 0) else out + t
    return out


def _tidy(t):
    """The shorter of two ways to write it."""
    from ..core.expressions import _text
    try:
        other = _simplify(t)
    except _PROBLEMS:
        return t
    return min((t, other), key=lambda v: len(_text(v, ["x"])[0]))


def _agrees(out, tree, exponential, first, count=12):
    """Do the first numbers of the power series fit?"""
    from ..calculus.power_series import power_series
    try:
        s = power_series(_Formula(out, ["x"]))
        below = 1
        for n in range(count):
            below *= max(n, 1) if exponential else 1
            want = _value(tree, [Fraction(n)], {}) / below if n >= first else Fraction(0)
            have = _exact(s[n])
            if not isinstance(want, Fraction) or have != want:
                return False
        return True
    except _PROBLEMS:
        return False


def coefficient_formula(f):
    """A formula for the coefficient of ``x**n`` in the power series of a fraction of polynomials.

    Parameters
    ----------
    f : function
        A fraction of polynomials in x with exact numbers, such as ``lambda x: x/(1 - x - x**2)``.

    Returns
    -------
    function
        A function of n = 0, 1, 2, ... that prints as a formula.

    Raises
    ------
    ValueError
        If f is something else, isn't finite at 0, or its top has a degree as high as its bottom. Then the first coefficients
        don't follow the formula of the others.

    See Also
    --------
    generating_function : The way back.
    solve_recurrence : The same from a rule for the numbers.
    power_series : Gives the numbers for any function.

    Examples
    --------
    In how many ways can you pay n cents with coins of 1 and 2 cents?

    >>> ways = coefficient_formula(lambda x: 1/((1 - x)*(1 - x**2)))
    >>> ways
    lambda n: (-1)**n/4 + (2*n + 3)/4
    >>> ways(100)
    Num('51')
    """
    if not callable(f) or isinstance(f, Num):
        raise TypeError("give a function of x")
    tree, names = _trace(f)
    if tree is None or len(names) != 1:
        raise ValueError("this needs a fraction of polynomials in one variable")
    try:
        r = _as_ratio(tree)
        top, bottom = ([Fraction(v.p, v.q) for v in p] for p in (r.n, r.d))
    except (*_PROBLEMS, AttributeError):
        raise ValueError("this needs a fraction of polynomials with exact numbers. power_series(f) gives the numbers for others") from None
    top, bottom = _shortened(top, bottom)
    if not bottom[0]:
        raise ValueError("f must be finite at 0")
    if len(top) >= len(bottom):
        whole, _ = _divided(top, bottom)
        text = _Formula(_signed_sum(whole, Expr("x", 0)), names).text
        raise ValueError(f"take {text} away from f first. It changes the first coefficients, so that no single formula fits them all")
    if not top:
        return _Formula(_K(0), ["n"])
    size = len(bottom) - 1
    a = []
    for n in range(size):
        a.append((top[n] if n < len(top) else Fraction(0)) - sum((bottom[j] * a[n - j] for j in range(1, n + 1)), Fraction(0)))
    return _Formula(_from_roots([-v for v in bottom[1:]], 0, a), ["n"])
