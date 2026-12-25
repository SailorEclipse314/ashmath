"""q-series: q-Pochhammer symbols, q-binomials, basic hypergeometric series and eta quotients."""

from ..calculus.power_series import (
    PowerSeries, _as_fraction, _constant, _inverse, _lowest, _plus, _q_power, _times)
from ..calculus.series import inf
from ..core.functions import exp, ln
from ..core.integers import _gcd, _isqrt
from ..core.num import Num
from ..core.polynomial import _Q, Polynomial
from ..core.precision import _log10_size, _real_part_if, _special_guard, _whole_number
from ..core.vector import _is_function
from ..number_theory.combinatorics import binomial, multinomial
from ..number_theory.sequences import _bernoulli_fraction
from .gamma_family import gamma

__all__ = ["q_series", "q_sum", "q_pochhammer", "q_number", "q_factorial", "q_binomial", "q_multinomial",
           "q_gamma", "q_hyper", "ramanujan_theta", "eta_quotient", "lambert_series", "eisenstein_series"]


# ---------------------------------------------------------------------------
# Every function here takes q as a number, and gives a number, or as a power series, and gives
# a power series with exact coefficients. In the second case q and the other inputs have to be
# c * x**k, where x is the variable of the series. Such an input goes around as (c, k).
#
# The products are made of factors 1 - c * x**k. One with k < 0 is -c * x**k * (1 - x**-k / c),
# so after taking those fronts out, only factors with k > 0 are left.
# ---------------------------------------------------------------------------

def _formal(*values):
    """Is one of these a series (or a polynomial)?"""
    return any(isinstance(v, (PowerSeries, Polynomial)) for v in values)


def _single(x, what):
    """x as (c, k) for c * q**k."""
    if isinstance(x, Polynomial):
        x = PowerSeries(x)
    if not isinstance(x, PowerSeries):
        return _as_fraction(x, what), 0
    if x._size is not None:
        found = [(k, v) for k, v in enumerate(x._first(x._size)[0]) if v]
        if not found:
            return _Q(0), 0
        if len(found) == 1:
            return x._at(x._low + found[0][0]), x._low + found[0][0]
    raise ValueError(f"{what} has to be a number times a power of {x.var}, like {x.var}**2 or "
                     f"-{x.var}, not {x}")


def _base(q):
    """The q of a formal series, as (c, k) and the name of its variable."""
    if not _formal(q):
        raise TypeError("if one of the inputs is a series, q must be one too")
    d, m = _single(q, "q")
    if not d or m < 1:
        raise ValueError(f"q has to be a positive power of the variable, not {q}")
    return d, m, q.var


def _factor(c, k):
    """1 - c*x**k as (front, its power, the rest), where the rest is (p, r, j) for
    1 - p/r * x**j with j > 0, or None for 1."""
    if not c:
        return _Q(1), 0, None
    if k > 0:
        return _Q(1), 0, (c.p, c.q, k)
    if k < 0:
        return -c, k, (c.q if c.p > 0 else -c.q, abs(c.p), -k)
    return 1 - c, 0, None


def _by_factor(a, factor):
    """The coefficients a, times 1 - p/r * x**j."""
    (c, d), (p, r, j) = a, factor
    if j >= len(c):
        return a
    if r == 1:
        return c[:j] + [v - p * w for v, w in zip(c[j:], c)], d
    return _lowest([r * v for v in c[:j]] + [r * v - p * w for v, w in zip(c[j:], c)], d * r)


def _over_factor(a, factor):
    """The coefficients a, divided by 1 - p/r * x**j."""
    (c, d), (p, r, j) = a, factor
    n = len(c)
    if j >= n:
        return a
    if r == 1:
        c = c[:]
        for i in range(j, n):
            c[i] += p * c[i - j]
        return c, d
    most = (n - 1) // j                                    # 1 + p/r * x**j + ...
    powers = [0] * n
    for i in range(most + 1):
        powers[i * j] = p ** i * r ** (most - i)
    return _times(a, (powers, r ** most), n)


def _signs_product(factors, n):
    """The product of 1 - p*x**j with p = 1 or -1, where at most two have the same j.

    One long number holds all coefficients, so a factor is a shift and a sum. None is
    above p(n)**2, with p(n) < 2**(3.71*sqrt(n))."""
    size = 8 * _isqrt(n) + 16
    size += -size % 8
    whole, full = 1, (1 << size * n) - 1
    for p, _, j in factors:
        if j < n:
            moved = whole << size * j
            whole = (whole - moved if p > 0 else whole + moved) & full
    half = 1 << (size - 1)
    shift = int.from_bytes(half.to_bytes(size // 8, "little") * n, "little")
    data = ((whole + shift) & full).to_bytes(size // 8 * n, "little")
    return [int.from_bytes(data[i:i + size // 8], "little") - half for i in range(0, len(data), size // 8)], 1


def _euler(n, m=1):
    """The first n coefficients of (1 - x**m)(1 - x**(2m))..., by Euler's pentagonal numbers."""
    c, k = [0] * n, 0
    while m * k * (3 * k - 1) // 2 < n:
        for j in {k, -k}:
            place = m * j * (3 * j - 1) // 2
            if place < n:
                c[place] = -1 if k % 2 else 1
        k += 1
    return c, 1


def _formal_product(a, base, count):
    """(a; q)_count as a series, where count is a whole number from 0 or None for infinity."""
    (c, e), (d, m, var) = a, base
    if not c or count == 0:
        return PowerSeries([1], var=var)
    front, low, first, j = _Q(1), 0, [], 0
    while (count is None or j < count) and e + m * j <= 0:
        f, k, rest = _factor(c, e + m * j)
        front, low = front * f, low + k
        if not front:
            return PowerSeries([0], var=var)
        if rest:
            first.append(rest)
        c, j = c * d, j + 1
    left = None if count is None else count - j
    start = e + m * j                                      # above 0
    signs = all(v.q == 1 and abs(v.p) == 1 for v in (c, d)) and all(r == 1 for _, r, _ in first)

    def make(n):
        if left is None and not first and c == d and d == 1 and start == m:
            return _euler(n, m)
        most = max((n - start + m - 1) // m, 0)
        most = most if left is None else min(most, left)
        factors, v = list(first), c
        for i in range(most):
            factors.append((v.p, v.q, start + m * i))
            v = v * d
        if signs:
            out = _signs_product(factors, n)
        else:
            out = _constant(_Q(1), n)
            for f in factors:
                out = _by_factor(out, f)
        return _lowest([front.p * v for v in out[0]], front.q * out[1])
    size = None
    if left is not None:
        size = 1 + sum(j for _, _, j in first) + start * left + m * left * (left - 1) // 2
    return PowerSeries._of(low, make, var, size)


# ---------------------------------------------------------------------------
# Making series
# ---------------------------------------------------------------------------

def q_series(f=None, var="q"):
    """A formula in q as an exact power series, where the formula can have the functions for q-series.

    Parameters
    ----------
    f : function, optional
        A function of q made of ``+ - * / **``, `q_pochhammer`, `q_binomial`, `q_sum` and so on.
        Without it you get the series q itself.
    var : str, optional
        The name of the variable when it prints.

    Returns
    -------
    PowerSeries
        The series. s[n] is the coefficient of ``q**n``, for any n.

    Raises
    ------
    TypeError
        If f isn't a function.

    See Also
    --------
    power_series : For formulas with exp, sin and so on.
    QProduct : Turns a series into a product.
    find_series_relations : Finds identities between series.

    Notes
    -----
    It calls f with the series q, so you can also make q once, with ``q = q_series()``, and calculate with it.

    Examples
    --------
    One over Euler's product counts partitions:

    >>> q_series(lambda q: 1/q_pochhammer(q, q))
    1 + q + 2*q**2 + 3*q**3 + 5*q**4 + 7*q**5 + ...

    Rogers and Ramanujan: this sum and this product are the same.

    >>> q = q_series()
    >>> left = q_sum(lambda n: q**(n**2)/q_pochhammer(q, q, n))
    >>> right = 1/(q_pochhammer(q, q**5)*q_pochhammer(q**4, q**5))
    >>> left.agrees(right, 300)
    True
    """
    q = PowerSeries([0, 1], var=var)
    if f is None:
        return q
    if not _is_function(f):
        raise TypeError("q_series needs a function of q, like q_series(lambda q: 1/q_pochhammer(q, q))")
    out = f(q)
    if isinstance(out, PowerSeries):
        return out
    if isinstance(out, Polynomial):
        return PowerSeries(out, var=var)
    return PowerSeries([out], var=var)


_QUIET = 6                      # so many terms in a row that are too high to matter end a sum


def q_sum(term, start=0, stop=inf):
    """An infinite sum of power series in q.

    Parameters
    ----------
    term : function
        Gets the whole number n and returns term n, a power series.
    start : int, optional
        The first n. It can also be -inf.
    stop : int, optional
        The last n.

    Returns
    -------
    PowerSeries
        The sum.

    Raises
    ------
    ValueError
        If the lowest powers of the terms don't go up, so that the sum makes no sense.
    TypeError
        If the terms aren't series.

    See Also
    --------
    q_hyper : Such sums where the ratio of two terms has a simple form.
    ramanujan_theta : Sums with only powers.
    nsum : Sums of numbers.

    Notes
    -----
    The lowest power in term n has to go up with n. A direction ends after 6 terms in a row that begin
    above the powers you ask for, so a term that suddenly begins lower after that is missed.

    Examples
    --------
    One of Ramanujan's mock theta functions:

    >>> q = q_series()
    >>> q_sum(lambda n: q**(n**2)/q_pochhammer(-q, q, n)**2)
    1 + q - 2*q**2 + 3*q**3 - 3*q**4 + 3*q**5 + ...

    Jacobi's theta function, with a sum over all whole numbers:

    >>> q_sum(lambda n: q**(n**2), -inf)
    1 + 2*q + 2*q**4 + 2*q**9 + 2*q**16 + 2*q**25 + ...
    """
    if not callable(term):
        raise TypeError("q_sum needs a function that gives term n, like q_sum(lambda n: q**n**2)")
    both, up = start is -inf or start == -inf, stop is inf or stop == inf
    first = 0 if both else _whole_number(start, "start")
    last = None if up else _whole_number(stop, "stop")
    if both and last is not None:
        first = last
    known = {}                                             # n: (the term, its lowest power)

    def get(n):
        if n not in known:
            t = term(n)
            if isinstance(t, Polynomial):
                t = PowerSeries(t)
            if not isinstance(t, PowerSeries):
                if not isinstance(t, (int, Num)):
                    raise TypeError(f"term {n} of q_sum isn't a power series, but {t!r}")
                t = PowerSeries([t])
            known[n] = t, t.start
        return known[n]

    def needed(below):
        """The n of the terms that begin below this power."""
        out = []
        for step, n in [(1, first)] + ([(-1, first - 1)] if both else []):
            quiet, tried = 0, 0
            while quiet < _QUIET and (step < 0 or last is None or n <= last):
                low = get(n)[1]
                if low is not None and low < below:
                    quiet = 0
                    out.append(n)
                else:
                    quiet += 1
                n, tried = n + step, tried + 1
                if tried > 20 * (below - bottom + 50):
                    raise ValueError("the terms of this sum don't begin at higher and higher powers")
        return out

    if last is not None and not both:
        for n in range(first, last + 1):
            get(n)
        lows = [low for _, low in known.values() if low is not None]
        ends = [t._size if t._size is None else t._low + t._size for t, _ in known.values()]
        low = min(lows, default=0)
        size = None if None in ends else max([e - low for e in ends] + [0])
    else:
        bottom = 0
        lows = [known[n][1] for n in needed(1)]
        low, size = min(lows, default=0), None
    bottom = low
    var = next((t.var for t, _ in known.values() if t._size != 1 or t._low), "q")

    def make(n):
        total = [0] * n, 1
        for k in known if last is not None and not both else needed(low + n):
            t, begin = known[k]
            if begin is None or begin - low >= n:
                continue
            c, d = t._first(low + n - t._low)
            c = [0] * (t._low - low) + c if t._low >= low else c[low - t._low:]
            total = _plus(total, (c, d))
        return total
    return PowerSeries._of(low, make, var, size)


# ---------------------------------------------------------------------------
# The q-Pochhammer symbol
# ---------------------------------------------------------------------------

_LONGEST = 2 * 10 ** 6


def _settled(compute):
    """compute() gives a number and how many digits it lost. Do it again with more if needed."""
    old, added = Num.precision, 0
    try:
        for _ in range(6):
            value, lost = compute()
            if lost <= added + 5:
                return value
            added = lost + 5
            Num.precision = old + added
        return value
    finally:
        Num.precision = old


def _float_log(x):
    """ln |x| for estimates."""
    old = Num.precision
    Num.precision = 20
    try:
        return float(ln(abs(x + 0)))
    finally:
        Num.precision = old


def _infinite(a, q):
    """((a; q)_infinity, lost digits) for |q| < 1.

    First the factors themselves, until x = a*q**k is small enough. The rest is
    exp(-sum of x**j / (j*(1 - q**j)))."""
    if not a or not q:
        return 1 - a, 0
    near, size = -_float_log(q), _float_log(a)             # a factor makes x smaller by e**-near
    digits = 2.303 * (Num.precision + 5)
    if not near:
        raise ArithmeticError("q is too close to 1 in size")

    def cost(t):
        return max(size + t, 0) / near + 3 * digits / t
    t = min([0.01, 0.03, 0.1, 0.3, 1, 2, 4, 8, 16], key=cost)       # x goes below e**-t
    if cost(t) > _LONGEST:
        raise ArithmeticError("q is too close to 1 in size, so the product takes too long")
    steps = max(int((size + t) / near) + 1, 0)
    x, out, least = a, Num(1), Num(1)
    for _ in range(steps):
        f = 1 - x
        if not f:
            return Num(0), 0
        least = min(least, abs(f))
        out *= f
        x *= q
    total, sizes, power, qj, j = Num(0), Num(0), Num(1), Num(1), 0
    tiny = Num(10) ** -(Num.precision + 5)
    while True:
        j += 1
        power, qj = power * x, qj * q
        part = power / (j * (1 - qj))
        total, sizes = total + part, sizes + abs(part)
        if abs(part) <= tiny * min(sizes, Num(1)):
            break
    lost = max(-_log10_size(least), 0) + max(-_log10_size(1 - q), 0) + max(_log10_size(sizes), 0)
    return out * exp(-total), lost + len(str(steps))


def _finite(a, q, n):
    """((a; q)_n, lost digits) for a whole number n from 0."""
    if n > _LONGEST:
        raise ArithmeticError(f"a product of {n} factors takes too long")
    x, out, least = a, Num(1), Num(1)
    tiny = Num(10) ** -(Num.precision + 8)
    fades = abs(q) < 1
    for _ in range(n):
        f = 1 - x
        if not f:
            return Num(0), 0
        least = min(least, abs(f))
        out *= f
        x *= q
        if fades and abs(x) < tiny * (1 - abs(q)):
            break
    return out, max(-_log10_size(least), 0) + len(str(n))


def _symbol(a, q, n):
    """(a; q)_n for numbers, n = None for infinity."""
    if n is None:
        if abs(q) >= 1:
            raise ValueError("the infinite product needs |q| < 1")
        return _settled(lambda: _infinite(a, q))
    if n.is_real() and n.is_integer():
        n = int(n)
        if n >= 0:
            return _settled(lambda: _finite(a, q, n))
        if not q:
            raise ZeroDivisionError("a negative n needs a q that isn't 0")

        def compute():
            value, lost = _finite(a * q ** n, q, -n)
            return value, lost
        below = _settled(compute)
        if not below:
            raise ZeroDivisionError(f"({a}; {q})_{n} has a factor 0 below the line")
        return 1 / below
    if not q or abs(q) >= 1:
        raise ValueError("if n isn't a whole number, q needs 0 < |q| < 1")
    below = _settled(lambda: _infinite(a * exp(n * ln(q)), q))
    if not below:
        raise ZeroDivisionError(f"({a}; {q})_{n} has a factor 0 below the line")
    return _settled(lambda: _infinite(a, q)) / below


@_special_guard
def _number_symbol(a, q, n):
    a, q = Num(a), Num(q)
    return _symbol(a, q, None if n is None else Num(n))


def q_pochhammer(a, q, n=inf):
    """The q-Pochhammer symbol (a; q)_n, the product (1 - a)(1 - a q)(1 - a q**2)... with n factors.

    Parameters
    ----------
    a : number or PowerSeries
        The first input. As a series, it has to be a number times a power of the variable, like ``-q**2``.
    q : number or PowerSeries
        The base. As a series, it has to be such a power too, but not below the first.
    n : int, optional
        How many factors. Without it there are infinitely many. For numbers it can be any number.

    Returns
    -------
    Num or PowerSeries
        The product. It is a series if q is one.

    Raises
    ------
    ValueError
        If ``|q|`` isn't below 1 in an infinite product, or a series isn't a number times a power.
    ZeroDivisionError
        If n is negative and one of the factors below the line is 0.
    ArithmeticError
        If q is so close to 1 that it takes too long.

    See Also
    --------
    q_series : Series with these in it.
    q_factorial, q_gamma : Made of these.
    QProduct : Finds such products for a series.
    rising_factorial : What ``(q**x; q)_n / (1 - q)**n`` becomes for q = 1.

    Notes
    -----
    For negative n, (a; q)_n is 1 / (a q**n; q)_(-n). For any n it is (a; q)_inf / (a q**n; q)_inf.

    Examples
    --------
    >>> q_pochhammer(2, 3, 4)                     # (1 - 2)(1 - 6)(1 - 18)(1 - 54)
    Num('4505')
    >>> q_pochhammer(0.5, 0.5)
    Num('0.28878809508660242127889972192923078008891190484069')

    With a series for q, exactly:

    >>> q = q_series()
    >>> q_pochhammer(q, q, 3)
    1 - q - q**2 + q**4 + q**5 - q**6
    >>> q_pochhammer(q, q)
    1 - q - q**2 + q**5 + q**7 - q**12 + ...
    >>> q_pochhammer(-q, q**2)                    # (1 + q)(1 + q**3)(1 + q**5)...
    1 + q + q**3 + q**4 + q**5 + q**6 + ...
    """
    endless = n is inf or isinstance(n, float) and n == float("inf")
    if not _formal(a, q):
        return _number_symbol(a, q, None if endless else n)
    base = d, m, var = _base(q)
    c, e = _single(a, "a")
    if endless:
        return _formal_product((c, e), base, None)
    n = _whole_number(n, "n")
    if n >= 0:
        return _formal_product((c, e), base, n)
    below = _formal_product((c * _q_power(d, n), e + m * n), base, -n)
    if below._size == 0:
        raise ZeroDivisionError(f"({a}; {q})_{n} has a factor 0 below the line")
    return 1 / below


# ---------------------------------------------------------------------------
# q-numbers and q-binomials
# ---------------------------------------------------------------------------

def _evaluate(c, q, exact, plain, formula):
    """What the user gets for a polynomial in q: the polynomial, a series or a number.

    c() gives its coefficients, exact(q) the value for a whole q that isn't 0, 1 or -1, plain()
    the value at 1, and formula(q) gives (value, lost digits), or None where it is 0/0."""
    if q is None:
        return Polynomial(c(), "q")
    if _formal(q):
        v, k = _single(q, "q")
        if k < 1:
            raise ValueError(f"q has to be a positive power of the variable, not {q}")
        out = []
        for a in c():
            out.append(a)
            out += [0] * (k - 1)
        if v != 1:
            power = _Q(1)
            for i in range(0, len(out), k):
                out[i], power = power * out[i], power * v
        return PowerSeries(out, var=q.var)
    if isinstance(q, int) and not isinstance(q, bool):
        return plain() if q == 1 else exact(q) if abs(q) > 1 else sum(
            v * q ** i for i, v in enumerate(c()))
    return _number_value(q, c, plain, formula)


@_special_guard
def _number_value(q, c, plain, formula):
    q = Num(q)
    if q == 1:
        return Num(plain())
    digits = Num.precision

    def compute():
        found = formula(q)
        return found if found is not None and found[1] < digits else (None, 0)
    value = _settled(compute)
    if value is None:                                      # 0/0, at a root of unity
        old, coefficients = Num.precision, c()
        Num.precision = old + len(str(sum(map(abs, coefficients))))
        try:
            value = Num(0)
            for v in reversed(coefficients):
                value = value * q + v
        finally:
            Num.precision = old
    return value


def _ones(n, q):
    """The product of 1 - q**k for k = 1 to n, and the smallest of the factors."""
    power, out, least = Num(1), Num(1), Num(1)
    for _ in range(n):
        power *= q
        f = 1 - power
        least = min(least, abs(f))
        out *= f
    return out, least


def _ratio(above, below, q, front=0):
    """The product of _ones(n) for n in above, over those in below, times (1 - q)**front."""
    out, least = Num(1), Num(1)
    for n in above:
        value, small = _ones(n, q)
        out, least = out * value, min(least, small)
    if front > 0:
        out *= (1 - q) ** front
    for n in below:
        value, small = _ones(n, q)
        if not small:
            return None
        out, least = out / value, min(least, small)
    if front < 0:
        out *= (1 - q) ** front
    return (out, max(-_log10_size(least), 0) + len(str(max(above, default=1)))) if least else None


def _from_0(n, what):
    n = _whole_number(n, what)
    if n < 0:
        raise ValueError(f"{what} needs a whole number of 0 or more")
    return n


def q_number(n, q=None):
    """The q-number [n] = 1 + q + q**2 + ... + q**(n - 1), which is n for q = 1.

    Parameters
    ----------
    n : int
        How many terms. If q is a number, it can be any number: then it is ``(1 - q**n)/(1 - q)``.
    q : number or PowerSeries, optional
        Without it you get a polynomial in q.

    Returns
    -------
    Polynomial, int, Num or PowerSeries
        An int if q is one.

    Raises
    ------
    ValueError
        If n is negative or not whole, and q isn't a number.

    See Also
    --------
    q_factorial : The product of these.

    Examples
    --------
    >>> q_number(4)
    q**3 + q**2 + q + 1
    >>> q_number(4, 10)
    1111
    >>> q_number(0.5, 4)
    Num('0.33333333333333333333333333333333333333333333333333')
    """
    if q is not None and not _formal(q):
        whole = Num(n)
        if not whole.is_integer() or whole < 0:
            return _any_number(whole, q)
    n = _from_0(n, "q_number")
    return _evaluate(lambda: [1] * n, q, lambda q: (q ** n - 1) // (q - 1), lambda: n,
                     lambda q: ((1 - q ** n) / (1 - q), max(-_log10_size(1 - q), 0)))


@_special_guard
def _any_number(n, q):
    q = Num(q)
    return n if q == 1 else _settled(lambda: ((1 - exp(n * ln(q))) / (1 - q), max(-_log10_size(1 - q), 0)))


def _factorial_coefficients(n):
    c = [1]
    for k in range(2, n + 1):                              # times 1 + q + ... + q**(k - 1)
        out, window = [], 0
        for i in range(len(c) + k - 1):
            window += (c[i] if i < len(c) else 0) - (c[i - k] if i >= k else 0)
            out.append(window)
        c = out
    return c


def q_factorial(n, q=None):
    """The q-factorial [1] [2] ... [n], which is n! for q = 1.

    Parameters
    ----------
    n : int
        A whole number of 0 or more.
    q : number or PowerSeries, optional
        Without it you get a polynomial in q.

    Returns
    -------
    Polynomial, int, Num or PowerSeries
        An int if q is one.

    Raises
    ------
    ValueError
        If n isn't a whole number of 0 or more.

    See Also
    --------
    q_number : The factors.
    q_gamma : For any n.
    q_binomial : Made of these.

    Notes
    -----
    The coefficient of ``q**k`` counts the orders of n things with k inversions: pairs that are in the
    wrong order.

    Examples
    --------
    >>> q_factorial(4)
    q**6 + 3*q**5 + 5*q**4 + 6*q**3 + 5*q**2 + 3*q + 1
    >>> q_factorial(4, 1)
    24
    >>> q_factorial(4, 0.5)
    Num('4.921875')
    """
    n = _from_0(n, "q_factorial")

    def exact(q):
        out = 1
        for k in range(1, n + 1):
            out *= (q ** k - 1) // (q - 1)
        return out
    return _evaluate(lambda: _factorial_coefficients(n), q, exact, lambda: multinomial([1] * n),
                     lambda q: _ratio([n], [], q, -n))


def _binomial_coefficients(n, k):
    k = min(k, n - k)
    c = [1] + [0] * (k * (n - k))
    for i in range(1, k + 1):                              # times 1 - q**(n - k + i), over 1 - q**i
        c = _over_factor(_by_factor((c, 1), (1, 1, n - k + i)), (1, 1, i))[0]
    return c


def q_binomial(n, k, q=None):
    """The q-binomial coefficient, or Gaussian binomial, which is n over k for q = 1.

    Parameters
    ----------
    n, k : int
        Whole numbers, with n of 0 or more. It is 0 if k is below 0 or above n.
    q : number or PowerSeries, optional
        Without it you get a polynomial in q.

    Returns
    -------
    Polynomial, int, Num or PowerSeries
        [n]! / ([k]! [n - k]!), with q-factorials. An int if q is one.

    Raises
    ------
    ValueError
        If n or k isn't a whole number, or n is negative.

    See Also
    --------
    binomial : With q = 1.
    q_multinomial : With more than two groups.
    partition : What the coefficients count.

    Notes
    -----
    The coefficient of ``q**m`` is how many partitions m has with at most k parts, all at most n - k.

    If q is a power of a prime, it is how many subspaces of dimension k a space of dimension n has over
    the field with q elements.

    Examples
    --------
    >>> q_binomial(4, 2)
    q**4 + q**3 + 2*q**2 + q + 1
    >>> q_binomial(4, 2, 1)
    6

    A space of 4 dimensions over the field with 2 elements has 35 planes through 0:

    >>> q_binomial(4, 2, 2)
    35
    """
    n, k = _from_0(n, "q_binomial"), _whole_number(k, "q_binomial")
    if k < 0 or k > n:
        return _evaluate(lambda: [0], q, lambda q: 0, lambda: 0, lambda q: (Num(0), 0))

    def exact(q):
        above = below = 1
        for i in range(1, min(k, n - k) + 1):
            above *= q ** (n - i + 1) - 1
            below *= q ** i - 1
        return above // below
    return _evaluate(lambda: _binomial_coefficients(n, k), q, exact, lambda: binomial(n, k),
                     lambda q: _ratio([n], [k, n - k], q))


def q_multinomial(parts, q=None):
    """The q-multinomial coefficient, [a + b + c + ...]! / ([a]! [b]! [c]! ...) with q-factorials.

    Parameters
    ----------
    parts : list of int
        The sizes of the groups: a, b, c, ...
    q : number or PowerSeries, optional
        Without it you get a polynomial in q.

    Returns
    -------
    Polynomial, int, Num or PowerSeries
        An int if q is one.

    Raises
    ------
    ValueError
        If a part isn't a whole number of 0 or more.

    See Also
    --------
    q_binomial : With two groups.
    multinomial : With q = 1.

    Examples
    --------
    >>> q_multinomial([1, 1, 2])
    q**5 + 2*q**4 + 3*q**3 + 3*q**2 + 2*q + 1
    >>> q_multinomial([1, 1, 2], 1)
    12
    """
    parts = [_from_0(k, "q_multinomial") for k in parts]
    pairs, total = [], 0                                   # as a product of q-binomials
    for k in parts:
        total += k
        pairs.append((total, k))

    def coefficients():
        out = [1]
        for n, k in pairs:
            c = _binomial_coefficients(n, k)
            out = _times((out, 1), (c, 1), len(out) + len(c) - 1)[0]
        return out

    def exact(q):
        out = 1
        for n, k in pairs:
            out *= q_binomial(n, k, q)
        return out
    return _evaluate(coefficients, q, exact, lambda: multinomial(parts),
                     lambda q: _ratio([total], parts, q))


@_special_guard
def q_gamma(x, q):
    """The q-gamma function, which becomes gamma(x) when q goes to 1.

    Parameters
    ----------
    x : number
        A real or complex number.
    q : number
        A real number above 0.

    Returns
    -------
    Num
        For q below 1 it is ``(q; q)_inf / (q**x; q)_inf * (1 - q)**(1 - x)``.

    Raises
    ------
    ValueError
        If q isn't a real number above 0, or x is 0 or a negative whole number.
    ArithmeticError
        If q is so close to 1 that it takes too long.

    See Also
    --------
    q_factorial : q_gamma(n + 1, q) for a whole number n.
    gamma : With q = 1.

    Notes
    -----
    q_gamma(x + 1, q) is q_gamma(x, q) times the q-number of x.

    Examples
    --------
    >>> q_gamma(5, 0.5)                           # q_factorial(4, 0.5)
    Num('4.921875')
    >>> q_gamma(0.5, 0.9)
    Num('1.7381843515621619258656061866136574221850292185014')
    """
    x, q = Num(x), Num(q)
    if not q.is_real() or q <= 0:
        raise ValueError(f"q_gamma needs a real q above 0, not {q}")
    if x.is_real() and x.is_integer() and x <= 0:
        raise ValueError(f"q_gamma has a pole at {x}")
    if q == 1:
        return gamma(x)
    front = Num(1)
    old = Num.precision
    Num.precision = old + 2 * max(-_log10_size(1 - q), 0) + 5
    try:
        if q > 1:
            front, q = exp(ln(q) * (x - 1) * (x - 2) / 2), 1 / q
        above = _settled(lambda: _infinite(q, q))
        below = _settled(lambda: _infinite(exp(x * ln(q)), q))
        return front * above / below * exp((1 - x) * ln(1 - q))
    finally:
        Num.precision = old


# ---------------------------------------------------------------------------
# Basic hypergeometric series
# ---------------------------------------------------------------------------

def _formal_hyper(a, b, base, z):
    """The series r_phi_s with every input as (c, k)."""
    d, m, var = base
    w = 1 + len(b) - len(a)
    zc, ze = z

    def last(params):
        """The first n where a factor 1 - c*d**n * x**(k + m*n) is 0, or None."""
        found = [-k // m for c, k in params if k <= 0 and k % m == 0 and c * _q_power(d, -k // m) == 1]
        return min(found, default=None)
    ends, breaks = last(a), last(b)
    if not zc:
        ends = 0
    if breaks is not None and (ends is None or ends > breaks):
        raise ZeroDivisionError("one of the numbers in b makes a factor 0 below the line")
    if ends is None and (w < 0 or w == 0 and ze < 1):
        raise ValueError("the terms of this series don't begin at higher and higher powers")

    def ratio(n):
        """Term n + 1 over term n: (number, power, factors above, factors below)."""
        dn = _q_power(d, n)
        number = zc * _q_power(dn, w) * (-1 if w % 2 else 1)
        power, above, below = ze + m * n * w, [], []
        for c, k in a:
            f, up, rest = _factor(c * dn, k + m * n)
            number, power = number * f, power + up
            above += [rest] if rest else []
        for c, k in b + [(d, m)]:
            f, up, rest = _factor(c * dn, k + m * n)
            number, power = number / f, power - up
            below += [rest] if rest else []
        return number, power, above, below

    # from `calm` on, the terms begin higher and higher
    calm = max([0] + [-(k // m) for _, k in a + b])
    if w > 0:
        calm = max(calm, -(ze // (m * w)))
    if ends is not None:
        calm = min(calm, ends)
    place = low = 0
    for n in range(calm if ends is None or w >= 0 and ze >= 0 else ends):
        place += ratio(n)[1]
        low = min(low, place)

    def make(size):
        total, term, front = ([0] * size, 1), _constant(_Q(1), size), _Q(1)
        place, n = 0, 0
        while True:
            at = place - low
            if at < size:
                c = [0] * at + [front.p * v for v in term[0][:size - at]]
                total = _plus(total, (c, term[1] * front.q))
            elif n >= calm and (ends is None or w >= 0 and ze >= 0):
                break
            if n == ends:
                break
            number, power, above, below = ratio(n)
            front, place, n = front * number, place + power, n + 1
            if n > calm and at < size and w >= 0 and ze >= 0:
                term = term[0][:max(size - (place - low), 1)], term[1]
            for f in above:
                term = _by_factor(term, f)
            for f in below:
                term = _over_factor(term, f)
        return total
    return PowerSeries._of(low, make, var)


@_special_guard
def _number_hyper(a, b, q, z):
    a, b, q, z = [Num(x) for x in a], [Num(x) for x in b], Num(q), Num(z)
    w = 1 + len(b) - len(a)
    zero = Num(10) ** -(Num.precision - 20)                # inputs like 0.3**-2 are rounded
    old, added = Num.precision, 0
    try:
        while True:
            total, term, biggest, power, n, few = Num(0), Num(1), Num(0), Num(1), 0, 0
            tiny = Num(10) ** -(Num.precision + 3)
            while True:
                total += term
                biggest = max(biggest, abs(term))
                above = [1 - x * power for x in a]
                if not z or any(abs(f) <= zero for f in above):
                    break
                if abs(q) >= 1 and n > 1000:
                    raise ValueError("this series needs |q| < 1, or a number like q**-3 in a that ends it")
                below = [1 - x * power for x in b] + [1 - q * power]
                if any(abs(f) <= zero for f in below):
                    raise ZeroDivisionError("one of the numbers in b makes a factor 0 below the line"
                                            if abs(1 - q * power) > zero else "q is a root of unity")
                step = z * (-power) ** w if w else z
                for f in above:
                    step *= f
                for f in below:
                    step /= f
                term *= step
                power *= q
                n += 1
                few = few + 1 if abs(term) <= tiny * abs(total) and abs(step) < 1 else 0
                # the ratio of the terms goes to z (w = 0) or to 0 (w > 0)
                if few >= 3 and abs(q) < 1 and abs(term) <= tiny * abs(total) * max(1 - abs(step), tiny):
                    break
                if n > 100 and abs(q) < 1 and abs(power) < tiny and (w < 0 or w == 0 and abs(z) >= 1):
                    raise ValueError("this series has no sum: it needs |z| < 1" if not w else
                                     "this series has no sum: a is too long")
                if n > _LONGEST // 10:
                    raise ArithmeticError("this series takes too long")
            if not total:
                return total
            lost = _log10_size(biggest) - _log10_size(total)
            if lost > added + 3 and added > 20 * old and lost >= Num.precision - 5:
                return Num(0)                              # nothing but rounding is left
            if lost <= added + 3 or added > 20 * old:
                real = all(x.is_real() for x in a + b + [q, z])
                return _real_part_if(real, total)
            added = lost + 5
            Num.precision = old + added
    finally:
        Num.precision = old


def q_hyper(a, b, q, z):
    """The basic hypergeometric series r_phi_s(a; b; q, z).

    Parameters
    ----------
    a, b : list
        The numbers above and below the line. For a series q, each has to be a number times a power of
        the variable.
    q : number or PowerSeries
        The base.
    z : number or PowerSeries
        The number whose powers are in the sum.

    Returns
    -------
    Num or PowerSeries
        The sum. With (x)_n for the q-Pochhammer symbol (x; q)_n, r numbers in a and s in b, term n is
        ``(a1)_n (a2)_n ... / ((b1)_n (b2)_n ... (q)_n) * ((-1)**n q**(n(n-1)/2))**(1 + s - r) * z**n``.

    Raises
    ------
    ValueError
        If the series has no sum.
    ZeroDivisionError
        If a number in b is ``q**-k`` for a whole number k from 0, unless one in a ends the sum before that.
    ArithmeticError
        If it takes too long, which happens for q close to 1.

    See Also
    --------
    hyper : The ordinary one, which it becomes for ``a = q**A``, ``b = q**B`` and q to 1.
    q_pochhammer : What the terms are made of.
    q_sum : Any other sum of series.

    Notes
    -----
    For numbers it needs ``|q| < 1``, and ``|z| < 1`` if r is s + 1. If a has a number ``q**-k``, the
    sum ends by itself and neither is needed.

    Examples
    --------
    The q-binomial theorem says that these two are the same:

    >>> q_hyper([0.3], [], 0.5, 0.2)
    Num('1.3603393301051643040887247107874593565069064538727')
    >>> q_pochhammer(0.06, 0.5) / q_pochhammer(0.2, 0.5)
    Num('1.3603393301051643040887247107874593565069064538727')

    The sum of ``q**(n**2) / (q; q)_n``, from Rogers and Ramanujan:

    >>> q = q_series()
    >>> q_hyper([], [0], q, q)
    1 + q + q**2 + q**3 + 2*q**4 + 2*q**5 + ...
    """
    a, b = list(a), list(b)
    if not _formal(q, z, *a, *b):
        return _number_hyper(a, b, q, z)
    base = _base(q)
    return _formal_hyper([_single(x, "a number in a") for x in a], [_single(x, "a number in b") for x in b],
                         base, _single(z, "z"))


# ---------------------------------------------------------------------------
# Theta functions, eta quotients and Lambert series
# ---------------------------------------------------------------------------

@_special_guard
def _number_theta(a, b):
    a, b = Num(a), Num(b)
    both = a * b
    if abs(both) >= 1:
        raise ValueError("ramanujan_theta needs |a*b| < 1")

    def compute():
        total, biggest = Num(1), Num(1)
        tiny = Num(10) ** -(Num.precision + 3)
        for step in (a, b):                                # 1, a, a*(a*(a*b)), ...
            term, n = Num(1), 0
            while True:
                term *= step
                step *= both
                total += term
                biggest = max(biggest, abs(term))
                n += 1
                if abs(step) < 1 and abs(term) <= tiny * (1 - abs(step)) * (abs(total) + tiny):
                    break
                if n > _LONGEST // 10:
                    raise ArithmeticError("a*b is too close to 1 in size, so the sum takes too long")
        if not total:
            return total, 0
        return total, max(_log10_size(biggest) - _log10_size(total), 0)
    return _settled(compute)


def ramanujan_theta(a, b):
    """Ramanujan's theta function f(a, b), the sum of a**(n(n+1)/2) b**(n(n-1)/2) over all whole n.

    Parameters
    ----------
    a, b : number or PowerSeries
        Both numbers, with ``|a b| < 1``, or series that are a number times a power of the variable.

    Returns
    -------
    Num or PowerSeries
        1 + (a + b) + a b (a**2 + b**2) + ...

    Raises
    ------
    ValueError
        If ``|a b|`` isn't below 1, or a series isn't a number times a power.
    ArithmeticError
        If ``|a b|`` is so close to 1 that it takes too long.

    See Also
    --------
    jtheta : Jacobi's four theta functions.
    q_sum : Other sums of series.

    Notes
    -----
    Jacobi's triple product says that it is ``(-a; ab)_inf (-b; ab)_inf (ab; ab)_inf``. So f(q, q) is
    theta_3(0, q), and ``f(-q, -q**2)`` is ``(q; q)_inf``.

    Examples
    --------
    >>> q = q_series()
    >>> ramanujan_theta(q, q)
    1 + 2*q + 2*q**4 + 2*q**9 + 2*q**16 + 2*q**25 + ...
    >>> ramanujan_theta(-q, -q**2).agrees(q_pochhammer(q, q), 1000)
    True
    >>> ramanujan_theta(0.1, 0.1) == jtheta(3, 0, 0.1)
    True
    """
    if not _formal(a, b):
        return _number_theta(a, b)
    var = next(x.var for x in (a, b) if _formal(x))
    (c, i), (d, j) = _single(a, "a"), _single(b, "b")
    if not c or not d:                                     # only n = -1, 0 and 1 are left
        return PowerSeries([1], var=var) + PowerSeries([c], i, var) + PowerSeries([d], j, var)
    if i + j < 1:
        raise ValueError("a*b has to be a positive power of the variable")

    def place(n):
        return i * (n * (n + 1) // 2) + j * (n * (n - 1) // 2)
    bottom = 0                                             # where the lowest power is
    while place(bottom + 1) < place(bottom):
        bottom += 1
    while place(bottom - 1) < place(bottom):
        bottom -= 1
    low = place(bottom)

    def make(size):
        found = {}
        for n, step in ((bottom, 1), (bottom - 1, -1)):
            while place(n) - low < size:
                k = place(n) - low
                found[k] = found.get(k, _Q(0)) + _q_power(c, n * (n + 1) // 2) * _q_power(d, n * (n - 1) // 2)
                n += step
        bottoms = _Q(1)
        for v in found.values():
            bottoms = _Q(1, bottoms.q * v.q // _gcd(bottoms.q, v.q))
        out = [0] * size
        for k, v in found.items():
            out[k] = v.p * (bottoms.q // v.q)
        return out, bottoms.q
    return PowerSeries._of(low, make, var)


def _whole_power(a, r, n):
    """The first n coefficients of a**r, for a whole number r from 0."""
    out = _constant(_Q(1), n)
    while r:
        out = _times(out, a, n) if r & 1 else out
        r >>= 1
        a = _times(a, a, n) if r else a
    return out


def eta_quotient(powers, leading=True, var="q"):
    """A product of powers of Dedekind's eta function, as a series in q.

    Parameters
    ----------
    powers : dict
        ``{d: r}`` for each factor eta(d tau)**r. Here eta(d tau) is ``q**(d/24)`` times the product of
        ``1 - q**(d n)`` for n = 1, 2, 3, ..., and ``q = e**(2 pi i tau)``.
    leading : bool, optional
        If False, the power of q in front is left out.
    var : str, optional
        The name of the variable when it prints.

    Returns
    -------
    PowerSeries
        The series, with whole numbers for coefficients.

    Raises
    ------
    ValueError
        If a d isn't a positive whole number or an r isn't whole, or if the power of q in front isn't
        whole and leading is True.

    See Also
    --------
    dedekind_eta : The value of eta for one tau.
    QProduct : Finds the powers for a series.
    ramanujan_tau : The coefficients for {1: 24}.

    Examples
    --------
    >>> eta_quotient({1: 24})                     # the modular discriminant
    q - 24*q**2 + 252*q**3 - 1472*q**4 + 4830*q**5 - 6048*q**6 + ...
    >>> eta_quotient({2: 5, 1: -2, 4: -2})        # the theta function 1 + 2q + 2q**4 + ...
    1 + 2*q + 2*q**4 + 2*q**9 + 2*q**16 + 2*q**25 + ...
    >>> eta_quotient({1: -1}, leading=False)
    1 + q + 2*q**2 + 3*q**3 + 5*q**4 + 7*q**5 + ...
    """
    factors = [(_whole_number(d, "eta_quotient"), _whole_number(r, "eta_quotient")) for d, r in dict(powers).items()]
    if any(d < 1 for d, _ in factors):
        raise ValueError("the d in eta(d tau) must be a positive whole number")
    front = sum(d * r for d, r in factors)
    if leading and front % 24:
        raise ValueError(f"this quotient begins at {var}**({_as_text(_Q(front, 24))}), which isn't a whole power. "
                         f"leading=False leaves that out")

    def make(n):
        sides = []
        for sign in (1, -1):
            out = _constant(_Q(1), n)
            for d, r in factors:
                if r * sign > 0:
                    few = (n - 1) // d + 1
                    c = _whole_power(_euler(few), r * sign, few)[0]
                    wide = [0] * n
                    wide[::d] = c
                    out = _times(out, (wide, 1), n)
            sides.append(out)
        above, below = sides
        return _times(above, _inverse(below, n), n) if any(r < 0 for _, r in factors) else above
    return PowerSeries._of(front // 24 if leading else 0, make, var)


def _as_text(q):
    return str(q.p) if q.q == 1 else f"{q.p}/{q.q}"


def lambert_series(a, var="q"):
    """The Lambert series of a sequence: the sum of a(n) q**n / (1 - q**n) for n = 1, 2, 3, ...

    Parameters
    ----------
    a : function or list
        A function that gives a(n), or the list [a(1), a(2), ...]. They have to be exact fractions.
    var : str, optional
        The name of the variable when it prints.

    Returns
    -------
    PowerSeries
        The coefficient of ``q**n`` is the sum of a(d) for all divisors d of n.

    Raises
    ------
    ValueError
        If a number isn't an exact fraction.

    See Also
    --------
    divisor_sigma : The coefficients if a(n) is a power of n.
    eisenstein_series : Made of these.

    Examples
    --------
    How many divisors each number has:

    >>> lambert_series(lambda n: 1)
    q + 2*q**2 + 2*q**3 + 3*q**4 + 2*q**5 + 4*q**6 + ...

    With Euler's phi you get n:

    >>> lambert_series(totient)
    q + 2*q**2 + 3*q**3 + 4*q**4 + 5*q**5 + 6*q**6 + ...
    """
    numbers = PowerSeries(a, start=1, var=var)

    def make(n):
        c, d = numbers._first(n)                           # c[k] belongs to k + 1
        out = [0] * n
        for k, v in enumerate(c, 1):
            if v:
                for i in range(k - 1, n, k):
                    out[i] += v
        return out, d
    return PowerSeries._of(1, make, var)


def eisenstein_series(k, var="q"):
    """The Eisenstein series E_k as an exact series in q.

    Parameters
    ----------
    k : int
        The weight, an even number of 2 or more.
    var : str, optional
        The name of the variable when it prints.

    Returns
    -------
    PowerSeries
        1 - 2k/B_k times the sum of ``sigma_(k-1)(n) q**n``, with B_k a Bernoulli number.

    Raises
    ------
    ValueError
        If k isn't an even number of 2 or more.

    See Also
    --------
    eisenstein : The value for one tau.
    find_series_relations : Finds how these are related.

    Examples
    --------
    >>> E4, E6 = eisenstein_series(4), eisenstein_series(6)
    >>> E4
    1 + 240*q + 2160*q**2 + 6720*q**3 + 17520*q**4 + 30240*q**5 + ...

    Klein's j-invariant:

    >>> E4**3/eta_quotient({1: 24})
    1/q + 744 + 196884*q + 21493760*q**2 + 864299970*q**3 + 20245856256*q**4 + ...
    """
    k = _whole_number(k, "eisenstein_series")
    if k < 2 or k % 2:
        raise ValueError("k should be an even number, 2 or more")
    top, bottom = _bernoulli_fraction(k)
    return lambert_series(lambda n: n ** (k - 1), var) * _Q(-2 * k * bottom, top) + 1
