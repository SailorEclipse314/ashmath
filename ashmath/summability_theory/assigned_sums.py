"""Values for series that diverge."""

from ..calculus.integrals import integral
from ..calculus.quadrature import gauss_rule
from ..calculus.roots import polyroots
from ..calculus.series import _levin_u
from ..core.functions import exp, ln
from ..core.matrix import Matrix, solve
from ..core.num import I, Num
from ..core.precision import _round_to
from ..core.vector import _is_function, Vector

__all__ = ["abel_sum", "borel_sum", "cesaro_sum", "euler_sum", "ramanujan_sum"]


# ---------------------------------------------------------------------------
# The terms
# ---------------------------------------------------------------------------

class _Terms:
    """The terms of a series. They are remembered, and worked out again if more digits are needed."""

    def __init__(self, f, start):
        if not _is_function(f):
            raise TypeError("f must be a function that gives the n-th term, like lambda n: (-1)**n")
        if not isinstance(start, int):
            raise ValueError("start must be a whole number")
        self.f, self.start, self.known, self.digits = f, start, [], 0

    def first(self, count):
        if Num.precision > self.digits:
            self.known, self.digits = [], Num.precision
        while len(self.known) < count:
            self.known.append(Num(self.f(Num(self.start + len(self.known)))))
        return self.known[:count]


def _digits(precision):
    if not isinstance(precision, int) or not 1 <= precision <= 40:
        raise ValueError("precision must be a whole number from 1 to 40")
    return precision


def _finished(v, precision, size=1):
    return _round_to(v, max(abs(v), Num(size) * Num(10) ** -3), precision)


def _is_tiny(v):
    return abs(v) < Num("1e-300")


def _outgrows_powers(terms):
    """Do the terms grow like z**n with abs(z) above 1, or faster? Powers of n don't count."""
    values = [abs(v) for v in terms.first(201)]
    sizes = [max(values[a:b]) for a, b in ((38, 51), (80, 101), (164, 201))]
    if any(map(_is_tiny, sizes)):
        return False
    first, second = ln(sizes[1] / sizes[0]), ln(sizes[2] / sizes[1])
    return second - first > Num("0.5")                    # it's 50*ln(z), and 0 for a power of n


def _growth(terms):
    """The p for which the terms grow like n**p, estimated from the first 400. None if they are 0 from some place on."""
    values = [abs(v) for v in terms.first(400)]
    low, high = max(values[100:200]), max(values[200:400])
    return None if _is_tiny(high) or _is_tiny(low) else ln(high / low) / ln(Num(2))


# ---------------------------------------------------------------------------
# Euler's and Abel's sums
# ---------------------------------------------------------------------------

def _by_averages(terms, digits, q=1, most=4000):
    """The sum with Euler's method (E, q), or None if that doesn't settle.

    Its terms are q/(1 + q) times the first number of the list a(0), a(1), ... after each number was replaced k times by (q*a(n) + a(n + 1))/(1 + q)."""
    old = Num.precision
    try:
        Num.precision = digits + 15
        first = terms.first(200)
        biggest = max(abs(v) for v in first)
        if _is_tiny(biggest):
            return Num(0)
        grown = max(0, int(ln(biggest + 1) / ln(Num(10)) * 2))
        if grown > 400:
            return None
        Num.precision = digits + 15 + grown
        q = Num(q)
        a, b = q / (1 + q), 1 / (1 + q)
        size, tail, total, quiet, k = 200, [], Num(0), 0, 0
        recent, before, slow = Num(0), None, 0
        # tail holds the last number of every row so far, so that one more term of the series gives one more row
        values, largest = terms.first(size), Num(0)
        while k < most:
            if k >= size:
                size = min(2 * size, most)
                values = terms.first(size)
            carry, below = values[k], []
            for v in tail:
                below.append(carry)
                carry = a * v + b * carry
            below.append(carry)
            tail = below
            part = b * carry if q == 1 else a * carry / q
            total += part
            largest = max(largest, abs(total))
            quiet = quiet + 1 if abs(part) <= Num(10) ** -(digits + 5) * max(largest, abs(first[0]), Num("1e-300")) else 0
            if quiet >= 12:
                return total
            k += 1
            recent = max(recent, abs(part))
            if k % 150 == 0:                              # do the parts shrink fast enough to get there before k = most?
                if before is not None and recent > before * Num(10) ** (Num(-150 * (digits + 5)) / most):
                    slow += 1
                    if slow == 2:
                        return None
                before, recent = recent, Num(0)
        return None
    finally:
        Num.precision = old


def _smoothed(terms, digits):
    """The sum of a series that converges or nearly does, after the waves are averaged away. None if that doesn't settle."""
    old = Num.precision
    Num.precision = 2 * digits + 60
    try:
        found = []
        for rounds, more in ((40, 2 * digits + 30), (40, 2 * digits + 44)):
            sums, total = [], Num(0)
            for v in terms.first(rounds + more):
                total += v
                sums.append(total)
            for _ in range(rounds):
                sums = [(v + w) / 2 for v, w in zip(sums, sums[1:])]
            steps = [sums[0]] + [w - v for v, w in zip(sums, sums[1:])]
            half, last = max(map(abs, steps[len(steps) // 2 - 2:len(steps) // 2 + 2])), max(map(abs, steps[-4:]))
            if last > Num(10) ** -(digits + 5) * max(map(abs, sums)):
                # Levin's method also gives values to 1 + 1 + 1 + ..., so the steps must shrink faster than 1/n
                middle = Num(rounds) / 2
                if ln(half / last) < Num("1.02") * ln((len(steps) + middle) / (len(steps) / Num(2) + middle)):
                    return None
            if not all(steps[1:]):
                found.append(sums[-1])
                continue
            start = 0 if steps[0] else 1
            result = _levin_u(sums, steps, start, len(sums) - 1 - start)
            if result is None:
                return None
            found.append(result[0])
        v, w = found
        return w if abs(v - w) <= Num(10) ** -(digits + 1) * max(abs(w), Num("1e-3")) else None
    finally:
        Num.precision = old


def _regular_value(terms, digits):
    """What the power series of the terms goes to at 1."""
    v = _by_averages(terms, digits)
    if v is None:
        v = _smoothed(terms, digits)
    if v is None:
        raise ArithmeticError("the sums don't settle down. The power series seems to go to infinity at 1, or to have another singular point close to it")
    return v


def euler_sum(f, start=0, q=1, precision=15):
    """The sum of a series with Euler's method (E, q), which averages neighboring terms.

    Parameters
    ----------
    f : function
        Gives the n-th term.
    start : int, optional
        The first n.
    q : number, optional
        Above 0. With a larger q the method can do more, but it goes more slowly.
    precision : int, optional
        How many significant digits you want, up to 40.

    Returns
    -------
    Num
        The sum. For a series that converges it is the ordinary one.

    Raises
    ------
    ArithmeticError
        If the averages don't settle down.
    ValueError
        If an argument can't be used.

    See Also
    --------
    abel_sum, borel_sum : Other methods.
    SummationMethod.euler : The averages themselves.

    Notes
    -----
    (E, q) sums the powers of z for each z with abs(z + q) < 1 + q. It is a good way to add up an alternating series that converges slowly, too.

    Examples
    --------
    1 - 2 + 4 - 8 + ... is 1/(1 + 2):

    >>> euler_sum(lambda n: (-2)**n)
    Num('0.333333333333333')
    >>> euler_sum(lambda n: (-1)**n/(n + 1)) - ln(2) < 1e-14
    True
    """
    digits, q, terms = _digits(precision), Num(q), _Terms(f, start)
    if not q.is_real() or q <= 0:
        raise ValueError("q must be above 0")
    v = _by_averages(terms, digits, q)
    if v is None:
        raise ArithmeticError("Euler's method doesn't settle down for this series" + ("" if q > 1 else ". Try a larger q, or borel_sum"))
    return _finished(v, digits)


def abel_sum(f, start=0, precision=15):
    """The Abel sum of a series: what the sum of f(n)*x**n goes to as x goes up to 1.

    Parameters
    ----------
    f : function
        Gives the n-th term.
    start : int, optional
        The first n.
    precision : int, optional
        How many significant digits you want, up to 40.

    Returns
    -------
    Num
        The sum. For a series that converges it is the ordinary one.

    Raises
    ------
    ArithmeticError
        If the terms grow like z**n with abs(z) above 1, or no limit is found.
    ValueError
        If an argument can't be used.

    See Also
    --------
    cesaro_sum : Weaker, with averages.
    borel_sum : For terms that grow faster.
    ramanujan_sum : For series such as 1 + 2 + 3 + ..., which Abel's method can't do.
    nsum : Series that converge.

    Notes
    -----
    The value comes from averages of neighboring terms (Euler's method), and not from sums at x close to 1. They agree if both exist.

    Examples
    --------
    1 - 1 + 1 - 1 + ... and 1 - 2 + 3 - 4 + ...:

    >>> abel_sum(lambda n: (-1)**n)
    Num('0.5')
    >>> abel_sum(lambda n: (-1)**(n - 1)*n, 1)
    Num('0.25')

    The sum of cos(n) from 0 on:

    >>> abel_sum(cos)
    Num('0.5')
    """
    digits, terms = _digits(precision), _Terms(f, start)
    if _outgrows_powers(terms):
        raise ArithmeticError("the terms grow too fast for Abel's method: their power series doesn't reach 1. Try euler_sum or borel_sum")
    return _finished(_regular_value(terms, digits), digits)


def _least_order(terms):
    """The smallest k for which the terms are small next to n**k."""
    p = _growth(terms)
    if p is None or p < Num("-0.02"):
        return 0
    return int(p + Num("0.03")) + 1


def cesaro_sum(f, start=0, order=None, precision=15):
    """The Cesaro sum (C, k) of a series: the limit of averages of its running totals.

    Parameters
    ----------
    f : function
        Gives the n-th term.
    start : int, optional
        The first n.
    order : int, optional
        k. 0 is the ordinary sum, 1 the average of the totals, and higher ones average even more. If you leave it out, k is as large as it has to be.
    precision : int, optional
        How many significant digits you want, up to 40.

    Returns
    -------
    Num
        The sum.

    Raises
    ------
    ArithmeticError
        If this order gives no value. For (C, k), the terms must be small next to n**k.
    ValueError
        If an argument can't be used.

    See Also
    --------
    SummationMethod.cesaro : The averages themselves.
    abel_sum : Works for each series that has a Cesaro sum, and gives the same.
    fejer_kernel : Averages of a Fourier series.

    Notes
    -----
    How fast the terms grow is estimated from the first 400 of them.

    Examples
    --------
    >>> cesaro_sum(lambda n: (-1)**n, order=1)
    Num('0.5')

    1 - 4 + 9 - 16 + ... needs averages of averages of averages:

    >>> cesaro_sum(lambda n: (-1)**(n - 1)*n**2, 1)
    Num('0')
    >>> cesaro_sum(lambda n: (-1)**(n - 1)*n**2, 1, order=2)
    Traceback (most recent call last):
        ...
    ArithmeticError: the terms are too large for (C, 2). This series needs at least (C, 3)
    """
    digits, terms = _digits(precision), _Terms(f, start)
    if order is not None and (not isinstance(order, int) or order < 0):
        raise ValueError("order must be a whole number, 0 or more")
    if _outgrows_powers(terms):
        raise ArithmeticError("the terms grow faster than any power of n, so there is no Cesaro sum")
    least = _least_order(terms)
    if order is not None and order < least:
        raise ArithmeticError(f"the terms are too large for (C, {order}). This series needs at least (C, {least})")
    return _finished(_regular_value(terms, digits), digits)


# ---------------------------------------------------------------------------
# Borel's sum
# ---------------------------------------------------------------------------

def _fraction_of(c, n):
    """The polynomials (top, bottom) of degree n whose quotient has the power series c, lowest power first."""
    rows = [[c[n + i - j] for j in range(1, n + 1)] for i in range(1, n + 1)]
    below = [Num(1)] + list(solve(Matrix(rows), Vector([-c[n + i] for i in range(1, n + 1)])))
    above = [sum((below[j] * c[i - j] for j in range(i + 1)), Num(0)) for i in range(n + 1)]
    return above, below


def _value(p, x):
    out = Num(0)
    for c in reversed(p):
        out = out * x + c
    return out


def _panels(digits, end=None):
    """Points and weights for integrals of exp(-t)*g(t) from 0 to end, or to where exp(-t) is too small to matter."""
    x, w = gauss_rule("legendre", 24)
    end = Num(digits + 4) * ln(Num(10)) if end is None else end
    low, step, out = Num(0), Num("0.5"), []
    while low < end:
        high = min(low + min(step, 4), end)
        half = (high - low) / 2
        out += [(low + half * (1 + c), half * v) for c, v in zip(x, w)]
        low, step = high, step * Num("1.5")
    return out


def _entire(c, order, digits, precision):
    """The integral if the series with the coefficients c(count) converges everywhere. None if it needs too many terms."""
    tiny, why = Num(10) ** -(digits + 5), "exp(-t)*B(t) doesn't go to 0 fast enough, so there is no Borel sum, or it can't be worked out this way"

    def enough(top):
        """The coefficients that are needed up to t = top, with enough digits. None if there are too many."""
        count = 200
        while count <= 3200:
            x, values = top ** order, c(count)
            sizes = [abs(v) * x ** n for n, v in enumerate(values)]
            if max(sizes[-20:]) <= tiny:
                extra = int(ln(max(sizes) + 1) / ln(Num(10))) + 5
                if Num.precision >= precision + extra:
                    return values
                Num.precision = precision + extra
            else:
                count *= 2
        return None

    # exp(-t)*B(t) may go down more slowly than exp(-t). How fast does it go down here?
    top = Num(digits + 4) * ln(Num(10))
    values = enough(top)
    if values is None:
        return None
    here, back = [max(abs(exp(-t) * _value(values, t ** order)) for t in (part * top, part * top * Num("0.97"), part * top * Num("0.94"))) for part in (1, Num("0.6"))]
    if here > tiny:
        rate = ln(back / here) / (top * Num("0.4"))
        if rate < Num("0.03"):
            raise ArithmeticError(why)
        top += ln(here / tiny) / rate * Num("1.2")
        values = enough(top)
        if values is None:
            raise ArithmeticError(why)
    panels, parts = _panels(digits, top), []
    sizes = [abs(v) for v in values]
    for k in range(0, len(panels), 24):                   # for small t the first terms are enough
        x, needed = panels[k + 23][0] ** order, len(values)
        while needed > 40 and max(sizes[needed - 20:needed]) * x ** (needed if x > 1 else needed - 20) <= tiny:
            needed -= 20
        parts += [w * exp(-t) * _value(values[:needed], t ** order) for t, w in panels[k:k + 24]]
    total = sum(parts, Num(0))
    if max(map(abs, parts[-24:])) > Num(10) ** -(digits + 1) * max(abs(total), Num("1e-3")):
        raise ArithmeticError(why)
    return total


def borel_sum(f, start=0, order=1, side=None, precision=15):
    """The Borel sum of a series, also if its terms grow like n!.

    Each term is divided by n!, which gives a function B(t) = f(0) + f(1)*t + f(2)*t**2/2! + ... The sum is the integral of exp(-t)*B(t) from 0 to infinity.

    Parameters
    ----------
    f : function
        Gives the n-th term.
    start : int, optional
        The first n.
    order : int, optional
        k, to divide by (k*n)! instead. Take 2 for terms that grow like (2*n)!.
    side : {None, 1, -1}, optional
        If B is infinite at some t above 0, the integral has to go around that place: above it with 1, or below it with -1. The two answers are different, and
        usually complex.
    precision : int, optional
        How many significant digits you want, up to 40.

    Returns
    -------
    Num
        The sum. For a series that converges it is the ordinary one.

    Raises
    ------
    ArithmeticError
        If the integral doesn't settle down, or B is infinite on the way and you didn't choose a side.
    ValueError
        If an argument can't be used.

    See Also
    --------
    abel_sum, euler_sum : For terms that don't grow as fast.
    asymptotic_series : Where such series come from. AsymptoticSeries.best stops at the smallest term.

    Notes
    -----
    Outside the circle where its series converges, B is worked out as a fraction of polynomials that has the same series (Pade). That needs terms with many
    digits, so f should be exact: 1/Num(3), and not 1/3. If exp(-t)*B(t) goes down only like a power of t, as for the sum of 1/n**2, this doesn't find the
    integral.

    Examples
    --------
    Euler's series 0! - 1! + 2! - 3! + ...:

    >>> borel_sum(lambda n: (-1)**n*factorial(n))
    Num('0.596347362323194')
    >>> integral(0, inf, lambda t: exp(-t)/(1 + t))
    Num('0.596347362323194')

    1 + 2 + 4 + 8 + ... has no Borel sum, but this one does, for any z with a real part below 1:

    >>> borel_sum(lambda n: (-3 + 4*I)**n)
    Num('0.125 + 0.125i')

    Without the signs, B is infinite at t = 1. The two sides differ by 2 pi i/e:

    >>> borel_sum(factorial, side=1)
    Num('0.697174883235066 + 1.15572734979092i')
    """
    digits, terms = _digits(precision), _Terms(f, start)
    if not isinstance(order, int) or not 1 <= order <= 4:
        raise ValueError("order must be 1, 2, 3 or 4")
    if side not in (None, 1, -1):
        raise ValueError("side must be 1 or -1, or left out")
    old = Num.precision
    try:
        Num.precision = work = digits + 20

        def shrunk(count):
            out, fact = [], Num(1)
            for n, v in enumerate(terms.first(count)):
                for j in range(order * (n - 1) + 1, order * n + 1) if n else ():
                    fact *= j
                out.append(v / fact)
            return out
        c = shrunk(161)
        if not any(c):
            return Num(0)
        near, far = [max((exp(ln(abs(v)) / n) for n, v in enumerate(c[a:b], a) if not _is_tiny(v)), default=Num(0)) for a, b in ((30, 41), (120, 161))]
        total = None
        if far > near * Num("1.6"):
            raise ArithmeticError(f"the terms grow too fast. Try order={order + 1}, which divides by ({order + 1}*n)!")
        if far < near * Num("0.6") or not far:            # the terms of B shrink faster than any power
            total = _entire(shrunk, order, digits, work)
        if total is None:
            total = _continued(shrunk, order, side, digits)
        return _finished(total, digits) + 0
    finally:
        Num.precision = old


def _continued(shrunk, order, side, digits):
    """The integral of exp(-t)*B(t**order), with fractions for B."""
    panels, before, why, missed = _panels(digits), None, None, 0
    turn = Num(1) if side is None else exp(I * side * Num("0.6"))
    if side is not None:                                  # exp(-t) goes down more slowly on a line that is turned
        panels = [(t / turn.real, w / turn.real) for t, w in panels]
    for n in (4, 7, 11, 16, 23, 32, 45, 60):
        Num.precision = digits + 20 + 4 * n
        c = shrunk(2 * n + 1)
        parts, m = None, n
        while parts is None and m:                       # a fraction of a lower degree may be all there is
            try:
                parts = _fraction_of(c, m)
            except ZeroDivisionError:
                m -= 1
        if parts is None:
            parts = [c[0]], [Num(1)]
        above, below = parts
        try:
            values = [w * turn * exp(-t * turn) * _value(above, (t * turn) ** order) / _value(below, (t * turn) ** order) for t, w in panels]
            total = sum(values, Num(0))
            if max(map(abs, values[-24:])) > Num(10) ** -(digits + 1) * max(abs(total), Num("1e-3")):
                total = None                              # it isn't at its end yet
        except ZeroDivisionError:
            total = None
        if side is None:
            why = _on_the_way(above, below, [t ** order for t, _ in panels], total is None or before is not None and abs(total - before) <= abs(total) / 10**6)
        if total is not None and before is not None and abs(total - before) <= Num(10) ** -(digits + 1) * max(abs(total), Num("1e-3")):
            if why is not None:
                raise ArithmeticError(f"the function B is infinite at about t = {float(why):.5g}. Choose side=1 or side=-1 to go around that place")
            return total
        missed = missed + 1 if total is None else 0
        if n >= 32 and missed > 2:                        # better fractions don't help
            break
        before = total
    if why is not None:
        raise ArithmeticError(f"the function B seems to be infinite at about t = {float(why):.5g}. Choose side=1 or side=-1 to go around that place")
    raise ArithmeticError("the integral doesn't settle down. If the terms grow faster than n!, try order=2. They must also be exact")


def _on_the_way(above, below, places, sure):
    """A place above 0, not after the last of these, where the fraction is infinite, or None. A zero of the top at the same place cancels it."""
    while len(below) > 1 and not below[-1]:
        below = below[:-1]
    slope, found = [k * v for k, v in enumerate(below)][1:], []
    if all(v.is_real() for v in below):                   # look for changes of the sign
        spots = [Num(0)] + places
        values = [_value(below, t) for t in spots]
        for a, b, v, w in zip(spots, spots[1:], values, values[1:]):
            if not w:
                found.append(b)
            elif (v > 0) != (w > 0):
                for _ in range(70):
                    middle = (a + b) / 2
                    if (_value(below, middle) > 0) == (v > 0):
                        a = middle
                    else:
                        b = middle
                found.append((a + b) / 2)
    elif sure and len(below) > 1:
        found = [r.real for r in polyroots(below[::-1], precision=20) if 0 < r.real <= places[-1] and abs(r.imag) <= Num("1e-12") * abs(r)]
    for t in found:
        if abs(_value(above, t) / _value(slope, t)) > Num("1e-10") * max(abs(above[0]), Num("1e-10")):
            return t
    return None


# ---------------------------------------------------------------------------
# Ramanujan's sum
# ---------------------------------------------------------------------------

def ramanujan_sum(f, start=1, a=0, precision=15):
    """The Ramanujan sum of a series: the constant that is left if the integral is taken away from the running totals.

    Parameters
    ----------
    f : function
        Gives the n-th term. It must also work for complex numbers, so a formula is best.
    start : int, optional
        The first n.
    a : number, optional
        Where the integral starts. Take 1 if f is infinite at 0.
    precision : int, optional
        How many significant digits you want, up to 30.

    Returns
    -------
    Num
        The constant.

    Raises
    ------
    ArithmeticError
        If an integral can't be worked out.
    ValueError
        If an argument can't be used.

    See Also
    --------
    abel_sum : For series whose terms change their signs.
    zeta : zeta(-1) is the value of 1 + 2 + 3 + ...
    exact_sum : Formulas for running totals.

    Notes
    -----
    The total of the terms up to n is about integral + constant + f(n)/2 + f'(n)/12 - ..., where the integral goes from a to n (the Euler-Maclaurin formula).
    This is the constant. For powers of n and a = 0 it is the same as the value of the zeta function.

    It isn't a sum in the usual sense: for a series that converges, the integral from a to infinity is missing, and leaving out the first term changes
    more than that term.

    Examples
    --------
    1 + 2 + 3 + ... and 1 + 1 + 1 + ...:

    >>> ramanujan_sum(lambda n: n) == round(Num(-1)/12, 16)
    True
    >>> ramanujan_sum(lambda n: 1)
    Num('-0.5')

    For the logarithms, it is the constant in Stirling's formula, ln(2*pi)/2, and for 1/n Euler's constant:

    >>> ramanujan_sum(ln), ln(2*pi())/2 - ramanujan_sum(ln) < 1e-14
    (Num('0.918938533204673'), True)
    >>> ramanujan_sum(lambda n: 1/n, a=1)
    Num('0.577215664901533')
    """
    if not _is_function(f):
        raise TypeError("f must be a function that gives the n-th term, like lambda n: n")
    if not isinstance(start, int):
        raise ValueError("start must be a whole number")
    if not isinstance(precision, int) or not 1 <= precision <= 30:
        raise ValueError("precision must be a whole number from 1 to 30")
    low, first = Num(a), Num(start)
    if not low.is_real():
        raise ValueError("a must be real")
    old = Num.precision
    try:
        Num.precision = precision + 15
        middle, turn = Num(f(first)), 2 * Num.pi()

        def side(t):
            """i*(f(start + i t) - f(start - i t))/(exp(2 pi t) - 1)"""
            return I * (Num(f(first + I * t)) - Num(f(first - I * t))) / (exp(turn * t) - 1)
        x, w = gauss_rule("legendre", 30)
        end, cuts, before = Num(precision + 8) * ln(Num(10)) / turn * Num("1.5"), 6, None
        while True:
            half = end / cuts / 2
            around = sum((half * v * side(half * (2 * k + 1 + c)) for k in range(cuts) for c, v in zip(x, w)), Num(0))
            if before is not None and abs(around - before) <= Num(10) ** -(precision + 2) * max(abs(around), Num("1e-2")):
                break
            if cuts > 100:
                raise ArithmeticError("the integral along the imaginary axis doesn't settle down. Does f work for complex numbers?")
            before, cuts = around, 2 * cuts
        try:
            before = Num(integral(low, first, f, precision=precision + 5)) if low != first else Num(0)
        except ArithmeticError as error:
            raise ArithmeticError(f"the integral of f from {low} to {first} can't be worked out. If f is infinite at 0, take a=1") from error
        return _finished(middle / 2 + around - before, precision) + 0
    finally:
        Num.precision = old
