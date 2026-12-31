"""Infinite sums and products, and series acceleration."""

from ..core.num import I, Num
from ..core.functions import exp, ln
from ..core.expressions import Expr, _CantWrite
from ..core.flows import _linear_in_f, _sampled
from ..core.precision import _log10_size, _special_guard, _whole_number
from ..core.compiled import _compiled

__all__ = ["inf", "nsum", "nprod", "shanks", "richardson", "levin"]


class _Infinity:
    """inf and -inf, as end points for integral, nsum, nprod and limit (not a number).

    I*inf and -I*inf are the ends of the imaginary axis, for integral. 2 + I*inf
    is the end of the line straight up through 2, and inf + 3*I that of the line
    to the right through 3i. shift is that 2 or 3i, or None if nothing was added.
    """
    __slots__ = ("sign", "imaginary", "shift")

    def __init__(self, sign, imaginary=False, shift=None):
        self.sign, self.imaginary, self.shift = sign, imaginary, shift

    @property
    def direction(self):
        """1, -1, I or -I."""
        return Num(0, self.sign) if self.imaginary else Num(self.sign)

    def __neg__(self):
        return _Infinity(-self.sign, self.imaginary, None if self.shift is None else -self.shift)

    def __pos__(self):
        return self

    def __mul__(self, other):
        if isinstance(other, _Infinity):
            raise ValueError(f"{self} * {other} has no meaning here")
        try:
            z = Num(other)
        except (TypeError, ValueError):
            return NotImplemented
        if not z or z.real and z.imag or self.shift is not None:
            raise ValueError(f"({self}) * ({z}) isn't one of inf, -inf, I*inf and -I*inf")
        turned = self.direction * z
        if turned.is_real():
            return _Infinity(1 if turned > 0 else -1)
        return _Infinity(1 if turned.imag > 0 else -1, True)

    __rmul__ = __mul__

    def __truediv__(self, other):
        return self * (1 / Num(other))

    def __add__(self, other):
        if isinstance(other, _Infinity):
            if other == self:
                return self
            raise ValueError(f"{self} + {other} has no meaning here")
        try:
            z = Num(other)
        except (TypeError, ValueError):
            return NotImplemented
        across = z.real if self.imaginary else I * z.imag  # inf + 5 is still inf
        if self.shift is None and not across and not (self.imaginary and z == 0):
            return self
        return _Infinity(self.sign, self.imaginary, (self.shift or Num(0)) + across)

    __radd__ = __add__

    def __sub__(self, other):
        return self + -other

    def __rsub__(self, other):
        return -self + other

    def __eq__(self, other):
        return isinstance(other, _Infinity) and (other.sign, other.imaginary) == (self.sign, self.imaginary) \
            and (other.shift or 0) == (self.shift or 0)

    def __hash__(self):
        return hash(("inf", self.sign, self.imaginary, str(self.shift or 0)))

    def __repr__(self):
        text = ("-" if self.sign < 0 else "") + ("I*inf" if self.imaginary else "inf")
        if not self.shift:
            return text
        if self.imaginary:
            return f"{self.shift} {'-' if self.sign < 0 else '+'} I*inf"
        return f"{text} {'-' if self.shift.imag < 0 else '+'} {abs(self.shift.imag)}*I"


inf = _Infinity(1)


def _infinite(x):
    """1 or -1 for inf or -inf (also Python's float ones), otherwise 0."""
    if isinstance(x, _Infinity):
        if x.imaginary or x.shift:
            raise ValueError(f"only inf and -inf work here, not {x}")
        return x.sign
    if isinstance(x, float) and x in (float("inf"), float("-inf")):
        return 1 if x > 0 else -1
    return 0


def _levin_u(sums, terms, n0, k):
    """Levin's u-transform from sums[n0 .. n0+k]; (value, rounding error), or None."""
    if n0 + k >= len(terms):
        return None
    top, bottom, biggest = Num(0), Num(0), Num(0)
    c = 1
    for j in range(k + 1):
        i = n0 + j
        if not terms[i]:
            return None
        w = Num((-c if j % 2 else c) * (i + 1) ** max(k - 2, 0)) / terms[i]
        top += w * sums[i]
        bottom += w
        biggest = max(biggest, abs(w) * (abs(sums[i]) + abs(terms[i])))
        c = c * (k - j) // (j + 1)
    if not bottom:
        return None
    return top / bottom, biggest / abs(bottom) * Num(10) ** -(Num.precision - 3)


def _wynn_epsilon(seq):
    """Wynn's epsilon algorithm (iterated Shanks); the last even-column entry."""
    before = [Num(0)] * (len(seq) + 1)
    row = list(seq)
    best = row[-1]
    column = 0
    while len(row) > 1:
        new = []
        for i in range(len(row) - 1):
            d = row[i + 1] - row[i]
            if not d:                       # already settled
                return row[i + 1] if column % 2 == 0 else best
            new.append(before[i + 1] + 1 / d)
        before, row = row, new
        column += 1
        if column % 2 == 0:
            best = row[-1]
    return best


def _cvz(b, n):
    """b_0 - b_1 + b_2 - ... from n terms (Cohen, Rodriguez Villegas, Zagier)."""
    # d = ((3 + sqrt 8)^n + (3 - sqrt 8)^n)/2, a whole number
    p, d = 1, 3
    for _ in range(n - 1):
        p, d = d, 6 * d - p
    x, c, total = -1, -d, Num(0)
    for k in range(n):
        c = x - c
        total += c * b[k]
        x = x * 2 * (k + n) * (k - n) // ((2 * k + 1) * (k + 1))
    return total / d


class _TermCache:
    """f(start), f(start+1), ... and the running totals, worked out once."""

    def __init__(self, f, start):
        self.f, self.start = f, start
        self.terms, self.sums = [], []

    def at(self, i):
        return Num(self.f(Num(self.start + i)))

    def upto(self, n):
        while len(self.terms) < n:
            t = self.at(len(self.terms))
            self.terms.append(t)
            self.sums.append(self.sums[-1] + t if self.sums else t)


def _agree(a, b, scale, digits):
    return abs(a - b) <= Num(10) ** -digits * max(abs(b), scale)


def _shrinking(terms, factor="0.98"):
    """Do the terms look like they go to 0? (compares blocks)"""
    n = len(terms)
    late = max(abs(t) for t in terms[n // 2:])
    early = max(abs(t) for t in terms[n // 4:n // 2])
    return late < early * Num(factor)


def _extrapolate(xs, ys):
    """The value at x = 0 of the polynomial through the points."""
    ys = list(ys)
    for step in range(1, len(xs)):
        for i in range(len(xs) - step):
            ys[i] = (xs[i + step] * ys[i] - xs[i] * ys[i + 1]) / (xs[i + step] - xs[i])
    return ys[0]


def _shape(term, powers=(14, 22)):
    """If term(n) behaves like r**-n * n**-p * (c0 + c1/n + ...), the pair
    (r, p), else None. Looked at far out and at two scales, because over a
    short stretch cos(n/1000)/n**2, say, can't be told from a power law
    (and the transforms then agree on a wrong answer)."""
    for power in powers:
        found = []
        for base in (2 ** power, 2 ** (power + 1)):
            points = [base + i * base // 4 for i in range(9)]
            xs, rs = [], []
            for i in points:
                try:
                    here, after = term(i), term(i + 1)
                except (ArithmeticError, ValueError):
                    return None
                if not here or not after:
                    return None
                rs.append(here / after)
                xs.append(Num(1) / (i + 1))
                if len(rs) == 2 and abs(rs[1] - rs[0]) > Num("0.01") * abs(rs[0]):
                    return None
            r = _extrapolate(xs, rs)
            if not r:
                return None
            found.append((r, _extrapolate(xs, [(v / r - 1) / x for v, x in zip(rs, xs)])))
        (r1, p1), (r2, p2) = found
        if abs(r1 - r2) <= Num(10) ** -12 * abs(r2) and abs(p1 - p2) <= Num(10) ** -9 * (abs(p2) + 1):
            return r2, p2
    return None


def _shape_converges(shape):
    """Does a sum of terms of this shape converge?"""
    r, p = shape
    small = Num(10) ** -7
    if abs(abs(r) - 1) > small:
        return abs(r) > 1
    return p.real > (1 if abs(r - 1) <= small else 0) + small


def _accept(a, b, scale, digits):
    """b if the estimates a and b agree to `digits`, 0 if both are 0 as far
    as can be told next to the size of the terms, None if they don't agree."""
    if abs(a - b) <= Num(10) ** -digits * abs(b):
        return b
    if max(abs(a), abs(b)) <= Num(10) ** (4 - digits) * scale:
        return Num(0)
    return None


def _levin_checked(terms, sums, digits, term, powers=(14, 22)):
    """The Levin value if separate estimates agree to `digits`, else None.
    term(i) works out any single term, to check how they behave far out."""
    if not _shrinking(terms, 1):
        return None                                # not before they start shrinking
    shape = _shape(term, powers)
    if shape is None or not _shape_converges(shape):
        return None
    scale = max(abs(t) for t in terms)
    for factor in (9, 13, 19, 28):
        k = digits * factor // 10 + 4
        for n0 in (0, 12):
            one = _levin_u(sums, terms, n0, k)
            two = _levin_u(sums, terms, n0 + 3, k + 2)
            if one is None or two is None:
                continue
            value = _accept(one[0], two[0], scale, digits)
            if value is None:
                continue
            room = Num(10) ** -digits * abs(value) if value else Num(10) ** (4 - digits) * scale
            if one[1] < room and two[1] < room:
                return value
    return None


def _condensed(cache, digits):
    """Van Wijngaarden's trick for terms of one sign: b_k = sum 2^j a(2^j k)
    turns the sum into the alternating one b_1 - b_2 + b_3 - ..., which
    also copes with logarithms in the terms."""
    skip = 8                                       # add the first few directly
    n = digits * 131 // 100 + 14
    tiny, slow = Num(10) ** -(digits + 6), Num("0.985")
    b, work = [], 0
    for k in range(1, n + 1):
        total, j, last = Num(0), 0, None
        while True:
            t = cache.at(skip - 1 + (k << j)) * (1 << j)
            total += t
            work += 1
            size = abs(t)
            if last is not None and j > 12:
                if size >= last * slow:
                    return None                    # not shrinking: diverges or too slow
                if size * last <= tiny * abs(total) * (last - size):
                    break
            last = size
            j += 1
            if work > 150000:
                return None
        b.append(total)
    one, two = _cvz(b, n - 8), _cvz(b, n)
    head = cache.sums[skip - 1]
    scale = max(abs(t) for t in cache.terms)
    return _accept(head + one, head + two, scale, digits)


class _Cancelled(Exception):
    """The terms cancel down to the rounding noise."""


def _direct_sum(cache, digits, limit, patient=False):
    """Plain adding, if the terms become negligible within `limit` terms.
    patient: don't give up before 2000 terms, however it looks."""
    n = 32
    tiny = Num(10) ** -(digits + 3)
    while True:
        cache.upto(n)
        t, value = cache.terms, cache.sums[-1]
        late = max(abs(x) for x in t[3 * n // 4:])
        early = max(abs(x) for x in t[n // 2:3 * n // 4])
        noise = max(abs(x) for x in t) * n * Num(10) ** -Num.precision
        goal = max(tiny * abs(value), noise)
        if late * 2 <= early or not late:
            if late * n * 3 <= goal:
                if noise and noise > tiny * abs(value):
                    raise _Cancelled
                return value
        if n >= limit:
            return None
        if n >= (2000 if patient else 100) and late and early:
            # digits still to go against digits gained per quarter of n
            gain = _log10_size(early) - _log10_size(late)
            need = _log10_size(late) - _log10_size(goal)
            if gain > 0:
                if n + need * (n // 4) // gain > limit:
                    return None
            elif late <= early or n >= 400:
                return None
        n = min(limit, n * 5 // 4 + 1)


def _infinite_sum(f, start, digits):
    """sum of f(n) for n = start, start + 1, ...; correct to about `digits`."""
    for times in (3, 12, 48):
        try:
            return _infinite_sum_at(f, start, digits, times * digits + 30)
        except _Cancelled:                         # try again with more digits
            pass
    return Num(0)


def _infinite_sum_at(f, start, digits, precision):
    old = Num.precision
    Num.precision = precision
    try:
        cache = _TermCache(_compiled(f, 1), start)
        value = _direct_sum(cache, digits, 1500)
        if value is not None:
            return value
        n = digits * 28 // 10 + 24
        cache.upto(n)
        terms, sums = cache.terms[:n], cache.sums[:n]
        if not _shrinking(terms, 1):
            value = _direct_sum(cache, digits, 12000, patient=True)   # they may shrink later
            if value is not None:
                return value
            raise ArithmeticError("the terms don't seem to go to 0, so the sum diverges")
        value = _levin_checked(terms, sums, digits, cache.at)
        if value is not None:
            return value
        scale = max(abs(t) for t in terms)
        tail = terms[8:]
        fading = _shrinking(terms)
        if not fading:
            shape = _shape(cache.at)
            fading = shape is not None and _shape_converges(shape)
        if fading and all(t.is_real() for t in tail):
            signs = [1 if t > 0 else -1 if t < 0 else 0 for t in tail]
            if 0 not in signs and all(a == -b for a, b in zip(signs, signs[1:])):
                b = [t if i % 2 == 0 else -t for i, t in enumerate(tail)]
                m = digits * 131 // 100 + 14
                one, two = sums[7] + _cvz(b, m - 8), sums[7] + _cvz(b, m)
                value = _accept(one, two, scale, digits)
                if value is not None:
                    return value
            if 0 not in signs and len(set(signs)) == 1:
                shape = _shape(cache.at)
                if shape is not None and not _shape_converges(shape):
                    raise ArithmeticError("the terms shrink like 1/n or slower, so the sum diverges")
                value = _condensed(cache, digits)
                if value is None:
                    value = _direct_sum(cache, digits, 12000, patient=True)
                if value is not None:
                    return value
                raise ArithmeticError("couldn't sum this: it diverges or converges too slowly")
        # patterns that repeat: add the terms in blocks, which makes them smooth
        for p in (2, 3, 4, 5, 6, 7, 8, 10, 12):
            count = digits * 21 // 10 + 24
            cache.upto(p * count)
            bs = [cache.sums[p * i + p - 1] for i in range(count)]
            bt = [bs[0]] + [bs[i] - bs[i - 1] for i in range(1, count)]
            if max(abs(t) for t in bt[8:]) <= Num(10) ** -(2 * digits) * scale:
                return bs[-1]                      # the blocks cancel completely
            if any(bt):
                value = _levin_checked(bt, bs, digits, lambda i: sum((cache.at(p * i + j) for j in range(p)), Num(0)))
                if value is not None:
                    return value
        # several oscillations at once: Shanks
        for m in (3 * digits, 5 * digits) if fading else ():
            m |= 1
            cache.upto(m + 8)
            one, two = _wynn_epsilon(cache.sums[:m]), _wynn_epsilon(cache.sums[5:m + 6])
            value = _accept(one, two, scale, digits)
            if value is not None:
                return value
        value = _direct_sum(cache, digits, 12000)
        if value is not None:
            return value
        raise ArithmeticError("couldn't sum this: it diverges or converges too slowly")
    finally:
        Num.precision = old


def _sum_bounds(start, end, name):
    out = []
    for x in (start, end):
        if _infinite(x):
            out.append(inf if _infinite(x) > 0 else -inf)
        else:
            out.append(_whole_number(x, name))
    return out


def _sum_any(f, a, b, digits):
    """The sum over a..b, where either end may be infinite."""
    if a == inf or b == -inf:
        return Num(0)
    if a == -inf and b == inf:
        return _infinite_sum(f, 0, digits) + _infinite_sum(lambda n: f(-n), 1, digits)
    if b == inf:
        return _infinite_sum(f, a, digits)
    if a == -inf:
        return _infinite_sum(lambda n: f(-n), -b, digits)
    total = Num(0)
    if b - a > 20:
        f = _compiled(f, 1)
    for n in range(a, b + 1):
        total += f(Num(n))
    return total


def _term(f, a, b):
    """The second or third term, because the first often has no slope even if the others do: 1/1**x and x*0."""
    first, way = (1, 1) if _infinite(a) and _infinite(b) else (b, -1) if _infinite(a) else (a, 1)
    many = 3 if _infinite(a) or _infinite(b) else max(1, min(3, int(b - a) + 1))
    term = _sampled(f, Num(first + way * (many - 1)))
    if isinstance(term, Expr):
        raise _CantWrite("nsum can't be part of a formula")
    return term


def nsum(f, start, end=inf):
    """The sum of f(n) over whole numbers n, usually without end.

    Parameters
    ----------
    f : function
        The term for n. It gets n as a Num, and is called with a higher Num.precision than yours.
    start, end : int, inf or -inf
        The first and the last n.

    Returns
    -------
    Num
        The sum, to Num.precision digits.

    Raises
    ------
    ArithmeticError
        If the sum diverges, or the answer can't be confirmed.

    See Also
    --------
    exact_sum : Sums as formulas.
    nprod : Products.
    limit : Limits.
    shanks, richardson, levin : Speed up a list of running totals yourself.
    summability : Sums for series that don't converge.

    Notes
    -----
    Slowly converging sums are accelerated, so they come out to the full precision too. An answer is
    only given when separate estimates agree.

    Examples
    --------
    The first is ``pi**2/6``, the second pi/4:

    >>> nsum(lambda n: 1/n**2, 1, inf)
    1.6449340668482264364724151666460251892189499012068
    >>> nsum(lambda n: (-1)**n/(2*n + 1), 0, inf)
    0.78539816339744830961566084581987572104929234984378
    >>> nsum(lambda n: n, 1, 100)
    5050
    """
    a, b = _sum_bounds(start, end, "nsum")
    moved = _linear_in_f(lambda g: nsum(g, start, end), f, _term(f, a, b))
    if moved is not None:
        return moved
    old = Num.precision
    Num.precision = old + 10
    try:
        value = _sum_any(f, a, b, old + 6)
    finally:
        Num.precision = old
    return value + 0


class _ZeroFactor(Exception):
    pass


def nprod(f, start, end=inf):
    """The product of f(n) over whole numbers n, usually without end.

    Parameters
    ----------
    f : function
        The factor for n. It gets n as a Num, and is called with a higher Num.precision than yours.
    start, end : int, inf or -inf
        The first and the last n.

    Returns
    -------
    Num
        The product, to Num.precision digits.

    Raises
    ------
    ArithmeticError
        If the factors don't go to 1, if the product shrinks to 0 or grows without end, or if the
        answer can't be confirmed.

    See Also
    --------
    nsum : Sums.

    Notes
    -----
    It works like nsum, on the logarithms of the factors.

    Examples
    --------
    The first is pi/2, which is Wallis's product:

    >>> nprod(lambda n: 4*n**2/(4*n**2 - 1), 1, inf)
    1.5707963267948966192313216916397514420985846996876
    >>> nprod(lambda n: 1 - 1/n**2, 2, inf)
    0.5
    """
    a, b = _sum_bounds(start, end, "nprod")
    old = Num.precision
    Num.precision = old + 10
    try:
        if a != -inf and b != inf and a != inf and b != -inf:
            value = Num(1)
            for n in range(a, b + 1):
                value *= f(Num(n))
        else:
            def log_term(n):
                v = Num(f(n))
                if not v:
                    raise _ZeroFactor
                return ln(v)
            try:
                value = exp(_sum_any(log_term, a, b, old + 8))
                if all(Num(f(Num(n))).is_real() for n in (range(a, a + 9) if b == inf and a != -inf
                                                          else range(-4, 5) if b == inf else range(b - 8, b + 1))):
                    value = value.real
            except _ZeroFactor:
                value = Num(0)
            except ArithmeticError:
                raise ArithmeticError("couldn't work out this product: it doesn't converge "
                                      "to a nonzero number, or does so too slowly") from None
    finally:
        Num.precision = old
    return value + 0


# ---- the transforms on their own ----
def _sequence(seq, least, name):
    seq = [Num(s) for s in seq]
    if len(seq) < least:
        raise ValueError(f"{name} needs at least {least} values")
    return seq


@_special_guard
def shanks(seq):
    """Guess where a list of running totals is heading, with the Shanks transformation.

    Parameters
    ----------
    seq : list of numbers
        The running totals s1, s2, ... of a series, or any sequence.

    Returns
    -------
    Num
        The estimate of the limit.

    Raises
    ------
    ValueError
        If there are too few values.

    See Also
    --------
    levin, richardson : Other methods.
    nsum : Chooses a method by itself, and checks the answer.

    Notes
    -----
    Best for alternating series and those that shrink like a geometric one. It repeats the
    transformation with Wynn's epsilon algorithm. The answer isn't checked.

    Examples
    --------
    Ten terms of 1 - 1/2 + 1/3 - ..., which is ln(2) = 0.693147...:

    >>> totals = [sum(Num(-1)**(k + 1)/k for k in range(1, n + 1)) for n in range(1, 11)]
    >>> print(f"{totals[-1]:.10f}")
    0.6456349206
    >>> print(f"{shanks(totals):.10f}")
    0.6931471425
    """
    return _wynn_epsilon(_sequence(seq, 3, "shanks"))


@_special_guard
def richardson(seq):
    """Guess where a list of running totals is heading, with Richardson extrapolation.

    Parameters
    ----------
    seq : list of numbers
        The running totals s1, s2, ... of a series, or any sequence. The first must be the one
        for n = 1.

    Returns
    -------
    Num
        The estimate of the limit.

    Raises
    ------
    ValueError
        If there are too few values.

    See Also
    --------
    shanks, levin : Other methods.
    nsum : Chooses a method by itself, and checks the answer.

    Notes
    -----
    It assumes that the n-th value is ``S + c1/n + c2/n**2 + ...``, where S is the limit. The answer isn't
    checked.

    Examples
    --------
    Ten terms of 1 + 1/4 + 1/9 + ..., which is ``pi**2/6`` = 1.644934...:

    >>> totals = [sum(1/Num(k)**2 for k in range(1, n + 1)) for n in range(1, 11)]
    >>> print(f"{totals[-1]:.10f}")
    1.5497677312
    >>> print(f"{richardson(totals):.10f}")
    1.6449340662
    """
    seq = _sequence(seq, 2, "richardson")
    N = len(seq) - 1
    total, c, fact = Num(0), 1, 1
    for j in range(2, N + 1):
        fact *= j
    for k in range(N + 1):                   # sum (-1)^(N-k) (k+1)^N C(N, k) s_(k+1) / N!
        total += (-1) ** (N - k) * (k + 1) ** N * c * seq[k]
        c = c * (N - k) // (k + 1)
    return total / fact


@_special_guard
def levin(seq):
    """Guess where a list of running totals is heading, with Levin's u-transform.

    Parameters
    ----------
    seq : list of numbers
        The running totals s1, s2, ... of a series, or any sequence.

    Returns
    -------
    Num
        The estimate of the limit.

    Raises
    ------
    ValueError
        If there are too few values.
    ArithmeticError
        If two values after each other are the same, or the method breaks down on this list.

    See Also
    --------
    shanks, richardson : Other methods.
    nsum : Chooses a method by itself, and checks the answer.

    Notes
    -----
    This is the strongest general method, for alternating series and those that shrink like a
    geometric one or a power. It also gives values to some divergent series. The answer isn't checked.

    Examples
    --------
    Ten terms of 1 - 1/2 + 1/3 - ..., which is ln(2) = 0.693147...:

    >>> totals = [sum(Num(-1)**(k + 1)/k for k in range(1, n + 1)) for n in range(1, 11)]
    >>> print(f"{levin(totals):.10f}")
    0.6931471806
    """
    seq = _sequence(seq, 3, "levin")
    terms = [seq[0]] + [seq[i] - seq[i - 1] for i in range(1, len(seq))]
    start = 0 if terms[0] else 1
    if not all(terms[start:]):
        if not terms[-1]:
            return seq[-1]                   # already settled
        raise ArithmeticError("levin needs every step in the list to be nonzero; try shanks")
    result = _levin_u(seq, terms, start, len(seq) - 1 - start)
    if result is None:
        raise ArithmeticError("levin broke down on this list; try shanks")
    return result[0]
