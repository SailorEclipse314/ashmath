"""Finding identities of q-series: products for sums, relations between series, and congruences."""

from ..calculus.power_series import PowerSeries, _inverse, _slope, _times
from ..core.integers import _gcd, _isqrt
from ..core.polynomial import _Q, Polynomial
from ..core.precision import _whole_number
from .q_functions import _as_text, _formal_product, eta_quotient

__all__ = ["QProduct", "find_series_relations", "find_congruences"]


# ---------------------------------------------------------------------------
# A series as a product of (1 - q**n)**e(n). If f is that product, then
#     -q f'/f = sum over n of n*e(n) * q**n/(1 - q**n)
# so coefficient n of the left side is the sum of d*e(d) for the divisors d of n, and taking
# those of smaller d away leaves n*e(n).
# ---------------------------------------------------------------------------

def _exponents(s, n):
    """[e(1), ..., e(n)] as _Q, for a PowerSeries that starts with a number other than 0."""
    c = s._first(n + 1)
    size = n + 1
    slope, d = _times(_slope(c), _inverse(c, size), n)
    left = [0] + [-v for v in slope]
    out = []
    for k in range(1, n + 1):
        v = left[k]
        out.append(_Q(v, d * k))
        for i in range(2 * k, n + 1, k):
            left[i] -= v
    return out


def _power_text(base, e):
    if e == 1:
        return base
    return f"{base}**{e.p}" if e.q == 1 else f'{base}**"{e.p}/{e.q}"'


class QProduct:
    """A power series in q as an infinite product of powers of 1 - q**n.

    Parameters
    ----------
    s : PowerSeries
        The series. Every series that isn't 0 has exactly one such product.
    terms : int, optional
        How many factors to look at when it searches for a pattern.

    Raises
    ------
    TypeError
        If s isn't a series.
    ZeroDivisionError
        If s seems to be 0.

    See Also
    --------
    q_pochhammer : What the product is written with.
    eta_quotient : A series from the powers in .eta.
    find_series_relations : Another way to find identities.

    Notes
    -----
    For a product P:

    * P[n] is the power of ``1 - q**n``, for any n from 1.
    * P.front is the number in front, and P.start the power of q in front.
    * P.period is m if P[n] depends only on n modulo m, and None if no m was found. The period
      has to fit three times in ``terms``.
    * P.eta is a dict ``{d: r}`` for `eta_quotient`, if the product is one of eta functions, and otherwise None.
    * P.series() is the product as a series, from the pattern only.

    It prints as code. A pattern that holds for all the terms it looked at is not a proof, but you can
    look further: ``P.series().agrees(s, 1000)``.

    Examples
    --------
    From one side of a Rogers-Ramanujan identity to the other:

    >>> q = q_series()
    >>> s = q_sum(lambda n: q**(n**2)/q_pochhammer(q, q, n))
    >>> P = QProduct(s)
    >>> P
    1/(q_pochhammer(q, q**5)*q_pochhammer(q**4, q**5))
    >>> P.period
    5
    >>> P.series().agrees(s, 500)
    True

    The theta function 1 + 2q + 2q**4 + 2q**9 + ... with eta functions:

    >>> P = QProduct(ramanujan_theta(q, q))
    >>> P
    q_pochhammer(q**2, q**2)**5/(q_pochhammer(q, q)**2*q_pochhammer(q**4, q**4)**2)
    >>> P.eta
    {1: -2, 2: 5, 4: -2}

    A polynomial:

    >>> QProduct(q_binomial(6, 2))
    (1 - q**5)*(1 - q**6)/((1 - q)*(1 - q**2))
    """

    def __init__(self, s, terms=200):
        if isinstance(s, Polynomial):
            s = PowerSeries(s)
        if not isinstance(s, PowerSeries):
            raise TypeError("QProduct needs a power series, like q_series(lambda q: 1/q_pochhammer(q, q))")
        terms = _whole_number(terms, "terms")
        if terms < 3:
            raise ValueError("terms must be 3 or more")
        self._start, self._s = s._shifted()
        self._front = self._s._at(0)
        self.var = s.var
        self._known = _exponents(self._s, terms)
        self._last = max([n for n, e in enumerate(self._known, 1) if e], default=0)
        self._ends = 2 * self._last <= terms                # only a few factors
        self._period = None if self._ends and self._last else self._find_period()
        self._eta = self._find_eta()

    def _find_period(self):
        e = self._known
        for m in range(1, len(e) // 3 + 1):
            if e[m:] == e[:-m]:
                return m
        return None

    def _find_eta(self):
        """{d: r}, where e(n) is the sum of r for all d that divide n."""
        m = self._period
        if m is None:
            return None
        found = {}
        for d in range(1, m + 1):
            r = self._known[d - 1]
            for k, v in found.items():
                if d % k == 0:
                    r = r - v
            if r:
                if m % d or r.q != 1:
                    return None
                found[d] = r
        return {d: r.p for d, r in found.items()}

    @property
    def front(self):
        """The number in front of the product, exactly."""
        from ..abstract_algebra.rings import QQ
        return QQ(self._front.p) / self._front.q

    @property
    def start(self):
        """The power of q in front of the product."""
        return self._start

    @property
    def period(self):
        """The m for which the power of ``1 - q**n`` only depends on n modulo m, or None."""
        return self._period

    @property
    def eta(self):
        """The powers of eta functions as ``{d: r}``, or None if the product isn't made of those."""
        return None if self._eta is None else dict(self._eta)

    def __getitem__(self, n):
        from ..abstract_algebra.rings import QQ
        n = _whole_number(n, "n")
        if n < 1:
            raise ValueError("the factors 1 - q**n begin at n = 1")
        if n > len(self._known):
            self._known = _exponents(self._s, max(n, 2 * len(self._known)))
        e = self._known[n - 1]
        return QQ(e.p) / e.q

    __iter__ = None                                        # it would never end

    def exponents(self, n):
        """The powers of ``1 - q``, ``1 - q**2``, ..., ``1 - q**n``, as a list."""
        return [self[k] for k in range(1, _whole_number(n, "n") + 1)]

    def _parts(self):
        """The factors as (first power, step or 0 for a single one, exponent), or None without a pattern."""
        if self._ends and self._last:
            return [(n, 0, e) for n, e in enumerate(self._known[:self._last], 1) if e]
        if self._period is None:
            return None
        if self._eta is not None:
            return [(d, d, _Q(r)) for d, r in self._eta.items()]
        return [(n, self._period, e) for n, e in enumerate(self._known[:self._period], 1) if e]

    def series(self):
        """The product as a power series, worked out from its pattern. Without a pattern it is a ValueError."""
        parts = self._parts()
        if parts is None:
            raise ValueError("no pattern was found in this product. QProduct(s, terms) with more terms "
                             "may find one")
        out = PowerSeries([self._front], self._start, self.var)
        if self._eta is not None:
            return out * eta_quotient(self._eta, leading=False, var=self.var)
        for n, step, e in parts:
            base = _Q(1), step or 1, self.var
            out = out * _formal_product((_Q(1), n), base, None if step else 1) ** e
        return out

    def __repr__(self):
        v, parts = self.var, self._parts()

        def power(n):
            return v if n == 1 else f"{v}**{n}"

        def factor(n, step):
            return f"q_pochhammer({power(n)}, {power(step)})" if step else f"(1 - {power(n)})"
        above, below = [], []
        front = self._front
        sign = "-" if front.p < 0 else ""
        if abs(front.p) != 1:
            above.append(str(abs(front.p)))
        if front.q != 1:
            below.append(str(front.q))
        if self._start:
            (above if self._start > 0 else below).append(power(abs(self._start)))
        if parts is None:
            some = [(n, e) for n, e in enumerate(self._known, 1) if e][:5]
            text = "*".join(above + [_power_text(factor(n, 0), e) for n, e in some])
            return f"<{sign}{text}*...{'/' + '/'.join(below) if below else ''}, without a pattern>"
        for n, step, e in parts:
            (above if e.p > 0 else below).append(_power_text(factor(n, step), _Q(abs(e.p), e.q)))
        text = sign + ("*".join(above) or "1")
        if not below:
            return text
        single = len(below) == 1
        return f"{text}/{below[0]}" if single else f"{text}/({'*'.join(below)})"

    __str__ = __repr__


# ---------------------------------------------------------------------------
# Relations
# ---------------------------------------------------------------------------

# The search works modulo a large prime, where numbers stay short. A coefficient p/q comes back from
# its remainder if p and q are below the root of half the prime. The answer is then checked exactly,
# and if it is wrong, the next prime is used.
_PRIMES = [2 ** 521 - 1, 2 ** 2203 - 1, 2 ** 9689 - 1]


def _fraction_from(r, p):
    """The fraction that is r modulo p, or None."""
    most = _isqrt(p // 2)
    a, b, s, t = p, r % p, 0, 1
    while b > most:
        k = a // b
        a, b, s, t = b, a - k * b, t, s - k * t
    if not t or abs(t) > most:
        return None
    return _Q(b, t) if t > 0 else _Q(-b, -t)


def _products(count, degree):
    """The powers (i, j, ...) with a sum up to degree, the lowest sum first."""
    def fixed(count, total):
        if count == 1:
            yield (total,)
            return
        for first in range(total + 1):
            for rest in fixed(count - 1, total - first):
                yield (first,) + rest
    for total in range(degree + 1):
        yield from fixed(count, total)


class _Unlucky(Exception):
    pass


def _relations(vectors, n, p):
    """[{powers: coefficient}] from the coefficients of all products, modulo the prime p first."""
    rows, found = [], []                                   # (place of the first 1, row, how it is made)
    for m, (c, d) in vectors.items():
        if any(all(i >= j for i, j in zip(m, lead)) for lead, _ in found):
            continue                                       # a multiple of a relation we have
        inverse = pow(d, p - 2, p)
        v, made = [x * inverse % p for x in c], {m: 1}
        for place, row, how in rows:
            k = v[place]
            if k:
                v = [(x - k * y) % p for x, y in zip(v, row)]
                for key, y in how.items():
                    made[key] = (made.get(key, 0) - k * y) % p
        place = next((i for i, x in enumerate(v) if x), None)
        if place is not None:
            inverse = pow(v[place], p - 2, p)
            rows.append((place, [x * inverse % p for x in v], {k: y * inverse % p for k, y in made.items()}))
            continue
        relation = {}
        for key, r in made.items():
            q = _fraction_from(r, p)
            if q is None:
                raise _Unlucky
            if q:
                relation[key] = q
        total = [_Q(0)] * n
        for key, q in relation.items():
            c, d = vectors[key]
            total = [t + _Q(q.p * x, q.q * d) if x else t for t, x in zip(total, c)]
        if any(total):
            raise _Unlucky
        found.append((m, relation))
    return [relation for _, relation in found]


def find_series_relations(series, degree=1, names=None, terms=None):
    """Polynomials in some power series that are 0.

    Parameters
    ----------
    series : list of PowerSeries
        The series.
    degree : int, optional
        The highest degree of the polynomials. With 1 they are sums of the series times numbers, and
        a number.
    names : list of str, optional
        What to call the series in the answer. Without it they are a, b, c, ...
    terms : int, optional
        How many coefficients to compare. Without it that is 30 more than there are unknowns.

    Returns
    -------
    list
        The polynomials, as elements of a PolynomialRing, with whole numbers for coefficients. Those that
        are a multiple of a simpler one are left out.

    Raises
    ------
    ValueError
        If there would be more than 1000 unknowns, or terms is too small.
    TypeError
        If one of them isn't a power series.

    See Also
    --------
    QProduct : Finds a product for one series.
    PowerSeries.agrees : Compares more coefficients.

    Notes
    -----
    The relations hold for all coefficients that it compared. That is not a proof, though for modular
    forms it can be one: two of weight k for the whole modular group are the same if the coefficients
    up to ``q**(k/12)`` are.

    Examples
    --------
    >>> E4, E6, E8 = [eisenstein_series(k) for k in (4, 6, 8)]
    >>> find_series_relations([E4, E8], degree=2, names=["E4", "E8"])
    [E4**2 - E8]

    The discriminant is a polynomial in two Eisenstein series:

    >>> find_series_relations([E4, E6, eta_quotient({1: 24})], degree=3, names=["P", "Q", "D"])
    [P**3 - Q**2 - 1728*D]

    Jacobi: the sum of the fourth powers of two theta functions is that of a third.

    >>> q = q_series()
    >>> t3, t4 = ramanujan_theta(q, q), ramanujan_theta(-q, -q)
    >>> u = 16*q*eta_quotient({4: 8, 2: -4}, leading=False)      # theta_2**4
    >>> find_series_relations([t3**4, t4**4, u])
    [a - b - c]
    """
    from ..abstract_algebra.polynomial_rings import PolynomialRing
    from ..abstract_algebra.rings import QQ
    series = [PowerSeries(s) if isinstance(s, Polynomial) else s for s in series]
    if not series or not all(isinstance(s, PowerSeries) for s in series):
        raise TypeError("find_series_relations needs a list of power series")
    degree = _whole_number(degree, "degree")
    if degree < 1:
        raise ValueError("degree must be 1 or more")
    if names is None:
        letters = "abcdefghijklmnopqrstuvwxyz"
        names = list(letters[:len(series)]) if len(series) <= 26 else [f"s{i}" for i in range(1, len(series) + 1)]
    names = list(names)
    if len(names) != len(series):
        raise ValueError(f"there are {len(series)} series, but {len(names)} names")
    count = 1
    for i in range(1, len(series) + 1):                    # binomial(series + degree, degree)
        count = count * (degree + i) // i
    if count > 1000:
        raise ValueError(f"this has {count} unknowns, which is too many. Use a lower degree or fewer series")
    n = count + 30 if terms is None else _whole_number(terms, "terms")
    if n <= count:
        raise ValueError(f"this has {count} unknowns, so terms must be more than that")

    low = min(0, degree * min(s._low for s in series))     # the lowest power there can be
    products = {}
    for m in _products(len(series), degree):
        if not any(m):
            products[m] = PowerSeries([1])
            continue
        i = next(i for i, k in enumerate(m) if k)
        less = m[:i] + (m[i] - 1,) + m[i + 1:]
        products[m] = products[less] * series[i]
    n -= low                                               # also for what is below q**0
    vectors = {}
    for m, s in products.items():
        c, d = s._first(max(n - (s._low - low), 0))
        vectors[m] = ([0] * (s._low - low) + c)[:n], d
    for p in _PRIMES:
        try:
            found = _relations(vectors, n, p)
            break
        except _Unlucky:
            continue
    else:
        raise ArithmeticError("the numbers in the relations are too long")
    ring = PolynomialRing(QQ, *names)
    variables = ring.variables if len(names) > 1 else [getattr(ring, names[0])]
    out = []
    for relation in found:
        below = above = 0
        for q in relation.values():
            below = q.q if not below else below // _gcd(below, q.q) * q.q
            above = _gcd(above, abs(q.p))
        total = ring(0)
        for m, q in relation.items():
            term = ring(q.p * (below // q.q) // above)
            for x, k in zip(variables, m):
                term = term * x ** k
            total = total + term
        out.append(total)
    return out


# ---------------------------------------------------------------------------
# Congruences
# ---------------------------------------------------------------------------

_ENOUGH = 20                    # so many coefficients must have the divisor


def find_congruences(s, largest=12, terms=500):
    """Where the coefficients of a series all have a common divisor, as Ramanujan found for partitions.

    Parameters
    ----------
    s : PowerSeries
        A series with whole numbers for coefficients.
    largest : int, optional
        The largest step m to try.
    terms : int, optional
        How many coefficients of s to look at. Steps that leave fewer than 20 of them are skipped.

    Returns
    -------
    list of tuple
        Each (m, r, d) says that s[m*n + r] is divisible by d for all n. If d is 0, they are all 0.
        What follows from one with a smaller m is left out.

    Raises
    ------
    ValueError
        If a coefficient isn't a whole number.
    TypeError
        If s isn't a power series.

    See Also
    --------
    PowerSeries.sift : The series with only those coefficients.
    partition : The partition numbers.

    Notes
    -----
    This is what the coefficients show, and not a proof. Powers of the variable below 0 are left out.

    Examples
    --------
    p(5n + 4) is a multiple of 5, p(7n + 5) of 7 and p(11n + 6) of 11:

    >>> find_congruences(partition_series())
    [(5, 4, 5), (7, 5, 7), (11, 6, 11)]
    >>> partition_series().sift(5, 4)
    5 + 30*q + 135*q**2 + 490*q**3 + 1575*q**4 + 4565*q**5 + ...

    No number of the form 4n + 3 is a sum of two squares:

    >>> q = q_series()
    >>> (4, 3, 0) in find_congruences(ramanujan_theta(q, q)**2)
    True
    """
    if isinstance(s, Polynomial):
        s = PowerSeries(s)
    if not isinstance(s, PowerSeries):
        raise TypeError("find_congruences needs a power series")
    largest, terms = _whole_number(largest, "largest"), _whole_number(terms, "terms")
    c, d = s._first(max(terms - s._low, 0))
    if d != 1:
        bad = next(k for k, v in enumerate(c) if v % d)
        raise ValueError(f"the coefficient of {s.var}**{s._low + bad} is {_as_text(_Q(c[bad], d))}, "
                         f"which isn't a whole number")
    c = [0] * s._low + c if s._low > 0 else c[-s._low:]
    found = []
    for m in range(1, min(largest, len(c) // _ENOUGH) + 1):
        for r in range(m):
            divisor = 0
            for v in c[r::m]:
                divisor = _gcd(divisor, abs(v))
                if divisor == 1:
                    break
            if divisor == 1:
                continue
            known = 1                                      # what follows from smaller steps
            for step, first, k in found:
                if m % step == 0 and r % step == first:
                    known = known * k // _gcd(known, k) if known and k else 0
            if known and (not divisor or known % divisor):
                found.append((m, r, divisor))
    return found
