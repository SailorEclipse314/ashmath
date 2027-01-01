"""Formulas for sequences of numbers."""

from ..core.float_functions import gcd
from ..core.fraction import Fraction
from .conjecture import Conjecture, exact

__all__ = ["conjecture_formula"]

_EXTRA = 4                      # so many more numbers than unknowns must fit


_PRIME = 2**61 - 1


def _is_hopeless(rows, n):
    """Is there surely no such vector? Remainders by a prime show it much sooner than the exact numbers."""
    table = []
    for row in rows:
        if any(v.denominator % _PRIME == 0 for v in row):
            return False
        row = [v.numerator * pow(v.denominator, _PRIME - 2, _PRIME) % _PRIME if v.denominator > 1 else v.numerator % _PRIME for v in row]
        for k, other in table:
            if row[k]:
                factor = row[k]
                row = [(v - factor * w) % _PRIME for v, w in zip(row, other)]
        k = next((k for k, v in enumerate(row) if v), None)
        if k is not None:
            head = pow(row[k], _PRIME - 2, _PRIME)
            table.append((k, [v * head % _PRIME for v in row]))
            if len(table) == n:
                return True
    return False


def _null_vector(rows, n):
    """Numbers x, not all 0, with the sum of row[k]*x[k] = 0 for all rows, or None. The later ones are 0 if possible."""
    table = []                                        # [(place of its 1, row)]
    for row in rows:
        row = list(row)
        for k, other in table:
            if row[k]:
                factor = row[k]
                row = [v - factor * w for v, w in zip(row, other)]
        k = next((k for k, v in enumerate(row) if v), None)
        if k is None:
            continue
        head = row[k]
        row = [v / head for v in row]
        table = [(j, [v - other[k] * w for v, w in zip(other, row)] if other[k] else other) for j, other in table] + [(k, row)]
        if len(table) == n:
            return None
    free = next(k for k in range(n) if all(j != k for j, _ in table))
    found = [Fraction(0)] * n
    found[free] = Fraction(1)
    for j, row in table:
        found[j] = -row[free]
    return found


def _whole(numbers):
    """The same up to a factor, as whole numbers without a common divisor."""
    below = 1
    for f in numbers:
        below = below * f.denominator // gcd(below, f.denominator)
    whole = [int(f * below) for f in numbers]
    above = 0
    for v in whole:
        above = gcd(above, abs(v))
    return [v // above for v in whole]


def _polynomial_text(c, letter="n"):
    """c[k] is the number in front of n**k, all whole."""
    text = ""
    for k in range(len(c) - 1, -1, -1):
        if c[k]:
            power = "" if k == 0 else letter if k == 1 else f"{letter}**{k}"
            size = abs(c[k])
            part = str(size) if not power else power if size == 1 else f"{size}*{power}"
            text += (" - " if c[k] < 0 else " + ") + part if text else ("-" if c[k] < 0 else "") + part
    return text or "0"


def _at(c, n):
    value = 0
    for a in reversed(c):
        value = value * n + a
    return value


class _Recurrence:
    """p_0(n)*a(n) = p_1(n)*a(n - 1) + ... + p_r(n)*a(n - r) + p(n), for whole n from start + r on."""

    def __init__(self, parts, rest, start, given):
        self.parts, self.rest, self.start, self.given = parts, rest, start, given
        self.known = dict(enumerate(given[:len(parts) - 1], start))

    def __call__(self, pair):
        n, value = pair
        return self.at(n) == exact(value)

    def at(self, n):
        if isinstance(n, bool) or not isinstance(n, int) or n < self.start:
            raise ValueError(f"n must be a whole number from {self.start}")
        last = max(self.known, default=self.start - 1)
        for k in range(last + 1, n + 1):
            head = _at(self.parts[0], k)
            if not head:                              # the rule doesn't say what comes here
                if k - self.start >= len(self.given):
                    raise ValueError(f"the rule doesn't give a({k})")
                self.known[k] = self.given[k - self.start]
                continue
            total = sum((_at(p, k) * self.known[k - i] for i, p in enumerate(self.parts[1:], 1)), Fraction(_at(self.rest, k)))
            self.known[k] = total / head
        return self.known[n]

    def fits(self, values):
        r = len(self.parts) - 1
        return all(sum(_at(p, n) * values[n - self.start - i] for i, p in enumerate(self.parts[1:], 1)) + _at(self.rest, n)
                   == _at(self.parts[0], n) * values[n - self.start] for n in range(self.start + r, self.start + len(values)))

    def __str__(self):
        def times(c, name):
            if not any(c[1:]):
                return "" if not c[0] else name if c[0] == 1 else f"-{name}" if c[0] == -1 else f"{c[0]}*{name}"
            text = _polynomial_text(c)
            return f"({text})*{name}" if sum(map(bool, c)) > 1 else f"{text}*{name}"
        head = self.parts[0]
        if len(self.parts) == 1:
            text = _polynomial_text(self.rest)
            if head[0] != 1:
                text = f"({text})/{head[0]}" if sum(map(bool, self.rest)) > 1 else f"{text}/{head[0]}"
            return f"a(n) = {text}"
        text = ""
        for part in [times(p, f"a(n - {i})") for i, p in enumerate(self.parts[1:], 1)] + [_polynomial_text(self.rest) if any(self.rest) else ""]:
            if part:
                text += f" - {part[1:]}" if text and part[0] == "-" else f" + {part}" if text else part
        starts = ", ".join(f"a({n}) = {self.given[n - self.start]}" for n in range(self.start, self.start + len(self.parts) - 1))
        return f"{times(head, 'a(n)')} = {text or 0}, {starts}"


def _guess(values, start):
    """The simplest rule that fits all of them, or None."""
    count, shapes = len(values), []
    for degree in range(0, 13):
        shapes.append((degree + 2, 0, 0, degree))
    for order in range(1, 9):
        for degree in range(0, 7):
            for rest in range(-1, 4):
                shapes.append(((order + 1) * (degree + 1) + rest + 1, order, degree, rest))
    for unknowns, order, degree, rest in sorted(shapes):
        if count - order < unknowns - 1 + _EXTRA:
            continue
        rows = []
        for n in range(start + order, start + count):
            row = [n ** k * values[n - start - i] for i in range(order + 1) for k in range(degree + 1)]
            rows.append(row + [Fraction(n ** k) for k in range(rest + 1)])
        found = None if _is_hopeless(rows, unknowns) else _null_vector(rows, unknowns)
        if found is None or not any(found[:degree + 1]):
            continue
        found = _whole(found)
        if next(v for v in reversed(found[:degree + 1]) if v) < 0:
            found = [-v for v in found]
        parts = [found[i * (degree + 1):(i + 1) * (degree + 1)] for i in range(order + 1)]
        parts = [parts[0]] + [[-v for v in p] for p in parts[1:]]
        rule = _Recurrence(parts, [-v for v in found[(order + 1) * (degree + 1):]], start, values)
        if rule.fits(values) and any(parts[-1]):
            return rule
    return None


def conjecture_formula(values, start=0, count=30):
    """Guess a formula for a sequence: a polynomial, or a rule that gives each number from the ones before.

    Parameters
    ----------
    values : callable or list
        A function of whole numbers, or the first numbers of the sequence. They must be whole numbers or exact fractions.
    start : int, optional
        The first n.
    count : int, optional
        For a function, how many numbers to guess from. The guess is then compared with as many more.

    Returns
    -------
    Conjecture or None
        The simplest formula that fits all the numbers, or None if there is none that is simple enough. ``c.predict(n)`` gives
        the n-th number by the formula.

    Raises
    ------
    ValueError
        If there are fewer than 6 numbers, or one isn't exact.

    See Also
    --------
    exact_sum : Sums with a proof.
    find_congruences : Guesses divisors of the coefficients of a series.
    find_series_relations : Guesses equations between series.

    Notes
    -----
    It looks for polynomials up to degree 12, and for rules that go back up to 8 places, whose factors can have n in them up to n**6. A
    formula must fit at least 4 more numbers than it has unknowns. That makes a wrong guess rare, but it is no proof.

    To compare it with more of them, use ``c.test([(n, a(n)), ...])``.

    Examples
    --------
    Into how many parts can n straight cuts divide a cake?

    >>> conjecture_formula([1, 2, 4, 7, 11, 16, 22, 29])
    <open: a(n) = (n**2 + n + 2)/2>

    In how many ways can brackets be put around n + 1 things?

    >>> catalan = [1, 1, 2, 5, 14, 42, 132, 429, 1430, 4862, 16796]
    >>> c = conjecture_formula(catalan)
    >>> c
    <open: (n + 1)*a(n) = (4*n - 2)*a(n - 1), a(0) = 1>
    >>> c.predict(20)
    6564120420

    There is no such rule for the primes:

    >>> print(conjecture_formula([p for p in range(200) if isprime(p)]))
    None
    """
    if isinstance(start, bool) or not isinstance(start, int):
        raise ValueError("start must be a whole number")
    more = []
    if callable(values):
        if isinstance(count, bool) or not isinstance(count, int) or count < 6:
            raise ValueError("count must be a whole number from 6")
        f = values
        values = [exact(f(n)) for n in range(start, start + count)]
        more = [exact(f(n)) for n in range(start + count, start + 2 * count)]
    else:
        values = [exact(v) for v in values]
        if len(values) < 6:
            raise ValueError("give at least 6 numbers")
    rule = _guess(values, start)
    if rule is None or more and not rule.fits(values + more):
        rule = _guess(values + more, start) if more else None
    if rule is None:
        return None
    return Conjecture._make(str(rule), rule, len(values) + len(more))
