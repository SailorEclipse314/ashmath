"""The arithmetic behind asymptotic series: sums of exponentials times powers and logarithms."""

from functools import cmp_to_key

from ..core.expressions import Expr
from ..core.functions import cos, exp, ln, sin, sqrt
from ..core.integers import _digits, _gcd
from ..core.num import I, Num
from ..core.polynomial import _Q
from ..core.state import LIBRARY

__all__ = []


# ---------------------------------------------------------------------------
# X is a variable that goes to infinity. (For a limit at a point a, x = a + 1/X.)
# A term is
#
#     c * exp(S) * X**-p * ln(X)**-r * ln(ln(X))**-s
#
# with fractions p, r, s, which are its key, and with S a sum of such terms without
# exponentials that go to infinity themselves. S goes around as a tuple of pairs
# (key, number), sorted, and is called the phase. Such terms can be multiplied, and for
# any two of them it is clear which one is larger in the end. Terms with sin and cos have
# i in the phase, and two of them can be equally large.
#
# A _Sum is a list of terms, the largest first, and a cut: everything that isn't larger
# than the cut is unknown. Without a cut the sum is exact. _Work.most is how many terms
# are kept. If too many cancel, _More is raised, and all of it is done again with more.
#
# The numbers in front are decimals with many more digits than wanted. A sum that is
# smaller than its parts by almost all these digits is taken to be 0.
# ---------------------------------------------------------------------------

_0, _1 = _Q(0), _Q(1)
_ONE = (_0, _0, _0)
_LOG, _LOGLOG = (_0, _Q(-1), _0), (_0, _0, _Q(-1))
_SPARE = 25                                      # digits that may be wrong at the end


class _More(Exception):
    """Too many terms cancel, so it needs more of them."""


class _TooHard(ValueError):
    """There is no such series, or it isn't of the kind that works here."""


def _times_key(k, m):
    if m is _ONE or k is _ONE:
        return k if m is _ONE else m
    (a, b, c), (p, q, r) = k, m
    return a + p, b + q if q.p else b, c + r if r.p else c


def _tiny():
    return Num(10) ** (_SPARE - Num.precision)


def _clean(c, size):
    """c without parts that are only rounding noise."""
    if c.is_real():
        return c if abs(c) > size * _tiny() else Num(0)
    least = max(size, abs(c)) * _tiny()
    return Num(*[p if abs(p) > least else 0 for p in (c.real, c.imag)])


def _phase(parts):
    """A phase from {key: number}."""
    return tuple(sorted(((k, c) for k, c in parts.items() if c), key=lambda part: part[0]))


def _phase_times(S, T, sign=1):
    if not T:
        return S
    if not S and sign == 1:
        return T
    out = dict(S)
    for k, c in T:
        old = out.get(k, Num(0))
        out[k] = _clean(old + c * sign, max(abs(old), abs(c)))
    return _phase(out)


def _name(S):
    """The phase with rounded numbers, to find out if two are the same."""
    return tuple((k, f"{c.real:.40g} {c.imag:.40g}") for k, c in S)


def _compare(a, b):
    """1 if the term a = (phase, key) is larger than b in the end, -1 if it's smaller, and 0 if they are equally large."""
    (S, k), (T, m) = a, b
    if S or T:
        gap = dict(_phase_times(S, T, -1))
        for power, at in ((k[0] - m[0], _LOG), (k[1] - m[1], _LOGLOG)):
            if power:
                gap[at] = gap.get(at, Num(0)) - power.num()
        for _, c in sorted(gap.items(), key=lambda part: part[0]):
            if abs(c.real) > _tiny():
                return 1 if c.real > 0 else -1
        k, m = (_0, _0, k[2]), (_0, _0, m[2])
    return 1 if k < m else -1 if m < k else 0


def _largest(a, b):
    """The larger one of two cuts, where None is no cut."""
    if a is None or b is None:
        return b if a is None else a
    return a if _compare(a, b) >= 0 else b


class _Sum:
    __slots__ = ("terms", "cut")

    def __init__(self, terms, cut=None):
        self.terms, self.cut = terms, cut             # [(phase, key, number)]

    def top(self):
        """How large it is: the phase and key of its largest term, or None for 0."""
        return self.terms[0][:2] if self.terms else self.cut


class _Work:
    """Does the arithmetic, with at most this many terms."""

    def __init__(self, most):
        self.most = most

    # ---- simple sums ----

    def number(self, c):
        return _Sum([((), _ONE, c)] if c else [])

    def term(self, c, key, phase=()):
        return _Sum([(phase, key, c)])

    def collect(self, terms, cut=None):
        """Terms in any order as a _Sum."""
        found = {}
        for S, k, c in terms:
            at = (_name(S), k) if S else k
            old = found.get(at)
            if old is None:
                found[at] = S, k, c, abs(c)
            else:
                found[at] = S, k, old[2] + c, max(old[3], abs(c))
        out = []
        for S, k, c, size in found.values():
            c = _clean(c, size)
            if c and (cut is None or _compare((S, k), cut) > 0):
                out.append((S, k, c))
        if any(S for S, _, _ in out):
            out.sort(key=lambda t: (_name(t[0]), t[1]))       # a fixed order for those that are equally large
            out.sort(key=cmp_to_key(lambda a, b: -_compare(a[:2], b[:2])))
        else:
            out.sort(key=lambda t: t[1])
        if len(out) > self.most:
            cut = out[self.most][:2]
            out = [t for t in out[:self.most] if _compare(t[:2], cut) > 0]
        return _Sum(out, cut)

    def add(self, a, b):
        return self.collect(a.terms + b.terms, _largest(a.cut, b.cut))

    def scale(self, a, c):
        return _Sum([(S, k, v * c) for S, k, v in a.terms], a.cut) if c else _Sum([])

    def subtract(self, a, b):
        return self.add(a, self.scale(b, Num(-1)))

    def multiply(self, a, b):
        cut = None
        for one, other in ((a, b), (b, a)):
            if one.cut is not None and other.top() is not None:
                S, k = other.top()
                cut = _largest(cut, (_phase_times(one.cut[0], S), _times_key(one.cut[1], k)))
        if len(b.terms) == 1 and b.terms[0][:2] == ((), _ONE):
            return _Sum(self.scale(a, b.terms[0][2]).terms, cut)
        if len(a.terms) + len(b.terms) <= self.most or any(S for S, _, _ in a.terms) or any(S for S, _, _ in b.terms):
            return self.collect([(_phase_times(S, T), _times_key(k, m), c * d) for S, k, c in a.terms for T, m, d in b.terms], cut)
        # only the largest terms will be kept, so there is no need for the others
        edge = sorted({_times_key(k, b.terms[0][1]) for _, k, _ in a.terms} | {_times_key(a.terms[0][1], m) for _, m, _ in b.terms})
        if len(edge) > self.most:
            cut = _largest(cut, ((), edge[self.most]))
        out = []
        for _, k, c in a.terms:
            for _, m, d in b.terms:
                key = _times_key(k, m)
                if cut is not None and not key < cut[1]:
                    if cut[0]:
                        continue
                    break
                out.append(((), key, c * d))
        return self.collect(out, cut)

    # ---- what comes from the largest term ----

    def split(self, a, what="this"):
        """(phase, key, number, rest) with a = the largest term * (1 + rest)."""
        if not a.terms:
            if a.cut is None:
                raise ZeroDivisionError("division by zero")
            raise _More
        S, k, c = a.terms[0]
        if len(a.terms) > 1 and _compare(a.terms[1][:2], (S, k)) == 0:
            raise _TooHard(f"{what} has no series here, because something in it swings around 0 again and again")
        back, turned, d = _phase_times((), S, -1), (-k[0], -k[1], -k[2]), 1 / c

        def moved(T, m):
            return _phase_times(T, back), _times_key(m, turned)
        rest = _Sum([(*moved(T, m), v * d) for T, m, v in a.terms[1:]], None if a.cut is None else moved(*a.cut))
        return S, k, c, rest

    def series(self, coefficient, d):
        """The sum of coefficient(j) * d**j, for a d that goes to 0."""
        out, power = self.number(coefficient(0)), self.number(Num(1))
        if not d.terms and d.cut is None:
            return out
        for j in range(1, self.most + 3):
            power = self.multiply(power, d)
            if out.cut is not None and power.top() is not None and _compare(power.top(), out.cut) <= 0:
                return out
            if power.top() is None:
                return out
            c = coefficient(j)
            out = self.add(out, self.scale(power, c)) if c else out if power.terms else _Sum(out.terms, _largest(out.cut, power.cut))
        following = self.multiply(power, d).top()
        return self.collect(out.terms, _largest(out.cut, following)) if following else out

    def quick(self, kind, d, r=None):
        """(1 + d)**r, ln(1 + d) or exp(d) for a d that goes to 0 and only has powers of X. None if it has anything else.

        If b = exp(d), then b' = d'*b, so n*b[n] is the sum of k*d[k]*b[n - k]. The others work in the same way. This takes about as long
        as one multiplication."""
        if not d.terms or any(S or k[1].p or k[2].p for S, k, _ in d.terms) or d.cut is not None and (d.cut[1][1].p or d.cut[1][2].p):
            return None
        top, bottom = 0, 1                                    # all the powers are multiples of top/bottom
        for _, k, _ in d.terms:
            q = k[0]
            top, bottom = _gcd(top * q.q, q.p * bottom), bottom * q.q
            g = _gcd(top, bottom)
            top, bottom = top // g, bottom // g
        places = [(k[0].p * bottom // (k[0].q * top), c) for _, k, c in d.terms]
        length = self.most * min(places[0][0], 6) + 2
        cut = None
        if d.cut is not None:
            if d.cut[0]:
                cut = d.cut
            else:
                q = d.cut[1][0]
                length = min(length, -(-q.p * bottom // (q.q * top)))     # rounded up
                cut = d.cut if _Q(length * top, bottom) != q else None
        a = [Num(0)] * length
        for n, c in places:
            if n < length:
                a[n] = c
        some = [(k, k * a[k]) for k in range(1, length) if a[k]]
        if kind == "ln":
            b = [Num(0)] * length                             # n*b[n] is kept, in slopes
            for n in range(1, length):
                total = n * a[n]
                size = abs(total)
                for k, _ in some:
                    if k >= n:
                        break
                    part = b[n - k] * a[k]
                    total, size = total - part, max(size, abs(part))
                b[n] = _clean(total, size) if total else total
            b = [Num(0)] + [c / n for n, c in enumerate(b) if n]
        else:
            b = [Num(1)]
            for n in range(1, length):
                total = size = Num(0)
                for k, w in some:
                    if k > n:
                        break
                    part = w * b[n - k] if kind == "exp" else (r * w - (n - k) * a[k]) * b[n - k]
                    total, size = total + part, max(size, abs(part))
                b.append(_clean(total, size) / n if total else total)
        terms = [((), (_Q(n * top, bottom), _0, _0), c) for n, c in enumerate(b) if c]
        return self.collect(terms, _largest(cut, ((), (_Q(length * top, bottom), _0, _0))))

    def to_zero(self, d):
        """Does it go to 0?"""
        return d.top() is None or _compare(d.top(), ((), _ONE)) < 0

    def around(self, a, what="this"):
        """(c, rest) with a = c + rest if a goes to the number c, or None if it goes to infinity."""
        one = ((), _ONE)
        if a.top() is None or self.to_zero(a):
            return Num(0), a
        if not a.terms:
            raise _More
        if _compare(a.top(), one) > 0:
            return None
        if a.terms[0][0] or len(a.terms) > 1 and _compare(a.terms[1][:2], one) == 0:
            raise _TooHard(f"{what} has no series here, because something in it swings again and again")
        if a.cut is not None and _compare(a.cut, one) >= 0:
            raise _More
        return a.terms[0][2], _Sum(a.terms[1:], a.cut)

    def side(self, a, what):
        """1 if a goes to infinity, -1 for minus infinity."""
        c = a.terms[0][2]
        if a.terms[0][0] and any(v.imag for _, v in a.terms[0][0]) or not c.is_real():
            raise _TooHard(f"{what} is only known here for real numbers that go to infinity")
        return 1 if c > 0 else -1

    # ---- powers, exp and ln ----

    def inverse(self, a):
        S, k, c, d = self.split(a, "one over it")
        return self.multiply(self.term(1 / c, (-k[0], -k[1], -k[2]), _phase_times((), S, -1)),
                             self.quick("power", d, Num(-1)) or self.series(lambda j: Num((-1) ** j), d))

    def divide(self, a, b):
        return self.multiply(a, self.inverse(b))

    def power(self, a, q):
        """a**q for a fraction q."""
        if q.q == 1 and 0 <= q.p <= 60:
            out, base, n = self.number(Num(1)), a, q.p
            while n:
                if n % 2:
                    out = self.multiply(out, base)
                n //= 2
                base = self.multiply(base, base) if n else base
            return out
        if not a.terms and a.cut is None:
            if q.p > 0:
                return a
            raise ZeroDivisionError("division by zero")
        S, k, c, d = self.split(a, "this power")
        r, known = q.num(), [Num(1)]

        def binomial(j):
            while len(known) <= j:
                known.append(known[-1] * (r - len(known) + 1) / len(known))
            return known[j]
        front = self.term(c ** r, (k[0] * q, k[1] * q, k[2] * q), _phase({m: v * r for m, v in S}))
        return self.multiply(front, self.quick("power", d, r) or self.series(binomial, d))

    def exp(self, a):
        parts, key, constant, small = {}, list(_ONE), Num(0), []
        one = ((), _ONE)
        if a.cut is not None and _compare(a.cut, one) >= 0:
            raise _More
        for S, k, c in a.terms:
            order = _compare((S, k), one)
            if order < 0:
                small.append((S, k, c))
            elif S:
                raise _TooHard("exp of something that has exp, sin or cos in it itself is too much here")
            elif order == 0:
                constant = c
            else:
                real = c.real
                for j, at in enumerate((_LOG, _LOGLOG)):
                    if k == at and real:                      # exp(a*ln(X)) is X**a
                        q = _fraction(real)
                        if q is not None:
                            key[j] = -q
                            c = c - real
                if c:
                    parts[k] = c
        inverse_factorial = [Num(1)]

        def coefficient(j):
            while len(inverse_factorial) <= j:
                inverse_factorial.append(inverse_factorial[-1] / len(inverse_factorial))
            return inverse_factorial[j]
        small = _Sum(small, a.cut)
        return self.multiply(self.term(exp(constant), tuple(key), _phase(parts)), self.quick("exp", small) or self.series(coefficient, small))

    def ln(self, a):
        S, k, c, d = self.split(a, "ln")
        if k[2]:
            raise _TooHard("ln(ln(ln(x))) is too much here")
        first = [((), m, v) for m, v in S] + [((), _LOG, -k[0].num())] * bool(k[0]) + [((), _LOGLOG, -k[1].num())] * bool(k[1])
        out = self.collect(first + ([((), _ONE, ln(c))] if c != 1 else []))
        return self.add(out, self.quick("ln", d) or self.series(lambda j: Num((-1) ** (j + 1)) / j if j else Num(0), d))


def _fraction(v, most=6):
    """A number as a fraction p/q with a small q, or None."""
    from ..core.precision import _fraction_near
    found = _fraction_near(v, Num.precision - _SPARE)
    return _Q(*found) if found is not None and found[1] < 10 ** most else None


# ---------------------------------------------------------------------------
# Functions of such sums
# ---------------------------------------------------------------------------

def _bernoulli(n):
    p, q = LIBRARY["bernfrac"](n)
    return Num(p) / q


def _double_factorials(first):
    """(2k - 1)!! for k = 0, 1, 2, ... from the start of the list, one more each time."""
    def value(n):
        out = Num(1)
        for j in range(n, 1, -2):
            out *= j
        return out
    return lambda k: value(first(k))


def _elementary(work, name, a):
    """The function of that name of a sum."""
    one, half = work.number(Num(1)), Num(1) / 2

    def plus(x, y):
        return work.add(x, y)

    def times_i(x, sign=1):
        return work.scale(x, I * sign)
    if name == "exp":
        return work.exp(a)
    if name == "ln":
        return work.ln(a)
    if name == "sqrt":
        return work.power(a, _Q(1, 2))
    if name in ("sin", "cos"):
        near = work.around(a, name)
        if near is None:
            up, down = work.exp(times_i(a)), work.exp(times_i(a, -1))
            return work.scale(work.subtract(up, down), -I / 2) if name == "sin" else work.scale(plus(up, down), Num(1) / 2)
        c, d = near
        up = work.quick("exp", times_i(d))
        if up is not None:                                    # exp(i*(c + d))
            down = work.quick("exp", times_i(d, -1))
            one, other = work.scale(up, exp(I * c)), work.scale(down, exp(-I * c))
            return work.scale(work.subtract(one, other), -I / 2) if name == "sin" else work.scale(plus(one, other), half)
        s, c = _clean(sin(c), Num(1)), _clean(cos(c), Num(1))    # cos(pi()/2) is 0
        values, factorials = [s, c, -s, -c] if name == "sin" else [c, -s, -c, s], [Num(1)]

        def coefficient(j):
            while len(factorials) <= j:
                factorials.append(factorials[-1] / len(factorials))
            return values[j % 4] * factorials[j]
        return work.series(coefficient, d)
    if name in ("sinh", "cosh"):
        up, down = work.exp(a), work.exp(work.scale(a, Num(-1)))
        return work.scale(plus(up, down) if name == "cosh" else work.subtract(up, down), Num(1) / 2)
    if name in ("tan", "cot", "sec", "csc", "tanh", "coth", "sech", "csch"):
        h = "h" * name.endswith("h")
        s, c = _elementary(work, "sin" + h, a), _elementary(work, "cos" + h, a)
        top, bottom = {"tan": (s, c), "cot": (c, s), "coth": (c, s), "tanh": (s, c)}.get(name, (one, s if name[:3] == "csc" else c))
        return work.divide(top, bottom)
    square = work.multiply(a, a)
    if name == "asinh":
        return work.ln(plus(a, work.power(plus(square, one), _Q(1, 2))))
    if name == "acosh":
        roots = [work.power(plus(a, work.number(Num(s))), _Q(1, 2)) for s in (1, -1)]
        return work.ln(plus(a, work.multiply(*roots)))
    if name == "atanh":
        return work.scale(work.subtract(work.ln(plus(one, a)), work.ln(work.subtract(one, a))), half)
    if name == "atan":
        up, down = work.ln(plus(one, times_i(a))), work.ln(plus(one, times_i(a, -1)))
        return work.scale(work.subtract(up, down), -I / 2)
    if name in ("asin", "acos"):
        out = times_i(work.ln(plus(times_i(a), work.power(work.subtract(one, square), _Q(1, 2)))), -1)
        return out if name == "asin" else work.subtract(work.number(Num.pi() / 2), out)
    if name == "acot":
        return _elementary(work, "atan", work.inverse(a))
    if name in ("asec", "acsc"):
        return _elementary(work, "acos" if name == "asec" else "asin", work.inverse(a))
    if name in ("abs", "sign"):
        if not a.terms and a.cut is None:
            return a
        _, _, c, _ = work.split(a, name)
        if not c.is_real() or a.terms[0][0] and any(v.imag for _, v in a.terms[0][0]):
            raise _TooHard(f"{name} is only known here for real numbers")
        return work.scale(a, Num(1 if c > 0 else -1)) if name == "abs" else work.number(Num(1 if c > 0 else -1))
    if name in ("real", "conjugate", "imag"):
        def turned(x):
            return _Sum([(tuple((k, v.conjugate()) for k, v in S), k, c.conjugate()) for S, k, c in x.terms], x.cut)
        if name == "conjugate":
            return turned(a)
        both = plus(a, turned(a)) if name == "real" else work.subtract(a, turned(a))
        return work.scale(both, half if name == "real" else -I / 2)
    return None


def _at_infinity(work, name, a):
    """A special function of a sum that goes to infinity or minus infinity."""
    side = work.side(a, name)
    one, pi = work.number(Num(1)), Num.pi()

    def scale(x, c):
        return work.scale(x, Num(c))
    minus = scale(a, -1)
    inverse = work.inverse(a) if name not in ("lambertw", "zeta", "dirichlet_eta", "li") else None

    def factorials(sign):
        known = [Num(1)]

        def coefficient(j):
            while len(known) <= j:
                known.append(known[-1] * len(known) * sign)
            return known[j]
        return coefficient

    def in_squares(coefficient, z):
        return work.series(coefficient, work.multiply(z, z))
    if name in ("erf", "erfc"):
        if side < 0:
            other = _at_infinity(work, name, minus)
            return scale(other, -1) if name == "erf" else work.subtract(work.number(Num(2)), other)
        odd = _double_factorials(lambda k: 2 * k - 1)
        tail = work.multiply(work.multiply(work.exp(scale(work.multiply(a, a), -1)), scale(inverse, 1 / sqrt(pi))),
                             in_squares(lambda k: odd(k) * Num((-1) ** k) / 2 ** k, inverse))
        return tail if name == "erfc" else work.subtract(one, tail)
    if name in ("erfi", "dawson"):
        odd = _double_factorials(lambda k: 2 * k - 1)
        out = work.multiply(scale(inverse, 1 / sqrt(pi) if name == "erfi" else Num(1) / 2),
                            in_squares(lambda k: odd(k) / Num(2) ** k, inverse))
        return out if name == "dawson" else work.multiply(work.exp(work.multiply(a, a)), out)
    if name == "li":
        if side < 0:
            raise _TooHard("li is only known here for numbers above 0")
        return _at_infinity(work, "ei", work.ln(a))
    if name in ("ei", "e1"):
        s = 1 if name == "ei" else -1
        if name == "e1" and side < 0:
            raise _TooHard("e1 isn't real for numbers below 0")
        return work.multiply(work.multiply(work.exp(scale(a, s)), inverse), work.series(factorials(s), inverse))
    if name in ("shi", "chi"):
        if side < 0:
            if name == "chi":
                raise _TooHard("chi isn't real for numbers below 0")
            return scale(_at_infinity(work, name, minus), -1)
        up, down = _at_infinity(work, "ei", a), _at_infinity(work, "e1", a)
        return scale(work.add(up, down) if name == "shi" else work.subtract(up, down), Num(1) / 2)
    if name in ("si", "ci"):
        if side < 0:
            if name == "ci":
                raise _TooHard("ci isn't real for numbers below 0")
            return scale(_at_infinity(work, name, minus), -1)
        whole = factorials(1)
        f = work.multiply(inverse, in_squares(lambda k: whole(2 * k) * (-1) ** k, inverse))
        g = work.multiply(work.multiply(inverse, inverse), in_squares(lambda k: whole(2 * k + 1) * (-1) ** k, inverse))
        s, c = _elementary(work, "sin", a), _elementary(work, "cos", a)
        if name == "ci":
            return work.subtract(work.multiply(f, s), work.multiply(g, c))
        return work.subtract(work.number(pi / 2), work.add(work.multiply(f, c), work.multiply(g, s)))
    if name in ("fresnels", "fresnelc"):
        if side < 0:
            return scale(_at_infinity(work, name, minus), -1)
        up, down = _double_factorials(lambda m: 4 * m - 1), _double_factorials(lambda m: 4 * m + 1)
        fourth = scale(work.power(inverse, _Q(4)), 1 / pi ** 2)
        f = work.multiply(scale(inverse, 1 / pi), work.series(lambda m: up(m) * (-1) ** m, fourth))
        g = work.multiply(scale(work.power(inverse, _Q(3)), 1 / pi ** 2), work.series(lambda m: down(m) * (-1) ** m, fourth))
        turn = scale(work.multiply(a, a), pi / 2)
        s, c = _elementary(work, "sin", turn), _elementary(work, "cos", turn)
        waves = work.subtract(work.multiply(f, s), work.multiply(g, c)) if name == "fresnelc" else \
            scale(work.add(work.multiply(f, c), work.multiply(g, s)), -1)
        return work.add(work.number(Num(1) / 2), waves)
    if name in ("gamma", "loggamma", "digamma"):
        if side < 0:
            raise _TooHard(f"{name} has poles all the way to minus infinity")
        if name == "gamma":
            return work.exp(_at_infinity(work, "loggamma", a))
        if name == "digamma":
            tail = in_squares(lambda k: -_bernoulli(2 * k) / (2 * k) if k else Num(0), inverse)
            return work.add(work.add(work.ln(a), scale(inverse, -Num(1) / 2)), tail)
        tail = work.multiply(inverse, in_squares(lambda k: _bernoulli(2 * k + 2) / ((2 * k + 1) * (2 * k + 2)), inverse))
        first = work.multiply(work.subtract(a, work.number(Num(1) / 2)), work.ln(a))
        return work.add(work.add(work.subtract(first, a), work.number(ln(2 * pi) / 2)), tail)
    if name in ("zeta", "dirichlet_eta") and side > 0:
        out = one
        for n in range(2, work.most + 3):                    # n**-a
            sign = -1 if name == "dirichlet_eta" and n % 2 == 0 else 1
            out = work.add(out, scale(work.exp(scale(a, -ln(Num(n)))), sign))
        following = work.exp(scale(a, -ln(Num(work.most + 3)))).top()
        return work.collect(out.terms, _largest(out.cut, following))
    if name == "lambertw" and side > 0:
        first = work.ln(a)
        out = work.subtract(first, work.ln(first))
        for _ in range(work.most + 3):                       # w = ln(a) - ln(w), one term better each time
            new = work.subtract(first, work.ln(out))
            if [t[:2] for t in new.terms] == [t[:2] for t in out.terms] and \
                    all(abs(s[2] - t[2]) <= abs(s[2]) * _tiny() for s, t in zip(new.terms, out.terms)):
                break
            out = new
        # what the two last steps agree on is right
        good = 0
        while good < min(len(new.terms), len(out.terms)) and new.terms[good][:2] == out.terms[good][:2] \
                and abs(new.terms[good][2] - out.terms[good][2]) <= abs(new.terms[good][2]) * _tiny():
            good += 1
        return work.collect(new.terms[:good], new.terms[good][:2] if good < len(new.terms) else new.cut)
    raise _TooHard(f"there is no series for {name} here")


def _near_a_pole(work, name, c, d):
    """A special function at c + d, where c is a pole or has a logarithm. None if it has neither."""
    whole = c.is_real() and c.is_integer()
    if name in ("gamma", "loggamma", "digamma") and whole and c <= 0:
        n = int(-c)
        factors = [work.add(work.number(c + j), d) for j in range(n + 1)]
        above = _finite(work, name, Num(1), d)                # the function n + 1 places to the right
        if name == "digamma":
            for f in factors:
                above = work.subtract(above, work.inverse(f))
            return above
        if name == "loggamma":
            for f in factors:
                above = work.subtract(above, work.ln(f))
            return above
        for f in factors:
            above = work.divide(above, f)
        return above
    if name == "zeta" and c == 1:
        stieltjes, known = LIBRARY["stieltjes"], []

        def coefficient(k):
            while len(known) <= k:
                j = len(known)
                known.append(Num(stieltjes(j)) * (-1) ** j / LIBRARY["factorial"](j))
            return known[k]
        return work.add(work.inverse(d), work.series(coefficient, d))
    if name in ("e1", "ei", "ci", "chi") and c == 0:
        factorial = LIBRARY["factorial"]
        even = name in ("ci", "chi")

        def coefficient(k):
            if not k or even and k % 2:
                return Num(0)
            sign = {"e1": (-1) ** (k + 1), "ei": 1, "chi": 1, "ci": (-1) ** (k // 2)}[name]
            return Num(sign) / (k * factorial(k))
        sign = -1 if name == "e1" else 1
        inside = _elementary(work, "abs", d) if name == "ei" else d
        first = work.scale(work.add(work.number(Num(LIBRARY["euler_gamma"]())), work.ln(inside)), Num(sign))
        return work.add(first, work.series(coefficient, d))
    if name == "li" and c == 1:
        return _special(work, "ei", work.ln(work.add(work.number(c), d)))
    if name == "li" and c == 0:
        return _special(work, "ei", work.ln(d))
    return None


def _finite(work, name, c, d):
    """A special function at c + d by its Taylor series."""
    from ..calculus.taylor_series import _coefficients
    try:
        known = _coefficients(LIBRARY[name], c, work.most + 3)
    except (ArithmeticError, TypeError):
        raise _TooHard(f"{name} has no series there") from None
    return work.series(lambda k: known[k], d)


def _special(work, name, a):
    near = work.around(a, name)
    if near is None:
        return _at_infinity(work, name, a)
    out = _near_a_pole(work, name, *near)
    return _finite(work, name, *near) if out is None else out


# ---------------------------------------------------------------------------
# A formula as such a sum
# ---------------------------------------------------------------------------

def _depends(t, memo):
    if id(t) not in memo:
        memo[id(t)] = t, t.op == "x" or any(_depends(a, memo) for a in t.args if isinstance(a, Expr))
    return memo[id(t)][1]


def _expand(work, t, x, memo, inside):
    """The formula t with the sum x in place of its variable."""
    if id(t) in memo:
        return memo[id(t)][1]
    from ..core.expressions import _evaluate
    op, args = t.op, t.args

    def of(part):
        return _expand(work, part, x, memo, inside)
    if op == "x":
        out = x[args[0]] if isinstance(x, list) else x
    elif not _depends(t, inside):
        out = work.number(Num(_evaluate(_exact_constants(t), [], {})))
    elif op == "neg":
        out = work.scale(of(args[0]), Num(-1))
    elif op == "root":
        out = work.power(of(args[0]), _Q(1, int(args[1])))
    elif op == "f":
        name, a = args[0], args[1]
        if name == "ln":
            out = _log(work, a, of, inside)
        else:
            out = _elementary(work, name, of(a))
            if out is None:
                out = _special(work, name, of(a))
    elif op in ("+", "-"):
        out = work.add(of(args[0]), of(args[1])) if op == "+" else work.subtract(of(args[0]), of(args[1]))
    elif op == "*":
        out = work.multiply(of(args[0]), of(args[1]))
    elif op == "/":
        out = work.divide(of(args[0]), of(args[1]))
    elif op == "**":
        q = None
        if not _depends(args[1], inside):
            v = Num(_evaluate(_exact_constants(args[1]), [], {}))
            q = _fraction(v) if v.is_real() else None
        out = work.power(of(args[0]), q) if q is not None else work.exp(work.multiply(of(args[1]), _log(work, args[0], of, inside)))
    else:
        raise _TooHard(f"{args[0] if args else op} has no series here")
    memo[id(t)] = t, out
    return out


def _exact_constants(t):
    """0.333... with all the digits that there were is 1/3, and 1.41421... is sqrt(2)."""
    if t.op == "c":
        v = t.args[0]
        if v.is_real() and not v.is_integer():
            digits = _digits(v._re[0])
            if digits > 35:
                from .expansions import _number, _product
                out = _product(_number(v, digits - 5))
                return t if out.op == "c" or out.op == "neg" and out.args[0].op == "c" else out
        return t
    if not any(isinstance(a, Expr) for a in t.args):
        return t
    return Expr(t.op, *[_exact_constants(a) if isinstance(a, Expr) else a for a in t.args])


def _log(work, t, of, inside):
    """ln of a formula, where ln(exp(u)) is u even if exp(u) is too large for a series."""
    if t.op == "f" and t.args[0] == "exp":
        return of(t.args[1])
    if t.op == "f" and t.args[0] == "gamma" and work.around(of(t.args[1])) is None:
        return _at_infinity(work, "loggamma", of(t.args[1]))
    if t.op in ("*", "/") and any(a.op in ("f", "**", "*", "/") for a in t.args):
        try:
            return work.ln(of(t))
        except _TooHard:
            pair = [_log(work, a, of, inside) for a in t.args]
            return work.add(*pair) if t.op == "*" else work.subtract(*pair)
    if t.op == "**" and (_depends(t.args[1], inside) or _depends(t.args[0], inside)):
        try:
            return work.ln(of(t))
        except _TooHard:
            return work.multiply(of(t.args[1]), _log(work, t.args[0], of, inside))
    return work.ln(of(t))
