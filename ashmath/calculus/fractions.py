"""Exact polynomials and fractions of polynomials, for antiderivatives and transforms."""

from itertools import combinations

from ..core.num import Num
from ..core.expressions import Expr, _call, _evaluate, _is_c, _K, _simplify, _terms
from ..core.polynomial import _Q
from ..core.precision import _fraction_near
from .roots import polyroots

__all__ = []


# ---------------------------------------------------------------------------
# A polynomial is a list of coefficients, lowest power first, with no zeros at
# the end ([] is 0). The coefficients are exact: fractions (_Q), or numbers
# like 1 + 2*sqrt(3) (_Ext). All those of one polynomial are of the same kind.
# ---------------------------------------------------------------------------

class _NoFormula(Exception):
    """This way of finding a formula doesn't work here."""


class _Ext:
    """a + b*r, where r*r = q isn't a square. a and b are fractions, or
    fractions of polynomials (_Ratio)."""

    __slots__ = ("a", "b", "q")

    def __init__(self, a, b, q):
        self.a, self.b, self.q = a, b, q

    def _other(self, o):
        return o if isinstance(o, _Ext) else _Ext(self.a * 0 + o, self.a * 0, self.q)

    def __add__(self, o):
        o = self._other(o)
        return _Ext(self.a + o.a, self.b + o.b, self.q)

    def __neg__(self):
        return _Ext(-self.a, -self.b, self.q)

    def __sub__(self, o):
        return self + (-self._other(o))

    def __mul__(self, o):
        o = self._other(o)
        return _Ext(self.a * o.a + self.b * o.b * self.q, self.a * o.b + self.b * o.a, self.q)

    def __truediv__(self, o):
        o = self._other(o)
        size = o.a * o.a - o.b * o.b * self.q
        top = self * o.conjugate()
        return _Ext(top.a / size, top.b / size, self.q)

    def __eq__(self, o):
        return not self - o

    def __bool__(self):
        return bool(self.a) or bool(self.b)

    def conjugate(self):
        return _Ext(self.a, -self.b, self.q)


def _trim(p):
    while p and not p[-1]:
        p = p[:-1]
    return p


def _poly_add(a, b):
    if len(a) < len(b):
        a, b = b, a
    return _trim([c + b[i] if i < len(b) else c for i, c in enumerate(a)])


def _poly_scale(a, c):
    return _trim([x * c for x in a])


def _poly_mul(a, b):
    if not a or not b:
        return []
    out = [a[0] * 0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] = out[i + j] + x * y
    return _trim(out)


def _poly_power(a, n):
    out = [a[-1] / a[-1]]
    for _ in range(n):
        out = _poly_mul(out, a)
    return out


def _poly_divmod(a, b):
    """(quotient, remainder)."""
    if not b:
        raise ZeroDivisionError("division by zero")
    a, quotient = list(a), []
    while len(a) >= len(b):
        c = a[-1] / b[-1]
        quotient.append(c)
        shift = len(a) - len(b)
        for i, y in enumerate(b[:-1]):
            a[shift + i] = a[shift + i] - c * y
        a.pop()
    return _trim(quotient[::-1]), _trim(a)


def _monic(p):
    return [c / p[-1] for c in p]


def _poly_gcd(a, b):
    while b:
        a, b = b, _poly_divmod(a, b)[1]
    return _monic(a)


def _poly_slope(p):
    return _trim([c * k for k, c in enumerate(p)][1:])


def _poly_inverse(a, m):
    """b with a*b = 1 up to multiples of m."""
    old, new = (m, []), (_poly_divmod(a, m)[1], [m[-1] / m[-1]])
    while len(new[0]) > 1:
        q, r = _poly_divmod(old[0], new[0])
        old, new = new, (r, _poly_add(old[1], _poly_scale(_poly_mul(q, new[1]), -1)))
    return _poly_divmod(_poly_scale(new[1], new[0][0] / new[0][0] / new[0][0]), m)[1]


class _Ratio:
    """A fraction of two polynomials in lowest terms."""

    __slots__ = ("n", "d")

    def __init__(self, n, d, reduced=False):
        if not d:
            raise ZeroDivisionError("division by zero")
        if not reduced:
            if not n:
                d = [d[-1] / d[-1]]
            elif len(d) > 1:
                g = _poly_gcd(n, d)
                if len(g) > 1:
                    n, d = _poly_divmod(n, g)[0], _poly_divmod(d, g)[0]
            n, d = [c / d[-1] for c in n], _monic(d)
        self.n, self.d = n, d

    def _other(self, o):
        if isinstance(o, _Ratio):
            return o
        one = self.d[-1]
        return _Ratio(_trim([one * o]), [one], True)

    def __add__(self, o):
        o = self._other(o)
        return _Ratio(_poly_add(_poly_mul(self.n, o.d), _poly_mul(o.n, self.d)),
                      _poly_mul(self.d, o.d))

    def __neg__(self):
        return _Ratio([-c for c in self.n], self.d, True)

    def __sub__(self, o):
        return self + (-self._other(o))

    def __mul__(self, o):
        o = self._other(o)
        return _Ratio(_poly_mul(self.n, o.n), _poly_mul(self.d, o.d))

    def __truediv__(self, o):
        o = self._other(o)
        return _Ratio(_poly_mul(self.n, o.d), _poly_mul(self.d, o.n))

    def __bool__(self):
        return bool(self.n)


# ---- exact constants ----

def _exact(t):
    """A constant formula as an exact fraction, or None (as for pi)."""
    if t.op == "c":
        return _Q.of(t.args[0]) if t.args[0].is_real() else None
    if t.op == "neg":
        a = _exact(t.args[0])
        return None if a is None else -a
    if t.op == "f" and t.args[0] == "Num":
        return _exact(t.args[1])
    if t.op in ("+", "-", "*", "/", "**"):
        a, b = _exact(t.args[0]), _exact(t.args[1])
        if a is None or b is None:
            return None
        if t.op == "**":
            if b.q != 1 or abs(b.p) > 200:
                return None
            power = _Q(a.p ** abs(b.p), a.q ** abs(b.p))
            return power if b.p >= 0 else 1 / power
        return {"+": lambda: a + b, "-": lambda: a - b, "*": lambda: a * b, "/": lambda: a / b}[t.op]()
    return None


def _square_part(n):
    """(k, d) with n = k*k*d and no square left in d (n may be negative)."""
    k, d, m, p = 1, 1 if n > 0 else -1, abs(n), 2
    while p * p <= m and p < 2000:
        while m % (p * p) == 0:
            m //= p * p
            k *= p
        if m % p == 0:
            m //= p
            d *= p
        p += 1
    whole = Num(m).sqrt()
    if m < 10 ** 40 and whole.is_integer():
        return k * int(whole), d
    return k, d * m


def _surd(q):
    """(k, d) with sqrt(q) = k*sqrt(d) for a fraction q, d a whole number."""
    k, d = _square_part(q.p * q.q)
    return _Q(k, q.q), d


def _written(c):
    """An exact number as a formula."""
    if isinstance(c, _Ext):
        root = _K(Num(0, 1)) if c.q == -1 else _call("sqrt", _K(c.q))
        return _written(c.a) + _written(c.b) * root
    if isinstance(c, _Q):
        return _K(c.p) / _K(c.q)
    return _K(c)


def _written_poly(p, x):
    """A polynomial as a formula in x (x is a formula too)."""
    total = _K(0)
    for k in range(len(p) - 1, -1, -1):
        c = p[k] if isinstance(p[k], Expr) else _written(p[k])
        total = total + c * x ** k
    return total


def _written_sqrt(c):
    """sqrt(c) as a formula, for a positive constant formula c."""
    q = _exact(c)
    if q is not None:
        k, d = _surd(q)
        return _written(k) * _call("sqrt", _K(d))
    s = _terms(c, {})
    if len(s) == 1:                        # sqrt(4*pi()**2) is 2*pi()
        (k, factors), = s.values()
        if k[0].is_real() and k[0] > 0 and factors:
            out = _written_sqrt(_K(k[0]) / _K(k[1]))
            for b, p in factors.values():
                if not p.is_integer() or not _positive(b):
                    return _call("sqrt", c)
                out = out * b ** int(p // 2) * (_call("sqrt", b) if p % 2 else 1)
            return out
    return _call("sqrt", c)


def _positive(c):
    v = Num(_evaluate(c, [], {}))
    return v.is_real() and v > 0


def _neat(c):
    """A constant formula, simplified. With one square root in it, like
    (1 + sqrt(5))**2, it comes out as a + b*sqrt(5)."""
    c = _simplify(c)
    if c.op in ("c", "x", "f"):
        return c
    d = []

    def atom(t):
        if t.op == "f" and t.args[0] == "sqrt" and _exact(t.args[1]) is not None:
            k, n = _surd(_exact(t.args[1]))
            if n < 2 or d and d[0] != n:
                raise _NoFormula
            d[:] = [n]
            return _Ext(_Q(0), k, n)
        q = _exact(t)
        if q is not None:
            return _Ext(q, _Q(0), d[0] if d else 2)
        if t.op in ("c", "f", "root", "pi", "e", "euler_gamma", "q"):
            raise _NoFormula
        return None
    try:
        for _ in range(2):                 # the first time finds the root
            value = _calculated(c, atom)
    except (_NoFormula, ZeroDivisionError):
        return c
    return _simplify(_written(value))


# ---- factoring ----

def _repeats(p):
    """[(factor, how often), ...]: the factors have only single roots."""
    p, out, k = _monic(p), [], 1
    g = _poly_gcd(p, _poly_slope(p))
    left = _poly_divmod(p, g)[0]
    while len(left) > 1:
        shared = _poly_gcd(left, g) if len(g) > 1 else [g[-1]]
        single = _poly_divmod(left, shared)[0]
        if len(single) > 1:
            out.append((single, k))
        left, g, k = shared, _poly_divmod(g, shared)[0], k + 1
    return out


def _product_of_roots(roots):
    """The polynomial (x - r1)*(x - r2)*..."""
    p = [Num(1)]
    for r in roots:
        p = [(p[i - 1] if i else 0) - (r * p[i] if i < len(p) else 0) for i in range(len(p) + 1)]
    return p


def _pieces(p):
    """The factors of p that have degree 1, 2 or 4 and can't be split with
    fractions. p has single roots only. _NoFormula if anything else is left."""
    if len(p) > 25:
        raise _NoFormula
    out, p = [], _monic(p)
    common = 1
    for c in p:
        common = _lcm(common, c.q)
    lead = common                          # common * p has whole coefficients
    digits = 30 + 2 * max(len(str(c.p * (common // c.q))) for c in p)
    if digits > 400:
        raise _NoFormula
    old = Num.precision
    Num.precision = digits
    try:
        roots = polyroots([Num(c.p * (common // c.q)) for c in reversed(p)])
        for size in (1, 2, 4):
            found = True
            while found and len(roots) >= size:
                found = False
                for some in combinations(range(len(roots)), size):
                    whole = [c * lead for c in _product_of_roots([roots[i] for i in some])]
                    near = [round(c.real) for c in whole]
                    if any(abs(c - n) > Num(10) ** -(digits // 2) for c, n in zip(whole, near)):
                        continue
                    factor = [_Q(int(n), lead) for n in near]
                    rest, left = _poly_divmod(p, factor)
                    if not left:
                        out.append(factor)
                        p, found = rest, True
                        roots = [r for i, r in enumerate(roots) if i not in some]
                        break
    finally:
        Num.precision = old
    if len(p) > 1:
        raise _NoFormula
    return out


def _lcm(a, b):
    return _Q(a, b).p * b


def _halves(p):
    """p, of degree 4, as two real quadratics with coefficients like 1 + sqrt(2)."""
    old = Num.precision
    Num.precision = 60
    try:
        r = polyroots([_as_num(c) for c in reversed(p)])
        for i, j, k in ((1, 2, 3), (2, 1, 3), (3, 1, 2)):
            sums, products = (r[0] + r[i], r[j] + r[k]), (r[0] * r[i], r[j] * r[k])
            d, parts = None, []
            for u, v in (sums, products):
                gap = _near((u - v) ** 2)
                middle = _near((u + v) / 2)
                if gap is None or middle is None:
                    break
                if not gap:
                    parts.append((middle, _Q(0)))
                    continue
                size, square = _surd(gap)
                if square < 2 or d not in (None, square):
                    break
                d = square
                parts.append((middle, size / 2 if u.real > v.real else -size / 2))
            if len(parts) < 2 or d is None:
                continue
            (s, ds), (m, dm) = parts
            one = [_Ext(m, dm, d), _Ext(-s, -ds, d), _Ext(_Q(1), _Q(0), d)]
            two = [c.conjugate() for c in one]
            if not _poly_add(_poly_mul(one, two), [_Ext(-c, _Q(0), d) for c in p]):
                return one, two
    finally:
        Num.precision = old
    raise _NoFormula


def _as_num(c):
    return Num(c.p) / c.q


def _near(x):
    """A real number as the simple fraction it is equal to, or None."""
    if abs(x.imag) > Num(10) ** -40:
        return None
    if abs(x) < Num(10) ** -40:
        return _Q(0)
    found = _fraction_near(x.real, 40)
    return None if found is None else _Q(*found)


def _partial_fractions(n, d):
    """n/d as (polynomial, [(top, factor, power), ...]): the fraction is the
    polynomial plus the sum of top/factor**power. Factors have degree 1 or 2."""
    whole, n = _poly_divmod(n, d)
    parts = []
    n = [c / d[-1] for c in n]
    d = _monic(d)
    if not n:
        return whole, parts
    for single, power in _repeats(d):
        for f in _pieces(single):
            block = _poly_power(f, power)
            others = _poly_divmod(d, block)[0]
            top = _poly_divmod(_poly_mul(n, _poly_inverse(others, block)), block)[1] \
                if len(others) > 1 else n
            for k in range(power, 0, -1):
                top, digit = _poly_divmod(top, f)
                if not digit:
                    continue
                if len(f) < 5:
                    parts.append((digit, f, k))
                    continue
                if power > 1:
                    raise _NoFormula
                one, two = _halves(f)
                lifted = [_Ext(c, _Q(0), one[0].q) for c in digit]
                for a, b in ((one, two), (two, one)):
                    parts.append((_poly_divmod(_poly_mul(lifted, _poly_inverse(b, a)), a)[1], a, 1))
    return whole, parts


# ---- from formulas to polynomials ----

def _is_free(t):
    """Is there no variable in the formula t?"""
    if t.op == "x":
        return False
    return all(not isinstance(a, Expr) or _is_free(a) for a in t.args)


def _whole_power(t):
    """n if t is the constant whole number n, else None."""
    return int(t.args[0]) if _is_c(t) and t.args[0].is_real() and t.args[0].is_integer() else None


def _calculated(t, atom):
    """The formula t worked out in another kind of number. atom(t) gives the
    value of a piece that isn't + - * / or a whole power; it may give None or
    raise _NoFormula. Constants go through atom as well."""
    value = atom(t)
    if value is not None:
        return value
    op, args = t.op, t.args
    if op == "neg":
        return -_calculated(args[0], atom)
    if op == "**":
        n = _whole_power(args[1])
        if n is None or abs(n) > 60:
            raise _NoFormula
        base = _calculated(args[0], atom)
        out = base
        for _ in range(abs(n) - 1):
            out = out * base
        return out if n > 0 else (out / out) / out
    if op not in ("+", "-", "*", "/"):
        raise _NoFormula
    a, b = _calculated(args[0], atom), _calculated(args[1], atom)
    return a + b if op == "+" else a - b if op == "-" else a * b if op == "*" else a / b


def _as_ratio(t, imaginary=False):
    """The formula t in one variable as a _Ratio. _NoFormula if it isn't one
    with exact coefficients. imaginary=True lets them hold I."""
    def lift(c):
        return _Ext(c, _Q(0), -1) if imaginary else c

    def atom(t):
        if t.op == "x":
            return _Ratio([lift(_Q(0)), lift(_Q(1))], [lift(_Q(1))], True)
        if _is_free(t):
            c = _exact(t)
            if c is not None:
                c = lift(c)
            elif imaginary and t.op == "c":
                c = _Ext(_Q.of(t.args[0].real), _Q.of(t.args[0].imag), -1)
            elif imaginary and t.op in ("+", "-", "*", "/", "neg"):
                return None
            else:
                raise _NoFormula
            return _Ratio(_trim([c]), [lift(_Q(1))], True)
        return None
    try:
        return _calculated(t, atom)
    except ZeroDivisionError:
        raise _NoFormula from None


def _coefficients(t, most=60):
    """The formula t as polynomial coefficients that are constant formulas,
    lowest power first (they may hold pi or sqrt(2)), or None."""
    if _is_free(t):
        return [] if _is_c(t, 0) else [t]
    op, args = t.op, t.args
    if op == "x":
        return [_K(0), _K(1)]
    if op not in ("neg", "+", "-", "*", "/", "**"):
        return None
    a = _coefficients(args[0], most)
    if a is None:
        return None
    if op == "neg":
        return [-c for c in a]
    if op == "/":
        return [c / args[1] for c in a] if _is_free(args[1]) else None
    if op == "**":
        n = _whole_power(args[1])
        if n is None or n < 1 or n * (len(a) - 1) > most:
            return None
        out = a
        for _ in range(n - 1):
            out = _multiplied(out, a)
        return out
    b = _coefficients(args[1], most)
    if b is None:
        return None
    if op == "*":
        return _multiplied(a, b)
    size = max(len(a), len(b))
    a, b = a + [_K(0)] * (size - len(a)), b + [_K(0)] * (size - len(b))
    out = [x + y if op == "+" else x - y for x, y in zip(a, b)]
    while out and _is_c(out[-1], 0):
        out.pop()
    return out


def _multiplied(a, b):
    out = [_K(0)] * (len(a) + len(b) - 1) if a and b else []
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] = out[i + j] + x * y
    return out
