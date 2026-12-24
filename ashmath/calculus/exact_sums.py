"""Exact sums: formulas for f(1) + f(2) + ... + f(n)."""

from ..core.integers import _binomial, _product
from ..core.num import Num
from ..core.expressions import (
    Expr, _build_sum, _build_term, _call, _CantWrite, _evaluate, _Formula, _is_c, _K, _simplify,
    _terms, _trace, _unknown_names)
from ..core.polynomial import _Q
from ..core.precision import _whole_number
from .antiderivatives import _recognized
from .fractions import (
    _as_ratio, _coefficients, _exact, _Ext, _is_free, _neat, _NoFormula, _partial_fractions, _poly_add,
    _poly_divmod, _poly_gcd, _poly_mul, _poly_scale, _Ratio, _trim, _whole_power, _written)
from .waves import _is_zero

__all__ = ["antidifference", "exact_sum"]


# ---------------------------------------------------------------------------
# f is split into parts, each a product of
#     a constant formula  (c),
#     a fraction of polynomials in k, with fractions as coefficients  (r),
#     g**k for a fraction g,
#     base**(a*k + d) for other bases, such as pi or e  (powers),
#     cos(a*k + b) or sin(a*k + b)  (wave),
#     gamma(a*k + b)**p with a whole number a, which is how factorials are written  (gammas),
#     digamma(k + b), loggamma(k + b) or ln(k + b)  (special).
# Parts that differ only in r are added up first, as they may have no formula alone.
# Then F with F(k + 1) - F(k) = f(k) is found for each:
#
#   - fractions of polynomials: partial fractions. Those that are the same but for a whole step in k
#     cancel out, and 1/(k + b) gives digamma(k + b)
#   - with g**k and gammas: Gosper's algorithm, which finds every F that is a fraction times f
#   - with other powers, cos and sin: F has the same form, so its coefficients follow one by one
#   - with digamma: summation by parts
# ---------------------------------------------------------------------------

ONE, ZERO = _Q(1), _Q(0)
MOST = 300                  # parts, and how far apart two fractions that cancel out may be


class _Part:
    __slots__ = ("c", "r", "g", "powers", "wave", "gammas", "special")

    def __init__(self, c=None, r=None, g=ONE, powers=(), wave=None, gammas=(), special=None):
        self.c = _K(1) if c is None else c
        self.r = _Ratio([ONE], [ONE], True) if r is None else r
        self.g = g
        self.powers = dict(powers)              # {key: (base, a, d)}, with None for the base e
        self.wave = wave                        # (kind, a, b)
        self.gammas = dict(gammas)              # {(a, b): p}, with 0 < b <= 1 if a > 0
        self.special = special                  # (name, b)

    def but(self, **changes):
        """This part with something changed."""
        old = {name: getattr(self, name) for name in self.__slots__}
        old.update(changes)
        return _Part(**old)

    def times(self, q):
        return self.but(r=self.r * _Ratio([_Q.of(q)], [ONE], True))

    def key(self):
        """What is the same in parts that can be added up."""
        wave = self.wave and (self.wave[0], repr(self.wave[1].key), repr(self.wave[2].key))
        powers = sorted((k, repr(a.key), repr(d.key)) for k, (_, a, d) in self.powers.items())
        gammas = sorted((a, b.p, b.q, p) for (a, b), p in self.gammas.items())
        special = self.special and (self.special[0], self.special[1].p, self.special[1].q)
        c = sorted(repr(k) for k in _terms(self.c, {}))
        return repr((c, self.g.p, self.g.q, powers, wave, gammas, special))

    def is_fraction(self):
        """Is it only a constant times r?"""
        return self.g == 1 and not (self.powers or self.wave or self.gammas or self.special)


def _line(b, a=1):
    """a*k + b as a polynomial."""
    return _trim([_Q.of(b), _Q.of(a)])


def _moved(p, h):
    """The polynomial p(k + h)."""
    out = []
    for c in reversed(p):
        out = _poly_add(_poly_mul(out, _line(h)), [c] if c else [])
    return out


def _moved_ratio(r, h):
    return _Ratio(_moved(r.n, h), _moved(r.d, h), True)


def _at(p, x):
    total = ZERO
    for c in reversed(p):
        total = total * x + c
    return total


# ---- splitting a formula into parts ----

def _of_constant(t):
    """A constant formula as parts, with its fractions in r."""
    q = _exact(t)
    if q is not None:
        return [_Part().times(q)] if q else []
    out = []
    for (n, d), factors in _terms(t, {}).values():
        rest = _build_term((Num(1), Num(1)), factors)
        for size, unit in ((n.real, rest), (n.imag, rest * _K(Num(0, 1)))):
            if size:
                out.append(_Part(unit).times(_Q.of(size) / _Q.of(d)))
    return out


def _product_of(a, b):
    """The product of two parts, as a list of parts."""
    if a.special and b.special:
        raise _NoFormula
    powers = dict(a.powers)
    for key, (base, n, d) in b.powers.items():
        if key in powers:
            n, d = _simplify(n + powers[key][1]), _simplify(d + powers[key][2])
        powers[key] = base, n, d
    gammas = dict(a.gammas)
    for key, p in b.gammas.items():
        gammas[key] = gammas.get(key, 0) + p
    c = _simplify(a.c * b.c)
    whole = _Part(None, a.r * b.r, a.g * b.g,
                  {k: v for k, v in powers.items() if not _is_zero(v[1])}, a.wave or b.wave,
                  {k: p for k, p in gammas.items() if p}, a.special or b.special)
    both = [whole]
    if a.wave and b.wave:           # cos(u)*cos(v) = (cos(u - v) + cos(u + v))/2 and so on
        (k1, a1, b1), (k2, a2, b2) = a.wave, b.wave
        low, high = (a1 - a2, b1 - b2), (a1 + a2, b1 + b2)
        if k1 == k2:
            both = _of_wave("cos", *low) + [q.times(1 if k1 == "cos" else -1) for q in _of_wave("cos", *high)]
        else:
            both = _of_wave("sin", *high) + [q.times(1 if k1 == "sin" else -1) for q in _of_wave("sin", *low)]
        whole.wave = None
        both = [out for q in both for out in _product_of(whole.times(_Q(1, 2)), q)]
    return [out for q in both for out in _times_constant(q, c)]


def _times_constant(part, c):
    c = _neat(_simplify(c * part.c))
    whole = _of_constant(c)
    if len(whole) > 1:
        return [part.but(c=c)]
    return [part.but(c=q.c, r=part.r * q.r) for q in whole]


def _of_wave(kind, a, b):
    a, b = _simplify(a), _simplify(b)
    if _is_zero(a):
        return _of_constant(_trig(kind, b))
    sign = 1
    if a.op == "neg" or _is_c(a) and a.args[0].is_real() and a.args[0] < 0:
        a, b, sign = _simplify(-a), _simplify(-b), -1 if kind == "sin" else 1
    return [_Part(wave=(kind, a, b)).times(sign)]


def _all_products(some, others):
    if len(some) * len(others) > MOST:
        raise _NoFormula
    return _gathered([p for a in some for b in others for p in _product_of(a, b)])


def _linear(t):
    """(a, b) if t is a*k + b with constant formulas a and b."""
    p = _coefficients(t, 1)
    if p is None or len(p) != 2:
        raise _NoFormula
    return _simplify(p[1]), _simplify(p[0])


def _exact_linear(t):
    a, b = map(_exact, _linear(t))
    if a is None or b is None or not a:
        raise _NoFormula
    return a, b


def _of_power(base, a, b):
    """base**(a*k + b) as parts. None is the base e."""
    if _is_zero(a):
        return _of_constant(_call("exp", b) if base is None else base ** b)
    n, q = _exact(a), None if base is None else _exact(base)
    out = _of_constant(_call("exp", b) if base is None else base ** b)
    if q and n is not None and n.q == 1 and abs(n.p) <= 1000:
        return [p.but(g=_power(q, n.p)) for p in out]
    key = "e" if base is None else repr(base.key)
    return [p.but(powers={key: (base, a, _K(0))}) for p in out]


def _power(q, n):
    return _Q(q.p ** n, q.q ** n) if n >= 0 else _Q(q.q ** -n, q.p ** -n)


def _of_gamma(a, b, p=1):
    """gamma(a*k + b)**p as a part. For a > 0 it's written with 0 < b <= 1."""
    if a.q != 1 or abs(a.p) > 20:
        raise _NoFormula
    if a.p < 0:                                 # the fractions would have poles that cancel out
        return _Part(gammas={(a.p, b): p})
    m = -(-b.p // b.q) - 1                      # b - m is in (0, 1]
    if abs(m) > MOST:
        raise _NoFormula
    b = b - m
    extra = [ONE]
    for j in range(min(m, 0), max(m, 0)):
        extra = _poly_mul(extra, _line(b + j, a))
    part = _Part(gammas={(a.p, b): p})
    r = _Ratio(extra, [ONE], True)
    for _ in range(abs(p)):
        part.r = part.r * r if (m > 0) == (p > 0) else part.r / r
    return part


def _inverse(part):
    if part.wave or part.special:
        raise _NoFormula
    q, = _of_constant(1 / part.c)
    return _Part(q.c, q.r / part.r, 1 / part.g,
                 {k: (base, _simplify(-a), _simplify(-d)) for k, (base, a, d) in part.powers.items()},
                 None, {k: -p for k, p in part.gammas.items()})


def _parts(t):
    """The formula t as a list of parts. _NoFormula if it isn't of that form."""
    if _is_free(t):
        return _of_constant(t)
    op, args = t.op, t.args
    if op == "x":
        return [_Part(r=_Ratio(_line(0), [ONE], True))]
    if op == "neg":
        return [p.times(-1) for p in _parts(args[0])]
    if op in "+-":
        return _gathered(_parts(args[0]) + [p.times(1 if op == "+" else -1) for p in _parts(args[1])])
    if op == "*":
        return _all_products(_parts(args[0]), _parts(args[1]))
    if op == "/":
        return _all_products(_parts(args[0]), _one_over(args[1]))
    if op == "**":
        n = _whole_power(args[1])
        if n is None:
            if not _is_free(args[0]):
                raise _NoFormula
            return _of_power(args[0], *_linear(args[1]))
        if abs(n) > 60:
            raise _NoFormula
        base = _parts(args[0]) if n > 0 else _one_over(args[0])
        out = base
        for _ in range(abs(n) - 1):
            out = _all_products(out, base)
        return out
    if op == "f":
        name, u = args
        if name == "exp":
            return _of_power(None, *_linear(u))
        if name in ("cosh", "sinh"):
            up, down = _call("exp", u), _call("exp", -u)
            return _parts((up + down if name == "cosh" else up - down) / 2)
        if name in ("cos", "sin"):
            return _of_wave(name, *_linear(u))
        if name == "gamma":
            return [_of_gamma(*_exact_linear(u))]
        if name in ("ln", "digamma", "loggamma"):
            a, b = _exact_linear(u)
            if name == "ln" and a.p > 0:
                return _of_constant(_call("ln", _K(a.p) / a.q)) + [_Part(special=("ln", b / a))]
            if a == 1:
                return [_Part(special=(name, b))]
    raise _NoFormula


def _one_over(t):
    try:
        return [_Part(r=_Ratio([ONE], [ONE], True) / _as_ratio(t))]
    except _NoFormula:
        pass
    parts = _parts(t)
    if len(parts) != 1:
        raise _NoFormula
    return [_inverse(parts[0])]


def _gathered(parts):
    """The parts that differ only in r added up. digamma(k + 3) and digamma(k + 1) also differ
    only by fractions."""
    lowest = {}
    for p in parts:
        if p.special and p.special[0] != "ln":
            name, b = p.special
            lowest.setdefault((name, (b.p % b.q, b.q)), []).append(b)
    waiting, found = list(parts), {}
    while waiting:
        p = waiting.pop(0)
        if p.special and p.special[0] != "ln":
            name, b = p.special
            low = min(lowest[name, (b.p % b.q, b.q)], key=lambda v: v.p)     # they have the same q
            steps = (b - low).p
            if 0 < steps <= 50:
                for j in range(steps):
                    at = low + j
                    waiting.append(p.but(special=None, r=p.r * _Ratio([ONE], _line(at)))
                                   if name == "digamma" else p.but(special=("ln", at)))
                p = p.but(special=(name, low))
        key = p.key()
        found[key] = p.but(r=found[key].r + p.r) if key in found else p
    if len(found) > MOST:
        raise _NoFormula
    return [p for p in found.values() if p.r]


# ---- finding F ----

def _total(parts):
    """Parts of an F with F(k + 1) - F(k) = the sum of the parts."""
    out, waiting = [], _gathered(parts)
    for _ in range(50):
        if not waiting:
            return _gathered(out)
        p = waiting.pop(0)
        if p.special:
            answer, rest = _by_parts(p)
            waiting = _gathered(waiting + rest)
        elif p.is_fraction():
            answer = _of_fraction(p)
        elif p.wave:
            answer = _of_waves(p)
        elif p.powers:
            answer = _of_powers(p)
        else:
            answer = [p.but(r=p.r * _gosper(p.r, p.g, p.gammas))]
        out += answer
    raise _NoFormula


def _polynomial_of(part):
    if len(part.r.d) > 1:
        raise _NoFormula
    return part.r.n


def _poly_total(p):
    """The polynomial q with q(k + 1) - q(k) = p(k) and q(0) = 0."""
    q = [ZERO] * (len(p) + 1)
    for i in range(len(p) - 1, -1, -1):
        known = ZERO
        for j in range(i + 2, len(q)):
            known = known + q[j] * _binomial(j, i)
        q[i + 1] = (p[i] - known) / (i + 1)
    return _trim(q)


def _of_fraction(part):
    try:
        whole, pieces = _partial_fractions(part.r.n, part.r.d)
        if any(isinstance(c, _Ext) for _, factor, _ in pieces for c in factor):
            raise _NoFormula
        return _of_pieces(part, whole, pieces)
    except _NoFormula:                          # the bottom may be too hard to factor
        return [part.but(r=part.r * _gosper(part.r, ONE, {}))]


def _of_pieces(part, whole, pieces):
    total, out = _Ratio(_poly_total(whole), [ONE], True), []
    groups = []                                 # [middle, factor, power, [(steps, top), ...]]
    for top, factor, power in pieces:
        middle = factor[-2] / (len(factor) - 1)
        for g in groups:
            steps = middle - g[0]
            if g[2] == power and steps.q == 1 and _moved(g[1], steps) == factor:
                g[3].append((steps.p, top))
                break
        else:
            groups.append([middle, factor, power, [(0, top)]])
    for _, factor, power, found in groups:
        first = min(steps for steps, _ in found)
        factor = _moved(factor, first)
        left = []
        for steps, top in found:
            steps -= first
            if steps > MOST:
                raise _NoFormula
            top = _moved(top, -steps)
            left = _poly_add(left, top)
            for j in range(steps):              # u(k + steps) is u(k) and what the sum of these adds
                bottom = [ONE]
                for _ in range(power):
                    bottom = _poly_mul(bottom, _moved(factor, j))
                total = total + _Ratio(_moved(top, j), bottom)
        if left:
            if len(factor) > 2 or power > 1:
                raise _NoFormula
            out.append(_Part(part.c, special=("digamma", factor[0])).times(left[0]))
    return [part.but(r=total)] + out


def _by_parts(part):
    """For a polynomial times digamma(k + b), or a constant times ln(k + b)."""
    if not part.but(special=None).is_fraction():
        raise _NoFormula
    p, (name, b) = _polynomial_of(part), part.special
    if name == "ln" and len(p) == 1:
        return [part.but(special=("loggamma", b))], []
    if name != "digamma":
        raise _NoFormula
    q = _poly_total(p)
    q = _poly_add(q, _trim([-_at(q, 1 - b)]))    # then q(k + 1) is a multiple of k + b
    rest = _Ratio(_poly_scale(_moved(q, 1), -1), _line(b))
    return [part.but(r=_Ratio(q, [ONE], True))], [part.but(special=None, r=rest)]


def _gosper(r, g, gammas):
    """The fraction u of polynomials for which F = u*f, where f = r * g**k * gammas."""
    if len(r.n) + len(r.d) > 60:
        raise _NoFormula
    top, bottom = [g], [ONE]                    # of f(k + 1)/f(k)
    for (a, b), power in gammas.items():
        step = [ONE]
        for j in range(abs(a)):
            step = _poly_mul(step, _line(b + (j if a > 0 else -1 - j), a))
        for _ in range(abs(power)):
            if (a > 0) == (power > 0):
                top = _poly_mul(top, step)
            else:
                bottom = _poly_mul(bottom, step)
    ratio = _Ratio(top, bottom) * _moved_ratio(r, 1) / r
    a, b, c = ratio.n, ratio.d, [ONE]
    for h in range(MOST // 3):                  # f(k+1)/f(k) = a(k)/b(k) * c(k+1)/c(k)
        if len(a) < 2 or len(b) < 2:
            break
        s = _poly_gcd(a, _moved(b, h))
        if len(s) > 1:
            a = _poly_divmod(a, s)[0]
            b = _poly_divmod(b, _moved(s, -h))[0]
            for j in range(1, h + 1):
                c = _poly_mul(c, _moved(s, -j))
    b = _moved(b, -1)
    x = _solution(a, b, c)
    return _Ratio(_poly_mul(b, x), c)


def _solution(a, b, c):
    """A polynomial x with a(k)*x(k + 1) - b(k)*x(k) = c(k)."""
    size = max(len(a), len(b))
    degree = len(c) - size
    if len(a) == len(b) and a[-1] == b[-1]:
        degree += 1
        if size > 1:
            other = (b[-2] - a[-2]) / a[-1]
            if other.q == 1:
                degree = max(degree, other.p)
    if not 0 <= degree <= 60:
        raise _NoFormula
    columns = []
    for i in range(degree + 1):
        power = [ZERO] * i + [ONE]
        columns.append(_poly_add(_poly_mul(a, _moved(power, 1)), _poly_scale(_poly_mul(b, power), -1)))
    height = max([len(c)] + [len(v) for v in columns])
    rows = [[v[i] if i < len(v) else ZERO for v in columns + [c]] for i in range(height)]
    x, done = [ZERO] * (degree + 1), []
    for j in range(degree + 1):
        pivot = next((row for row in rows if row[j]), None)
        if pivot is None:
            continue
        rows.remove(pivot)
        pivot = [v / pivot[j] for v in pivot]
        rows = [[v - row[j] * w for v, w in zip(row, pivot)] if row[j] else row for row in rows]
        done.append((j, pivot))
    if any(row[-1] for row in rows):
        raise _NoFormula
    for j, pivot in reversed(done):
        value = pivot[-1]
        for i in range(j + 1, degree + 1):
            value = value - pivot[i] * x[i]
        x[j] = value
    return _trim(x)


def _growth(part):
    """What g**k and the powers are multiplied by when k grows by 1, as a formula."""
    out = _K(part.g.p) / part.g.q
    for base, a, _ in part.powers.values():
        out = out * (_call("exp", a) if base is None else base ** a)
    return _simplify(out)


def _with_coefficients(part, coefficients):
    """The part with a polynomial that has constant formulas as coefficients."""
    out = []
    for i, c in enumerate(coefficients):
        power = _Ratio([ZERO] * i + [ONE], [ONE], True)
        out += _times_constant(part.but(r=power), c)
    return out


def _of_powers(part):
    if part.gammas:
        raise _NoFormula
    p, growth = _polynomial_of(part), _growth(part)
    less = _simplify(growth - 1)
    if _is_zero(less) or len(p) > 12:
        raise _NoFormula
    q = {}
    for i in range(len(p) - 1, -1, -1):
        later = _K(0)                           # what the higher coefficients add in q(k + 1)
        for j in q:
            later = later + _K(_binomial(j, i)) * q[j]
        q[i] = _simplify((_written(p[i]) - growth * later) / less)
    return _with_coefficients(part, [q[i] for i in range(len(p))])


def _of_waves(part):
    if part.gammas:
        raise _NoFormula
    p, (kind, a, b) = _polynomial_of(part), part.wave
    if len(p) == 1 and part.g == 1 and not part.powers:
        half = _trig("sin", _simplify(a / 2))
        if _is_zero(half):
            raise _NoFormula
        middle = _simplify(b - a / 2)
        new = part.but(wave=("sin" if kind == "cos" else "cos", a, middle))
        return _times_constant(new.times(_Q(1 if kind == "cos" else -1, 2)), 1 / half)
    if len(p) > 12:
        raise _NoFormula
    turn = _trig("cos", a), _trig("sin", a)     # F = u*cos + v*sin
    if part.powers or not any(t.op == "f" and t.args[0] in ("cos", "sin") for t in turn):
        if part.powers and len(p) > 2:          # the coefficients would be very long
            raise _NoFormula
        growth = _growth(part)
        u, v = _wave_coefficients(p, kind, _simplify(growth * turn[0]), _simplify(growth * turn[1]), _written,
                                  lambda t: _neat(_simplify(t)))
    else:
        # exactly, as x + y*sin(a) where x and y are fractions of polynomials in cos(a)
        square = _Ratio([ONE, ZERO, _Q(-1)], [ONE], True)
        none = _Ratio([], [ONE], True)
        C = _Ratio(_line(0, part.g), [ONE], True)
        S = _Ratio([part.g], [ONE], True)
        u, v = _wave_coefficients(p, kind, _Ext(C, none, square), _Ext(none, S, square),
                                  lambda q: _Ext(_Ratio(_trim([_Q.of(q)]), [ONE], True), none, square), lambda t: t)

        def written(t):
            return _ratio_formula(t.a, turn[0]) + _ratio_formula(t.b, turn[0]) * turn[1]
        u, v = [written(t) for t in u], [written(t) for t in v]
    return (_with_coefficients(part.but(wave=("cos", a, b)), u) +
            _with_coefficients(part.but(wave=("sin", a, b)), v))


def _wave_coefficients(p, kind, c, s, number, tidy):
    """The polynomials u and v, lowest power first, for which u*cos(a*k + b) + v*sin(a*k + b)
    is the sum of p times cos or sin. c and s are the growth times cos(a) and sin(a)."""
    one, zero = number(1), number(0)
    less = tidy(c - one)
    size = tidy(less * less + s * s)
    if isinstance(size, Expr) and _is_zero(size):
        raise _NoFormula
    u, v = {}, {}
    for i in range(len(p) - 1, -1, -1):
        here, later_u, later_v = number(p[i]), zero, zero
        for j in u:
            times = number(_binomial(j, i))
            later_u, later_v = later_u + times * u[j], later_v + times * v[j]
        x = tidy((here if kind == "cos" else zero) - c * later_u - s * later_v)
        y = tidy((here if kind == "sin" else zero) + s * later_u - c * later_v)
        u[i], v[i] = tidy((less * x - s * y) / size), tidy((less * y + s * x) / size)
    order = range(len(p))
    return [u[i] for i in order], [v[i] for i in order]


def _trig(kind, angle):
    """cos or sin of a constant formula, as a root if it's a multiple of pi/4 or pi/6."""
    s = _terms(_simplify(angle), {})
    if len(s) == 1:
        ((n, d), factors), = s.values()
        if n.is_real() and [(b.op, p == 1) for b, p in factors.values()] == [("pi", True)] \
                and n.is_integer() and d in (1, 2, 3, 4, 6):
            steps = int(n) * (12 // int(d)) % 24                 # in steps of pi/12
            if kind == "cos":
                steps = (steps + 6) % 24                         # cos(x) is sin(x + pi/2)
            sign, steps = (-1, steps - 12) if steps >= 12 else (1, steps)
            root = _K({0: 0, 2: 1, 3: 2, 4: 3, 6: 4}[min(steps, 12 - steps)])
            return _simplify(_call("sqrt", root) * sign / 2)
    return _call(kind, angle)


# ---- F at other places ----

def _shifted(parts, h):
    """The parts of F(k + h), for a fraction h."""
    out, step = [], _K(h.p) / h.q
    for p in parts:
        new = p.but(r=_moved_ratio(p.r, h))
        if p.powers:
            new.powers = {key: (base, a, _simplify(d + a * step)) for key, (base, a, d) in p.powers.items()}
        if p.wave:
            kind, a, b = p.wave
            new.wave = kind, a, _simplify(b + a * step)
        if p.special:
            name, b = p.special
            new.special = name, b + h
        new.gammas, some = {}, [new]
        for (a, b), power in p.gammas.items():
            some = [q for v in some for q in _product_of(v, _of_gamma(_Q(a), b + h * a, power))]
        if p.g != 1:
            if h.q == 1:
                some = [q.times(_power(p.g, h.p)) for q in some]
            else:
                some = [q for v in some for q in _times_constant(v, (_K(p.g.p) / p.g.q) ** step)]
        out += some
    return out


def _below(parts):
    """digamma(n + 2) as digamma(n + 1) + 1/(n + 1), where that leaves no new fractions."""
    out = []
    for p in parts:
        if p.special and p.special[0] == "digamma" and not _poly_divmod(p.r.n, _line(p.special[1] - 1))[1]:
            b = p.special[1] - 1
            out.append(p.but(special=("digamma", b)))
            out.append(p.but(special=None, r=p.r * _Ratio([ONE], _line(b))))
        else:
            out.append(p)
    return out


def _value(part, m):
    """The part at the whole number m, as constant parts."""
    q = _at(part.r.d, m)
    if not q:
        raise ZeroDivisionError("division by zero")
    q, c = _at(part.r.n, m) / q, part.c
    if not q:
        return []
    if part.g != 1:
        if abs(m) * len(str(abs(part.g.p) + part.g.q)) > 10 ** 5:
            c = c * (_K(part.g.p) / part.g.q) ** _K(m)
        else:
            q = q * _power(part.g, m)
    for (a, b), power in part.gammas.items():
        at = b + a * m
        if at.q == 1 and at.p <= 0 and power < 0:                     # 1/gamma is 0 there
            return []
        if at.q == 1 and 0 < at.p <= 5000:
            q = q * _power(_Q(_product(range(2, at.p))), power)
        else:
            c = c * _call("gamma", _K(at.p) / at.q) ** power
    for base, a, d in part.powers.values():
        power = _simplify(a * m + d)
        c = c * (_call("exp", power) if base is None else base ** power)
    if part.wave:
        kind, a, b = part.wave
        c = c * _trig(kind, _simplify(a * m + b))
    if part.special:
        name, at = part.special[0], part.special[1] + m
        if name == "digamma" and at.q == 1 and 0 < at.p <= 300:       # 1 + 1/2 + ... - euler_gamma()
            total = ZERO
            for j in range(1, at.p):
                total = total + _Q(1, j)
            c = c * (_K(total.p) / total.q - Expr("euler_gamma"))
        elif name == "loggamma" and at.q == 1 and 0 < at.p <= 30:
            c = c * _call("ln", _K(_product(range(2, at.p))))
        else:
            if at.p <= 0 and (at.q == 1 or name == "ln"):
                raise ValueError(f"{name} has no real value there")
            c = c * _call(name, _K(at.p) / at.q)
    return [p.times(q) for p in _of_constant(_simplify(c))]


# ---- writing it ----

def _factors(p):
    """(c, [(factor, power), ...]) with whole coefficients in the factors, for the polynomial p."""
    from ..abstract_algebra.factoring import factor_polynomial, primitive
    from ..abstract_algebra.polynomial_rings import PolynomialRing
    from ..abstract_algebra.rings import ZZ
    c, whole = primitive(tuple(p))
    if len(p) > 40:
        return _Q.of(c), [(whole, 1)] if len(whole) > 1 else []
    unit, found = factor_polynomial(PolynomialRing(ZZ, "x"), whole)
    c = _Q.of(c) * unit[0]
    for factor, power in found:
        if len(factor) == 1:
            c = c * factor[0] ** power
    return c, [(factor, power) for factor, power in found if len(factor) > 1]


def _plus(x, d):
    return x + d if d >= 0 else x - -d


def _poly_formula(p, x):
    """A polynomial with whole coefficients as a formula in x."""
    parts = []
    for i in range(len(p) - 1, -1, -1):
        if p[i]:
            term = _K(abs(p[i])) * x ** i
            parts.append(Expr("neg", term) if p[i] < 0 else term)
    return _build_sum(parts)


def _taken_out(p, number):
    """(m, d) with number = m * p**d, for p > 1: 6 * 2**x is 3 * 2**(x + 1)."""
    d = 0
    while number % p == 0:
        number, d = number // p, d + 1
    return number, d


def _ratio_formula(r, x):
    return _part_formula(_Part(r=r), x) if r else _K(0)


def _part_formula(part, x):
    """The part as a formula in x."""
    # (n + 1)*gamma(n + 1) is gamma(n + 2)
    r, gammas = part.r, []
    for (a, b), power in part.gammas.items():
        for _ in range(50 if a > 0 else 0):
            block = [ONE]
            for _ in range(abs(power)):
                block = _poly_mul(block, _line(b, a))
            rest, left = _poly_divmod(r.n if power > 0 else r.d, block)
            if left:
                break
            r = _Ratio(rest, r.d) if power > 0 else _Ratio(r.n, rest)
            b = b + 1
        gammas.append((a, b, power))
    (n, above), (d, below) = _factors(r.n), _factors(r.d)
    c = n / d
    top, bottom = abs(c.p), c.q
    p, q = part.g.p, part.g.q
    up = down = 0
    if p > 1:
        top, up = _taken_out(p, top)
        if not up:
            bottom, up = _taken_out(p, bottom)
            up = -up
    if q > 1:
        bottom, down = _taken_out(q, bottom)
        if not down:
            top, down = _taken_out(q, top)
            down = -down
    out, under = _K(top) * part.c, _K(bottom)
    if out.op == "/":
        out, under = out.args[0], under * out.args[1]
    for sort, factors in ((1, above), (-1, below)):
        for factor, power in sorted(factors, key=lambda v: (len(v[0]), abs(v[0][0]))):
            formula = _poly_formula(factor, x) ** power
            if sort > 0:
                out = Expr("*", out, formula) if not _is_c(out, 1) else formula
            else:
                under = under * formula
    if p != 1:
        out = out * _K(p) ** _plus(x, up)
    if q != 1:
        under = under * _K(q) ** _plus(x, down)
    for base, a, d in part.powers.values():
        power = _simplify(a * x + d)
        out = out * (_call("exp", power) if base is None else base ** power)
    for a, b, power in gammas:
        f = _call("gamma", _poly_formula([b.p, a], x) if b.q == 1 else _simplify(a * x + _K(b.p) / b.q))
        if power > 0:
            out = out * f ** power
        else:
            under = under * f ** -power
    if part.wave:
        kind, a, b = part.wave
        out = out * _call(kind, _simplify(a * x + b))
    if part.special:
        name, b = part.special
        out = out * _call(name, _simplify(x + _K(b.p) / b.q))
    out = out / under
    return Expr("neg", out) if c.p < 0 else out


def _formula_of(parts, x):
    """The sum of the parts as a formula in x."""
    if not parts:
        return _K(0)

    def place(p):
        if not p.is_fraction():
            return 0
        still = len(p.r.n) == 1 and len(p.r.d) == 1
        return (2 if still else 1) if _is_c(p.c) else 1
    return _build_sum([_part_formula(p, x) for p in sorted(parts, key=place)])


# ---- the functions ----

def _read(f, what):
    """(tree, variable names) of a function of one variable."""
    if not callable(f) or isinstance(f, Num):
        raise TypeError(f"{what}() needs a function, like {what}(lambda k: k**2)")
    tree, var = _trace(f)
    if tree is None:
        raise ValueError(f"this function can't be written as one formula: {_trace.why}")
    if _unknown_names([tree]):
        raise ValueError(f"{what}() can't work with unknown functions, so replace them first")
    if len(var) != 1:
        raise TypeError(f"f has {len(var)} variables, but {what}() takes a function of one")
    return tree, var


_PROBLEMS = (_NoFormula, _CantWrite, ArithmeticError, ValueError, TypeError, RecursionError)


def _found(tree, var):
    """(parts of f, parts of F) for the formula tree of f."""
    old = Num.precision
    Num.precision = max(old, 50)
    try:
        f = _parts(_recognized(tree))
        return f, _total(f)
    except _PROBLEMS:
        raise ValueError(f"couldn't find a formula for the sum of {_Formula(tree, var).text}. "
                         f"nsum(f, a, b) adds it up between two numbers.") from None
    finally:
        Num.precision = old


def _same(a, b):
    return abs(a - b) <= Num(10) ** -(Num.precision * 6 // 10) * max(abs(a), abs(b), Num(1))


def antidifference(f):
    """The indefinite sum of a function: F with F(k + 1) - F(k) = f(k), as a formula.

    Parameters
    ----------
    f : function
        A function of one variable, without if statements.

    Returns
    -------
    function
        A function whose difference is f. It prints as a formula.

    Raises
    ------
    ValueError
        If no formula is found. Many functions have none. Then nsum(f, a, b) still gives numbers.
    TypeError
        If f isn't a function of one variable.

    See Also
    --------
    exact_sum : The sum from one number to another, as a formula.
    difference : The opposite.
    antiderivative : The same for integrals.

    Notes
    -----
    f(a) + f(a + 1) + ... + f(b) is F(b + 1) - F(a), the way an integral is F(b) - F(a).

    Any constant can be added to the answer. The one left out here is not written.

    It works for sums and products of polynomials, powers like ``2**k``, factorials, cos and sin, for
    fractions of polynomials, and for polynomials times harmonic numbers. The variable is meant to be a
    whole number. A factorial comes out as gamma, where gamma(k + 1) is k!.

    For fractions of polynomials times powers and factorials it uses Gosper's algorithm. That finds
    every answer that is f times a fraction of polynomials.

    Examples
    --------
    >>> F = antidifference(lambda k: k**2)
    >>> F
    lambda k: k*(k - 1)*(2*k - 1)/6
    >>> F(11) - F(1)
    Num('385')
    >>> antidifference(lambda k: 1/k)
    lambda k: digamma(k)
    >>> antidifference(lambda k: k * factorial(k))
    lambda k: gamma(k + 1)
    """
    tree, var = _read(f, "antidifference")
    here, total = _found(tree, var)
    answer = _formula_of(total, Expr("x", 0))
    agreed = 0
    for k in (2, 3, 5, 8, 12, 17, 24, 33):
        try:
            want = Num(_evaluate(tree, [Num(k)], {}))
            have = Num(_evaluate(answer, [Num(k + 1)], {})) - Num(_evaluate(answer, [Num(k)], {}))
        except (ArithmeticError, ValueError):
            continue
        if not _same(want, have):
            agreed = 0
            break
        agreed += 1
    if not agreed:
        raise ValueError(f"couldn't find a formula for the sum of {_Formula(tree, var).text}. "
                         f"nsum(f, a, b) adds it up between two numbers.")
    return _Formula(answer, var)


def exact_sum(f, lower=1, upper=None):
    """The sum f(lower) + f(lower + 1) + ... + f(n), as a formula in n.

    Parameters
    ----------
    f : function
        A function of one variable, without if statements.
    lower : int, optional
        Where the sum starts.
    upper : int, optional
        Where it ends. If you leave it out, you get a formula for every end.

    Returns
    -------
    function or Num
        A function of n that prints as a formula, for whole numbers n of lower or more. With upper you
        get the sum itself.

    Raises
    ------
    ValueError
        If no formula is found, f has no value somewhere in the sum, or an end isn't a whole number.
    TypeError
        If f isn't a function of one variable.

    See Also
    --------
    nsum : Sums as numbers, also to infinity and without a formula.
    antidifference : The formula behind it, and what kinds of functions work.
    falling_powers : Another way to sum a polynomial.

    Notes
    -----
    With upper, nothing is added up one by one, so a sum of 10**30 terms is as quick as one of 10.
    If f has only fractions, powers and factorials, a sum that is a whole number comes out with all its
    digits.

    Examples
    --------
    >>> exact_sum(lambda k: k**2)
    lambda n: n*(n + 1)*(2*n + 1)/6
    >>> exact_sum(lambda k: 2**k, 0)
    lambda n: 2**(n + 1) - 1
    >>> exact_sum(lambda k: 1/(k*(k + 1)))
    lambda n: n/(n + 1)
    >>> exact_sum(lambda k: k**3, 1, 10**20)
    Num('25000000000000000000500000000000000000002500000000000000000000000000000000000000')

    The harmonic numbers need digamma:

    >>> exact_sum(lambda k: 1/k)
    lambda n: digamma(n + 1) + euler_gamma()
    """
    tree, var = _read(f, "exact_sum")
    lower = _whole_number(lower, "exact_sum")
    if upper is not None:
        from .series import _infinite
        if _infinite(upper):
            raise ValueError("exact_sum needs an end. nsum(f, a, inf) adds up to infinity")
        upper = _whole_number(upper, "exact_sum")
    here, total = _found(tree, var)
    old = Num.precision
    Num.precision = max(old, 50)
    try:
        for m in _whole_roots(here, lower):
            if upper is None or m <= upper:
                raise ValueError(f"f has no value at {m}, which is in the sum")
        answer = _from(lower, tree, here, total)
        formula = None if answer is None else _formula_of(answer, Expr("x", 0))
        if formula is None or not _adds_up(tree, formula, lower, upper):
            raise ValueError(f"couldn't find a formula for the sum of {_Formula(tree, var).text} from {lower}. "
                             f"nsum(f, a, b) adds it up between two numbers.")
        if upper is not None:
            result = _worked_out(answer, upper) if upper >= lower else Num(0)
    finally:
        Num.precision = old
    if upper is None:
        return _Formula(formula, ["n"])
    return result if result.is_integer() and result.is_real() else result + 0


def _whole_roots(parts, lower):
    """The whole numbers of lower or more where a bottom is 0."""
    found = set()
    for p in parts:
        if len(p.r.d) > 1:
            for factor, _ in _factors(p.r.d)[1]:
                if len(factor) == 2 and factor[1] == 1 and -factor[0] >= lower:
                    found.add(-factor[0])
    return sorted(found)


def _from(lower, tree, here, total):
    """The parts of F(n + 1) - F(lower). None if F has no value somewhere in between."""
    start, first = lower, []
    roots = _whole_roots(total, lower)
    if roots == [lower]:                        # then start one further on
        start = lower + 1
        first = [v for p in here for v in _value(p, lower)]
    elif roots:
        return None
    try:
        at_start = [v.times(-1) for p in total for v in _value(p, start)]
    except (ArithmeticError, ValueError):
        return None
    still = _K(0)
    for v in at_start + first:
        still = still + _written(v.r.n[0]) * v.c
    return _gathered(_below(_shifted(total, ONE)) + _of_constant(_simplify(still)))


def _adds_up(tree, formula, lower, upper):
    """Is the formula right for the first few sums?"""
    total = Num(0)
    for n in range(lower, lower + 8):
        if upper is not None and n > upper:
            break
        try:
            total += Num(_evaluate(tree, [Num(n)], {}))
        except (ArithmeticError, ValueError):
            raise ValueError(f"f has no value at {n}, which is in the sum") from None
        try:
            if not _same(total, Num(_evaluate(formula, [Num(n)], {}))):
                return False
        except (ArithmeticError, ValueError):
            return False
    return True


def _worked_out(parts, n):
    """The value at the whole number n, exactly if it is a fraction."""
    exact, other = ZERO, _K(0)
    for part in parts:
        for v in _value(part, n):
            if _is_c(v.c, 1):
                exact = exact + v.r.n[0]
            else:
                other = other + _K(v.r.n[0].p) / v.r.n[0].q * v.c
    whole = Num(exact.p) if exact.q == 1 else exact.num()
    return whole if _is_c(other, 0) else whole + Num(_evaluate(other, [], {}))
