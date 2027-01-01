"""Convolutions of pieces as formulas."""

from ..core.expressions import _build_sum, _call, _is_c, _K, _put, _REBUILD, _simplify, Expr
from ..core.num import I, Num
from ..core.precision import _round_to
from ..number_theory.combinatorics import binomial, factorial
from .distributions import _Piece, _separated
from .smoothness import _same, _variables

__all__ = []


# ---------------------------------------------------------------------------
# In one variable, a function made of powers and exponentials that begins at a is a sum of
#
#     c (x - a)**k exp(r (x - a)) for x > a.
#
# The convolution of two of these is a sum of such ones again, from partial fractions of k! j!/((s - r)**(k + 1) (s - q)**(j + 1)). What ends
# at b is one that begins at a minus one that begins at b. What only has an end on the right is turned around first.
# ---------------------------------------------------------------------------

def _key(r):
    """A rate as a key, without its last digits."""
    size = max(abs(r), Num(1))
    return str(_round_to(r, size, Num.precision - 8))


def _add(some, k, r, c):
    key = k, _key(r)
    old = some.get(key)
    some[key] = r, c if old is None else old[1] + c


def _powers(t):
    """{(k, key of r): (r, c)} for a formula that is the sum of c x**k exp(r x)."""
    from ..core.expressions import _evaluate
    if not _variables(t):
        c = Num(_evaluate(t, [], {}))
        return {(0, _key(Num(0))): (Num(0), c)} if c else {}
    op, args = t.op, t.args
    out = {}
    if op == "x":
        return {(1, _key(Num(0))): (Num(0), Num(1))}
    if op == "neg":
        return {key: (r, -c) for key, (r, c) in _powers(args[0]).items()}
    if op in "+-":
        for part, sign in ((args[0], 1), (args[1], 1 if op == "+" else -1)):
            for (k, _), (r, c) in _powers(part).items():
                _add(out, k, r, sign * c)
        return out
    if op == "*":
        return _multiplied(_powers(args[0]), _powers(args[1]))
    if op == "/" and not _variables(args[1]):
        c = Num(_evaluate(args[1], [], {}))
        return {key: (r, v / c) for key, (r, v) in _powers(args[0]).items()}
    if op == "/" and args[1].op == "f" and args[1].args[0] == "exp":
        return _multiplied(_powers(args[0]), _powers(_call("exp", -args[1].args[1])))
    if op == "**":
        if _is_c(args[1]) and args[1].args[0].is_integer() and 0 <= args[1].args[0] <= 60:
            out = _powers(_K(1))
            base = _powers(args[0])
            for _ in range(int(args[1].args[0])):
                out = _multiplied(out, base)
            return out
        if not _variables(args[0]):               # 2**x
            return _powers(_call("exp", args[1] * _call("ln", args[0])))
    if op == "f" and args[0] in ("exp", "cos", "sin", "cosh", "sinh"):
        line = _powers(args[1])
        if all(not r and k <= 1 for (k, _), (r, _) in line.items()):
            m = line.get((1, _key(Num(0))), (0, Num(0)))[1]
            n = line.get((0, _key(Num(0))), (0, Num(0)))[1]
            name = args[0]
            turn = I if name in ("cos", "sin") else Num(1)
            if name == "exp":
                _add(out, 0, m, n.exp())
            else:
                half = Num(1) / 2 if name in ("cos", "cosh") else 1 / (2 * turn)
                _add(out, 0, turn * m, (turn * n).exp() * half)
                _add(out, 0, -turn * m, (-turn * n).exp() * half * (1 if name in ("cos", "cosh") else -1))
            return out
    raise ValueError("a convolution as a formula needs functions made of powers, exp, sin and cos. "
                     "With a test function, T.convolve(phi) always works")


def _multiplied(some, others):
    out = {}
    for (k, _), (r, c) in some.items():
        for (j, _), (q, d) in others.items():
            _add(out, k + j, r + q, c * d)
    return out


def _around(some, a):
    """The same as a list of (k, r, c), with powers of x - a in place of x."""
    out = {}
    for (k, _), (r, c) in some.items():
        c = c * (r * a).exp() if a and r else c
        for j in range(k + 1):
            if a or j == k:
                _add(out, j, r, c * binomial(k, j) * (a**(k - j) if k > j else 1))
    return [(k, r, c) for (k, _), (r, c) in out.items() if c]


def _begins(t, low, high):
    """[(a, k, r, c)] for the function t between low and high."""
    some = _powers(t)
    out = [(low, k, r, c) for k, r, c in _around(some, low)]
    if high is not None:
        out += [(high, k, r, -c) for k, r, c in _around(some, high)]
    return out


def _of_two(k, r, j, q):
    """x**k exp(r x) * x**j exp(q x), both from 0 on, as a list of (power, rate, number)."""
    if _key(r) == _key(q):
        return [(k + j + 1, r, Num(factorial(k) * factorial(j)) / factorial(k + j + 1))]
    out, whole = [], Num(factorial(k) * factorial(j))
    for (n, a), (m, b) in (((k, r), (j, q)), ((j, q), (k, r))):
        for i in range(n + 1):
            out.append((n - i, a, whole * (-1)**i * binomial(m + i, i) / (a - b)**(m + 1 + i) / factorial(n - i)))
    return out


def _written_back(some, digits):
    """The formula for the sum of c x**k exp(r x)."""
    from ..transforms.fourier_series import _written
    x, parts, done = Expr("x", 0), [], set()
    size = max((abs(c) for _, c in some.values()), default=Num(0))
    tiny = size * Num(10)**(12 - Num.precision)

    def number(v):
        show = digits + 8
        return _written(v, digits, show) if v.is_real() else _written(v.real, digits, show) + _written(v.imag, digits, show) * _K(I)

    def add(c, k, wave):
        if abs(c.imag) <= tiny:
            c = c.real
        if abs(c) > tiny:
            parts.append(number(c) * x**k * wave)
    for (k, key), (r, c) in sorted(some.items(), key=lambda t: (-t[0][0], t[0][1])):
        if (k, key) in done:
            continue
        up = _call("exp", number(r.real) * x) if abs(r.real) > Num(10)**(12 - Num.precision) else _K(1)
        w = r.imag
        if abs(w) <= Num(10)**(12 - Num.precision):
            add(c, k, up)
            continue
        other = k, _key(r.conjugate())            # exp(i w x) and exp(-i w x) together
        d = some.get(other, (None, Num(0)))[1]
        done |= {(k, key), other}
        if w < 0:
            c, d, w = d, c, -w
        add(c + d, k, up * _call("cos", number(w) * x))
        add(I * (c - d), k, up * _call("sin", number(w) * x))
    return _simplify(_build_sum(parts)) if parts else _K(0)


def _line(p, q):
    """The convolution of two factors in one variable: (formula, low, high, None) or (number formula, None, None, (a, k)).
    A factor is (formula in x, low, high, spike)."""
    (f, a, b, s), (g, c, d, t) = p, q
    if s is None and t is not None:
        return _line(q, p)
    x = Expr("x", 0)
    if s is not None:
        place, k = s
        if t is not None:
            return [(f * g, None, None, (place + t[0], k + t[1]))]
        if k:                                      # the slopes are worked out by the pieces themselves
            raise ValueError
        return [(f * _put(g, [x - _K(place)], {}) if place else f * g, None if c is None else c + place, None if d is None else d + place, None)]
    if a is None and b is None:                    # cut what goes both ways
        return _line((f, Num(0), None, None), q) + _line((f, None, Num(0), None), q)
    if c is None and d is None:
        return _line(q, p)
    if a is None and d is None or b is None and c is None:
        return _two_sided(p, q) if d is not None else _two_sided(q, p)
    if a is None or c is None:
        def turned(f, low, high):
            return _put(f, [-x], {}), -high, None if low is None else -low, None
        return [(_turned_back(h), None if high is None else -high, None if low is None else -low, None)
                for h, low, high, _ in _line(turned(f, a, b), turned(g, c, d))]
    old = Num.precision
    Num.precision = old + 15
    try:
        found = []                                 # [place, {(k, r): number}] around that place
        for u, k, r, v in _begins(f, a, b):
            for w, j, q, y in _begins(g, c, d):
                place = u + w
                here = next((s for s in found if _same(s[0], place)), None)
                if here is None:
                    here = [place, {}]
                    found.append(here)
                for m, z, n in _of_two(k, r, j, q):
                    _add(here[1], m, z, n * v * y)
        found.sort(key=lambda t: t[0])
        out, total = [], {}
        for i, (place, some) in enumerate(found):
            for (k, _), (r, v) in _moved(some, place).items():
                _add(total, k, r, v)
            size = max((abs(v) for _, v in total.values()), default=Num(0))
            kept = {key: (r, v) for key, (r, v) in total.items() if abs(v) > size * Num(10)**(15 - Num.precision)}
            high = found[i + 1][0] if i + 1 < len(found) else None
            if high is None and b is not None and d is not None:
                break                              # after the end of both there is nothing
            if kept:
                out.append((_written_back(kept, old - 8), place + 0, high, None))
    finally:
        Num.precision = old
    return [(f, None if low is None else low + 0, None if high is None else high + 0, s) for f, low, high, s in out]


def _turned_back(f):
    """f(-x), with cos(x) for cos(-x) and -sin(x) for sin(-x)."""
    x = Expr("x", 0)

    def tidy(t):
        if t.op == "f" and t.args[0] in ("cos", "sin"):
            u = _simplify(_put(t.args[1], [-x], {}))
            if u.op == "neg":
                return _call("cos", u.args[0]) if t.args[0] == "cos" else -_call("sin", u.args[0])
            return _call(t.args[0], u)
        if t.op == "x":
            return -x
        if not any(isinstance(a, Expr) for a in t.args):
            return t
        args = [tidy(a) if isinstance(a, Expr) else a for a in t.args]
        return _call(*args) if t.op == "f" else _REBUILD[t.op](*args)
    return _simplify(tidy(f))


def _two_sided(p, q):
    """p begins somewhere and q ends somewhere, and neither has another end. Both must die away fast enough together. In the terms of _of_two,
    the pole of q now belongs to what lies on the left."""
    (f, a, _, _), (g, _, d, _) = p, q
    old = Num.precision
    Num.precision = old + 15
    try:
        right, left = {}, {}
        for k, r, u in _around(_powers(f), a):
            for j, s, v in _around(_powers(g), d):
                if not (s - r).real > Num(10)**(20 - Num.precision):
                    raise ValueError("this convolution has no finite value: one of the two must be bounded, both must end on the same side, "
                                     "or both must die away")
                for m, z, n in _of_two(k, r, j, s):
                    if _key(z) == _key(r):
                        _add(right, m, z, -n * u * v)
                    else:
                        _add(left, m, z, n * u * v)
        place, out = a + d, []
        for some, low, high in ((right, place, None), (left, None, place)):
            out.append((_written_back(_moved(some, place), old - 8), None if low is None else low + 0, None if high is None else high + 0, None))
    finally:
        Num.precision = old
    return [(f, None if low is None else low + 0, None if high is None else high + 0, s) for f, low, high, s in out]


def _moved(some, place):
    """Powers of x in place of x - place."""
    total = {}
    for (k, _), (r, v) in some.items():
        v = v * (-r * place).exp() if r and place else v
        for j in range(k + 1):
            if place or j == k:
                _add(total, j, r, v * binomial(k, j) * ((-place)**(k - j) if k > j else 1))
    return total


def _convolution(p, q):
    """The convolution of two pieces, as a list of pieces."""
    from .distributions import _split
    if not (any(p.lazy) or any(q.lazy)):          # exp(-abs(x)) has two halves
        some, others = _split(p), _split(q)
        if len(some) > 1 or len(others) > 1:
            return [t for u in some for v in others for t in _convolution(u, v)]
    n, x = len(p.box), Expr("x", 0)
    everything = set(range(n))
    parts = _separated(p.f, everything), _separated(q.f, everything)
    if None in parts:
        raise ValueError("in several variables, a convolution as a formula needs products of functions of one variable")
    # the derivatives of spikes wait until the end
    lazy = tuple(a + b for a, b in zip(p.lazy, q.lazy))
    after = tuple(sum(s.spikes[j][1] for s in (p, q) if j in s.spikes) for j in range(n))
    out = []
    for some in parts[0]:
        for other in parts[1]:
            terms = [(some.get(None, _K(1)) * other.get(None, _K(1)), [], {})]
            for j in range(n):
                factors = []
                for piece, d in ((p, some), (q, other)):
                    f = _put(d.get(j, _K(1)), [x] * n, {})
                    factors.append((f, *piece.box[j], (piece.spikes[j][0], 0) if j in piece.spikes else None))
                if any(lazy) and all(f[3] is None for f in factors) and (p.lazy[j] or q.lazy[j]):
                    raise ValueError("a convolution as a formula needs functions made of powers, exp, sin and cos")
                new = []
                for f, box, spikes in terms:
                    for g, low, high, s in _line(*factors):
                        g = _put(g, [Expr("x", j)], {})
                        new.append((f * g, box + [(low, high)], {**spikes, j: s} if s is not None else spikes))
                terms = new
            out += [_Piece(_simplify(f), box, spikes, lazy) for f, box, spikes in terms]
    from .distributions import _slopes, _tidied
    for j in range(n):
        for _ in range(after[j]):
            out = _tidied([t for piece in out for t in _slopes(piece, j)])
    return out
