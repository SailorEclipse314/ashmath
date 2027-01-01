"""Integrals over several variables to any number of digits, one inside the other.

A formula such as abs(x - y) or ln(x**2 + y**2) isn't smooth everywhere, and an integral only has many digits if it is cut there. The
places come from polynomials: what is inside of abs, ln and roots, and below a line. For the last variable, the places where such a polynomial
is 0 move with the variables before it. The integral over the last variable is then a smooth function of the one before, except where
these places meet each other or an end, or where two of them turn into none. That gives polynomials with one variable less, and so on.

The integrals themselves run in C++, see cpp/nested.cpp."""

from ..core.compiled import _steps, Formula
from ..core.expressions import _call, _evaluate, _is_c, _K, _put, _simplify, Expr
from ..core.functions import exp as _exp, ln as _ln
from ..core.num import Num
from .smoothness import _polynomial, _variables, _below, _same

__all__ = []


def _in_powers(t, k):
    """The coefficients of a polynomial of variable k, lowest first, as formulas of the others. None if it isn't one."""
    if k not in _variables(t):
        return [t]
    op, args = t.op, t.args
    if op == "x":
        return [_K(0), _K(1)]
    if op not in ("neg", "+", "-", "*", "/", "**"):
        return None
    a = _in_powers(args[0], k)
    if a is None:
        return None
    if op == "neg":
        return [-c for c in a]
    if op == "/":
        return None if k in _variables(args[1]) else [c / args[1] for c in a]
    if op == "**":
        if not _is_c(args[1]) or not args[1].args[0].is_integer() or not 0 < args[1].args[0] <= 8:
            return None
        out = a
        for _ in range(int(args[1].args[0]) - 1):
            out = _times(out, a)
        return out
    b = _in_powers(args[1], k)
    if b is None:
        return None
    if op == "*":
        return _times(a, b)
    size = max(len(a), len(b))
    a, b = a + [_K(0)] * (size - len(a)), b + [_K(0)] * (size - len(b))
    return _trimmed([x + y if op == "+" else x - y for x, y in zip(a, b)])


def _times(a, b):
    if len(a) + len(b) > 14:
        return None
    out = [_K(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            out[i + j] = out[i + j] + x * y
    return _trimmed(out)


def _trimmed(c):
    c = [_simplify(v) for v in c]
    while len(c) > 1 and _is_c(c[-1], 0):
        c.pop()
    return c


def _put_in(t, k, v):
    """The formula with v in place of variable k."""
    top = max(_variables(t) | {k})
    return _simplify(_put(t, [v if j == k else Expr("x", j) for j in range(top + 1)], {}))


def _parts(t, found):
    """The factors of a formula without powers, roots and absolute values: where it is 0, one of them is."""
    if not _variables(t):
        return found
    if t.op == "neg" or t.op == "f" and t.args[0] in ("abs", "sqrt"):
        _parts(t.args[-1], found)
    elif t.op == "**" and not _variables(t.args[1]):
        _parts(t.args[0], found)
    elif t.op in "*/" and t.op != "**":
        _parts(t.args[0], found)
        _parts(t.args[1], found)
    elif t.key not in found:
        found[t.key] = t
    return found


def _risky(t, found=None):
    """{key: formula}, where the formula t may not be smooth where one of these is 0."""
    found = {} if found is None else found
    op, args = t.op, t.args
    risky = args[1] if op == "/" or op == "f" and args[0] in ("ln", "sqrt", "abs") else \
        args[0] if op == "**" and not (_is_c(args[1]) and args[1].args[0].is_integer() and args[1].args[0] >= 0) else None
    if risky is not None:
        _parts(risky, found)
    for a in args:
        if isinstance(a, Expr):
            _risky(a, found)
    return found


def _peaks(t):
    """What is inside of exp, one list for each product in the formula. The function is only there where their sum isn't far below 0."""
    if t.op == "neg":
        return _peaks(t.args[0])
    if t.op in ("+", "-"):
        return _peaks(t.args[0]) + _peaks(t.args[1])
    if t.op == "*":
        some = [a + b for a in _peaks(t.args[0]) for b in _peaks(t.args[1])]
        return some[:20]
    if t.op == "/":
        return _peaks(t.args[0])
    return [[t.args[1]]] if t.op == "f" and t.args[0] == "exp" else [[]]


def _different(peaks, n):
    """The lists without those that have the same sum as another one."""
    from ..core.precision import _round_to
    at = [Num(3 * k * k + 7 * k + 5) / 11 for k in range(n)]
    found = {}
    for exponents in peaks:
        try:
            v = sum((Num(_evaluate(t, at, {})) for t in exponents), Num(0))
            key = str(_round_to(v, max(abs(v), Num(1)), Num.precision - 10))
        except (ArithmeticError, ValueError):
            key = len(found)
        found.setdefault(key, exponents)
    return list(found.values())


def _edges(exponents, k, last, digits):
    """Where the function gets too small to matter in the direction of variable k, whatever the variables after it are, as formulas of the
    variables before it."""
    total = _K(Num(12 * digits + 150) / 5)
    for t in exponents:
        degrees = [_in_powers(t, j) for j in range(k, last + 1)]
        if all(c and len(c) <= 3 for c in degrees):
            total = total + t
    for j in range(last, k, -1):                  # the largest value for all x_j
        c = _in_powers(_simplify(total), j)
        if c is None or len(c) == 2 or len(c) > 3:
            return []
        total = c[0] - c[1]**2 / (4 * c[2]) if len(c) == 3 else c[0]
    c = _in_powers(_simplify(total), k)
    return _roots(c) if c and 1 < len(c) <= 3 else []


def _meet(a, b):
    """The resultant of two polynomials of degree 1 or 2: 0 where they have a common zero."""
    if len(a) > len(b):
        a, b = b, a
    if len(b) == 2:
        return a[1] * b[0] - b[1] * a[0]
    if len(a) == 2:
        return b[2] * a[0]**2 - b[1] * a[0] * a[1] + b[0] * a[1]**2
    return (a[2] * b[0] - b[2] * a[0])**2 - (a[2] * b[1] - b[2] * a[1]) * (a[1] * b[0] - b[1] * a[0])


class _NotPlain(Exception):
    """This can't be worked out here."""


def _axes(risky, cells, above, peaks=(), digits=0):
    """What cpp/nested.cpp needs to know about each variable, from the polynomials and the ends of the cells: (low, high, places, breaks,
    edges, polynomials that must be above 0). cells has a list of (low, high) for each variable."""
    n = len(cells)
    levels = [{} for _ in range(n)]

    def add(t):
        for part in _parts(_simplify(t), {}).values():
            levels[max(_variables(part))].setdefault(part.key, part)
    for t in list(risky.values()) + above:
        add(t)
    out = [None] * n
    for k in range(n - 1, 0, -1):
        low, high = cells[k][0][0], cells[k][-1][1]
        places = [b for _, b in cells[k][:-1]]
        polynomials, breaks = [], []
        for t in list(levels[k].values()):
            c = _in_powers(t, k)
            if c is None or len(c) > 3:
                if c is None or _variables(t) != {k}:
                    continue                      # if this matters, the digits don't settle, and that is noticed
            if _variables(t) == {k}:
                places += [v for v in _zeros_of(t, k) if _below(low, v) and _below(v, high)]
                if len(c) > 3:
                    continue
            polynomials.append(c)
            if _variables(t) != {k}:
                breaks += _roots(c)
        places = _sorted(places)
        edges = [v for exponents in _different(peaks, n) for v in _edges(exponents, k, n - 1, digits)]
        for c in polynomials:
            add(c[-1])
            if len(c) == 3:
                add(c[1]**2 - 4 * c[2] * c[0])
            for v in [low, high] + places:
                if v is not None:
                    add(sum((a * _K(v)**i for i, a in enumerate(c[1:], 1)), c[0]))
        for i, a in enumerate(polynomials):
            for b in polynomials[i + 1:]:
                add(_meet(a, b))
        out[k] = low, high, places, breaks, edges, [t for t in above if max(_variables(t)) == k or k == n - 1 and max(_variables(t)) == 0]
    low, high = cells[0][0][0], cells[0][-1][1]
    places = [b for _, b in cells[0][:-1]]
    for t in levels[0].values():
        places += [v for v in _zeros_of(t, 0) if _below(low, v) and _below(v, high)]
    places = _sorted(places)
    if low is None and high is None and not places:
        places = [Num(0)]
    out[0] = low, high, places, [], [], above if n == 1 else []
    return out


def _roots(c):
    """Where a polynomial of degree 1 or 2 is 0, as formulas."""
    if len(c) == 2:
        return [-c[0] / c[1]]
    if _is_c(c[1], 0):
        root = _call("sqrt", -c[0] / c[2])
        return [root, -root]
    inside = _call("sqrt", c[1]**2 - 4 * c[2] * c[0])
    return [(-c[1] + inside) / (2 * c[2]), (-c[1] - inside) / (2 * c[2])]


def _center(risky, n):
    """The point a for which all polynomials of several variables are only multiplied by a number if x - a is, such as 0 for x**2 + y**2 and
    x - y. Then ln, 1/r and the like are worst there. None if there isn't one."""
    from ..core.expressions import _diff
    from ..core.matrix import Matrix, solve
    several = [t for t in risky.values() if len(_variables(t)) > 1]
    if not several:
        return None
    centers = [[Num(0)] * n]
    zero = [Num(0)] * n
    for t in several:
        slopes = [_diff(t, {}, k) for k in range(n)]
        rows = [[_simplify(_diff(v, {}, k)) for k in range(n)] for v in slopes]
        if any(_variables(v) for row in rows for v in row):
            continue
        rows = Matrix([[Num(_evaluate(v, zero, {})) for v in row] for row in rows])
        if rows.is_invertible():
            centers.append(list(solve(rows, [-Num(_evaluate(v, zero, {})) for v in slopes])))
    way = [Num(3 * k * k + 7 * k + 5) / 11 * (-1)**k for k in range(n)]
    for a in centers:
        if all(_degree(t, a, way) is not None for t in several):
            return a
    return None


def _degree(t, a, way):
    """m if t(a + s x) is s**m t(a + x), else None."""
    try:
        one, two, three = [Num(_evaluate(t, [u + s * v for u, v in zip(a, way)], {})) for s in (1, 2, 3)]
    except (ArithmeticError, ValueError):
        return None
    for m in range(1, 7):
        if all(abs(v - one * s**m) <= Num(10)**(8 - Num.precision) * abs(v) for s, v in ((2, two), (3, three))):
            return m
    return None


def _as_gaussians(tree, n):
    """A formula with exp(-w r)/r**m in it, where r**2 is a sum of functions of one variable each, with one more variable u from 0 to 1.
    Its integral over u is the formula: 1/r**m is a sum of functions exp(-v**2 r**2), which are products. None if that doesn't help.

    The integral over v from 0 to infinity of v**(m - 1) exp(-v**2 r**2) is gamma(m/2)/(2 r**m), and with m = 1 and exp(-w**2/(4 v**2))
    beside it there is exp(-w r) as well. Here v = u/sqrt(1 - u**2)."""
    from ..special.gamma_family import gamma
    from .distributions import _separated
    squares = {}

    def look(t):
        inside = t.args[1] if t.op == "f" and t.args[0] == "sqrt" or t.op == "/" else t.args[0] if t.op == "**" else None
        if inside is not None and inside.op in "+-" and len(_variables(inside)) > 1:
            squares[inside.key] = inside
        for a in t.args:
            if isinstance(a, Expr):
                look(a)
    look(tree)
    if len(squares) != 1:
        return None
    (key, square), = squares.items()

    def with_size(t, r):
        """With the variable r for the root, and below a line."""
        if t.op == "f" and t.args[0] == "sqrt" and t.args[1].key == key:
            return r
        args = [with_size(a, r) if isinstance(a, Expr) else a for a in t.args]
        if t.op == "/" and t.args[1].key == key:
            args[1] = r**2
        elif t.op == "**" and t.args[0].key == key and not (_is_c(t.args[1]) and t.args[1].args[0].is_integer() and t.args[1].args[0] > 0):
            return r**(2 * args[1])
        return Expr(t.op, *args)
    r, u = Expr("x", n), Expr("x", n)
    f = with_size(tree, r)
    points = [[Num(3 * k * k + 7 * k + 5 + i) / 11 * (-1)**k for k in range(n)] for i in range(2)]
    try:
        values = [[Num(_evaluate(f, x + [Num(v)], {})) for v in (1, 2, 3, 4)] for x in points]
        found = None
        for m in range(1, 7):
            ratio = values[0][0] / (values[0][1] * 2**m)
            if not ratio.is_real() or ratio <= 0:
                return None
            w = _ln(ratio)
            if abs(w) < Num(10)**(-Num.precision // 2):
                w = Num(0)
            if w >= 0 and (m == 1 or not w) and all(
                    abs(row[v - 1] * v**m * _exp(w * (v - 1)) - row[0]) <= Num(10)**(-Num.precision // 2) * abs(row[0])
                    for row in values for v in (2, 3, 4)):
                found = m, w
                break
        if found is None:
            return None
    except (ArithmeticError, ValueError):
        return None
    m, w = found
    rest = _put(f, [Expr("x", k) for k in range(n)] + [_K(1)], {}) * _K(_exp(w) * 2 / gamma(Num(m) / 2))
    power = -square * u**2 / (1 - u**2)
    parts = _separated(power, set(range(n))) or []
    new = rest * u**(m - 1) / (_call("sqrt", 1 - u**2)**(m + 2))
    if w:
        new = new * _call("exp", -_K(w * w / 4) * (1 - u**2) / u**2)
    for d in parts:
        if len(d) > 2 or not set(d) - {None}:
            return None
        k = next(iter(set(d) - {None}))
        new = new * _call("exp", d[k] * d.get(None, _K(1)))
    return new


def _quick(t, k, positive=False):
    """The same formula with less work for each value of variable k. It is written as a sum of x_k**m * (a polynomial of x_k) * (other functions) *
    exp(a polynomial of x_k), with one polynomial for everything that has the same other functions, and what doesn't depend on x_k worked
    out on its own. positive says that x_k is above 0."""
    from ..core.precision import _round_to
    x, n = Expr("x", k), max(_variables(t) | {k}) + 1
    places = [[Num(3 * i * i + 7 * i + 5 + j) / 11 for i in range(n)] for j in range(2)]

    def horner(c):
        out = c[-1]
        for v in c[-2::-1]:
            out = out * x + v
        return out

    def key(v):
        try:
            values = [Num(_evaluate(v, x, {})) for x in places]
            return tuple(str(_round_to(u, max(abs(u), Num(1)), Num.precision - 10)) for u in values)
        except (ArithmeticError, ValueError):
            return v.key

    def products(some, others):
        if len(some) * len(others) > 60:
            raise OverflowError
        return [(m + j, _times_in(c, d), f * g, e + h) for m, c, f, e in some for j, d, g, h in others]

    def _times_in(c, d):
        out = [_K(0)] * (len(c) + len(d) - 1)
        for i, u in enumerate(c):
            for j, v in enumerate(d):
                out[i + j] = out[i + j] + u * v
        return out

    def terms(t):
        """[(m, polynomial, other functions, exponent), ...]."""
        one, zero = _K(1), _K(0)
        c = _in_powers(t, k)
        if c is not None:
            m = 0
            while len(c) > 1 and _is_c(c[0], 0):
                c, m = c[1:], m + 1
            return [(m, c, one, zero)]
        op, args = t.op, t.args
        if op == "neg":
            return [(m, [-v for v in c], f, e) for m, c, f, e in terms(args[0])]
        if op in ("+", "-"):
            return terms(args[0]) + terms(args[1] if op == "+" else -args[1])
        if op == "*":
            return products(terms(args[0]), terms(args[1]))
        if op == "/":
            below = terms(args[1])
            if len(below) == 1:
                (m, c, f, e), = below
                new = (-m, [1 / c[0]], 1 / f, -e) if len(c) == 1 else (-m, [one], 1 / (f * horner(c)), -e)
            else:
                new = 0, [one], 1 / go(args[1]), zero
            return products(terms(args[0]), [new])
        if op == "f" and args[0] == "exp" and _in_powers(args[1], k) is not None:
            return [(0, [one], one, args[1])]
        inside = args[1] if op == "f" else args[0] if op == "**" and not _variables(args[1]) else None
        if inside is not None and (op == "**" or args[0] in ("sqrt", "ln", "abs")):
            c = _in_powers(inside, k)
            if positive and c and all(_is_c(v, 0) for v in c[:-1]):
                m, v = len(c) - 1, c[-1]
                if op == "**":
                    power = args[1].args[0] * m if _is_c(args[1]) else None
                    if power is not None and power.is_integer():
                        return [(int(power), [v**args[1]], one, zero)]
                    return [(0, [v**args[1]], x**(m * args[1]), zero)]
                if args[0] == "ln":
                    return [(0, [_K(m)], _call("ln", x), zero), (0, [_call("ln", v)], one, zero)]
                if args[0] == "abs" or m % 2 == 0:
                    return [(m if args[0] == "abs" else m // 2, [_call(args[0], v)], one, zero)]
        return [(0, [one], go(t), zero)]

    def go(t):
        """Only inside of functions."""
        if k not in _variables(t):
            return t
        c = _in_powers(t, k)
        if c is not None:
            return horner(c)
        args = [go(a) if isinstance(a, Expr) else a for a in t.args]
        if t.op == "f":
            if positive and t.args[0] == "sqrt":
                c = _in_powers(t.args[1], k)
                if c and len(c) % 2 and all(_is_c(v, 0) for v in c[:-1]):
                    return x**((len(c) - 1) // 2) * _call("sqrt", c[-1])
            return _call(*args)
        return _put(Expr(t.op, *[Expr("x", i) for i in range(len(args))]), args, {})

    try:
        found = terms(t)
    except OverflowError:
        return t
    together = {}
    for m, c, f, e in found:
        f = _simplify(f)
        name = key(f), key(e)
        if name in together:
            j, d, f, e = together[name]
            low = min(m, j)
            c, d = [_K(0)] * (m - low) + c, [_K(0)] * (j - low) + d
            size = max(len(c), len(d))
            c, d = c + [_K(0)] * (size - len(c)), d + [_K(0)] * (size - len(d))
            m, c = low, [u + v for u, v in zip(c, d)]
        together[name] = m, c, f, e
    out = None
    for m, c, f, e in together.values():
        c = [_simplify(v) for v in c]
        while len(c) > 1 and _is_c(c[-1], 0):
            c.pop()
        new = horner(c) * f
        if m:
            new = new * x**m if m > 0 else new / x**-m
        if not _is_c(e, 0):
            new = new * _call("exp", horner(_in_powers(e, k)))
        out = new if out is None else out + new
    return out


def _cones(tree, risky, cells, above, a):
    """The same integral as a sum of others: (formula, polynomials, cells, above). Where x_k - a_k is the largest of all differences, s
    is its size and the others are s times a number from -1 to 1. That number is the variable outside. Around a, everything is smooth then."""
    n = len(cells)
    s = Expr("x", n - 1)
    out = []
    for k in range(n):
        for sign in (1, -1):
            way = [Expr("x", i) for i in range(n - 1)]
            way.insert(k, _K(sign))
            x = [_simplify(_K(v) + s * u) for u, v in zip(way, a)]
            low, high = cells[k][0][0], cells[k][-1][1]
            if sign > 0 and high is not None and high <= a[k] or sign < 0 and low is not None and low >= a[k]:
                continue
            polynomials, inside = {}, [_simplify(_put(t, x, {})) for t in above]

            def note(t):
                if _variables(t):
                    polynomials.setdefault(t.key, t)
            for t in risky.values():
                if len(_variables(t)) > 1:
                    note(_simplify(_put(t, [_simplify(_K(v) + u) for u, v in zip(way, a)], {})))
                else:
                    note(_simplify(_put(t, x, {})))
            for t in inside:
                note(t)
            for j in range(n):
                ends = [cells[j][0][0]] + [b for _, b in cells[j]]
                for i, v in enumerate(ends):
                    if v is None or _same(v, a[j]) and j == k:
                        continue
                    t = _simplify(x[j] - _K(v)) if not _same(v, a[j]) else way[j]
                    note(t)
                    if i in (0, len(ends) - 1) and _variables(t):
                        inside.append(t if i == 0 else _simplify(-t))
            f = _simplify(_quick(_put(tree, x, {}), n - 1, True) * s**(n - 1))
            out.append((f, polynomials, [[(Num(-1), Num(1))]] * (n - 1) + [[(Num(0), None)]], inside))
    return out


def _zeros_of(t, k):
    from ..calculus.roots import polyroots
    c = _polynomial(t, k) or []
    while c and not c[-1]:
        c.pop()
    if len(c) < 2:
        return []
    return [r.real for r in polyroots(c[::-1]) if abs(r.imag) <= Num(10)**(-Num.precision // 3) * max(abs(r), Num(1))]


def _sorted(places):
    out = []
    for v in sorted(places):
        if not out or not _same(out[-1], v):
            out.append(v)
    return out


def _formula(t, n):
    try:
        steps, ends = _steps([_worked_out(t)])
        return Formula(steps, ends, n)
    except (KeyError, ValueError, TypeError):
        raise _NotPlain from None


def _worked_out(t):
    """The formula with numbers in place of its parts without variables."""
    if t.op == "c" or t.op == "x":
        return t
    if not _variables(t):
        return _K(Num(_evaluate(t, [], {})))
    new = [_worked_out(a) if isinstance(a, Expr) else a for a in t.args]
    return Expr(t.op, *new)


def _order(tree, n, only=None):
    """(cost, the variable for the outside, {variable: its group} for the others, the parts of the sum). With the right variable outside, the
    rest is often a sum of products, where each factor has only a few of the variables in it. None if it isn't for any."""
    from .distributions import _separated
    best = None
    for k in range(n) if only is None else [only]:
        group = {j: j for j in range(n) if j != k}
        for i in list(group):
            for j in list(group):
                if i < j and group[i] != group[j] and _separated(tree, {i, j}) is None:
                    group = {v: group[i] if g == group[j] else g for v, g in group.items()}
        if n > 2 and len(set(group.values())) == 1:
            continue
        parts = _separated(tree, group)
        if parts is not None:
            parts = _together([{g: _simplify(v) for g, v in d.items()} for d in parts])
            sizes = list(group.values())
            cost = sum(100**sizes.count(g) for d in parts for g in d if g is not None)
            if best is None or cost < best[0]:
                best = cost, k, group, parts
    return best


def _together(parts):
    """The sum of products with those added up that only differ in one factor."""
    parts, n = [dict(d) for d in parts], 0
    while n != len(parts):
        n, out = len(parts), []
        for d in parts:
            for other in out:
                names = [g for g in set(d) | set(other) if d.get(g, _K(1)).key != other.get(g, _K(1)).key]
                if len(names) <= 1:
                    g = names[0] if names else None
                    other[g] = other.get(g, _K(1)) + d.get(g, _K(1))
                    break
            else:
                out.append(d)
        parts = out
    return parts


def _nested_integral(tree, cells, digits, above=()):
    """The integral of the formula over a box, and about the integral of its absolute value. It is good to that many digits of the second. None
    if the formula has something in it that this can't do.

    cells has a list of (low, high) for each variable, one beside the other. The function is 0 where one of the polynomials above isn't
    above 0. Raises ArithmeticError if the digits don't settle."""
    if Formula is None:
        return None
    n, old = len(cells), Num.precision
    work = digits + 22
    try:
        while work < 12 * digits + 100:
            Num.precision = work + 5
            try:
                value, size, cut, sure = _tried(tree, cells, digits + 5, list(above), n, work)
            except _NotPlain:
                return None
            if not cut:
                if sure:
                    return value, size
                break
            work = work * 2
    finally:
        Num.precision = old
    raise ArithmeticError("couldn't get this integral. The test function may be too steep or too narrow, or the integral infinite")


def _measured(tree, cells, digits, above=()):
    """(the integral, how wrong it can be). It has fewer digits if all of them don't settle. None if this can't do it at all."""
    while digits >= 10:
        try:
            found = _nested_integral(tree, cells, digits, above)
            return found and (found[0], found[1] * Num(10)**-digits)
        except ArithmeticError:
            digits = digits * 2 // 3
    return None


def _inside_parts(places, box, low, high, count=200):
    """The parts of low to high where all places (formulas of x_0) are inside the box, cut where one goes through an end of it."""
    from ..calculus.roots import find_root
    from ..core.expressions import _Formula
    walls = [_Formula(t - _K(v), ["x"]) for t, ends in zip(places, box) for v in ends if v is not None]
    points = [low + (high - low) * i / count for i in range(count + 1)]
    cuts = []
    for g in walls:
        values = [g(x).real for x in points]
        cuts += [find_root(g, (a, b)) for a, b, u, v in zip(points, points[1:], values, values[1:]) if u * v < 0]
        cuts += [x for x, u in zip(points, values) if not u]
    cuts = _sorted([v for v in cuts if _below(low, v) and _below(v, high)])
    out = []
    for a, b in zip([low] + cuts, cuts + [high]):
        middle = [Num(_evaluate(t, [(a + b) / 2], {})).real for t in places]
        if all((u is None or v > u) and (w is None or v < w) for v, (u, w) in zip(middle, box)):
            out.append((a, b))
    return out


def _on_curve(tree, places, box, low, high, digits):
    """(the integral of the formula of x_0 from low to high, as far as the places are in the box, how wrong it can be). None if it can't be done."""
    found = [_measured(tree, [[ends]], digits) for ends in _inside_parts(places, box, low, high)]
    return None if None in found else (sum((v for v, _ in found), Num(0)), sum((slip for _, slip in found), Num(0)))


def _on_surface(tree, places, box, lows, highs, digits):
    """The same for two variables, to 9 digits at most."""
    from ..calculus.integrals import integral
    digits = min(digits, 9)
    if Formula is None or None in lows or None in highs:
        return None

    def at(t, s):
        return _simplify(_put(t, [_K(s), Expr("x", 0)], {}))

    def touched(s):
        return bool(_inside_parts([at(t, s) for t in places], box, lows[1], highs[1], 40))

    def along(s):
        found = _on_curve(at(tree, s), [at(t, s) for t in places], box, lows[1], highs[1], digits + 5)
        if found is None:
            raise _NotPlain
        return found[0]
    points = [lows[0] + (highs[0] - lows[0]) * i / 40 for i in range(41)]
    seen, total, slip = [touched(s) for s in points], Num(0), Num(0)
    ends = [points[0]] if seen[0] else []
    for a, b, u, v in zip(points, points[1:], seen, seen[1:]):
        if u != v:                                # where the surface goes into the box or leaves it
            for _ in range(40):
                middle = (a + b) / 2
                a, b = (middle, b) if touched(middle) == u else (a, middle)
            ends.append(b if u else a)
    ends += [points[-1]] * (len(ends) % 2)
    try:
        for a, b in zip(ends[::2], ends[1::2]):
            good = digits
            while True:
                try:
                    v = Num(integral(a, b, along, precision=good))
                    break
                except ArithmeticError:
                    good -= 2
                    if good < 4:
                        raise
            total, slip = total + v, slip + abs(v) * Num(10)**-good
    except _NotPlain:
        return None
    return total, slip


def _shown(value, slip, digits):
    """The value with at most that many digits, and only those that are sure."""
    from ..core.precision import _round_to
    if not slip:
        return _round_to(value, abs(value), digits)
    size = max(abs(value), slip)
    good = 0
    while good < digits and slip * Num(10)**(good + 1) < size:
        good += 1
    return _round_to(value, size, good) if good else Num(0)


def _turned(t, order):
    """The formula with the variables in that order."""
    new = [None] * len(order)
    for i, j in enumerate(order):
        new[j] = Expr("x", i)
    return _put(t, new, {})


def _tried(tree, cells, digits, above, n, work):
    if n == 1:
        first = _axes(_risky(tree), cells, above)[0]
        return Formula.nested(_first(first), [(_formula(tree, 1), [])], digits, work)
    risky, peaks = _risky(tree), _peaks(tree)
    a = _center(risky, n)
    if a is not None and not above and n > 2:
        more = _as_gaussians(tree, n)
        found = _order(more, n + 1, n) if more is not None else None
        if found and found[0] < 100**(n - 1) * 20:
            return _products(more, cells + [[(Num(0), Num(1))]], found, digits, work)
    if a is not None:
        total = [_one(f, polynomials, some, positive, _peaks(f), digits, work) for f, polynomials, some, positive in _cones(tree, risky, cells, above, a)]
        return sum((v for v, *_ in total), Num(0)), sum((v for _, v, *_ in total), Num(0)), any(v[2] for v in total), all(v[3] for v in total)
    found = _order(tree, n) if not above else None
    if found is None:
        return _one(tree, risky, cells, above, peaks, digits, work)
    return _products(tree, cells, found, digits, work)


def _products(tree, cells, found, digits, work):
    n = len(cells)
    _, k, group, parts = found
    places, products = [], []
    for d in parts:
        before = d.get(None)
        inside = []
        for g in sorted(set(group.values())):
            some = [j for j in group if group[j] == g]
            m = len(some) + 1
            t = _simplify(_turned(d.get(g, _K(1)), [k] + some + [j for j in group if j not in some]))
            axes = _axes(_risky(t), [cells[k]] + [cells[j] for j in some], [], _peaks(t), digits)
            places += axes[0][2]
            inside.append((_formula(_quick(t, m - 1), m), [(low, high, cuts, [_formula(b, m) for b in breaks], [_formula(b, m) for b in edges], [])
                                                           for low, high, cuts, breaks, edges, _ in axes[1:]]))
        if before is not None:
            before = _simplify(_turned(before, [k] + list(group)))
            places += _axes(_risky(before), [cells[k]], [])[0][2]
            before = _formula(before, 1)
        products.append((before, inside))
    places = [b for _, b in cells[k][:-1]] + places
    return Formula.nested((cells[k][0][0], cells[k][-1][1], _sorted(places), [], [], []), products, digits, work)


def _one(tree, risky, cells, above, peaks, digits, work):
    n = len(cells)
    axes = _axes(risky, cells, above, peaks, digits)
    inside = [(low, high, places, [_formula(b, n) for b in breaks], [_formula(b, n) for b in edges], [_formula(v, n) for v in positive])
              for low, high, places, breaks, edges, positive in axes[1:]]
    return Formula.nested(_first(axes[0]), [(None, [(_formula(_quick(tree, n - 1), n), inside)])], digits, work)


def _first(axis):
    if axis[5]:
        raise _NotPlain
    return axis[:3] + ([], [], [])
