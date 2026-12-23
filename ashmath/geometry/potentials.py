"""Finding a form whose exterior derivative is a given one."""

from itertools import permutations

from ..core.num import Num
from ..core.expressions import (
    Expr, _as_expr, _call, _CantWrite, _diff, _evaluate, _K, _simplify, _unknown_names)
from ..calculus.antiderivatives import _find
from ..calculus.fractions import _NoFormula
from ..tensors.fields import _add_to, _plain, _slopes, TensorField
from ..tensors.polynomials import _p_make, _p_terms
from ..tensors.quotients import _never_negative, _Ring
from ..tensors.tensor import _sorted_sign

__all__ = []


# ---------------------------------------------------------------------------
# To find a with da = w, take the parts of w with dz in them, w = dz*p + (the rest),
# and integrate p by z, with x and y held still. If that is a, then w - da has no
# dz, and as it is closed there is no z in it either. So it is a form in x and y
# alone, and the same is done for y and then for x. If a formula isn't found, the
# coordinates are tried in another order.
#
# _find in calculus/antiderivatives.py only knows formulas in one variable, so an
# integral by z of f(x, y, z) needs a way to split off the rest:
#
#   - f is c * p**n * dp/dz, where c has no z: c * p**(n + 1)/(n + 1)
#   - f is c * g(p) * dp/dz for a function g in f, like exp(x*z)
#   - with z = u*s, or z = (s - b)/a, f is c * h(s) where c has no z: h(s) is what
#     f is for fixed x and y. u is chosen from f, like sqrt(x**2 + y**2)
#   - f is a sum of those
# ---------------------------------------------------------------------------

_ORDERS = 6                         # of the coordinates


def _potential(field):
    """The field whose exterior derivative is this one, which must be closed."""
    trees = field._trees()
    if _unknown_names(trees.values()):
        raise ValueError("potential() can't work with unknown functions, so replace them first")
    n = field.dimension
    for count, order in enumerate(permutations(range(n - 1, -1, -1))):
        if count == _ORDERS:
            break
        try:
            answer = _by_coordinates(field, order)
        except (_NoFormula, ArithmeticError, _CantWrite, ValueError, RecursionError):
            continue
        if _derivative(answer) == field:
            return answer
    raise ValueError("couldn't find a formula for a potential of this form")


def _derivative(field):
    """The exterior derivative of a field with only the components that go up."""
    out = {}
    for index, q in _slopes(field).items():
        key, sign = _sorted_sign(index[-1:] + index[:-1])
        if key is not None:
            _add_to(out, key, q if sign == 1 else -q)
    return _plain(field, out, field.positions + "d")


def _field(like, trees, positions):
    ring = _Ring(len(like.names), trees.values())
    return TensorField._make(like.dimension, like.names, positions, ring,
                             {i: ring.quotient(t) for i, t in trees.items()})


def _by_coordinates(field, order):
    whole, left = {}, field
    for z in order:
        pieces = {}
        for index, t in left._trees().items():
            if z in index:
                place = index.index(z)
                part = _tidy(_split_roots(_integral_by(t, z, len(field.names)), len(field.names)), len(field.names))
                pieces[index[:place] + index[place + 1:]] = -part if place % 2 else part
        if not pieces:
            continue
        for i, t in pieces.items():
            whole[i] = whole[i] + t if i in whole else t
        rest = left - _derivative(_field(field, pieces, field.positions[1:]))
        trees = {}
        for index, t in rest._trees().items():
            if z in index:
                raise _NoFormula
            trees[index] = _without(t, z)
        left = _field(field, trees, field.positions)
    if not left.is_zero():
        raise _NoFormula
    return _field(field, whole, field.positions[1:])


def _uses(t, k):
    """Is variable k in formula t?"""
    return t.op == "x" and t.args[0] == k or any(isinstance(a, Expr) and _uses(a, k) for a in t.args)


def _without(t, z):
    """t, which doesn't change with variable z, without z in it."""
    if not _uses(t, z):
        return t
    for value in (1, 0, 2):
        try:
            return _simplify(_put(t, {z: _K(value)}))
        except (ArithmeticError, ValueError):
            pass
    raise _NoFormula


def _put(t, values, memo=None):
    """Formula t with other formulas for some of its variables."""
    memo = {} if memo is None else memo
    if id(t) not in memo:
        if t.op == "x":
            new = values.get(t.args[0], t)
        else:
            new = Expr(t.op, *[_put(a, values, memo) if isinstance(a, Expr) else a for a in t.args])
        memo[id(t)] = t, new
    return memo[id(t)][1]


# ---- integrals by one of several variables ----

def _integral_by(t, z, count):
    """A formula whose derivative by variable z is t. The others are held still."""
    t = _simplify(t)
    if not _uses(t, z):
        return t * Expr("x", z)
    for way in (_by_inner, _by_scaling):
        for f in way(t, z, count):
            return f
    terms = _split_top(t, z, count)
    if len(terms) < 2:
        raise _NoFormula
    total = _K(0)
    for part in terms:
        total = total + _integral_by(part, z, count)
    return total


def _split_top(t, z, count):
    """t as a sum: the terms above the line, with those together that only differ by
    how z is in them."""
    ring = _Ring(count, [t])
    q = ring.quotient(t)
    terms = _p_terms(q.top).items()
    moving = [i == z or (a is not None and _uses(a.tree, z)) for i, a in enumerate(ring.atoms)]
    # first by the functions without z in them, then also by the coordinates, then every term
    for left_out in ([i < count or m for i, m in enumerate(moving)], moving, [False] * ring.size):
        groups = {}
        for powers, c in terms:
            still = tuple(0 if m else k for m, k in zip(left_out, powers))
            groups.setdefault(still, {})[powers] = c
        if len(groups) > 1:
            break
    return [ring.formula(ring.make(_p_make(g, ring.size), q.bottom)) for g in groups.values()]


def _tidy(t, count):
    ring = _Ring(count, [t])
    return ring.formula(ring.quotient(t))


def _split_roots(t, count):
    """t with sqrt(p/q) as sqrt(p)/sqrt(q) for sums that are never negative, such as
    x**2 + y**2, so that the same roots look the same."""
    if not any(isinstance(a, Expr) for a in t.args):
        return t
    t = Expr(t.op, *[_split_roots(a, count) if isinstance(a, Expr) else a for a in t.args])
    if t.op == "f" and t.args[0] == "sqrt":
        base, power = t.args[1], 1
    elif t.op == "**" and t.args[1].op == "c" and (2 * t.args[1].args[0]).is_integer() \
            and not t.args[1].args[0].is_integer():
        base, power = t.args[0], int(2 * t.args[1].args[0])
    else:
        return t
    ring = _Ring(count, [base])
    n, d, powers, sums = ring.factors(ring.quotient(base))
    safe = [(ring._sum(p), k) for p, k in sums if _never_negative(ring._sum(p))]
    rest = [(p, k) for p, k in sums if not _never_negative(ring._sum(p))]
    out = _call("sqrt", ring.written(n, d, powers, rest))
    for p, k in safe:
        out = Expr("*", out, Expr("**", _call("sqrt", p), _K(k)))
    return Expr("**", out, _K(power))


def _inside(t, z, found):
    """Every part of formula t that has variable z in it."""
    if _uses(t, z):
        found.setdefault(repr(t.key), t)
        for a in t.args:
            if isinstance(a, Expr):
                _inside(a, z, found)
    return found


def _by_inner(t, z, count):
    """c * p**n * dp/dz, and c * g(p) * dp/dz for a function g in t."""
    s = Expr("x", 0)
    for p in _inside(t, z, {}).values():
        if p.op in ("+", "-", "*", "/"):                   # to some power, often in a root
            slope = _diff(p, {}, z)
            for n in (_K(-1), _K(1), Num("0.5"), Num("-0.5"), Num("-1.5"), _K(-2), _K(2), Num("-2.5"),
                      _K(-3), _K(3), Num("1.5")):
                n = _as_expr(n)
                if p.op in "*/" and n.args[0].is_integer():
                    continue                               # ln(x/y) would hide ln(x) and ln(y)
                if not _agrees(t, Expr("*", Expr("**", p, n), slope), z, count):
                    continue
                c = _tidy(Expr("/", t, Expr("*", Expr("**", p, n), slope)), count)
                if _uses(c, z):
                    continue
                power = n.args[0] + 1
                yield c * _call("ln", p) if not power else c * Expr("**", p, _K(power)) / _K(power)
        elif p.op == "f" and p.args[0] not in ("sqrt", "Num"):
            name, u = p.args
            slope = _diff(u, {}, z)
            for n in (1, 2, -1, -2):
                g = Expr("**", _call(name, s), _K(n))
                if not _agrees(t, Expr("*", _put(g, {0: u}), slope), z, count):
                    continue
                c = _tidy(Expr("/", t, Expr("*", _put(g, {0: u}), slope)), count)
                if _uses(c, z):
                    continue
                try:
                    yield c * _put(_find(_simplify(g)), {0: u})
                except _NoFormula:
                    pass


def _values(count):
    """Points to compare formulas at."""
    return [[Num(f"{a}.{(37 * i + 11 * k) % 89 + 10}") for i in range(count)]
            for k, a in enumerate((0, 1, 2))]


def _agrees(f, g, z, count):
    """Is f/g the same for different z, at a few points? Quicker than working it out."""
    tried = 0
    for x in _values(count):
        ratios = []
        for value in ("0.3137", "0.8391", "1.7713"):
            x = list(x)
            x[z] = Num(value)
            try:
                ratios.append(Num(_evaluate(f, x, {})) / Num(_evaluate(g, x, {})))
            except (ArithmeticError, ValueError):
                pass
        if len(ratios) > 1:
            tried += 1
            if any(abs(r - ratios[0]) > abs(ratios[0]) * Num(10) ** -25 for r in ratios):
                return False
    return tried > 0


def _by_scaling(t, z, count):
    """With z = a*s + b, t is c * h(s) where c has no z."""
    for a, b in _scales(t, z, count):
        s = Expr("x", z)
        moved = _put(t, {z: Expr("+", Expr("*", a, s), b)})
        for fixed in _fixed_values(a, z, count):
            h = _put(moved, fixed)
            if not _agrees(moved, h, z, count):
                continue
            try:
                h = _simplify(h)
                H = _find(_put(h, {z: Expr("x", 0)}))
            except (_NoFormula, ArithmeticError, ValueError):
                continue
            best = None
            for value in ("0", "1", "0.75", "0.6", "2"):
                try:
                    at = {z: _K(Num(value))}
                    c = _tidy(Expr("/", _put(moved, at), _put(h, at)), count)
                except (ArithmeticError, ValueError):
                    continue
                if best is None or len(repr(c)) < len(repr(best)):
                    best = c
            if best is None:
                continue
            back = Expr("/", Expr("-", s, b), a)
            answer = Expr("*", Expr("*", a, best), _put(H, {0: back}))
            if _same(_diff(answer, {}, z), t, z, count):
                yield answer


def _same(f, g, z, count):
    for x in _values(count):
        try:
            a, b = Num(_evaluate(f, x, {})), Num(_evaluate(g, x, {}))
        except (ArithmeticError, ValueError):
            continue
        if abs(a - b) > Num(10) ** -25 * max(abs(b), Num(1)):
            return False
    return True


def _scales(t, z, count):
    """(a, b) to try, for z = a*s + b."""
    x, zero = Expr("x", z), _K(0)
    yield _K(1), zero
    seen = set()

    def new(a, b):
        key = repr(a.key), repr(b.key)
        if key in seen:
            return False
        seen.add(key)
        return True
    parts = [p for p in _inside(t, z, {}).values() if p.op != "x"]
    for p in parts:                                        # s = p, if p is m*z + k
        if p.op == "f" or p.op == "**" and p.args[0].op == "e":
            continue
        try:
            m = _tidy(_diff(p, {}, z), count)
            if _uses(m, z) or m.op == "c" and not m.args[0]:
                continue
            k = _tidy(_put(p, {z: zero}), count)
            a, b = _tidy(Expr("/", _K(1), m), count), _tidy(Expr("/", Expr("neg", k), m), count)
        except (ArithmeticError, ValueError, _CantWrite):
            continue
        if new(a, b):
            yield a, b
    for p in parts:                                        # p = m*z**2 + k
        if p.op not in ("+", "-"):
            continue
        try:
            m = _tidy(Expr("/", _diff(p, {}, z), Expr("*", _K(2), x)), count)
            if _uses(m, z):
                continue
            ring = _Ring(count, [Expr("/", _put(p, {z: zero}), m)])
            q = ring.quotient(Expr("/", _put(p, {z: zero}), m))
            a = ring.root(q, signed=True)
        except (ArithmeticError, ValueError, _CantWrite):
            continue
        if not (a.op == "c" and not a.args[0]) and new(a, zero):
            yield a, zero
    for k in range(count):
        if k != z and _uses(t, k) and new(Expr("x", k), zero):
            yield Expr("x", k), zero


def _fixed_values(a, z, count):
    """Numbers for the other variables, best those where a is a fraction."""
    others = [k for k in range(count) if k != z]
    if not others:
        yield {}
        return
    good, rest = [], []
    for step in (1, 2, 0):
        for start in (1, 2, 3, 4):
            values = {k: _K(start + step * i) for i, k in enumerate(others)}
            try:
                size = Num(_evaluate(a, [Num(0) if k == z else values[k].args[0] for k in range(count)], {}))
            except (ArithmeticError, ValueError):
                continue
            (good if size.is_real() and (size * 60).is_integer() else rest).append(values)
    yield from good[:3] + rest[:2]
