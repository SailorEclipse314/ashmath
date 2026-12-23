"""Finding the symmetries of a metric: its Killing fields."""

from ..core.num import Num
from ..core.expressions import Expr, _call, _evaluate, _diff, _K, _simplify, _s_add, _s_mul
from ..core.functions import sqrt
from ..core.matrix import Matrix
from ..core.precision import _fraction_near
from ..linear_algebra.row_reduction import rank
from .fields import lie_derivative, TensorField
from .quotients import _Ring
from .tensor import _indices

__all__ = []


# ---------------------------------------------------------------------------
# V is a Killing field if the Lie derivative of the metric along V is 0. Those
# equations are linear in V, so we take many simple fields F1, F2, ... and look for
# the numbers c with c1*F1 + c2*F2 + ... a Killing field. Each point gives
# n*(n+1)/2 equations for the c. They are solved with 50 digits, the c are
# recognized as fractions, and each answer is then checked as an exact formula.
#
# Each simple field points along one coordinate, and its size is a product of
# functions of one coordinate each, chosen by how the metric uses that one. If the
# metric doesn't use x at all, then fields with sin(x) and cos(x) can't cancel those
# with 1, x and x**2, so each such family gives equations of its own.
#
# When there are too many products, only those of 2 functions are tried. What that
# misses often comes back from the Lie derivative of one Killing field along another,
# which is again a Killing field.
# ---------------------------------------------------------------------------

_MOST = 120                   # simple fields in one family, unless they are products of 2


def _walk(t, seen):
    """Every formula inside t."""
    if id(t) not in seen:
        seen[id(t)] = t
        for a in t.args:
            if isinstance(a, Expr):
                _walk(a, seen)
    return seen


def _uses(t):
    return {s.args[0] for s in _walk(t, {}).values() if s.op == "x"}


def _pieces(trees, k, constant, time):
    """Families of functions of coordinate k that a Killing field may need. The first
    one also has 1 in it."""
    x = Expr("x", k)
    inside = {}
    for t in trees:
        _walk(t, inside)
    inside = [t for t in inside.values() if k in _uses(t)]
    if constant:                                           # the metric is the same everywhere
        return [[x]]
    if not inside:                                         # x isn't in the metric
        out = [[x, Expr("**", x, _K(2))], [_call("sin", x), _call("cos", x)]]
        return out + [[_call("sinh", x), _call("cosh", x)]] if time else out
    out = {}
    for t in inside:
        if t.op == "f" and _uses(t) == {k}:
            name, a = t.args
            if name in ("sin", "cos", "tan", "sec", "csc", "cot"):
                f, g = _call("sin", a), _call("cos", a)
            elif name in ("sinh", "cosh", "tanh"):
                f, g = _call("sinh", a), _call("cosh", a)
            elif name == "exp":
                f, g = t, None
            else:
                continue
            if name in ("cos", "sec", "cosh"):
                f, g = g, f
            more = [f, Expr("/", _K(1), f)] + ([g, Expr("/", g, f)] if g is not None else [])
            for f in map(_simplify, more):
                out[repr(f.key)] = f
    return [list(out.values()) or [x, Expr("**", x, _K(2)), Expr("/", _K(1), x)]]


def _products(families):
    """Lists of products of these functions, one list for each choice of families.
    A product is a list of (k, function, its derivative)."""
    out = [()]
    for k, f in enumerate(families):
        out = [c + (i,) for c in out for i in range(len(f))]
    for choice in out:
        count = len(families)
        for f, i in zip(families, choice):
            count *= len(f[i]) + (i == 0)
        products = [[]]
        for k, (f, i) in enumerate(zip(families, choice)):
            longer = [p + [(k, t, _diff(t, {}, k))] for p in products for t in f[i]
                      if count <= _MOST or len(p) < 2]
            products = products + longer if i == 0 else longer
        if products:
            yield products


def _killing_fields(g):
    """Those that can be found this way, as TensorFields."""
    n, count = g.dimension, len(g.names)
    trees = g._g._trees()
    slopes = {(i, k): _diff(t, {}, k) for i, t in trees.items() for k in range(n)}
    constant = not any(_uses(t) & set(range(n)) for t in trees.values())
    old = Num.precision
    Num.precision = 60
    try:
        for x in _somewhere(count):
            try:
                rows = _values_at(g, x)
                break
            except (ZeroDivisionError, ValueError):
                pass
        time = not (Matrix(rows).is_positive_definite() or (-Matrix(rows)).is_positive_definite())
        families = [_pieces(trees.values(), k, constant, time) for k in range(n)]
        parts = [c for products in _products(families) for c in _solutions(g, slopes, products)]
    finally:
        Num.precision = old
    out = []
    for part in parts:
        ring = _Ring(count, list(part.values()))
        V = TensorField._make(n, g.names, "u", ring, {i: ring.quotient(t) for i, t in part.items()})
        if lie_derivative(V, g).is_zero() and _independent(out + [V]):
            out.append(V)
    k = 0
    while k < len(out) and len(out) < n * (n + 1) // 2:    # the brackets of all pairs
        for V in out[:k]:
            W = lie_derivative(V, out[k])
            if _independent(out + [W]):
                out.append(W)
        k += 1
    return out


def _values_at(g, x):
    trees, memo = g._g._trees(), {}
    return [[_evaluate(trees[i, j], x, memo) if (i, j) in trees else Num(0)
             for j in range(g.dimension)] for i in range(g.dimension)]


def _solutions(g, slopes, products):
    """The Killing fields that are sums of these products, as {(a,): formula}."""
    n, zero = g.dimension, Num(0)
    pairs = [(i, j) for i, j in _indices((n, n)) if i <= j]
    products = products[::-1]                              # the simplest ones come last
    fields = [(a, f) for f in products for a in range(n)]
    rows, points = [], _somewhere(len(g.names))
    while len(rows) < len(fields) + 2 * len(pairs):
        x, memo = next(points), {}
        try:
            at = _values_at(g, x)
            change = {key: _evaluate(t, x, memo) for key, t in slopes.items()}
            values = []                                    # each product and its derivatives
            for f in products:
                whole, along = Num(1), [zero] * n
                for k, t, d in f:
                    size = _evaluate(t, x, memo)
                    along = [c * size for c in along]
                    along[k] = whole * _evaluate(d, x, memo)
                    whole = whole * size
                values.append((whole, along))
            if not all(v.is_real() for f, d in values for v in [f] + d) or \
                    not all(v.is_real() for v in change.values()):
                continue
        except (ZeroDivisionError, ValueError):
            continue
        for i, j in pairs:
            rows.append([f * change.get(((i, j), a), zero) + at[a][j] * d[i] + at[i][a] * d[j]
                         for f, d in values for a in range(n)])
    out = []
    for c in _null_vectors(rows):
        parts = {}
        for (a, f), v in zip(fields, c):
            if abs(v) < Num(10) ** -25:
                continue
            q = _fraction_near(v, 25)
            if q is None:                                  # not a fraction, so not one of ours
                break
            t = Expr("/", _K(q[0]), _K(q[1]))
            for _, piece, _ in f:
                t = _s_mul(t, piece)
            parts[a,] = _s_add(parts[a,], t) if (a,) in parts else t
        else:
            out.append(parts)
    return out[::-1]


_BITS = 200


def _null_vectors(rows):
    """The solutions c of rows * c = 0, one for each unknown that can be chosen freely.
    Whole numbers, meaning multiples of 2**-_BITS, make this fast without the C++ core."""
    table = []
    for row in rows:
        size = max(abs(v) for v in row)
        if size:
            table.append([int(v / size * 2 ** _BITS) for v in row])
    count, pivots = len(rows[0]), []
    small = 1 << _BITS // 3
    for j in range(count):
        done = len(pivots)
        best = max(range(done, len(table)), key=lambda i: abs(table[i][j]), default=None)
        if best is None or abs(table[best][j]) < small:
            continue
        table[done], table[best] = table[best], table[done]
        pivot = table[done][j]
        first = table[done][j:] = [(v << _BITS) // pivot for v in table[done][j:]]
        for i, row in enumerate(table):
            by = row[j]
            if i != done and by:
                row[j:] = [v - (by * w >> _BITS) if w else v for v, w in zip(row[j:], first)]
        pivots.append(j)
    out = []
    for free in range(count):
        if free not in pivots:
            c = [Num(0)] * count
            c[free] = Num(1)
            for i, j in enumerate(pivots):
                c[j] = -Num(table[i][free]) / 2 ** _BITS
            out.append(c)
    return out


def _independent(fields):
    """Is none of these a sum of the others times numbers?"""
    n, count = fields[0].dimension, len(fields[0].names)
    points = _somewhere(count)
    constants = next(points)[n:]                           # the same everywhere
    columns = []
    while len(columns) < len(fields) + 2 * n:
        x = next(points)[:n] + constants
        try:
            values = [V(*x) for V in fields]
        except (ZeroDivisionError, ValueError):
            continue
        columns += [[v[a] for v in values] for a in range(n)]
    return rank(Matrix(columns)) == len(fields)


def _somewhere(count):
    """Points without any pattern, with coordinates between 0.2 and 1.2."""
    k = 1
    for _ in range(5000):
        x = []
        for _ in range(count):
            k += 1
            v = sqrt(Num(k * k + 1)) * 1000
            x.append(v - int(v) + Num("0.2"))
        yield x
    raise ArithmeticError("couldn't find points where this metric has values")
