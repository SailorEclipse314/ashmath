"""Distributions: functions with jumps, spikes and poles that can always be differentiated, in any number of variables."""

from ..calculus.integrals import integral
from ..calculus.series import inf
from ..core.expressions import (
    _call, _CantWrite, _diff, _evaluate, _Formula, _is_c, _K, _put, _simplify, _text, _trace, _unknown_names, Expr)
from ..core.num import I, Num
from ..core.precision import _round_to, _whole_number
from ..fourier_analysis.generalized_functions import _number_text, _short, GeneralizedFunction
from ..number_theory.combinatorics import binomial, factorial
from .smoothness import (
    _below, _box_text, _common, _corners, _crossings, _derived, _is_smooth, _is_tame, _kinks, _names, _narrow, _number, _place_text,
    _read_box, _read_orders, _same, _variables, bump, TestFunction)

__all__ = ["Distribution"]


# ---------------------------------------------------------------------------
# A distribution is a sum of pieces
#
#     D^lazy ( f(x) * [x is in the box] * the product of delta^(k)(x_j - a) over the variables j in spikes )
#
# f doesn't depend on the variables in spikes. If f is smooth on the box with its ends, a derivative is worked out: that of f, and a
# spike at each end of the box where f jumps. If it isn't, as for ln(abs(x)), the derivative waits in `lazy`, and goes over to the test
# function in the end.
#
# What doesn't fit into this, such as a layer on a sphere, is a _Rule: only what it does to test functions is known.
# ---------------------------------------------------------------------------

class _Piece:
    __slots__ = ("f", "box", "spikes", "lazy")

    def __init__(self, f, box, spikes=(), lazy=None):
        self.f, self.box, self.spikes = f, list(box), dict(spikes)
        self.lazy = tuple(lazy) if lazy is not None else (0,) * len(box)
        for j in self.spikes:
            self.box[j] = (None, None)

    def but(self, **changes):
        old = {"f": self.f, "box": self.box, "spikes": self.spikes, "lazy": self.lazy}
        old.update(changes)
        return _Piece(**old)

    def times(self, c):
        return self.but(f=self.f * c)

    def group(self):
        """What must be the same to add two of them up, but for the box."""
        return self.lazy, tuple(sorted((j, str(_round_to(a, abs(a), Num.precision - 8)), k) for j, (a, k) in self.spikes.items()))


class _Rule:
    """What a distribution does to a test function, with a text for it. If it is a derivative, source is (the rule it comes from, orders)."""

    __slots__ = ("act", "text", "key", "source")

    def __init__(self, act, text, key, source=None):
        self.act, self.text, self.key, self.source = act, text, key, source


def _derived_rule(r, orders, names):
    base, before = r.source or (r, [0] * len(orders))
    total = [j + k for j, k in zip(before, orders)]
    sign = (-1)**sum(total)
    return _Rule(lambda phi, digits: _times(base.act(phi.derivative(*total), digits), sign),
                 _lazy_text(orders, names) + f"({r.text})", ("D", tuple(orders), r.key), (base, total))


def _split(piece):
    """The piece cut where an abs in it changes its sign, as a list of pieces without that abs."""
    for t in _absolutes(piece.f):
        names = _variables(t.args[1])
        if len(names) != 1:
            continue
        j, = names
        places = _crossings(t.args[1], j, *piece.box[j])
        if places is None:
            continue
        ends = [piece.box[j][0]] + places + [piece.box[j][1]]
        out = []
        for low, high in zip(ends, ends[1:]):
            middle = (low + high) / 2 if low is not None and high is not None else low + 1 if high is None and low is not None \
                else high - 1 if high is not None else Num(0)
            try:
                v = Num(_evaluate(_put(t.args[1], [_K(middle)] * len(piece.box), {}), [], {}))
            except (ArithmeticError, ValueError):
                break
            if not v.is_real() or not v:
                break
            box = list(piece.box)
            box[j] = low, high
            new = piece.but(f=_simplify(_changed(piece.f, t.key, t.args[1] if v > 0 else -t.args[1])), box=box)
            out += _split(new)
        else:
            return out
    return [piece]


def _absolutes(t):
    if t.op == "f" and t.args[0] == "abs":
        yield t
    for a in t.args:
        if isinstance(a, Expr):
            yield from _absolutes(a)


def _changed(t, key, new):
    """The formula with one part of it changed."""
    if t.key == key:
        return new
    if not any(isinstance(a, Expr) for a in t.args):
        return t
    args = [_changed(a, key, new) if isinstance(a, Expr) else a for a in t.args]
    if t.op == "f":
        return _call(*args)
    from ..core.expressions import _REBUILD
    return _REBUILD[t.op](*args) if t.op in _REBUILD else Expr(t.op, *args)


def _set(t, j, a, n):
    """The formula with the number a for variable j."""
    from ..transforms.fourier_series import _written
    t = _simplify(_put(t, [_written(a, Num.precision - 8, Num.precision) if i == j else Expr("x", i) for i in range(n)], {}))
    if not _variables(t) and _has_pi(t):          # sin(pi()) is 0
        v = Num(_evaluate(t, [], {}))
        if abs(v) < Num(10)**(8 - Num.precision):
            return _K(0)
        if v.is_real():
            w = _written(v, Num.precision - 8)
            return w if len(_text(w, [])[0]) < 20 else t
    return t


def _has_pi(t):
    return t.op == "pi" or any(_has_pi(a) for a in t.args if isinstance(a, Expr))


def _slopes(piece, j):
    """The derivative of a piece by variable j, as a list of pieces."""
    if j in piece.spikes and not any(piece.lazy):
        a, k = piece.spikes[j]
        return [piece.but(spikes={**piece.spikes, j: (a, k + 1)})]
    return _settled(piece.but(lazy=[k + (i == j) for i, k in enumerate(piece.lazy)]))


def _settled(piece):
    """The piece with as many of the derivatives that wait worked out as possible."""
    if not any(piece.lazy):
        return [piece]
    if piece.f.op in "+-" and not _is_smooth(piece.f, piece.box):          # one term after the other
        u, v = piece.f.args
        return _settled(piece.but(f=u)) + _settled(piece.but(f=v if piece.f.op == "+" else -v))
    for j, k in enumerate(piece.lazy):
        if k:
            found = _worked_out(piece.but(lazy=(0,) * len(piece.box)), j)
            if found is not None:
                left = [m - (i == j) for i, m in enumerate(piece.lazy)]
                return [t for p in found for t in _settled(p.but(lazy=left))]
    return [piece]


def _worked_out(piece, j):
    """The derivative by variable j of a piece without others that wait, or None if it isn't a function with spikes."""
    n = len(piece.box)
    if j in piece.spikes:
        a, k = piece.spikes[j]
        return [piece.but(spikes={**piece.spikes, j: (a, k + 1)})]
    parts, out = [piece] if _is_smooth(piece.f, piece.box) else _split(piece), []
    for p in parts:
        slope = _simplify(_diff(p.f, {}, j))
        if _is_smooth(p.f, p.box):
            ends = [None if end is None else _set(p.f, j, end, n) for end in p.box[j]]
            cells = [(*p.box[j], *ends)]
        elif _variables(p.f) == {j} and _is_tame(p.f, j, p.box):
            cells = _with_limits(p.f, slope, j, p.box[j], n)
            if cells is None:
                return None
        else:
            return None
        for low, high, first, last in cells:
            box = [(low, high) if i == j else e for i, e in enumerate(p.box)]
            out.append(p.but(f=slope, box=box))
            if low is not None:
                out.append(p.but(f=first, spikes={**p.spikes, j: (low, 0)}))
            if high is not None:
                out.append(p.but(f=_simplify(-last), spikes={**p.spikes, j: (high, 0)}))
    return [p for p in out if not _is_c(p.f, 0)]


def _with_limits(f, slope, j, ends, n):
    """[(low, high, the limit of f at low, that at high)] for the stretches between the places where f isn't smooth, or None if f or the
    integral of its slope has no limit somewhere."""
    from ..transforms.fourier_series import _written
    low, high = ends
    places = [low] + sorted(v for v in _kinks(f).get(j, []) if _below(low, v) and _below(v, high)) + [high]

    def limit(a, side):
        old = Num.precision
        Num.precision = 450
        try:
            found = []
            for e in (380, 400):
                x = [Num(0)] * n
                x[j] = a + side * Num(10)**-e
                found.append(Num(_evaluate(f, x, {})))
                if abs(Num(_evaluate(slope, x, {}))) > Num(10)**(e * 99 // 100):      # it must have an integral
                    return None
            if abs(found[0] - found[1]) > Num(10)**-60:
                return None
        except (ArithmeticError, ValueError):
            return None
        finally:
            Num.precision = old
        v = _round_to(found[1], max(abs(found[1]), Num(1)), old)
        return _written(v, old - 8, old) if v.is_real() else _K(v)
    out = []
    for a, b in zip(places, places[1:]):
        first, last = (None if v is None else limit(v, side) for v, side in ((a, 1), (b, -1)))
        if a is not None and first is None or b is not None and last is None:
            return None
        out.append((a, b, first, last))
    return out


def _vanishes(t, box, summands=None):
    """Is the formula 0, up to rounding errors of what was added up?"""
    if _is_c(t, 0):
        return True
    if summands is None or len(summands) < 2:
        return False
    seen = 0
    for i in range(1, 6):
        x = [_somewhere(ends, i * (3 + j)) for j, ends in enumerate(box)]
        try:
            v, sizes = abs(Num(_evaluate(t, x, {}))), [abs(Num(_evaluate(s, x, {}))) for s in summands]
        except (ArithmeticError, ValueError):
            continue
        if v > max(sizes) * Num(10)**(10 - Num.precision):
            return False
        seen += 1
    return seen > 0


def _is_same(t, box, u, other):
    """Are the two formulas the same function, for the first in its box and for the second in the other?"""
    if t.key == u.key:
        return True
    if _absolutes_in(t) or _absolutes_in(u):
        return False
    return _vanishes(t - u, box, [t, u]) and _vanishes(t - u, other, [t, u])


def _absolutes_in(t):
    return any(True for _ in _absolutes(t))


def _added(parts, box):
    """The sum of some formulas in the box, as simple as it can be."""
    total = parts[0]
    for t in parts[1:]:
        total = total + t
    total = _simplify(total)
    if _absolutes_in(total) and any(_absolutes_in(t) != _absolutes_in(parts[0]) for t in parts):
        halves = _split(_Piece(total, box))
        if len(halves) == 1:                      # ln(-x) - ln(abs(x)) is 0 for x < 0
            total = halves[0].f
    if _variables(total) and not _is_c(total, 0):
        try:
            v = Num(_evaluate(total, [_somewhere(e, 1) for e in box], {}))
        except (ArithmeticError, ValueError):
            return total
        if v.is_real() and _vanishes(total - _K(v), box, [*parts, _K(v)]):
            from ..transforms.fourier_series import _written
            return _written(v, Num.precision - 10, Num.precision)
    return total


def _somewhere(ends, i):
    """A place between the two ends, another one for each i."""
    a, b = ends
    share = Num((i * 7919) % 97 + 1) / 99
    if a is not None and b is not None:
        return a + (b - a) * share
    return a + 3 * share if a is not None else b - 3 * share if b is not None else 6 * share - 3


def _tidied(pieces):
    """The pieces added up where they can be, and cut where others begin or end, so that equal sums look the same."""
    groups = {}
    for p in pieces:
        groups.setdefault(p.group(), []).append(p)
    out, again = [], False
    for some in groups.values():
        n, model = len(some[0].box), some[0]
        cuts = []
        for j in range(n):
            places = []
            for p in some:
                places += [v for v in p.box[j] if v is not None and not any(_same(v, w) for w in places)]
            places = [None] + sorted(places) + [None]
            cuts.append(list(zip(places, places[1:])))
        cells = 1
        for c in cuts:
            cells *= len(c)
        found = {}
        if len(some) > 1 and cells <= 200:
            for p in some:
                inside = [[i for i, cell in enumerate(cuts[j]) if _common([p.box[j]], [cell])] for j in range(n)]
                places = [()]
                for some_cells in inside:
                    places = [q + (i,) for q in places for i in some_cells]
                for q in places:
                    found.setdefault(q, []).append(p.f)
            sums = {}
            for q, parts in sorted(found.items()):
                cell = [cuts[j][i] for j, i in enumerate(q)]
                total = _added(parts, cell) if len(parts) > 1 else parts[0]
                if not _vanishes(total, cell, parts):
                    sums[q] = total
            whole = [(tuple((i, i + 1) for i in q), t) for q, t in sums.items()]

            def box_of(q):
                return [(cuts[j][i][0], cuts[j][k - 1][1]) for j, (i, k) in enumerate(q)]
            for j in range(n):                    # put neighbors with the same formula together
                rows = {}
                for q, t in whole:
                    row = rows.setdefault(q[:j] + q[j + 1:], [])
                    if row and row[-1][0][j][1] == q[j][0] and _is_same(row[-1][1], box_of(row[-1][0]), t, box_of(q)):
                        old, t = row[-1]
                        row[-1] = old[:j] + ((old[j][0], q[j][1]),) + old[j + 1:], t
                    else:
                        row.append((q, t))
                whole = sorted((v for row in rows.values() for v in row), key=lambda v: v[0])
            some = [model.but(f=t, box=box_of(q)) for q, t in whole]
            if any(model.lazy):                   # the sum can be nicer than its parts
                new = [_worked_out_once(p) for p in some]
                again = again or any(v is not None for v in new)
                some = [t for p, v in zip(some, new) for t in (v or [p])]
            out += some
        else:
            out += [p for p in some if not _is_c(p.f, 0)]
    return _tidied(out) if again else sorted(out, key=lambda p: (len(p.spikes), sum(p.lazy)))


def _worked_out_once(piece):
    """The piece with one of the derivatives that wait worked out, at least for a part of it, or None."""
    for j, k in enumerate(piece.lazy):
        if k:
            found = _worked_out(piece.but(lazy=(0,) * len(piece.box)), j)
            if found is not None:
                return [p.but(lazy=[m - (i == j) for i, m in enumerate(piece.lazy)]) for p in found]
    if piece.f.op in "+-":
        u, v = piece.f.args
        parts = [piece.but(f=u), piece.but(f=v if piece.f.op == "+" else -v)]
        if any(_is_smooth(p.f, p.box) for p in parts):
            return [t for p in parts for t in (_settled(p) if _is_smooth(p.f, p.box) else [p])]
    return None


# ---- integrals ----

def _separated(t, variables):
    """The formula as a list of {variable or None: factor}, if it is a sum of products of functions of one variable. Else None. variables is a
    set of them, and the others count as numbers. It can also be {variable: group}, to get functions of the variables in one group."""
    if not isinstance(variables, dict):
        variables = {v: v for v in variables}
    names = {variables[v] for v in _variables(t) if v in variables}
    if len(names) <= 1:
        return [{next(iter(names), None): t}]
    op, args = t.op, t.args
    if op == "neg":
        some = _separated(args[0], variables)
        return some and [{**d, None: -d.get(None, _K(1))} for d in some]
    if op in "+-":
        some, other = _separated(args[0], variables), _separated(-args[1] if op == "-" else args[1], variables)
        return some + other if some and other and len(some) + len(other) <= 60 else None
    if op == "*":
        return _all_products(_separated(args[0], variables), _separated(args[1], variables))
    if op == "/":
        below = _separated(args[1], variables)
        if below is None or len(below) != 1:
            return None
        return _all_products(_separated(args[0], variables), [{k: 1 / v for k, v in below[0].items()}])
    if op == "**" and not any(v in variables for v in _variables(args[1])):
        base = _separated(args[0], variables)
        if base and len(base) == 1:
            if args[1].op == "c" and args[1].args[0].is_integer():
                return [{k: v**args[1] for k, v in base[0].items()}]
        elif base and args[1].op == "c" and args[1].args[0].is_integer() and 0 < args[1].args[0] <= 4:
            out = base
            for _ in range(int(args[1].args[0]) - 1):
                out = _all_products(out, base)
            return out
    if op == "f" and args[0] == "exp":
        inside = _separated(args[1], variables)
        if inside and all(len(d.keys() - {None}) <= 1 for d in inside):
            out = {}
            for d in inside:
                k = next(iter(d.keys() - {None}), None)
                v = _K(1)
                for part in d.values():
                    v = v * part
                out[k] = out[k] + v if k in out else v
            return [{k: _call("exp", v) for k, v in out.items()}]
    return None


def _all_products(some, others):
    if not some or not others or len(some) * len(others) > 60:
        return None
    out = []
    for a in some:
        for b in others:
            new = dict(a)
            for k, v in b.items():
                new[k] = new[k] * v if k in new else v
            out.append(new)
    return out


def _ends(low, high):
    return -inf if low is None else low, inf if high is None else high


def _one_integral(t, j, low, high, precision):
    """The integral of a formula of variable j alone. It is cut where the formula may blow up."""
    places = [v for v in _kinks(t).get(j, []) if _below(low, v) and _below(v, high)]
    places += [v for v in _corners(t, j, low, high) if not any(_same(v, w) for w in places)]
    places, total = [low] + sorted(places) + [high], Num(0)
    s = Expr("x", 0)

    def add(f, a, b):
        try:
            return Num(integral(*_ends(a, b), _Formula(f, ["x"]), precision=precision))
        except ArithmeticError:                   # next to the end of a bump, where it is as small as exp(-10**6)
            from .boxes import _box_integral
            v = _box_integral(f, [[(a, b)]], precision) if precision <= 12 else None
            if v is None or v[1] > abs(v[0]) * Num(10)**(2 - precision):
                raise
            return v[0]

    def risky(v):
        """Isn't it smooth there?"""
        return v is not None and not _is_smooth(t, [(None, None)] * j + [(v, v)])
    for a, b in zip(places, places[1:]):
        middle = [(a, b)]
        if risky(a) and risky(b):
            middle = [(a, (a + b) / 2), ((a + b) / 2, b)]
        for c, d in middle:
            side = 1 if risky(c) else -1 if risky(d) else 0
            if not side:
                total += add(_put(t, [s] * (j + 1), {}), c, d)
                continue
            # x = a + s**4 makes roots and logarithms at a harmless
            start, end = (c, d) if side > 0 else (d, c)
            f = _simplify(_put(t, [_K(start) + side * s**4 if start else side * s**4] * (j + 1), {}) * 4 * s**3)
            total += add(f, Num(0), None if end is None else abs(end - start)**(Num(1) / 4))
    return total


def _integrated(t, free, box, precision, extra=None):
    """(the integral of the formula t over its free variables in the box, how wrong it can be). The box is also cut at the extra places
    {variable: places} where that matters."""
    from .nested import _measured
    if not free:
        v = Num(_evaluate(t, [Num(0)] * len(box), {}))
        return v, abs(v) * Num(10)**-precision
    parts = _separated(t, set(free))
    if parts is not None:
        total, slip, known = Num(0), Num(0), {}
        for d in parts:
            v, size, wrong = Num(1), Num(1), Num(0)        # wrong is for the factors so far together
            for j in sorted(set(free) | {k for k in d if k is not None}):
                part = d.get(j, _K(1))
                if (j, part.key) not in known:
                    known[j, part.key] = _along(part, j, *box[j], precision)
                new, error = known[j, part.key]
                wrong = wrong * (abs(new) + error) + size * error
                v, size = v * new, size * abs(new)
            if None in d:
                c = Num(_evaluate(d[None], [Num(0)] * len(box), {}))
                v, wrong = v * c, wrong * abs(c)
            total, slip = total + v, slip + wrong
        return total, slip
    f = _put(t, [Expr("x", free.index(i)) if i in free else _K(0) for i in range(len(box))], {})
    if precision > (9 if len(free) == 2 else 6):
        found = _measured(f, [[box[j]] for j in free], precision)
        if found is not None:
            return found
    digits = min(precision, 9 if len(free) == 2 else 6)
    box = _inside(box, 16)                        # for floats
    from .boxes import _box_integral_of
    kinks, cells = _kinks(t), []
    for j in free:
        low, high = box[j]
        places = sorted(v for v in kinks.get(j, []) + (extra or {}).get(j, []) if _below(low, v) and _below(v, high))
        places = [low] + [v for i, v in enumerate(places) if not i or not _same(places[i - 1], v)] + [high]
        cells.append(list(zip(places, places[1:])))
    found = _box_integral_of(t, free, cells, digits)
    if found is not None:
        return found
    boxes = [[]]
    for some in cells:
        boxes = [c + [ends] for c in boxes for ends in some]
    f = _Formula(f, _names(len(free)))
    total, digits = Num(0), digits - 1
    for cell in boxes:
        ends = [_ends(*c) for c in cell]
        total += Num(integral([a for a, _ in ends], [b for _, b in ends], f, n=len(free), precision=digits))
    return total, abs(total) * Num(10)**-digits


def _along(t, j, low, high, precision):
    """(the integral of a formula of variable j alone, how wrong it can be)."""
    from .nested import _measured
    found = _measured(_put(t, [Expr("x", 0)] * (j + 1), {}), [[(low, high)]], precision)
    if found is not None:
        return found
    while True:
        try:
            v = _one_integral(t, j, low, high, precision)
            return v, abs(v) * Num(10)**-precision
        except ArithmeticError:
            if precision <= 10:
                raise
            precision = 15 if precision > 15 else max(10, precision - 3)      # fewer digits are better than none


def _inside(box, digits):
    """The support of a test function without a hair at its ends. There it is 0 anyway, but rounding could get to the other side, where
    formulas such as exp(-1/(1 - x**2)) blow up."""
    out, old = [], Num.precision
    Num.precision = max(old, digits + 5)
    try:
        for low, high in box:
            hair = Num(10)**-digits * max([abs(v) for v in (low, high) if v is not None]
                                          + ([high - low] if None not in (low, high) else [Num(0)]))
            out.append((None if low is None else low + hair, None if high is None else high - hair))
    finally:
        Num.precision = old
    return out


def _paired(piece, phi, precision, others=()):
    """(a piece of a distribution at a test function, how wrong the number can be). Others without spikes in the same box go along."""
    n = len(piece.box)
    orders = [k + (piece.spikes[j][1] if j in piece.spikes else 0) for j, k in enumerate(piece.lazy)]
    box = _common(piece.box, _inside(phi._box, precision + 10))
    if box is None:
        return Num(0), Num(0)
    for j, (a, _) in piece.spikes.items():
        low, high = phi._box[j]
        if not (_below(low, a) and _below(a, high)):
            return Num(0), Num(0)
    t = piece.f * _derived(phi._tree, orders)
    if sum(orders) % 2:
        t = -t
    for other in others:
        new = other.f * _derived(phi._tree, other.lazy)
        t = t - new if sum(other.lazy) % 2 else t + new
    if piece.spikes:
        t = _put(t, [_K(piece.spikes[j][0]) if j in piece.spikes else Expr("x", j) for j in range(n)], {})
    return _integrated(t, [j for j in range(n) if j not in piece.spikes], box, precision, _narrow(piece.f))


def _times(found, c):
    """(number, how wrong it can be) times c."""
    return found[0] * c, found[1] * abs(c)


# ---- the class ----

class Distribution:
    """A function that can also have jumps, spikes and worse, and always has a derivative.

    Parameters
    ----------
    f : function, number or GeneralizedFunction
        A formula of one or more variables, which can have abs, ln and roots in it. Its integral over any box must be finite.
    on : pair or list of pairs, optional
        (low, high) for each variable, with None or inf for no end. Outside of that it is 0.
    dimension : int, optional
        For a number, how many variables there are.

    Raises
    ------
    ValueError
        If f isn't a formula, or its integral isn't finite somewhere, as for 1/x. For that there are Distribution.power and
        principal_value.

    See Also
    --------
    GeneralizedFunction : Sums of powers, waves, steps, spikes and poles in one variable, with their Fourier transforms.
    fundamental_solution : What a differential operator turns into a spike.
    bump : A test function.
    Measure : Can be integrated against more functions, but has no derivative.

    Notes
    -----
    A distribution T is known by the numbers T.pair(phi), the "integral" of T times phi, for all test functions phi. The derivative is
    defined by moving it to phi, with a minus sign, so it always exists.

    ``T + S``, ``T - S``, ``k*T`` and ``g*T`` with a smooth function g work. So does ``T*S``, but only if they aren't both singular at the same
    place. T == S compares two that are made of formulas.

    Derivatives are worked out if possible: each jump gives a spike. Where that can't be done, as for ln(abs(x)), it says D(...).

    Examples
    --------
    >>> T = Distribution(lambda x: abs(x))
    >>> T.derivative(2)
    <distribution of x: 2*delta(x)>
    >>> Distribution(lambda x: x**2, on=(0, 1)).derivative()
    <distribution of x: 2*x for 0 < x < 1, -delta(x - 1)>

    In two variables. A square whose corners are spikes, and edges are steps:

    >>> S = Distribution(1, on=[(0, 1), (0, 2)])
    >>> S.derivative(1, 0)
    <distribution of x, y: delta(x) - delta(x - 1) for 0 < y < 2>
    >>> S.derivative(1, 1).pair(lambda x, y: exp(-x**2 - y**2)) == (1 - exp(-1)) * (1 - exp(-4))
    True
    """

    def __init__(self, f, on=None, dimension=None):
        if isinstance(f, Distribution):
            self._set(f._pieces, f._rules, f._names)
            return
        if isinstance(f, GeneralizedFunction):
            if on is not None:
                raise ValueError("a GeneralizedFunction has its own ends")
            self._set(*_of_generalized(f), ["x"])
            return
        if type(f).__name__ == "_Piecewise":
            if on is not None:
                raise ValueError("a function made of pieces has its own ends")
            self._set(_of_pieces(f), [], f._names)
            return
        if callable(f) and not isinstance(f, Num):
            if isinstance(f, TestFunction):
                tree, names, on = f._tree, f._names, f._box if on is None else on
            else:
                tree, names = _trace(f)
            if tree is None or _unknown_names([tree]):
                raise ValueError("this function can't be written as a formula. Give its pieces one by one with on=, and add them")
            if dimension not in (None, len(names)):
                raise ValueError(f"f has {len(names)} variables, not {dimension}")
        else:
            if dimension is None:
                dimension = len(on) if on is not None and len(on) and isinstance(on[0], (tuple, list)) else 1
            tree, names = _K(f), _names(_whole_number(dimension, "dimension"))
        piece = _Piece(_simplify(tree) if not isinstance(f, TestFunction) else tree, _read_box(on, len(names)))
        _check(piece)
        self._set([piece], [], names)

    def _set(self, pieces, rules, names):
        self._pieces, self._names = _tidied(pieces), list(names)
        found = {}
        for c, rule in rules:
            old = found.get(rule.key)
            found[rule.key] = (old[0] + c if old else Num(c)), rule
        self._rules = [(c, rule) for c, rule in found.values() if c]

    @classmethod
    def _make(cls, pieces, rules, names):
        self = object.__new__(cls)
        self._set(pieces, rules, names)
        return self

    # -- some to start with --
    @classmethod
    def delta(cls, *place, orders=None):
        """Dirac's delta at a place, given by one number for each variable. orders says how often it is differentiated by each.

        >>> Distribution.delta(1).pair(lambda x: exp(-x**2)) == exp(-1)
        True
        >>> Distribution.delta(0, 2, orders=(1, 0))
        <distribution of x, y: delta'(x)*delta(y - 2)>
        """
        if len(place) == 1 and (isinstance(place[0], (tuple, list)) or type(place[0]).__name__ == "Vector"):
            place = tuple(place[0])
        place = [_number(a) for a in place or (0,)]
        if None in place:
            raise ValueError("the place must be finite")
        n = len(place)
        orders = (0,) * n if orders is None else _read_orders((orders,) if isinstance(orders, int) else tuple(orders), n)
        return cls._make([_Piece(_K(1), [(None, None)] * n, {j: (a, k) for j, (a, k) in enumerate(zip(place, orders))})], [], _names(n))

    @classmethod
    def step(cls, *corner):
        """1 where each variable is larger than its number in corner, and 0 elsewhere.

        >>> Distribution.step(0, 0).derivative(1, 1)
        <distribution of x, y: delta(x)*delta(y)>
        """
        return cls(1, on=[(a, None) for a in corner or (0,)])

    @classmethod
    def power(cls, s, side="right"):
        """``x**s`` for x > 0 and 0 for x < 0, for any real s, as a distribution of one variable. For s of -1 or less that is Hadamard's finite
        part of the integral. side="left" is its mirror image ``(-x)**s`` for x < 0, and "both" is their sum ``abs(x)**s``.

        >>> Distribution.power(Num(-3)/2).pair(lambda x: exp(-x))
        -3.5449077018110320545963349666822903655950989122448
        >>> f"{gamma(Num(-1)/2):.15}"
        '-3.54490770181103'
        """
        s = Num(s)
        if not s.is_real():
            raise ValueError("s must be real")
        if side not in ("right", "left", "both"):
            raise ValueError('side must be "right", "left" or "both"')
        if side == "left":
            return cls.power(s).scale(-1)
        if side == "both":
            return cls.power(s) + cls.power(s, "left")
        x, box = Expr("x", 0), [(Num(0), None)]
        if s > -1:
            return cls._make([_Piece(x**_K(s), box)], [], ["x"])
        if s.is_integer():
            k = int(-s)
            c = Num((-1)**(k - 1)) / factorial(k - 1)
            extra = sum((Num(1) / i for i in range(1, k)), Num(0))
            pieces = [_Piece(_K(c) * _call("ln", x), box, lazy=(k,))]
            if extra:
                pieces.append(_Piece(_K(c * extra), [(None, None)], {0: (Num(0), k - 1)}))
            return cls._make(pieces, [], ["x"])
        m, below = 0, Num(1)
        while s + m <= -1:                         # the derivative of x**(s + 1)/(s + 1)
            m += 1
            below *= s + m
        return cls._make([_Piece(x**_K(s + m) / _K(below), box, lazy=(m,))], [], ["x"])

    @classmethod
    def delta_of(cls, g, on=None):
        """delta(g(x)): a spike of size ``1/abs(g'(r))`` at each place r where g is 0. Unless g is a polynomial, say with on=(low, high) where
        to look.

        >>> Distribution.delta_of(lambda x: x**2 - 4)
        <distribution of x: delta(x + 2)/4 + delta(x - 2)/4>
        >>> Distribution.delta_of(sin, on=(-1, 7))
        <distribution of x: delta(x) + delta(x - pi()) + delta(x - 2*pi())>
        """
        from ..calculus.derivatives import derivative
        tree, names = _trace(g)
        if tree is None or len(names) != 1:
            raise ValueError("this needs a formula of one variable")
        f = _Formula(tree, names)
        if on is None:
            from .smoothness import _zeros
            from ..calculus.fractions import _coefficients
            try:
                p = _coefficients(tree)
            except Exception:
                p = None
            if not p:
                raise ValueError("g isn't a polynomial, so say where to look with on=(low, high)")
            places = _zeros(tree).get(0, [])
        else:
            from ..calculus.proofs import proven_roots
            low, high = _read_box(on, 1)[0]
            if low is None or high is None:
                raise ValueError("the ends must be finite")
            found = proven_roots(g, low, high)
            if found.possible:
                raise ValueError("g may touch 0 without crossing it somewhere, where delta(g(x)) has no meaning")
            places = [r.midpoint for r in found.proven]
        slope, pieces = derivative(f), []
        for r in places:
            v = abs(Num(slope(r)))
            if v <= Num(10)**(10 - Num.precision):
                raise ValueError(f"g touches 0 at {_place_text(r)} without crossing it, so delta(g(x)) has no meaning")
            pieces.append(_Piece(_K(1 / v), [(None, None)], {0: (_round_to(r, max(abs(r), Num(1)), Num.precision), 0)}))
        return cls._make(pieces, [], ["x"])

    @classmethod
    def layer(cls, curve, lower, upper, density=1):
        """A spike spread along a curve or surface: it gives the integral of the test function along it.

        curve is a function of t from lower to upper that gives a list of coordinates. For a surface it has two variables, and lower and
        upper are lists. density is a number or a function of the same variables.

        >>> circle = Distribution.layer(lambda t: [cos(t), sin(t)], 0, 2*pi())
        >>> round(circle.pair(lambda x, y: x**2*exp(-x**2 - y**2)) - pi()*exp(-1), 12)
        0
        """
        count = curve.__code__.co_argcount
        tracers = [Expr("x", k) for k in range(count)]
        from ..core.state import _tracing
        _tracing[0] += 1
        try:
            from ..core.expressions import _as_expr
            parts = [_as_expr(v) for v in curve(*tracers)]
            weight = _as_expr(density(*tracers)) if callable(density) and not isinstance(density, Num) else _K(density)
        except _CantWrite:
            raise ValueError("the curve must be given by formulas") from None
        finally:
            _tracing[0] -= 1
        if count not in (1, 2) or any(p is None for p in parts) or weight is None:
            raise ValueError("this needs a curve with one variable or a surface with two, given by formulas")
        rows = [[_diff(p, {}, k) for p in parts] for k in range(count)]
        dots = [[sum((a * b for a, b in zip(u, v)), _K(0)) for v in rows] for u in rows]
        size = _call("sqrt", _simplify(dots[0][0] if count == 1 else dots[0][0] * dots[1][1] - dots[0][1] * dots[0][1]))
        ends = (lower, upper) if count == 1 else (list(lower), list(upper))
        points = [_Formula(p, ["s", "t"][:count]) for p in parts]
        weight = _Formula(weight * size, ["s", "t"][:count])

        def act(phi, precision):
            from .nested import _measured, _on_curve, _on_surface

            def f(*t):
                v = phi(*[p(*t) for p in points])
                return v * weight(*t) if v else v
            tree = _put(phi._tree, parts, {}) * weight.tree
            lows, highs = [[_number(v) for v in (e if count == 2 else [e])] for e in ends]
            if all(a is None and b is None for a, b in phi._box):
                found = _measured(tree, [[e] for e in zip(lows, highs)], precision)
                f = _Formula(tree, ["s", "t"][:count])
            elif count == 2:
                found = _on_surface(tree, parts, phi._box, lows, highs, precision)
            else:
                found = None if None in lows + highs else _on_curve(tree, parts, phi._box, lows[0], highs[0], precision)
            if found is not None:
                return found
            digits = precision if count == 1 else min(precision, 8)
            while True:                                    # fewer digits if they don't all settle
                try:
                    v = Num(integral(*ends, f, n=count, precision=digits))
                    return v, abs(v) * Num(10)**-digits
                except ArithmeticError:
                    if digits < 10:
                        raise
                    digits = digits * 2 // 3
        text = f"layer on {'a curve' if count == 1 else 'a surface'}"
        return cls._make([], [(Num(1), _Rule(act, text, ("layer", id(act))))], _names(len(parts)))

    # -- looking inside --
    @property
    def dimension(self):
        """How many variables it has."""
        return len(self._names)

    @property
    def support(self):
        """A box outside of which it is 0: (low, high) for each variable, with None for no end. None if it is 0 everywhere."""
        if self._rules:
            return [(None, None)] * self.dimension
        if not self._pieces:
            return None
        out = []
        for j in range(self.dimension):
            pairs = [(p.spikes[j][0],) * 2 if j in p.spikes else p.box[j] for p in self._pieces]
            low = None if any(a is None for a, _ in pairs) else min(a for a, _ in pairs)
            high = None if any(b is None for _, b in pairs) else max(b for _, b in pairs)
            out.append((low, high))
        return out

    @property
    def order(self):
        """How many derivatives of a test function are needed at most to work it out. 0 for functions and for delta."""
        if self._rules:
            raise ValueError("the order of a distribution that isn't made of formulas isn't known")
        return max((sum(p.lazy) + sum(k for _, k in p.spikes.values()) for p in self._pieces), default=0)

    def spikes(self):
        """The spikes at single places: a list of (place, orders, number). In one variable place and order are numbers, else tuples."""
        out = []
        for p in self._pieces:
            if len(p.spikes) == self.dimension and not any(p.lazy):
                place = tuple(p.spikes[j][0] for j in range(self.dimension))
                orders = tuple(p.spikes[j][1] for j in range(self.dimension))
                v = Num(_evaluate(p.f, [Num(0)] * self.dimension, {}))
                out.append((place[0], orders[0], v) if self.dimension == 1 else (place, orders, v))
        return sorted(out, key=lambda t: t[:2])

    def __call__(self, *x):
        """The value at a place where it is an ordinary function."""
        if len(x) != self.dimension:
            raise TypeError(f"it has {self.dimension} variable{'s' * (self.dimension > 1)}")
        x, total = [Num(v) for v in x], Num(0)
        if self._rules:
            raise ValueError("this distribution isn't given by a formula")
        for p in self._pieces:
            if p.spikes:
                if all(_same(x[j], a) for j, (a, _) in p.spikes.items()):
                    raise ValueError("it has a spike there, so no value")
                continue
            if any(v is not None and _same(v, x[j]) for j, ends in enumerate(p.box) for v in ends):
                raise ValueError("it jumps there, so it has no value")
            if all(_below(a, v) and _below(v, b) for v, (a, b) in zip(x, p.box)):
                total += Num(_evaluate(_derived(p.f, p.lazy), x, {}))
        return total

    def pair(self, phi, precision=None):
        """The number that it gives for a test function: the integral of the two together.

        phi is a TestFunction such as ``bump(0, 1)``, or a smooth function that dies away quickly. The answer has precision digits, or
        Num.precision if you leave that out. Two variables that belong together, as in ln(x**2 + y**2), take a second or so, and three of
        them up to a minute. A lower precision is faster. If not all digits can be made sure of, you get only those that are. Without the
        C++ core that is so for two variables (up to 9 digits) and three (6) that belong
        together, and a corner leaves about 3.

        >>> T = Distribution(lambda x: ln(abs(x)))
        >>> round(T.derivative().pair(lambda x: x*exp(-x**2)) - sqrt(pi()), 12)
        0
        """
        if not isinstance(phi, TestFunction):
            phi = TestFunction(phi)
        if phi.dimension != self.dimension:
            raise ValueError(f"the test function needs {self.dimension} variable{'s' * (self.dimension > 1)}")
        precision = Num.precision if precision is None else _whole_number(precision, "precision")
        from .nested import _shown
        old = Num.precision
        Num.precision = max(old, precision + 10)
        try:
            total, slip = self._paired(phi, precision + 3)
        finally:
            Num.precision = old
        return _shown(total, slip, precision)

    def _paired(self, phi, precision):
        """(the number for a test function, how wrong it can be)."""
        together, found = {}, []
        for p in self._pieces:                             # one integral for the whole box is faster
            key = (str(p.box),) if not p.spikes else (str(p.box), len(together))
            together.setdefault(key, []).append(p)
        for some in together.values():
            found.append(_paired(some[0], phi, precision, some[1:]))
        together = {}
        for c, rule in self._rules:                        # derivatives of one rule go over to the test function together
            base, orders = rule.source or (rule, [0] * self.dimension)
            if sum(orders):
                new = phi.derivative(*orders) * (c * (-1)**sum(orders))
            else:
                new = phi * c if c != 1 else phi
            together[base.key] = (base, together[base.key][1] + new) if base.key in together else (base, new)
        found += [base.act(new, precision) for base, new in together.values()]
        return sum((v for v, _ in found), Num(0)), sum((slip for _, slip in found), Num(0))

    def __repr__(self):
        by, names = {}, self._names
        for p in self._pieces:
            text = _piece_text(p, names)
            by.setdefault(_box_text(p.box, names), []).append(text)
        parts = []
        for where, texts in by.items():
            text = " + ".join(texts).replace("+ -", "- ")
            parts.append(f"{text} for {where}" if where else text)
        for c, rule in self._rules:
            number = _number_text(c)
            parts.append({"1": "", "-1": "-"}.get(number, number + "*") + rule.text)
        where = [t for t in parts if " for " in t]
        plain = " + ".join(t for t in parts if " for " not in t).replace("+ -", "- ")
        return f"<distribution of {', '.join(names)}: {', '.join(where + [plain] * bool(plain)) or '0'}>"

    def __eq__(self, other):
        try:
            other = self._other(other)
        except ValueError:
            return False
        if other is None:
            return NotImplemented
        rest = self - other
        return not rest._pieces and not rest._rules

    __hash__ = None

    # -- arithmetic --
    def _other(self, x):
        """x as a Distribution of the same variables, or None."""
        if not isinstance(x, Distribution):
            if isinstance(x, (GeneralizedFunction, TestFunction)) or callable(x) and not isinstance(x, Num):
                x = Distribution(x)
            else:
                try:
                    x = Distribution(Num(x), dimension=self.dimension)
                except (TypeError, ValueError):
                    return None
        if x.dimension != self.dimension:
            raise ValueError(f"one has {self.dimension} variables, the other {x.dimension}")
        return x

    def __add__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self._make(self._pieces + other._pieces, self._rules + other._rules, self._names)
    __radd__ = __add__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self + other * -1

    def __rsub__(self, other):
        return self * -1 + other

    def __truediv__(self, k):
        return self * (1 / Num(k))

    def __mul__(self, other):
        if isinstance(other, (int, float, complex, Num)) and not isinstance(other, bool):
            k = Num(other)
            return self._make([p.times(_K(k)) for p in self._pieces], [(c * k, r) for c, r in self._rules], self._names)
        other = self._other(other)
        if other is None:
            return NotImplemented
        if other._rules or self._rules:
            some, smooth = (self, other) if self._rules else (other, self)
            if smooth._rules or len(smooth._pieces) != 1 or not _whole_smooth(smooth._pieces[0]):
                raise ValueError("this can only be multiplied by a smooth function")
            g = smooth._pieces[0].f
            rules = [(c, _Rule(lambda phi, digits, act=r.act: act(phi * _Formula(g, self._names), digits),
                               f"{_factor_text(g, self._names)}*{r.text}", ("times", g.key, r.key))) for c, r in some._rules]
            return self._make([t for p in some._pieces for t in _product(p, smooth._pieces[0])], rules, self._names)
        return self._make([t for p in self._pieces for q in other._pieces for t in _product(p, q)], [], self._names)
    __rmul__ = __mul__

    # -- what you can do with it --
    def derivative(self, *orders):
        """The derivative: how often by each variable, or once if there is only one variable.

        >>> Distribution(lambda x, y: x*y, on=[(0, None), (None, None)]).derivative(2, 0)
        <distribution of x, y: y*delta(x)>
        """
        orders = _read_orders(orders, self.dimension)
        pieces = self._pieces
        for j, count in enumerate(orders):
            for _ in range(count):
                pieces = _tidied([t for p in pieces for t in _slopes(p, j)])
        rules = self._rules
        if any(orders) and rules:
            sign = (-1)**sum(orders)
            rules = [(c, _derived_rule(r, orders, self._names)) for c, r in rules]
        return self._make(pieces, rules, self._names)

    def apply(self, operator):
        """What a differential operator makes of it. The operator is a polynomial in the derivatives by each variable, with numbers in front.

        >>> Distribution(lambda x: exp(-abs(x))).apply(lambda D: D**2 - 1)
        <distribution of x: -2*delta(x)>
        """
        out = self._make([], [], self._names)
        for orders, c in _operator(operator, self.dimension).items():
            out = out + self.derivative(orders) * c
        return out

    def scale(self, *factors):
        """T(c x): the same with another scale, one number for each variable. -1 is the mirror image.

        >>> Distribution.delta(1).scale(2)
        <distribution of x: delta(x - 0.5)/2>
        """
        if len(factors) == 1 and self.dimension > 1:
            factors *= self.dimension
        factors = [_number(c) for c in factors]
        if len(factors) != self.dimension or any(not c for c in factors):
            raise ValueError("give one number that isn't 0 for each variable")
        return self._moved(factors, [Num(0)] * self.dimension)

    def shift(self, *places):
        """The same moved by a number for each variable: T(x - a)."""
        places = [_number(a) for a in places]
        if len(places) != self.dimension or None in places:
            raise ValueError("give one number for each variable")
        return self._moved([Num(1)] * self.dimension, [-a for a in places])

    def _moved(self, c, b):
        """T(c x + b)."""
        n, pieces = self.dimension, []
        inside = [_K(c[j]) * Expr("x", j) + _K(b[j]) for j in range(n)]
        for p in self._pieces:
            f, box, spikes = _put(p.f, inside, {}), [], {}
            for j in range(n):
                low, high = (None if v is None else (v - b[j]) / c[j] for v in p.box[j])
                box.append((low, high) if c[j] > 0 else (high, low))
                f = f / _K(c[j]**p.lazy[j])        # (D F)(c x) is D(F(c x))/c
                if j in p.spikes:
                    a, k = p.spikes[j]
                    spikes[j] = (a - b[j]) / c[j], k
                    f = f / _K(abs(c[j]) * c[j]**k)
            pieces.append(_Piece(_simplify(f), box, spikes, p.lazy))
        size = Num(1)
        for v in c:
            size *= abs(v)

        def moved(phi):                            # phi((x - b)/c)
            back = [(Expr("x", j) - _K(b[j])) / _K(c[j]) for j in range(n)]
            box = []
            for j, (low, high) in enumerate(phi._box):
                low, high = (None if v is None else c[j] * v + b[j] for v in (low, high))
                box.append((low, high) if c[j] > 0 else (high, low))
            return TestFunction._make(_put(phi._tree, back, {}), phi._names, box)
        same = all(_same(v, Num(1)) for v in c) and not any(b)
        rules = self._rules if same else [
            (k, _Rule(lambda phi, digits, act=r.act: _times(act(moved(phi), digits), 1 / size), f"({r.text}, moved)",
                      ("moved", tuple(map(str, c)), tuple(map(str, b)), r.key))) for k, r in self._rules]
        return self._make(pieces, rules, self._names)

    def tensor(self, other):
        """The product T(x) S(y), in all variables of both.

        >>> Distribution.delta(0).tensor(Distribution.step(0))
        <distribution of x, y: delta(x) for y > 0>
        """
        if not isinstance(other, Distribution):
            other = Distribution(other)
        if self._rules or other._rules:
            raise ValueError("this needs distributions that are made of formulas")
        n, m = self.dimension, other.dimension
        pieces = []
        for p in self._pieces:
            for q in other._pieces:
                g = _put(q.f, [Expr("x", n + j) for j in range(m)], {})
                pieces.append(_Piece(p.f * g, p.box + q.box, {**p.spikes, **{n + j: v for j, v in q.spikes.items()}}, p.lazy + q.lazy))
        return self._make(pieces, [], _names(n + m))

    def convolve(self, other):
        """The convolution with another distribution, as a formula, or with a TestFunction, as an ordinary smooth function.

        One of the two must be bounded, or both must have an end on the same side. Spikes work with everything. Functions
        must be made of powers, exp, sin and cos, and in several variables of products of functions of one variable.

        >>> square = Distribution(1, on=(0, 1))
        >>> square.convolve(square)
        <distribution of x: x for 0 < x < 1, 2 - x for 1 < x < 2>
        >>> Distribution.delta(0, orders=1).convolve(square)
        <distribution of x: delta(x) - delta(x - 1)>
        >>> f = Distribution.step(0).convolve(bump())
        >>> round(f(2), 10)
        0.4439938162
        """
        if isinstance(other, TestFunction):
            if other.dimension != self.dimension:
                raise ValueError("the two have different numbers of variables")
            return _Smoothed(self, other)
        from .convolutions import _convolution
        other = self._other(other)
        if other is None:
            raise TypeError("give a Distribution or a TestFunction")
        if self._rules or other._rules:
            some, spikes = (self, other) if self._rules else (other, self)
            if spikes._rules or any(len(p.spikes) != self.dimension for p in spikes._pieces):
                raise ValueError("this can only be convolved with spikes and with test functions")
            out = self._make([], [], self._names)
            for p in spikes._pieces:
                place, orders = [p.spikes[j][0] for j in range(self.dimension)], [p.spikes[j][1] + p.lazy[j] for j in range(self.dimension)]
                out = out + some.derivative(orders).shift(*place) * Num(_evaluate(p.f, [Num(0)] * self.dimension, {}))
            return out
        return self._make([t for p in self._pieces for q in other._pieces for t in _convolution(p, q)], [], self._names)

    def smoothed(self, radius):
        """The convolution with a bump of this radius and integral 1: an ordinary smooth function that is close to it.

        >>> f = Distribution.step(0).smoothed("0.5")
        >>> f(-1), round(f(0), 10), round(f(1), 10)
        (0, 0.5, 1)
        """
        b = bump([0] * self.dimension if self.dimension > 1 else 0, radius)
        return self.convolve(b * (1 / b.integral()))

    def to_generalized(self):
        """The same as a GeneralizedFunction, if it is made of powers of x, waves, steps and spikes in one variable."""
        if self.dimension != 1 or self._rules:
            raise ValueError("this needs a distribution of one variable that is made of formulas")
        from ..fourier_analysis.generalized_functions import unit_step
        out = GeneralizedFunction(0)
        for p in self._pieces:
            if p.spikes:
                a, k = p.spikes[0]
                new = GeneralizedFunction._make([("spike", k, a, 0, Num(_evaluate(p.f, [Num(0)], {})))])
            else:
                pole = _pole(p)
                if pole is not None:              # derivatives of ln(abs(x)) are poles
                    new = GeneralizedFunction._make([pole])
                else:
                    try:
                        new = GeneralizedFunction(_Formula(p.f, ["t"]))
                    except ValueError:
                        raise ValueError(f"{_Formula(p.f, self._names).text} isn't made of powers and waves") from None
                    low, high = p.box[0]
                    if low is not None and high is not None:
                        new = new * (unit_step(low) - unit_step(high))
                    elif low is not None:
                        new = new * unit_step(low)
                    elif high is not None:
                        new = new * (GeneralizedFunction(1) - unit_step(high))
                    new = new.derivative(p.lazy[0]) if p.lazy[0] else new
            out = out + new
        return out

    def fourier_transform(self):
        """The Fourier transform, the integral of this times ``e**(-i w x)``, as a distribution of w. It must be made of powers of x, waves,
        steps and spikes in one variable.

        >>> Distribution(lambda x: cos(2*x)).fourier_transform()
        <distribution of w: pi()*delta(w - 2) + pi()*delta(w + 2)>
        """
        out = Distribution(self.to_generalized().fourier_transform())
        out._names = ["w"]
        return out

    def agrees(self, other, count=5):
        """Do the two give the same numbers for some test functions, to about 6 digits? This works for all distributions, while == is only for
        formulas."""
        other = self._other(other)
        if other is None:
            raise TypeError("give a Distribution")
        if self == other:
            return True
        for i in range(_whole_number(count, "count")):
            center = [Num((i * (17 + 11 * j) + 5 * j + 1) % 13 - 6) / 7 for j in range(self.dimension)]
            phi = bump(center, 1 + Num(i % 3) / 2)
            a, b = self.pair(phi), other.pair(phi)
            if abs(a - b) > Num("1e-6") * max(abs(a), abs(b), phi.integral()):
                return False
        return True


class _Smoothed:
    """x -> T(phi(x - .)), what the convolution with a test function is."""

    def __init__(self, T, phi):
        self.T, self.phi, self._names = T, phi, T._names

    def __call__(self, *x):
        n = len(self._names)
        if len(x) != n:
            raise TypeError(f"this function has {n} variables")
        if any(isinstance(v, Expr) for v in x):
            raise _CantWrite("a convolution with a test function isn't a formula")
        x = [Num(v) for v in x]
        tree = _put(self.phi._tree, [_K(x[j]) - Expr("x", j) for j in range(n)], {})
        box = [(None if b is None else v - b, None if a is None else v - a) for v, (a, b) in zip(x, self.phi._box)]
        return self.T.pair(TestFunction._make(tree, self._names, box))

    def derivative(self, *orders):
        """The derivative goes over to the test function."""
        return _Smoothed(self.T, self.phi.derivative(*orders))

    def __repr__(self):
        return f"<smooth function of {', '.join(self._names)}: convolution with a test function>"


# ---- helpers of the class ----

def _check(piece):
    """An error if the integral over a small box isn't finite, as far as it can be seen from one variable at a time."""
    for j, places in _kinks(piece.f).items():
        low, high = piece.box[j]
        if _variables(piece.f) != {j}:
            continue
        for a in places:
            for side in (1, -1):
                if side > 0 and not (low is None or a >= low or _same(a, low)) or side > 0 and high is not None and not a < high:
                    continue
                if side < 0 and not (high is None or a <= high or _same(a, high)) or side < 0 and low is not None and not a > low:
                    continue
                sizes = []
                for e in (Num(10)**-12, Num(10)**-24):
                    x = [Num(0)] * len(piece.box)
                    x[j] = a + side * e
                    try:
                        sizes.append(abs(Num(_evaluate(piece.f, x, {}))) * e)
                    except (ArithmeticError, ValueError):
                        raise ValueError(f"this function has no value next to {_place_text(a)}") from None
                if sizes[1] and sizes[1] > sizes[0] * Num("0.9"):
                    raise ValueError(f"the integral of this function isn't finite around {_place_text(a)}. For 1/x there is "
                                     f"Distribution(principal_value()), and for other powers Distribution.power")


def _pole(p):
    """A derivative of c*ln(abs(x - a)) as the term of a GeneralizedFunction, or None."""
    places = _kinks(p.f).get(0, [])
    if not p.lazy[0] or p.box[0] != (None, None) or len(places) != 1:
        return None
    a, k = places[0], p.lazy[0]
    f = _call("ln", _call("abs", Expr("x", 0) - _K(a)))
    try:
        x = [a + Num("0.3")]
        c = Num(_evaluate(p.f, x, {})) / Num(_evaluate(f, x, {}))
    except (ArithmeticError, ValueError):
        return None
    if not _vanishes(p.f - _K(c) * f, p.box, [p.f, _K(c) * f]):
        return None
    from ..transforms.fourier_series import _written
    c = Num(_evaluate(_written(c, Num.precision - 8, Num.precision), [], {}))
    return "pole", k, a, 0, c * (-1)**(k - 1) * factorial(k - 1)


def _of_generalized(G):
    from ..transforms.fourier_series import _written
    pieces, x, terms = [], Expr("x", 0), G._each()
    for kind, k, a, b, c in terms:
        wave = _K(1)
        if b:                                      # exp(i b x) and exp(-i b x) together are cos and sin
            other = next((t[4] for t in terms if t[:4] == (kind, k, a, -b)), None)
            turn = _written(abs(b), Num.precision - 8, Num.precision) * x
            if other is None:
                wave = _call("exp", _K(I if b > 0 else -I) * turn)
            elif b < 0:
                continue
            else:
                wave = _simplify(_K(c + other) * _call("cos", turn) + _K(I * (c - other)) * _call("sin", turn))
                c = Num(1)
        whole = [(None, None)]
        if kind == "spike":
            pieces.append(_Piece(_K(c), whole, {0: (a, k)}))
        elif kind == "power":
            pieces.append(_Piece(_K(c) * x**k * wave, whole))
        elif kind == "sign":
            f = (x - _K(a))**k * wave if a else x**k * wave
            pieces += [_Piece(_K(c) * f, [(a, None)]), _Piece(_K(-c) * f, [(None, a)])]
        else:                                      # 1/x**k is a derivative of ln(abs(x))
            pole = _Piece(_K(c * (-1)**(k - 1) / factorial(k - 1)) * _call("ln", _call("abs", x - _K(a))), whole, lazy=(k,))
            pieces += _product(pole, _Piece(wave, whole)) if b else [pole]
    return pieces, []


def _of_pieces(f):
    """The pieces of a function from piecewise()."""
    out, found = [], f._sets()
    if found is None:
        if f.otherwise is not None or any(callable(where) or not f._is_box(where) for _, where in f.pieces):
            raise ValueError("in several variables, the pieces must be boxes without otherwise")
        boxes = [(g, _read_box(where, f.count)) for g, where in f.pieces]
        if any(_common(a, b) for i, (_, a) in enumerate(boxes) for _, b in boxes[:i]):
            raise ValueError("the pieces must not overlap")
    else:
        boxes = []
        for g, places in found:
            for low, high in places._pairs():      # (-1, 0 or 1 for infinity, the number, which side of it)
                a, b = None if low[0] else low[1], None if high[0] else high[1]
                if _below(a, b):                  # single points don't count
                    boxes.append((g, [(a, b)]))
    for g, box in boxes:
        if callable(g) and not isinstance(g, Num):
            tree, _ = _trace(g)
            if tree is None:
                raise ValueError("each piece must be a formula")
        else:
            tree = _K(g)
        piece = _Piece(_simplify(tree), box)
        _check(piece)
        out.append(piece)
    return out


def _whole_smooth(p):
    return not p.spikes and not any(p.lazy) and all(e == (None, None) for e in p.box) and _is_smooth(p.f, p.box)


def _product(p, q):
    """The product of two pieces, as a list of pieces. An error where it has no meaning."""
    n = len(p.box)
    if any(q.lazy) and not any(p.lazy):
        p, q = q, p
    if any(p.lazy):
        if not _whole_smooth(q):
            raise ValueError("a distribution like D(ln(abs(x))) can only be multiplied by a smooth function")
        j = next(j for j, k in enumerate(p.lazy) if k)        # g D(T) = D(g T) - g' T
        inside = p.but(lazy=[k - (i == j) for i, k in enumerate(p.lazy)])
        first = [t for v in _product(inside, q) for t in _slopes(v, j)]
        slope = _simplify(_diff(q.f, {}, j))
        return first if _is_c(slope, 0) else first + _product(inside, q.but(f=_simplify(-slope)))
    for j in p.spikes.keys() & q.spikes.keys():
        if _same(p.spikes[j][0], q.spikes[j][0]):
            raise ValueError("the product of two distributions that are singular at the same place has no meaning")
        return []
    for some, other in ((p, q), (q, p)):
        for j, (a, k) in some.spikes.items():
            low, high = other.box[j]
            if low is not None and _same(a, low) or high is not None and _same(a, high):
                raise ValueError("a spike times a jump at the same place has no meaning")
            if not (_below(low, a) and _below(a, high)):
                return []
            near = [(a, a) if i == j else e for i, e in enumerate(other.box)]
            if not _is_smooth(other.f, near):
                raise ValueError("a spike can only be multiplied by a function that is smooth there")
    box = _common(p.box, q.box)
    if box is None:
        return []
    spikes = {**p.spikes, **q.spikes}
    terms = [(p.f * q.f, {})]
    for j, (a, k) in spikes.items():              # g(x) delta^(k)(x - a), by Leibniz' rule
        new = []
        for f, done in terms:
            for i in range(k + 1):
                slope = _set(_derived(f, [i * (m == j) for m in range(n)]), j, a, n)
                new.append((slope * _K((-1)**i * binomial(k, i)), {**done, j: (a, k - i)}))
        terms = new
    return [_Piece(_simplify(f), box, done) for f, done in terms if not _is_c(f, 0)]


def _operator(P, n):
    """{orders: number} for a polynomial in the derivatives."""
    if isinstance(P, dict):
        return P
    if not callable(P):
        raise TypeError("the operator must be a function like lambda D: D**2 + 1")
    tree, names = _trace(P)
    if tree is None:
        raise ValueError(f"the operator must be a polynomial in the derivatives: {_trace.why}")
    if len(names) != n:
        raise ValueError(f"the operator has {len(names)} variables, but there are {n}")

    def read(t):
        if t.op == "x":
            return {tuple(int(i == t.args[0]) for i in range(n)): Num(1)}
        if not _variables(t):
            return {(0,) * n: Num(_evaluate(t, [], {}))}
        if t.op == "neg":
            return {k: -v for k, v in read(t.args[0]).items()}
        if t.op in "+-":
            out = read(t.args[0])
            for k, v in read(t.args[1]).items():
                out[k] = out.get(k, Num(0)) + (v if t.op == "+" else -v)
            return out
        if t.op == "*":
            return times(read(t.args[0]), read(t.args[1]))
        if t.op == "/" and not _variables(t.args[1]):
            c = Num(_evaluate(t.args[1], [], {}))
            return {k: v / c for k, v in read(t.args[0]).items()}
        if t.op == "**" and _is_c(t.args[1]) and t.args[1].args[0].is_integer() and t.args[1].args[0] >= 0:
            out, base = {(0,) * n: Num(1)}, read(t.args[0])
            for _ in range(int(t.args[1].args[0])):
                out = times(out, base)
            return out
        raise ValueError("the operator must be a polynomial in the derivatives, with numbers in front")

    def times(a, b):
        out = {}
        for k, v in a.items():
            for m, w in b.items():
                key = tuple(i + j for i, j in zip(k, m))
                out[key] = out.get(key, Num(0)) + v * w
        return out
    return {k: v for k, v in read(tree).items() if v}


# ---- text ----

def _lazy_text(orders, names):
    if len(names) == 1:
        return "D" if orders[0] == 1 else f"D**{orders[0]}"
    return "*".join(f"D_{name}" + (f"**{k}" if k > 1 else "") for name, k in zip(names, orders) if k)


def _nicer(t):
    """The formula with fractions and roots instead of long decimals."""
    if t.op == "c" and not t.args[0].is_integer():
        v = t.args[0]
        from ..transforms.fourier_series import _written
        if v.is_real():
            return _written(v, Num.precision - 8, Num.precision)
        return _written(v.imag, Num.precision - 8, Num.precision) * _K(I) if not v.real and v.imag != 1 else t
    if not any(isinstance(a, Expr) for a in t.args):
        return t
    args = [_nicer(a) if isinstance(a, Expr) else a for a in t.args]
    return Expr(t.op, *args)


def _plain(text):
    """Text that is only for reading: 1/3 instead of what Python needs, and long numbers with 10 digits."""
    return _short(text).replace("Num(1)", "1")


def _factor_text(t, names):
    text, level = _text(t, names)
    return text if level >= 2 else f"({text})"


def _piece_text(p, names):
    parts = []
    for j, (a, k) in sorted(p.spikes.items()):
        inside = names[j] if not a or _same(a, Num(0)) else f"{names[j]} {'-' if a > 0 else '+'} {_place_text(abs(a))}"
        parts.append(("delta" + "'" * k if k < 4 else f"delta^({k})") + f"({inside})")
    f = _simplify(_nicer(p.f))
    spikes = "*".join(parts)
    if any(p.lazy):
        front = _K(1)
        if f.op in ("*", "/", "neg") and not p.spikes:          # numbers go outside
            sign = f.op == "neg"
            f = f.args[0] if sign else f
            if f.op == "/" and not _variables(f.args[1]):
                front, f = front / f.args[1], f.args[0]
            if f.op == "*" and not _variables(f.args[0]):
                front, f = front * f.args[0], f.args[1]
            front = -front if sign else front
        inside = _plain(_text(f, names)[0]) if not spikes else spikes if _is_c(f, 1) else f"{_plain(_factor_text(f, names))}*{spikes}"
        text = f"{_lazy_text(p.lazy, names)}({inside})"
        if _is_c(front, 1):
            return text
        if _is_c(front, -1):
            return "-" + text
        return f"{_plain(_factor_text(_simplify(front), names))}*{text}"
    if not parts:
        return _plain(_text(f, names)[0])
    sign = f.op == "neg" or f.op == "c" and f.args[0].is_real() and f.args[0] < 0
    f = _simplify(-f) if sign else f
    if _is_c(f, 1):
        text = spikes
    elif f.op == "/" and not _variables(f.args[1]):
        top = _factor_text(f.args[0], names)
        top = "" if top in ("1", "Num(1)") else top + "*"
        text = f"{top}{spikes}/{_text(f.args[1], names)[0] if _text(f.args[1], names)[1] > 2 else '(' + _text(f.args[1], names)[0] + ')'}"
    elif not _variables(f) and f.op == "c":
        text = f"{_number_text(f.args[0])}*{spikes}"
    else:
        text = f"{_factor_text(f, names)}*{spikes}"
    return "-" * sign + _plain(text)
