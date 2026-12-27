"""The chance of an event and the mean of a formula, for any formulas in independent random variables.

Each random variable is a formula in independent sources. First, sources that are only added are joined into
one when their sum has a known law. What is left is added up over the discrete ones, and integrated over the
continuous ones but the last. For the last one, the event is a few intervals whose ends are found from the
formula, and the cdf gives their chance.
"""

from itertools import count, product

from ..core.expressions import _as_expr, _diff, _evaluate, _K, _simplify, _terms, Expr
from ..core.functions import asinh, exp, ln, sinh, sqrt
from ..core.num import Num
from .formulas import (
    _count_of, _ids, _isolated, _linear_parts, _multiplied_out, _put_in, _TooMany, _zeros)
from .integrating import _integrated, _ordered
from .laws import _as_table, _infinite, _summed, Gamma, HALF, Normal

__all__ = []

_numbers = count()
_ENOUGH = 2000000                 # combinations of values that are looked at
_NUMERIC = 28                     # digits to work with where there are integrals


class _Source:
    """Something random that nothing else has an influence on. law is what one number does. Several numbers that
    belong together have rows, a list of (values, chance), or a density f of all of them with their ranges."""

    def __init__(self, law=None, rows=None, f=None, ranges=None):
        self.law, self.rows, self.f = law, rows, f
        self.region = True                  # a condition that the values of a density always meet
        size = 1 if law is not None else len(rows[0][0]) if rows is not None else len(ranges)
        self.ids = tuple(next(_numbers) for _ in range(size))
        self.ranges = [_Range(*r) for r in ranges] if ranges else None

    @property
    def discrete(self):
        return self.rows is not None or self.law is not None and self.law.lattice

    def law_of(self, var):
        """The law of one number. For a density of several, only where it lives."""
        return self.law if self.law is not None else self.ranges[self.ids.index(var)]

    def trees(self):
        return [Expr("x", k) for k in self.ids]


def _with_values(sources):
    """Every combination of the values of some discrete sources: (their numbers, the chance)."""
    if not sources:
        yield {}, Num(1)
        return
    first, rest = sources[0], sources[1:]
    rows = first.rows if first.rows is not None else [((Num(k),), first.law.pdf(Num(k))) for k in first.law.values()]
    for env, p in _with_values(rest):
        for values, q in rows:
            yield env | dict(zip(first.ids, values)), p * q


class _Range:
    """Where a number with others in its density lives."""

    exact = lattice = False

    def __init__(self, low, high, marks=()):
        self.low, self.high, self._marks = low, high, list(marks)

    def marks(self):
        return self._marks

    def middle(self):
        if self._marks:
            return self._marks[len(self._marks) // 2]
        return (self.low + self.high) / 2 if self.low is not None and self.high is not None else \
            self.low + 1 if self.low is not None else self.high - 1 if self.high is not None else Num(0)

    def quantile(self, p, upper=False):
        end = self.high if upper else self.low
        return end if end is not None else self.middle() + (30 if upper else -30)


# ---------------------------------------------------------------------------
# Conditions, as trees: ("and", ...), ("or", ...), ("not", one), (">", formula) and so on, True or False
# ---------------------------------------------------------------------------

def _holds(relation, v):
    if not v.is_real():
        raise ValueError(f"this event compares {v}, which isn't real")
    return v > 0 if relation == ">" else v >= 0 if relation == ">=" else not v if relation == "==" else bool(v)


def _near_zero(v, tree, numbers=()):
    """v, but 0 if it is only what rounding left next to the numbers that made it."""
    if v:
        size = max([abs(x) for x in numbers] + [abs(c) for c in _constants(tree)], default=Num(0))
        if abs(v) <= size * Num(10) ** (12 - Num.precision):
            return Num(0)
    return v


def _constants(tree):
    if tree.op == "c":
        return [tree.args[0]]
    return [c for a in tree.args if isinstance(a, Expr) for c in _constants(a)]


def _true(event, env):
    """Whether the event happens for these numbers."""
    if isinstance(event, bool):
        return event
    op = event[0]
    if op == "and":
        return all(_true(e, env) for e in event[1:])
    if op == "or":
        return any(_true(e, env) for e in event[1:])
    if op == "not":
        return not _true(event[1], env)
    return _holds(op, _near_zero(_evaluate(event[1], env, {}), event[1], env.values()))


def _joined(op, parts):
    """and or or of events, without those that are already known."""
    out = []
    for p in parts:
        if isinstance(p, bool):
            if p == (op == "or"):
                return p
        elif p[0] == op:
            out += p[1:]
        else:
            out.append(p)
    return (op == "and") if not out else out[0] if len(out) == 1 else (op, *out)


def _opposite(event):
    return not event if isinstance(event, bool) else event[1] if event[0] == "not" else ("not", event)


def _leaves(event):
    if isinstance(event, bool):
        return []
    if event[0] in ("and", "or", "not"):
        return [leaf for part in event[1:] for leaf in _leaves(part)]
    return [event]


def _changed(event, change, numbers=()):
    """The event with change(formula) for each formula. Those without variables become True or False."""
    if isinstance(event, bool):
        return event
    if event[0] in ("and", "or"):
        return _joined(event[0], [_changed(e, change, numbers) for e in event[1:]])
    if event[0] == "not":
        return _opposite(_changed(event[1], change, numbers))
    tree = change(event[1])
    if not _ids(tree):
        return _holds(event[0], _near_zero(_evaluate(tree, {}, {}), event[1], numbers))
    return (event[0], tree)


def _event_ids(event):
    return frozenset().union(*[_ids(tree) for _, tree in _leaves(event)])


def _only(sources, ids):
    """Those of the sources, {number: source}, that these variables belong to."""
    return {k: sources[v] for v in ids for k in sources[v].ids}


def _groups(sets, sources):
    """Which of these sets of variables have a source in common, directly or through others: lists of places."""
    groups = []
    for place, ids in enumerate(sets):
        ids, places = {k for v in ids for k in sources[v].ids}, [place]
        for group in [g for g in groups if g[0] & ids]:
            groups.remove(group)
            ids, places = ids | group[0], group[1] + places
        groups.append((ids, places))
    return [sorted(places) for _, places in groups]


# ---------------------------------------------------------------------------
# Fewer sources
# ---------------------------------------------------------------------------

def _forms(tree, out):
    """Every sum in a formula as {variable: factor}, also of a single variable, for all sums inside it."""
    form = {}
    for c, factors in _terms(tree, {}).values():
        one = next(iter(factors.values()), None)
        if len(factors) == 1 and one[0].op == "x" and one[1] == 1 and c[0].is_real():
            form[one[0].args[0]] = c[0] / c[1]
            continue
        for base, _ in factors.values():
            if base.op == "x":
                out.append({base.args[0]: Num(1)})
            elif base.op in ("+", "-", "*", "/", "neg"):
                _forms(base, out)
            else:
                for part in base.args:
                    if isinstance(part, Expr) and _ids(part):
                        _forms(part, out)
    if form:
        out.append(form)


def _merged(trees, sources):
    """The same formulas with fewer sources: those that are always added in the same proportion become one if
    their sum has a known law. The square of a normal variable is a gamma variable."""
    trees, sources = _squares(trees, sources)
    trees, sources = _turned(trees, sources)
    forms = []
    for t in trees:
        _forms(t, forms)
    groups = {}
    for v in sorted(set().union(*forms)) if forms else ():
        if sources[v].law is None:
            continue
        row = [form.get(v, Num(0)) for form in forms]
        first = next(c for c in row if c)
        old, Num.precision = Num.precision, Num.precision - 10
        key = tuple(str(c / first) for c in row)
        Num.precision = old
        groups.setdefault(key, []).append((first, v))
    for members in groups.values():
        joined = _summed([(first, sources[v].law) for first, v in members]) if len(members) > 1 else members
        if len(joined) >= len(members):
            continue
        new, total = dict(sources), _K(0)
        for factor, law in joined:
            source = _Source(law)
            new[source.ids[0]] = source
            total = total + factor * Expr("x", source.ids[0])
        gone, first = {v for _, v in members}, members[0]

        def join(form):
            """The sum with the new sources in place of those of this group."""
            rest = _sum_of({v: c for v, c in form.items() if v not in gone})
            return rest + form[first[1]] / first[0] * total if first[1] in form else rest
        trees, sources = [_rebuilt(t, join) if _ids(t) & gone else t for t in trees], new
    return trees, sources


def _sum_of(form):
    total = _K(0)
    for v, c in form.items():
        total = total + c * Expr("x", v)
    return total


def _rebuilt(tree, change):
    """The formula with change({variable: factor}) in place of every sum of variables in it."""
    form, total = {}, _K(0)
    for c, factors in _terms(tree, {}).values():
        number, one = c[0] / c[1], next(iter(factors.values()), None)
        if len(factors) == 1 and one[0].op == "x" and one[1] == 1 and c[0].is_real():
            form[one[0].args[0]] = number
            continue
        product_ = _K(number)
        for base, power in factors.values():
            if base.op == "x" or base.op in ("+", "-", "*", "/", "neg"):
                new = _rebuilt(base, change)
            else:
                new = Expr(base.op, *[_rebuilt(a, change) if isinstance(a, Expr) and _ids(a) else a for a in base.args])
            product_ = product_ * (new if power == 1 else new ** _as_expr(power))
        total = total + product_
    return _simplify_unless_extreme(total + change(form) if form else total)


def _turned(trees, sources):
    """Normal variables that are only there in some sums, as standard normal ones: the first sum has only the first
    of them, the second only two, and so on. Independent normal variables stay independent when you turn them."""
    if sum(isinstance(sources[v].law, Normal) for t in trees for v in _ids(t)) < 2:
        return trees, sources
    forms = []
    for t in trees:
        _forms(t, forms)
    normal = sorted(v for v in set().union(*forms) if isinstance(sources[v].law, Normal)) if forms else []
    if len(normal) < 2:
        return trees, sources
    forms.sort(key=lambda form: len(form) == 1)
    rows = [[form.get(v, Num(0)) * sources[v].law.sd for v in normal] for form in forms]
    axes, clean = [], {}
    tiny = Num(10) ** (15 - Num.precision)

    def parts(row):
        """The row in terms of the axes, with what is only rounding as 0. A new axis if it takes one."""
        size, rest, out = sqrt(sum((c * c for c in row), Num(0))), list(row), []
        for axis in axes:
            along = sum((a * b for a, b in zip(axis, rest)), Num(0))
            rest = [r - along * a for r, a in zip(rest, axis)]
            out.append(along if abs(along) > tiny * size else Num(0))
        left = sqrt(sum((c * c for c in rest), Num(0)))
        if left > tiny * size:
            axes.append([c / left for c in rest])
            out.append(left)
        return out
    for form, row in zip(forms, rows):
        if any(row):
            clean[_row_key(form, normal)] = parts(row)
    if len(axes) == len(normal) and not any(len(form.keys() & set(normal)) > 1 for form in forms):
        return trees, sources
    new, made = dict(sources), []
    for _ in axes:
        source = _Source(Normal(Num(0), Num(1)))
        new[source.ids[0]] = source
        made.append(source.ids[0])

    def turn(form):
        out = _sum_of({v: c for v, c in form.items() if v not in normal})
        if form.keys() & set(normal):
            mean = sum((c * sources[v].law.mean for v, c in form.items() if v in normal), Num(0))
            out = out + _sum_of({v: c for v, c in zip(made, clean[_row_key(form, normal)]) if c}) + mean
        return out
    return [_rebuilt(t, turn) for t in trees], new


def _row_key(form, normal):
    return tuple(str(form[v]) if v in form else "" for v in normal)


def _squares(trees, sources):
    """Normal variables around 0 that are only there as squares, as gamma variables."""
    ids = frozenset().union(*[_ids(t) for t in trees])
    fit = [v for v in ids if isinstance(sources[v].law, Normal) and not sources[v].law.mean]
    if not fit:
        return trees, sources

    def is_square(t):
        return t.op == "**" and t.args[0].op == "x" and t.args[1].op == "c" and t.args[1].args[0].is_integer() \
            and t.args[1].args[0] > 0 and not int(t.args[1].args[0]) % 2

    def alone(t):
        """The variables that are there without a square."""
        if t.op == "x":
            return {t.args[0]}
        return set() if is_square(t) else set().union(*[alone(a) for a in t.args if isinstance(a, Expr)])
    trees = [_simplify_unless_extreme(t) for t in trees]
    fit = set(fit) - set().union(*[alone(t) for t in trees])
    if not fit:
        return trees, sources
    sources, new = dict(sources), {}
    for v in fit:
        source = _Source(Gamma(HALF, 2 * sources[v].law.sd ** 2))
        sources[source.ids[0]], new[v] = source, Expr("x", source.ids[0])

    def change(t):
        if is_square(t) and t.args[0].args[0] in new:
            return new[t.args[0].args[0]] ** _K(int(t.args[1].args[0]) // 2)
        return Expr(t.op, *[change(a) if isinstance(a, Expr) else a for a in t.args])
    return [change(t) for t in trees], sources


def _simple_law(tree, sources):
    """The law of a formula if it has a simple one, else None."""
    (tree,), sources = _merged([tree], sources)
    linear, other = _linear_parts(tree)
    if other or len(linear) != 1:
        return None
    (var, a), = linear.items()
    law = sources[var].law
    if law is None:
        return None
    b = _evaluate(tree, {var: Num(0)}, {})
    return law if a == 1 and not b else (_as_table(law) or law).affine(a, b)


def _range(tree, sources):
    """The lowest and the highest value that a formula can have (None: no end), or wider than that if a variable is
    in it more than once."""
    op, args = tree.op, tree.args
    if op == "x":
        if sources[args[0]].rows is not None:
            place = sources[args[0]].ids.index(args[0])
            values = [row[0][place] for row in sources[args[0]].rows]
            return min(values), max(values)
        law = sources[args[0]].law_of(args[0])
        return law.low, law.high
    if not _ids(tree):
        value = _evaluate(tree, {}, {})
        return value, value
    if op == "of":
        ends = [_range(a, sources) for a in args[1:]]
        lows, highs = [a for a, _ in ends], [b for _, b in ends]
        if args[0] == "largest":
            return (max(a for a in lows if a is not None) if any(a is not None for a in lows) else None,
                    None if None in highs else max(highs))
        return (None if None in lows else min(lows),
                min(b for b in highs if b is not None) if any(b is not None for b in highs) else None)
    a, b = _range(args[1] if op == "f" else args[0], sources)
    if op == "neg":
        return None if b is None else -b, None if a is None else -a
    if op in ("+", "-"):
        c, d = _range(args[1], sources)
        if op == "-":
            c, d = None if d is None else -d, None if c is None else -c
        return None if None in (a, c) else a + c, None if None in (b, d) else b + d
    if op == "/" and not _ids(args[1]):
        op, args = "*", (args[0], _K(1 / _evaluate(args[1], {}, {})))
    if op == "*":
        c, d = _range(args[1], sources)
        if c is not None and c == d or a is not None and a == b:
            k, a, b = (c, a, b) if c is not None and c == d else (a, c, d)
            a, b = (None if x is None else x * k for x in (a, b))
            return (a, b) if k > 0 else (b, a)
        if a is not None and c is not None and a >= 0 and c >= 0:
            return a * c, None if None in (b, d) else b * d
        if None not in (a, b, c, d):
            corners = [a * c, a * d, b * c, b * d]
            return min(corners), max(corners)
        return None, None
    if op == "/":
        c, d = _range(args[1], sources)
        if a is not None and c is not None and a >= 0 and c >= 0:
            return (Num(0) if d is None else a / d), None if b is None or not c else b / c
        return None, None
    if op == "f" and args[0] in ("exp", "sqrt", "ln", "sinh", "asinh"):
        f = {"exp": exp, "sqrt": sqrt, "ln": ln, "sinh": sinh, "asinh": asinh}[args[0]]
        return (Num(0) if args[0] == "exp" else None) if a is None or args[0] == "ln" and a <= 0 else f(a), \
            None if b is None else f(b)
    if op == "f" and args[0] in ("sin", "cos"):
        return Num(-1), Num(1)
    if op == "f" and args[0] == "abs" or op == "**" and not _ids(args[1]):
        k = Num(1) if op == "f" else _evaluate(args[1], {}, {})
        if a is not None and a >= 0:
            if k > 0:
                return a ** k, None if b is None else b ** k
            return Num(0) if b is None else b ** k, None if not a else a ** k
        if k > 0 and (op == "f" or k.is_integer() and not int(k) % 2):
            far = None if None in (a, b) else max(abs(a), abs(b)) ** k
            return (abs(b) ** k if b is not None and b < 0 else Num(0)), far
        if k > 0 and k.is_integer():
            return None if a is None else a ** k, None if b is None else b ** k
    return None, None


# ---------------------------------------------------------------------------
# Adding up and integrating
# ---------------------------------------------------------------------------

class _Run:
    """The mean of value where the event happens, and 0 where it doesn't. With at, a formula that has a density,
    it is the density of that at 0, times the mean of the rest there."""

    def __init__(self, event, value, sources, at=None):
        used = _event_ids(event) | _ids(_or_zero(value)) | _ids(_or_zero(at))
        event = _joined("and", [event] + [s.region for s in {id(s): s for s in _only(sources, used).values()}.values()])
        trees = [tree for _, tree in _leaves(event)] + [t for t in (value, at) if t is not None]
        new, sources = _merged(trees, sources)
        waiting = iter(new)
        self.event = _changed(event, lambda tree: next(waiting))
        self.value = next(waiting) if value is not None else None
        self.at = next(waiting) if at is not None else None
        ids = _event_ids(self.event) | _ids(_or_zero(self.value)) | _ids(_or_zero(self.at))
        self.sources = _only(sources, ids)
        different = list({id(s): s for s in self.sources.values()}.values())
        self.discrete = sorted((s for s in different if s.discrete),
                               key=lambda s: (s.law is not None and not s.law.table, len(s.rows or ()) or
                                              (len(s.law.chances) if s.law.table else 0)))
        self.continuous = [v for s in different if not s.discrete for v in s.ids]
        valued = _ids(_or_zero(self.value))
        self.numeric = len(self.continuous) > 1 or bool(self.continuous) and self.at is None and (
            bool(valued & set(self.continuous)) or any(self.sources[v].law is None for v in self.continuous))
        self.exact = not self.numeric and all(s.law is None or s.law.exact for s in different)
        self.slopes, self.most = {}, 6000

    def result(self):
        old = Num.precision
        if self.numeric or not self.exact:
            Num.precision = min(old, _NUMERIC)
        try:
            return self._over_discrete(self.discrete, self.event, {}), self.exact
        finally:
            Num.precision = old

    # ---- discrete ----

    def _over_discrete(self, left, event, env):
        if event is False:
            return Num(0)
        if not left:
            return self._start_continuous(event, env)
        source, rest = left[0], left[1:]
        if source.rows is not None:
            total = Num(0)
            for values, p in source.rows:
                now = env | dict(zip(source.ids, values))
                total += p * self._over_discrete(rest, self._with(event, dict(zip(source.ids, values))), now)
            return total
        var, law = source.ids[0], source.law
        if not rest and not self.continuous and var not in _ids(_or_zero(self.value)) and not law.table:
            return self._lattice(event, var, law) * self._worth(env)
        if not rest and not self.continuous:           # no need to rebuild formulas for the last one
            return sum((law.pdf(Num(k)) * self._worth(env | {var: Num(k)}) for k in law.values()
                        if _true(event, {var: Num(k)})), Num(0))
        total = Num(0)
        for k in law.values():
            k = Num(k)
            total += law.pdf(k) * self._over_discrete(rest, self._with(event, {var: k}), env | {var: k})
        return total

    def _with(self, event, numbers):
        return _changed(event, lambda tree: _put_in(tree, numbers), numbers.values())

    def _worth(self, env):
        return Num(1) if self.value is None else _evaluate(self.value, env, {})

    def _lattice(self, event, var, law):
        """The chance of an event with one variable on the whole numbers, from its cdf."""
        if event is True:
            return Num(1)
        breaks = []
        for _, tree in _leaves(event):
            for found in _zeros(tree, var, law):
                breaks += found
        tiny = Num(10) ** (15 - Num.precision)
        ends = set()
        for b in breaks:
            near = Num(round(b))
            ends |= {near} if abs(b - near) <= tiny * (1 + abs(b)) else {near - 1, near, near + 1}
        ends = sorted(k for k in ends if k >= 0 and (law.high is None or k <= law.high))
        total, before = Num(0), Num(-1)
        for k in ends + [None]:
            last = k - 1 if k is not None else law.high
            if (last is None or last > before) and _true(event, {var: before + 1}):
                total += law.mass(before if before >= 0 else None, last)
            if k is not None:
                if _true(event, {var: k}):
                    total += law.pdf(k)
                before = k
        return total

    # ---- continuous ----

    def _start_continuous(self, event, env):
        if not self.continuous:
            if self.at is not None:
                raise ValueError("this has no density, because its values are separate numbers. Use pmf or events")
            return self._worth(env) if event is True else Num(0)
        trees = [t for _, t in _leaves(event)]
        at = None if self.at is None else _put_in(self.at, env)
        if at is not None and not _ids(at):
            if not _near_zero(_evaluate(at, {}, {}), self.at, env.values()):
                raise ValueError("this has no density, because it can be exactly this number with a chance above 0")
            return Num(0)

        def rank(v):
            """The higher, the better as the last one."""
            law = self.sources[v].law_of(v)
            alone = all(_count_of(t, v) <= 1 for t in trees)
            if at is not None:
                return (v in _ids(at), _count_of(at, v) == 1, alone)
            return (self.sources[v].law is not None, alone, any(_ids(t) >= {v} for t in trees), law.exact)
        order = sorted(self.continuous, key=rank)
        if len(order) > 4:
            raise ValueError(f"this takes an integral over {len(order)} independent continuous variables, which is "
                             "too much. Use X.sample(n) to estimate it")
        return self._over(order, event, at, env, 0)

    def _digits(self):
        return {1: 14, 2: 13, 3: 9, 4: 6}[len(self.continuous)]

    def _weight(self, var, env, left):
        """The density that comes in when var gets its value."""
        source = self.sources[var]
        if source.law is not None:
            return source.law.pdf(env[var])
        return source.f(*[env[v] for v in source.ids]) if not set(source.ids) & set(left) else Num(1)

    def _over(self, order, event, at, env, depth):
        if event is False:
            return Num(0)
        var, rest = order[0], order[1:]
        law = self.sources[var].law_of(var)
        if not rest:
            return self._last(var, law, event, at, env)
        points = law.marks() + self._corners(var, rest, event, at)

        def f(y):
            now = env | {var: y}
            weight = self._weight(var, now, rest)
            if not weight:
                return Num(0)
            return weight * self._over(rest, self._with(event, {var: y}), None if at is None else _put_in(at, {var: y}),
                                       now, depth + 1)
        return _integrated(f, law.low, law.high, points, self._digits() + depth, _width(law), self.most)

    def _corners(self, var, rest, event, at):
        """Values of var where the other intervals of the event begin or end somewhere else."""
        law, out = self.sources[var].law_of(var), []
        trees = [t for _, t in _leaves(event)]
        for tree in trees + ([at] if at is not None else []):
            if var not in _ids(tree):
                continue
            others = [v for v in rest if v in _ids(tree)]
            choices = []
            for v in others:
                other = self.sources[v].law_of(v)
                special = [x for x in (other.low, other.high) if x is not None]
                numbers = {w: self.sources[w].law_of(w).middle() for w in _ids(tree) - {v}}
                try:
                    special += _zeros(_put_in(tree, numbers), v, other)[1]
                except (ValueError, ZeroDivisionError):
                    pass
                choices.append(special + (other.marks() if tree is at else []))
            combinations = 1
            for c in choices:
                combinations *= len(c)
            if combinations <= 64:
                for values in product(*choices):
                    try:
                        for found in _zeros(_put_in(tree, dict(zip(others, values))), var, law):
                            out += found
                    except (ValueError, ZeroDivisionError):
                        pass
        if len(rest) == 1:                          # where two ends of intervals cross
            v = rest[0]
            sides = [s for s in (_isolated(t, v) for t in trees + ([at] if at is not None else []) if v in _ids(t))
                     if s is not None]
            for i, a in enumerate(sides):
                for b in sides[:i]:
                    gap = _simplify(a - b)
                    if var in _ids(gap):
                        for found in _zeros(gap, var, law):
                            out += found
        return out

    def _cells(self, event, var, law):
        """The intervals where the event happens, as pairs of ends (None: no end)."""
        if event is True:
            return [(law.low, law.high)]
        breaks = []
        for _, tree in _leaves(event):
            for found in _zeros(tree, var, law):
                breaks += found
        points = _ordered(breaks, law.low, law.high)
        ends, cells = [law.low] + points + [law.high], []
        for a, b in zip(ends, ends[1:]):
            inside = law.middle() if a is None and b is None else (a + b) / 2 if None not in (a, b) else \
                a + abs(a) + 1 if a is not None else b - abs(b) - 1
            if _true(event, {var: inside}):
                if cells and a is not None and cells[-1][1] == a:
                    a = cells.pop()[0]
                cells.append((a, b))
        return cells

    def _last(self, var, law, event, at, env):
        if at is not None:
            return self._at_points(var, law, event, at, env)
        valued = var in _ids(_or_zero(self.value))
        cells = self._cells(event, var, law)
        if not valued and self.sources[var].law is not None:
            total = sum((law.mass(a, b) for a, b in cells), Num(0))
            return total * self._worth(env) if total else total

        def f(x):
            now = env | {var: x}
            weight = self._weight(var, now, ())
            return weight * self._worth(now) if weight else weight
        points = list(law.marks())
        if valued:
            points += [x for found in self._turns(var, law, env) for x in found]
        return sum((_integrated(f, a, b, points, self._digits() + len(self.continuous), _width(law)) for a, b in cells), Num(0))

    def _turns(self, var, law, env):
        """Where the value is 0, or has a corner."""
        try:
            tree = _put_in(self.value, env)
            return _zeros(tree, var, law) if _count_of(tree, var) == 1 else ()
        except (ValueError, ZeroDivisionError):
            return ()

    def _at_points(self, var, law, event, at, env):
        """What the density puts on the places where at is 0."""
        if self.at.key not in self.slopes:
            self.slopes[self.at.key] = {}
        slopes = self.slopes[self.at.key]
        if var not in slopes:
            slopes[var] = _simplify(_diff(self.at, {}, var))
        total = Num(0)
        for x in _ordered(_zeros(at, var, law)[0], None, None):
            if law.low is not None and x < law.low or law.high is not None and x > law.high:
                continue
            now = env | {var: x}
            if _true(event, {var: x}):
                weight = self._weight(var, now, ())
                if weight:
                    slope = abs(_evaluate(slopes[var], now, {}))
                    if not slope:
                        raise ValueError("the density is infinite here")
                    total += weight * self._worth(now) / slope
        return total


def _or_zero(tree):
    return tree if tree is not None else _K(0)


def _width(law):
    marks = law.marks()
    return (marks[-1] - marks[0]) / 4 if len(marks) > 1 else None


def _chance(event, sources):
    """(the chance of an event, whether all digits are right)."""
    if isinstance(event, bool):
        return Num(int(event)), True
    if event[0] == "not":
        p, exact = _chance(event[1], sources)
        if p <= HALF:
            return 1 - p, exact
        flipped = _turned_around(event[1])
        return _chance(flipped, sources) if flipped is not None else (1 - p, exact)
    if event[0] == "and":
        groups = _groups([_event_ids(e) for e in event[1:]], sources)
        if len(groups) > 1:
            total, all_exact = Num(1), True
            for places in groups:
                p, exact = _chance(_joined("and", [event[1 + k] for k in places]), sources)
                total, all_exact = total * p, all_exact and exact
            return total, all_exact
    if event[0] == "or" and len(_groups([_event_ids(e) for e in event[1:]], sources)) > 1:
        p, exact = _chance(("and", *map(_opposite, event[1:])), sources)
        if p < Num("0.999"):
            return 1 - p, exact
    return _Run(event, None, sources).result()


def _turned_around(event):
    """The opposite of one inequality, as an inequality."""
    if event[0] in (">", ">="):
        return (">=" if event[0] == ">" else ">", _simplify(-event[1]))
    return None


# ---------------------------------------------------------------------------
# Means
# ---------------------------------------------------------------------------

def _split_exponent(tree):
    """[(factor, variable), ...] and a constant for a sum of variables, or None."""
    linear, other = _linear_parts(tree)
    if other or len(linear) != len(_ids(tree)):
        return None
    return linear, _evaluate(_simplify(tree), {v: Num(0) for v in linear}, {})


def _factors(parts):
    """The factors of a term, with powers of e taken apart: e**(x + y) is e**x e**y. Also a number."""
    number, out = Num(1), []
    for base, power in parts:
        inside = base.args[1] if base.op == "f" and base.args[0] == "exp" else None
        if base.op == "**" and not _ids(base.args[0]):
            k = _evaluate(base.args[0], {}, {})
            inside = base.args[1] * ln(k) if k > 0 else None
        found = _split_exponent(inside) if inside is not None and _ids(inside) else None
        if found:
            linear, constant = found
            number *= exp(constant * power)
            out += [(("exp", v), frozenset((v,)), c * power) for v, c in linear.items()]
        elif not _ids(base):
            number *= _evaluate(base, {}, {}) ** power
        else:
            out.append((base, _ids(base), power))
    return number, out


def _nodes(tree):
    return [tree] + [t for a in tree.args if isinstance(a, Expr) for t in _nodes(a)]


def _mean(tree, sources):
    """(the mean of a formula, whether all digits are right)."""
    if any(t.op not in ("x", "c", "+", "-", "neg") for t in _nodes(tree)):
        (tree,), sources = _merged([tree], sources)
    try:
        terms = _multiplied_out(tree)
    except _TooMany:
        return _Run(True, tree, sources).result()
    total, exact = Num(0), True
    for c, parts in terms:
        number, factors = _factors(parts)
        value = c * number
        for places in _groups([ids for _, ids, _ in factors], sources):
            group = [factors[k] for k in places]
            closed = _closed(group, sources)
            if closed is None:
                closed, sure = _hard(group, sources)
                exact = exact and sure
            elif not all(sources[v].law.exact for _, ids, _ in group for v in ids):
                exact = False
            value *= closed
        total += value
    return total, exact


def _closed(group, sources):
    """The mean of x**r e**(a x) by a formula, or None."""
    ids = frozenset().union(*[ids for _, ids, _ in group])
    if len(ids) != 1:
        return None
    var, = ids
    law = sources[var].law
    if law is None:
        return None
    r = a = Num(0)
    for base, _, power in group:
        if isinstance(base, tuple):
            a += power
        elif base.op == "x":
            r += power
        else:
            return None
    if not a:
        return law.power(r)
    if law.table:
        return sum((p * x ** r * exp(a * x) for x, p in law.chances.items()), Num(0))
    if law.edge is not None and a >= law.edge:
        _infinite()
    tilted = law.tilt(a)
    if tilted is None:
        return law.mgf(a) if not r and law.mgf is not None else None
    grown = tilted[1].power(r) if r else Num(1)
    return None if grown is None else tilted[0] * grown


def _hard(group, sources):
    """The mean of a product by adding up and integrating."""
    tree = _K(1)
    for base, _, power in group:
        if isinstance(base, tuple):
            tree = tree * Expr("f", "exp", power * Expr("x", base[1]))
        else:
            tree = tree * (base if power == 1 else base ** _as_expr(power))
    if len(group) == 1 and not isinstance(group[0][0], tuple) and group[0][0].op == "of" and not all(
            sources[v].discrete for v in _ids(tree)):
        return _mean_of_extreme(group[0][0], group[0][2], sources), False
    return _Run(True, tree, sources).result()


def _compared(relation, tree):
    """tree > 0 and so on, where the largest or the smallest of several becomes a condition for each."""
    if relation not in (">", ">="):
        return (relation, tree)
    mine = [(c, next(iter(f.values()))) for c, f in _terms(tree, {}).values() if any(_has_extreme(b) for b, _ in f.values())]
    if len(mine) != 1:
        return (relation, tree)
    c, (inside, power) = mine[0]
    if inside.op != "of" or power != 1:
        return (relation, tree)
    c = c[0] / c[1]
    other = _simplify(tree - c * inside)
    parts = [_compared(relation, _simplify_unless_extreme(c * p + other)) for p in inside.args[1:]]
    return ("or" if (inside.args[0] == "largest") == (c > 0) else "and", *parts)


def _has_extreme(tree):
    return tree.op == "of" or any(_has_extreme(a) for a in tree.args if isinstance(a, Expr))


def _simplify_unless_extreme(tree):
    return tree if _has_extreme(tree) else _simplify(tree)


def _mean_of_extreme(tree, power, sources):
    """The mean of the largest or smallest of several to some power, from its cdf."""
    if not power.is_integer() or power < 0:
        raise ValueError("only whole powers of the largest or smallest have a mean that ashmath finds")
    r, old = int(power), Num.precision
    if len(tree.args) == 3 and r in (1, 2) and len(_groups([_ids(a) for a in tree.args[1:]], sources)) == 1:
        # the largest of a and b is (a + b + |a - b|)/2, and its square (a**2 + b**2 + |a - b| (a + b))/2
        a, b = tree.args[1:]
        gap = Expr("f", "abs", _simplify(a - b)) * (1 if r == 1 else a + b)
        return (_mean(a ** r + b ** r, sources)[0] + (1 if tree.args[0] == "largest" else -1) * _mean(gap, sources)[0]) / 2
    Num.precision = _NUMERIC
    try:
        parts, up = tree.args[1:], tree.args[0] == "largest"
        low, high = _range(tree, sources)
        separate = len(_groups([_ids(a) for a in parts], sources)) == len(parts)
        laws = [_simple_law(a, sources) if separate else None for a in parts]
        marks = [m for law in laws if law is not None for m in law.marks()] or [
            m for v in _ids(tree) if sources[v].law is not None for m in sources[v].law.marks()]
        marks += [end for law in laws if law is not None for end in (law.low, law.high) if end is not None]

        def chance(z, above):
            """The chance to be above z, or below."""
            if None in laws:
                return _chance(_compared(">", tree - z if above else z - tree), sources)[0]
            all_ = Num(1)                          # all are below z, or all above
            for law in laws:
                all_ *= law.cdf(z, not up)
            return all_ if above != up else 1 - all_
        # the mean of T**r is the integral of r z**(r - 1) P(T > z) above 0, minus that of P(T < z) below 0
        value = Num(0)
        if high is None or high > 0:
            start = max(low, Num(0)) if low is not None else Num(0)
            value += start ** r + _integrated(lambda z: r * z ** (r - 1) * chance(z, True), start, high, marks)
        if low is None or low < 0:
            end = min(high, Num(0)) if high is not None else Num(0)
            value += (end ** r if end else 0) - _integrated(lambda z: r * z ** (r - 1) * chance(z, False), low, end, marks)
        return value
    finally:
        Num.precision = old


def _density(tree, z, event, sources):
    """(the density of a formula at z where the event happens too, whether all digits are right)."""
    if tree.op == "of":
        total, exact = Num(0), True
        others = tree.args[1:]
        for i, part in enumerate(others):
            rest = [_compared(">", _simplify_unless_extreme(z - o if tree.args[0] == "largest" else o - z))
                    for k, o in enumerate(others) if k != i]
            value, sure = _density(part, z, _joined("and", [event] + rest), sources)
            total, exact = total + value, exact and sure
        return total, exact
    if not isinstance(event, bool):
        parts = event[1:] if event[0] == "and" else (event,)
        own = frozenset(k for v in _ids(tree) for k in sources[v].ids)
        groups = _groups([own] + [_event_ids(e) for e in parts], sources)
        mine = next(g for g in groups if 0 in g)
        away = [parts[k - 1] for g in groups if g is not mine for k in g]
        if away:
            p, sure = _chance(_joined("and", away), sources)
            value, exact = _density(tree, z, _joined("and", [parts[k - 1] for k in mine if k]), sources)
            return p * value, sure and exact
    return _Run(event, None, sources, at=_simplify(tree - z)).result()
