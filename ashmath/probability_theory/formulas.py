"""Formulas in random variables: taking them apart, and finding where they reach a value."""

from ..core.expressions import _as_expr, _evaluate, _K, _simplify, _single, _sum_add, _sum_mul, _terms, Expr
from ..core.functions import acos, acosh, asin, asinh, atanh, cosh, exp, ln, sin, sinh, sqrt, tan
from ..core.num import Num
from .integrating import _where

__all__ = []

_MANY = 3000                      # terms, after multiplying out


class _TooMany(Exception):
    """Multiplied out, a formula has too many terms."""


def _ids(tree, memo=None):
    """The numbers of the variables in a formula, as a frozenset."""
    memo = {} if memo is None else memo
    if id(tree) not in memo:
        if tree.op == "x":
            found = frozenset((tree.args[0],))
        else:
            found = frozenset().union(*[_ids(a, memo) for a in tree.args if isinstance(a, Expr)])
        memo[id(tree)] = found
    return memo[id(tree)]


def _count_of(tree, var):
    if tree.op == "x":
        return int(tree.args[0] == var)
    return sum(_count_of(a, var) for a in tree.args if isinstance(a, Expr))


def _coefficient(c):
    return c[0] / c[1]


def _linear_parts(tree):
    """({variable: factor} for those that are only added, the variables that are used in other ways)."""
    linear, other, rest = {}, set(), []
    for c, factors in _terms(tree, {}).values():
        one = next(iter(factors.values()), None)
        if len(factors) == 1 and one[0].op == "x" and one[1] == 1 and c[0].is_real():
            linear[one[0].args[0]] = _coefficient(c)
        else:
            rest += [b for b, _ in factors.values()]
    for b in rest:
        other |= _ids(b)
    return {v: c for v, c in linear.items() if v not in other}, other


def _multiplied_out(tree):
    """The formula as a list of (factor, [(base, power), ...]) that add up to it, with whole powers of sums
    multiplied out."""
    def expand(terms):
        out = {}
        for c, factors in terms.values():
            now = _single(c, {k: f for k, f in factors.items() if not splits(*f)})
            for base, power in factors.values():
                if splits(base, power):
                    inside = expand(_terms(base, {}))
                    for _ in range(int(power)):
                        now = _sum_mul(now, inside, expand=True)
                        if len(now) > _MANY:
                            raise _TooMany
            out = _sum_add(out, now)
            if len(out) > _MANY:
                raise _TooMany
        return out

    def splits(base, power):
        return power.is_integer() and 0 < power <= 40 and base.op in ("+", "-", "*", "/", "neg") and len(_terms(base, {})) > 1
    return [(_coefficient(c), list(factors.values())) for c, factors in expand(_terms(tree, {})).values()]


def _put_in(tree, env, memo=None):
    """The formula with numbers in place of some variables."""
    memo = {} if memo is None else memo
    if id(tree) not in memo:
        found = _ids(tree)
        if not found & env.keys():
            new = tree
        elif found <= env.keys():
            new = _as_expr(_evaluate(tree, env, {}))
        elif tree.op == "x":
            new = tree
        else:
            new = Expr(tree.op, *[_put_in(a, env, memo) if isinstance(a, Expr) else a for a in tree.args])
        memo[id(tree)] = new
    return memo[id(tree)]


# ---------------------------------------------------------------------------
# Where a formula in one variable has a value
# ---------------------------------------------------------------------------

_INVERSES = {                    # {name: what x can be when f(x) = y}
    "exp": lambda y: [ln(y)] if y > 0 else [],
    "ln": lambda y: [exp(y)],
    "sqrt": lambda y: [y * y] if y >= 0 else [],
    "abs": lambda y: [y, -y] if y > 0 else [y] if not y else [],
    "sinh": lambda y: [asinh(y)],
    "asinh": lambda y: [sinh(y)],
    "tanh": lambda y: [atanh(y)] if abs(y) < 1 else [],
    "cosh": lambda y: [acosh(y), -acosh(y)] if y >= 1 else [],
    "acosh": lambda y: [cosh(y)] if y >= 0 else [],
    "atan": lambda y: [tan(y)] if abs(y) < Num.pi() / 2 else [],
    "asin": lambda y: [sin(y)] if abs(y) <= Num.pi() / 2 else [],
}
_ENDS = {"ln": 0, "sqrt": 0, "abs": 0, "cosh": 0}          # where the formula stops or turns around


class _NoInverse(Exception):
    pass


def _solutions(tree, var, value, special):
    """The x where tree is value, for a formula that has x only once. Places where it stops, turns around
    or blows up go to the list special."""
    if tree.op == "x":
        return [value]
    op, args = tree.op, tree.args
    if op == "neg":
        return _solutions(args[0], var, -value, special)
    if op == "f":
        if args[0] not in _INVERSES:
            raise _NoInverse
        if args[0] in _ENDS:
            special += _solutions(args[1], var, Num(_ENDS[args[0]]), special)
        return [x for y in _INVERSES[args[0]](value) for x in _solutions(args[1], var, y, special)]
    if op == "root":
        return _solutions(args[0], var, value ** args[1], special) if value >= 0 else []
    if op not in ("+", "-", "*", "/", "**"):
        raise _NoInverse
    left = var in _ids(args[0])
    inside, other = (args[0], args[1]) if left else (args[1], args[0])
    k = _evaluate(other, {}, {})
    if op == "+":
        return _solutions(inside, var, value - k, special)
    if op == "-":
        return _solutions(inside, var, value + k if left else k - value, special)
    if op == "*":
        return _solutions(inside, var, value / k, special) if k else []
    if op == "/":
        if left:
            return _solutions(inside, var, value * k, special)
        special += _solutions(inside, var, Num(0), special)
        return _solutions(inside, var, k / value, special) if value and k else []
    if not left:                                       # k ** x
        if not k > 0 or k == 1:
            raise _NoInverse
        return _solutions(inside, var, ln(value) / ln(k), special) if value > 0 else []
    if not k.is_real():
        raise _NoInverse
    turning = _solutions(inside, var, Num(0), special)
    if not k.is_integer() or k < 0 or not int(k) % 2:
        special += turning
    if not value:
        return turning if k > 0 else []
    size = exp(ln(abs(value)) / k) if k != 2 else sqrt(abs(value))
    if not k.is_integer():
        found = [size] if value > 0 else []
    elif int(k) % 2:
        found = [size if value > 0 else -size]
    else:
        found = [size, -size] if value > 0 else []
    return [x for y in found for x in _solutions(inside, var, y, special)]


def _polynomial_roots(tree, var):
    """The real roots of a formula that is a polynomial in x, or None if it isn't one."""
    from ..calculus.roots import polyroots
    found = {}
    try:
        for c, factors in _multiplied_out(tree):
            power = 0
            for base, p in factors:
                if base.op != "x" or not p.is_integer() or p < 0:
                    return None
                power += int(p)
            found[power] = found.get(power, Num(0)) + c
    except _TooMany:
        return None
    top = max(found, default=0)
    if top > 30 or not all(c.is_real() for c in found.values()):
        return None
    while top and not found.get(top):
        top -= 1
    if not top:
        return []
    a, b, c = (found.get(k, Num(0)) for k in (2, 1, 0))
    if top == 1:
        return [-c / b]
    if top == 2:
        inside = b * b - 4 * a * c
        if inside < 0:
            return []
        far = -(b + (sqrt(inside) if b >= 0 else -sqrt(inside))) / 2
        return [far / a, c / far] if far else [Num(0)]
    tiny = Num(10) ** -(Num.precision // 2)
    return [z.real for z in polyroots([found.get(k, Num(0)) for k in range(top, -1, -1)])
            if abs(z.imag) <= tiny * (1 + abs(z))]


def _zeros(tree, var, law):
    """(the x where the formula is 0, other x where it may change its sign or turn around), for a formula
    whose only variable is x. law says where to look, if it takes looking."""
    special = []
    if _count_of(tree, var) != 1:
        tree = _simplify(tree)
        if var not in _ids(tree):
            return [], []
    if _count_of(tree, var) == 1:
        try:
            found = _solutions(tree, var, Num(0), special)
            return [x for x in found if x.is_real()], [x for x in special if x.is_real()]
        except _NoInverse:
            special = []
    found = _polynomial_roots(tree, var)
    if found is not None:
        return found, []
    return _looked_for(tree, var, law), []


def _looked_for(tree, var, law):
    """Zeros found by looking at many places."""
    ends = [law.low if law.low is not None else law.quantile(Num("1e-15")),
            law.high if law.high is not None else law.quantile(Num("1e-15"), True)]
    marks = sorted({*ends, *(m for m in law.marks() if ends[0] < m < ends[1])})
    places = [a + (b - a) * k / 80 for a, b in zip(marks, marks[1:]) for k in range(80)] + [marks[-1]]

    def f(x):
        v = _evaluate(tree, {var: x}, {})
        return v if v.is_real() else None
    old, Num.precision = Num.precision, 20
    try:
        values = []
        for x in places:
            try:
                values.append(f(x))
            except (ZeroDivisionError, ValueError):
                values.append(None)
    finally:
        Num.precision = old
    found = []
    for a, b, u, v in zip(places, places[1:], values, values[1:]):
        if u is None or v is None:
            continue
        if not u:
            found.append(a)
        elif (u > 0) != (v > 0) and v:
            x = _where(f, a, b)
            found.append(x)
    if values[-1] is not None and not values[-1]:
        found.append(places[-1])
    return found


def _isolated(tree, var):
    """x as a formula of the others where tree is 0, or None if it takes more than + - * and /."""
    if _count_of(tree, var) != 1:
        tree = _simplify(tree)
    if _count_of(tree, var) != 1:
        return None
    side = _K(0)
    while tree.op != "x":
        op, args = tree.op, tree.args
        if op == "neg":
            tree, side = args[0], -side
            continue
        if op not in ("+", "-", "*", "/"):
            return None
        left = var in _ids(args[0])
        inside, other = (args[0], args[1]) if left else (args[1], args[0])
        side = {"+": lambda: side - other, "-": lambda: side + other if left else other - side,
                "*": lambda: side / other, "/": lambda: side * other if left else other / side}[op]()
        tree = inside
    return side


