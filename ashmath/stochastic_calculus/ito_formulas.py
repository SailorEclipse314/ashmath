"""What formulas with a random part need: reading them, taking them apart, and turning them around."""

from ..calculus.derivatives import UnknownFunction
from ..core.expressions import _as_expr, _call, _diff, _evaluate, _Formula, _K, _put, _simplify, Expr
from ..core.num import Num
from ..core.state import _naming, _tracing
from ..core.vector import Vector
from ..core.matrix import Matrix
from ..probability_theory.formulas import _ids

__all__ = []


def _traced(f, count, what):
    """What f gives for formulas in place of its numbers: a formula, or a list, or a list of lists."""
    _tracing[0] += 1
    _naming[0] += 1
    try:
        out = f(*[Expr("x", k) for k in range(count)])
        return _trees(out, what)
    except (ArithmeticError, TypeError, ValueError) as problem:
        raise ValueError(f"{what} can't be written as a formula: {problem}") from None
    except Exception as problem:                         # comparisons raise a private kind of error
        raise ValueError(f"{what} can't be written as a formula: {problem or 'it compares its variables'}") from None
    finally:
        _tracing[0] -= 1
        _naming[0] -= 1


def _trees(v, what):
    if isinstance(v, Matrix):
        v = v.entries
    if isinstance(v, (list, tuple, Vector)):
        return [_trees(x, what) for x in v]
    tree = _as_expr(v if isinstance(v, Expr) else Num(v))
    if tree is None:
        raise ValueError(f"{what} must give numbers")
    return tree


def _named(tree, names):
    return _Formula(tree, names)


def _moved(tree, places):
    """The formula with variable k in place number places[k]."""
    return _put(tree, [Expr("x", k) for k in places], {}) if list(places) != list(range(len(places))) else tree


_PLACES = ("0.3137", "0.7391", "1.2713", "0.5819", "2.1177", "0.9341", "1.6180", "0.4142")


def _values(tree, count, shifts=8):
    """The values of a formula in some places where it has one."""
    out = []
    for s in range(shifts):
        x = [Num(_PLACES[(k * 3 + s) % len(_PLACES)]) + Num(k) / 97 for k in range(count)]
        try:
            v = Num(_evaluate(tree, x, {}))
        except (ArithmeticError, ValueError):
            continue
        if v.is_real():
            out.append((x, v))
    return out


def _is_zero(tree, count, size=None):
    """Is the formula 0 everywhere? By its form, or else by its values in some places. size is a formula that says what small means."""
    tree = _simplify(tree)
    if tree.op == "c":
        return not tree.args[0]
    values = _values(tree, count)
    small = Num(10) ** (12 - Num.precision)

    def scale(x):
        try:
            return 1 + abs(Num(_evaluate(size, x, {}))) if size is not None else Num(1)
        except (ArithmeticError, ValueError):
            return Num(1)
    return len(values) >= 2 and all(abs(v) <= small * scale(x) for x, v in values)


def _add_up(trees):
    out = _K(0)
    for t in trees:
        out = out + t
    return out


def _slope(tree, k):
    return _simplify(_diff(tree, {}, k))


def _antiderivative(tree, k):
    """An antiderivative in variable k of a formula that has no other variable. ValueError if none is found."""
    from ..calculus.antiderivatives import antiderivative
    tree = _simplify(tree)
    if not _ids(tree):
        return _simplify(tree * Expr("x", k))
    if _ids(tree) != {k}:
        raise ValueError("there are other letters in it")
    found = antiderivative(_Formula(_put(tree, [Expr("x", 0)] * (k + 1), {}), ["x"]))
    return _put(found.tree, [Expr("x", k)], {})


def _parts(tree, k, other):
    """The formula as a sum of products: [(a formula without variable k, one without the variables in other)]. ValueError if that fails."""
    ids = _ids(tree)
    if k not in ids:
        return [(tree, _K(1))]
    if not ids & other:
        return [(_K(1), tree)]
    op, args = tree.op, tree.args
    if op == "neg":
        return [(-g, h) for g, h in _parts(args[0], k, other)]
    if op in ("+", "-"):
        a, b = _parts(args[0], k, other), _parts(args[1], k, other)
        return a + (b if op == "+" else [(-g, h) for g, h in b])
    if op == "*":
        return [(g * p, h * q) for g, h in _parts(args[0], k, other) for p, q in _parts(args[1], k, other)]
    if op == "/":
        bottom = _parts(args[1], k, other)
        if len(bottom) == 1:
            p, q = bottom[0]
            return [(g / p, h / q) for g, h in _parts(args[0], k, other)]
    if op == "**" and args[1].op == "c" and args[1].args[0].is_integer() and 0 < args[1].args[0] <= 12:
        base = _parts(args[0], k, other)
        out = [(_K(1), _K(1))]
        for _ in range(int(args[1].args[0])):
            out = [(g * p, h * q) for g, h in out for p, q in base]
        return out
    if op == "f" and args[0] == "exp":
        inside = _parts(args[1], k, other)
        if all(k not in _ids(g * h) or not _ids(g * h) & other for g, h in inside):
            free = _add_up(g * h for g, h in inside if k not in _ids(g * h))
            return [(_call("exp", _simplify(free)), _call("exp", _simplify(_add_up(g * h for g, h in inside if k in _ids(g * h)))))]
    raise ValueError("the variables can't be taken apart")


def _polynomial(tree, places):
    """{powers of the variables in places: factor} for a polynomial, or None. The factors are Nums."""
    def times(a, b):
        out = {}
        for p, v in a.items():
            for q, w in b.items():
                key = tuple(i + j for i, j in zip(p, q))
                out[key] = out.get(key, Num(0)) + v * w
        return out
    zero = (0,) * len(places)

    def read(t):
        if not _ids(t):
            return {zero: Num(_evaluate(t, [], {}))}
        op, args = t.op, t.args
        if op == "x":
            return {tuple(int(p == args[0]) for p in places): Num(1)} if args[0] in places else None
        if op == "neg":
            a = read(args[0])
            return a and {p: -v for p, v in a.items()}
        if op in ("+", "-", "*"):
            a, b = read(args[0]), read(args[1])
            if a is None or b is None:
                return None
            if op == "*":
                return times(a, b)
            for p, v in b.items():
                a[p] = a.get(p, Num(0)) + (v if op == "+" else -v)
            return a
        if op == "/" and not _ids(args[1]):
            a, b = read(args[0]), Num(_evaluate(args[1], [], {}))
            return a and {p: v / b for p, v in a.items()}
        if op == "**" and args[1].op == "c" and args[1].args[0].is_integer() and 0 <= args[1].args[0] <= 60:
            a = read(args[0])
            if a is None:
                return None
            out = {zero: Num(1)}
            for _ in range(int(args[1].args[0])):
                out = times(out, a)
            return out
        return None
    found = read(tree)
    return found if found is None else {p: v for p, v in found.items() if v}


_BACK = {"exp": lambda y: _call("ln", y), "ln": lambda y: _call("exp", y), "sqrt": lambda y: y * y, "asin": lambda y: _call("sin", y),
         "atan": lambda y: _call("tan", y), "tan": lambda y: _call("atan", y), "sin": lambda y: _call("asin", y), "sinh": lambda y: _call("asinh", y),
         "asinh": lambda y: _call("sinh", y), "tanh": lambda y: _call("atanh", y), "atanh": lambda y: _call("tanh", y), "acosh": lambda y: _call("cosh", y)}


def _solved_for(tree, k, y):
    """All formulas x with tree(x) = y, for a formula that has variable k only once. y is a formula too."""
    op, args = tree.op, tree.args
    if op == "x":
        return [y]
    if op == "neg":
        return _solved_for(args[0], k, -y)
    if op == "f" and args[0] in _BACK:
        return _solved_for(args[1], k, _BACK[args[0]](y))
    if op in ("+", "-", "*", "/", "**") and (k in _ids(args[0])) != (k in _ids(args[1])):
        left = k in _ids(args[0])
        a, b = args
        if op == "+":
            return _solved_for(a if left else b, k, y - (b if left else a))
        if op == "-":
            return _solved_for(a, k, y + b) if left else _solved_for(b, k, a - y)
        if op == "*":
            return _solved_for(a if left else b, k, y / (b if left else a))
        if op == "/":
            return _solved_for(a, k, y * b) if left else _solved_for(b, k, a / y)
        if left and b.op == "c":
            p = b.args[0]
            if p == -1:
                return _solved_for(a, k, 1 / y)
            root = _call("sqrt", y) if p == 2 else y ** _simplify(_K(1) / b)
            return _solved_for(a, k, root) + (_solved_for(a, k, -root) if p.is_integer() and int(p) % 2 == 0 else [])
        if not left:
            return _solved_for(b, k, _call("ln", y) / _call("ln", a))
    raise ValueError("it can't be turned around")


def _unknown(name, names):
    """UnknownFunction as a function of formulas."""
    p = UnknownFunction(name, names)

    def call(*x):
        _tracing[0] += 1
        try:
            return p(*x)
        finally:
            _tracing[0] -= 1
    return call
