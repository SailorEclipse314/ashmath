"""Formulas as fast Python code for ordinary floats, and all the places in a box where functions are 0."""

from ..core import float_functions as floats
from ..core.expressions import _as_expr, _diff, _simplify, Expr
from ..core.num import Num
from ..core.state import _tracing
from ..core.vector import Vector

__all__ = []


# ---------------------------------------------------------------------------
# From formulas to code
#
# Each part of a formula becomes a line such as "t3 = t1*t2". Parts that occur more than once are worked out once. The code only
# has names made here and numbers written by repr, never text from outside.
# ---------------------------------------------------------------------------

def _root(x, n):
    if x < 0:
        raise ValueError("no real root")
    return x ** (1 / n)


def _power(x, y):
    out = x ** y
    if isinstance(out, complex):
        raise ValueError("no real power")
    return out


_FUNCTIONS = {"Num": "{}", "sqrt": "sqrt({})", "exp": "exp({})", "ln": "log({})", "sin": "sin({})", "cos": "cos({})", "tan": "tan({})", "sec": "(1/cos({}))",
              "csc": "(1/sin({}))", "cot": "(1/tan({}))", "asin": "asin({})", "acos": "acos({})", "atan": "atan({})", "sinh": "sinh({})",
              "cosh": "cosh({})", "tanh": "tanh({})", "asinh": "asinh({})", "acosh": "acosh({})", "atanh": "atanh({})", "abs": "abs({})",
              "real": "{}", "conjugate": "{}", "imag": "(0.0*{})", "erf": "erf({})", "gamma": "gamma({})"}
_NAMES = {name: getattr(floats, name) for name in ("sqrt", "exp", "log", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh",
                                                 "asinh", "acosh", "atanh", "erf", "gamma", "isfinite")}
_NAMES.update(_root=_root, _power=_power)
_TROUBLE = (ArithmeticError, ValueError)


class _NoCode(Exception):
    """A formula has a part that floats can't do here."""


def _lines(trees, variables, prefix):
    """(lines of code, the names of the answers) for these formulas in variables with these names."""
    lines, known = [], {}

    def number(v):
        v = Num(v)
        if not v.is_real():
            raise _NoCode
        text = repr(float(v))
        return f"({text})" if text[0] == "-" else text

    def name(t):
        if t.key in known:
            return known[t.key]
        op, args = t.op, t.args
        if op == "x":
            return variables[args[0]]
        if op == "c":
            return number(args[0])
        if op in ("pi", "e"):
            return repr(getattr(floats, op))
        if op == "neg":
            text = f"-{name(args[0])}"
        elif op == "f" and args[0] in _FUNCTIONS:
            text = _FUNCTIONS[args[0]].format(name(args[1]))
        elif op == "root":
            text = f"_root({name(args[0])}, {int(args[1])})"
        elif op in ("+", "-", "*", "/"):
            text = f"{name(args[0])} {op} {name(args[1])}"
        elif op == "**":
            base, power = name(args[0]), args[1]
            if power.op == "c" and power.args[0].is_real() and power.args[0].is_integer() and abs(power.args[0]) < 1000:
                n = int(power.args[0])
                text = f"{base}*{base}" if n == 2 else f"{base}*{base}*{base}" if n == 3 else f"{base}**{n}" if n >= 0 else f"{base}**({n})"
            else:
                text = f"_power({base}, {name(power)})"
        else:
            raise _NoCode
        known[t.key] = new = f"{prefix}{len(lines)}"
        lines.append(f"{new} = {text}")
        return new
    return lines, [name(t) for t in trees] if trees else []


def _built(text, name):
    space = dict(_NAMES)
    exec(text, space)
    return space[name]


def _float_function(trees, n):
    """A function of n floats that gives the values of the formulas as a tuple."""
    variables = [f"x{k}" for k in range(n)]
    lines, ends = _lines(trees, variables, "t")
    body = "".join(f"    {line}\n" for line in lines)
    return _built(f"def f({', '.join(variables)}):\n{body}    return ({', '.join(ends)},)\n", "f")


def _float_steps(trees):
    """run(x, h, m, keep) for the equations x' = trees: m steps of size h with the method of Runge and Kutta.

    It gives the list x after that, or all m lists after each step if keep is True."""
    n = len(trees)
    names = [f"x{k}" for k in range(n)]
    body = []
    for stage in range(4):
        here = names if not stage else [f"y{stage}_{k}" for k in range(n)]
        if stage:
            factor = "h" if stage == 3 else "half"
            body += [f"{y} = {x} + {factor}*{e}" for y, x, e in zip(here, names, ends)]
        lines, ends = _lines(trees, here, f"t{stage}_")
        body += lines
        # an answer can be a number or a variable that changes later, so each gets its own name
        body += [f"k{stage}_{k} = {e}" for k, e in enumerate(ends)]
        ends = [f"k{stage}_{k}" for k in range(n)]
    body += [f"{x} = {x} + sixth*(k0_{k} + 2.0*(k1_{k} + k2_{k}) + k3_{k})" for k, x in enumerate(names)]
    inside = "".join(f"        {line}\n" for line in body)
    text = (f"def run(x, h, m, keep=False):\n    {', '.join(names)}, = x\n    half, sixth, out = h/2, h/6, []\n    for _ in range(m):\n{inside}"
            f"        if keep:\n            out.append(({', '.join(names)},))\n    return out if keep else [{', '.join(names)}]\n")
    return _built(text, "run")


def _outputs(f, n):
    """The formulas of a function of n variables that returns a number or a list, or None if it can't be written as formulas."""
    _tracing[0] += 1
    try:
        out = f(*[Expr("x", k) for k in range(n)])
        trees = [_as_expr(v) for v in (out if isinstance(out, (list, tuple, Vector)) else [out])]
        return None if any(t is None for t in trees) else trees
    except Exception:
        return None
    finally:
        _tracing[0] -= 1


def _slopes_of(trees, n):
    """The matrix of the derivatives, as formulas."""
    return [[_simplify(_diff(t, {}, j)) for j in range(n)] for t in trees]


def _from_floats(x, digits=15):
    """A float as a Num with this many digits."""
    return Num(f"{x:.{digits}g}")


# ---------------------------------------------------------------------------
# Where are functions 0?
# ---------------------------------------------------------------------------

def _solved(A, b):
    """x with A x = b for small lists of floats, or None."""
    n = len(b)
    rows = [list(r) + [v] for r, v in zip(A, b)]
    for k in range(n):
        p = max(range(k, n), key=lambda i: abs(rows[i][k]))
        if not abs(rows[p][k]) > 0:
            return None
        rows[k], rows[p] = rows[p], rows[k]
        for i in range(k + 1, n):
            c = rows[i][k] / rows[k][k]
            if c:
                rows[i] = [u - c * v for u, v in zip(rows[i], rows[k])]
    x = [0.0] * n
    for k in range(n - 1, -1, -1):
        x[k] = (rows[k][n] - sum(rows[k][j] * x[j] for j in range(k + 1, n))) / rows[k][k]
    return x if all(map(floats.isfinite, x)) else None


def _spread(box, count):
    """Places that fill a box evenly (Halton's sequence), after its center."""
    primes = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]
    yield [(a + b) / 2 for a, b in box]
    for i in range(1, count):
        place = []
        for (a, b), p in zip(box, primes):
            part, k, v = 1.0, i, 0.0
            while k:
                part /= p
                v += part * (k % p)
                k //= p
            place.append(a + (b - a) * v)
        yield place


def _zeros_in_box(values, slopes, box, count=600, more_unknowns=None):
    """Lists of floats in the box where values(x) is 0, with Newton's method from many places. slopes(x) is a list of rows.

    more_unknowns(x) can give starting values for further unknowns, which may have any size."""
    sizes, found = [b - a for a, b in box], []
    if len(box) > 12:
        raise ValueError("this works for at most 12 variables")
    starts = list(_spread(box, count))
    if len(box) == 1 and more_unknowns is None:          # between two places with different signs there is one
        (a, b), before, more = box[0], None, []
        for k in range(4 * count + 1):
            x = a + (b - a) * k / (4 * count)
            try:
                v = values([x])[0]
            except _TROUBLE:
                before = None
                continue
            if before is not None and (before[1] < 0) != (v < 0):
                more.append([(before[0] + x) / 2])
            before = x, v
        starts = more + starts[:count // 3]
    n = len(box)
    for x in starts:
        try:
            if more_unknowns:
                x = x + more_unknowns(x)
            step = x
            for _ in range(60):
                v = values(x)
                if not any(v):
                    break
                step = _solved(slopes(x), v)
                if step is None:
                    break
                much = max(abs(d) / s for d, s in zip(step, sizes))
                x = [p - d / max(1.0, 10 * much) for p, d in zip(x, step)]
                if not all(a - s / 4 <= p <= b + s / 4 for p, (a, b), s in zip(x, box, sizes)):
                    step = None
                    break
                if much < 1e-13:
                    break
            rows = slopes(x)
            scale = max([abs(c) * s for row in rows for c, s in zip(row, sizes)] + [1e-300])
            at_end = values(x)
            if step is None and any(at_end) or not all(abs(c) <= 1e-8 * scale for c in at_end):
                continue
        except _TROUBLE:
            continue
        if all(a - 1e-9 * s <= p <= b + 1e-9 * s for p, (a, b), s in zip(x, box, sizes)) and \
                not any(all(abs(p - q) < 1e-6 * s for p, q, s in zip(x, y, sizes)) for y in found):
            found.append(x)
    return sorted(found)


class _Unsettled(ArithmeticError):
    """Newton's method doesn't find a zero near the start."""


def _all_digits(F, x, p):
    """The place near x where F, a function from a list of Nums to a list, is 0, to p digits. The derivatives are differences."""
    from ..core.matrix import Matrix, solve
    old = Num.precision
    try:
        Num.precision = 3 * p + 20
        x = [Num(v) for v in x]
        tiny, size = Num(10) ** -(p + 8), max([abs(v) for v in x] + [Num(0)]) or Num(1)
        first = last = None
        for _ in range(60):
            v = F(x)
            if not any(v):
                return x
            columns = []
            for j in range(len(x)):
                moved = list(x)
                h = tiny * max(size, Num("1e-6"))
                moved[j] = moved[j] + h
                columns.append([(b - a) / h for a, b in zip(v, F(moved))])
            try:
                step = list(solve(Matrix([list(r) for r in zip(*columns)]), Vector(v)))
            except ZeroDivisionError:
                raise _Unsettled("the slopes there are level") from None
            length = max(abs(d) for d in step)
            first = length if first is None else first
            if length > 100 * max(first, size / 1000):
                raise _Unsettled("it goes away from the start")
            x = [a - d for a, d in zip(x, step)]
            if length <= size * Num(10) ** -(p + 5):
                return x
            last = length
        raise _Unsettled(f"it still moves by {last:.3}")
    finally:
        Num.precision = old
