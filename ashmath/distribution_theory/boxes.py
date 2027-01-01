"""Integrals over boxes in several dimensions, quickly and to about 10 digits, for formulas that may blow up at corners and edges. nested.py
gets any number of digits."""

from ..core import float_functions as floats
from ..core.expressions import _is_c, _K, _put, Expr
from ..core.num import Num
from .smoothness import _variables

__all__ = []

_PLAIN = {"exp": "exp", "sin": "sin", "cos": "cos", "sinh": "sinh", "cosh": "cosh", "tanh": "tanh", "atan": "atan", "asinh": "asinh",
          "sqrt": "sqrt", "ln": "log"}
_REAL = {**_PLAIN, "erf": "erf", "erfc": "erfc"}


class _NotFast(Exception):
    """The formula has something in it that floats do not have, or no real value."""


def _program(tree, n, conditions, complex_ones):
    """The text of a function that adds up the formula over a grid. x0, x1, ... are the variables. What depends on one variable is worked out
    once for each of its values, and the rest as far outside in the loops as it can be."""
    names = _PLAIN if complex_ones else _REAL
    known, single, inside, counter = {}, [[] for _ in range(n)], [[] for _ in range(n)], [0]

    def value(t):
        """(the text for a formula, its variables)."""
        if t.key in known:
            return known[t.key]
        op, args = t.op, t.args
        if op == "x":
            return f"x{args[0]}", frozenset([args[0]])
        if op == "c":
            v = args[0]
            if not v.is_real() and not complex_ones:
                raise _NotFast
            return f"({float(v)!r})" if v.is_real() else f"({complex(v)!r})", frozenset()
        if op in ("pi", "e"):
            return f"({floats.pi if op == 'pi' else floats.e!r})", frozenset()
        if op == "neg":
            a, where = value(args[0])
            text = f"-{a}"
        elif op == "f" and (args[0] in names or args[0] == "abs"):
            a, where = value(args[1])
            text = f"{names.get(args[0], 'abs')}({a})"
        elif op == "**" and _is_c(args[1]) and args[1].args[0].is_integer() and 0 < args[1].args[0] <= 4:
            a, where = value(args[0])
            text = "*".join([a] * int(args[1].args[0]))
        elif op in ("+", "-", "*", "/", "**"):
            (a, some), (b, others) = value(args[0]), value(args[1])
            text, where = f"{a} {op} {b}", some | others
        else:
            raise _NotFast
        if not where:                             # a number
            known[t.key] = f"({text})", where
            return known[t.key]
        counter[0] += 1
        name = f"v{counter[0]}"
        if len(where) == 1:
            single[next(iter(where))].append((name, text))
        else:
            inside[max(where)].append(f"{name} = {text}")
        known[t.key] = name, where
        return known[t.key]
    checks = {}
    for t, low, high in conditions:
        name, where = value(t)
        if where:
            level = max(where)
            parts = ([f"{name} <= {float(low)!r}"] if low is not None else []) + ([f"{name} >= {float(high)!r}"] if high is not None else [])
            if parts:
                checks.setdefault(level, []).append((name, f"if {' or '.join(parts)}: continue"))
    final, _ = value(tree)
    lines = ["def add_up(grids):"]
    for j in range(n):                            # the tables of one variable
        lines += [f"    rows{j} = []", f"    for i{j}, x{j}, w{j} in grids[{j}]:", "        try:"]
        lines += [f"            {name} = {text}" for name, text in single[j]]
        lines += [f"            rows{j}.append((i{j}, x{j}, w{j}{''.join(', ' + name for name, _ in single[j])}))",
                  "        except (ZeroDivisionError, OverflowError):", "            pass"]
        lines += [f"    seen{j} = {{}}"]
    lines += ["    total = size = 0.0"]
    pad = "    "
    for j in range(n):
        lines += [f"{pad}for i{j}, x{j}, w{j}{''.join(', ' + name for name, _ in single[j])} in rows{j}:"]
        pad += "    "
        lines += [f"{pad}part{j} = 0.0"]
        body = [f"W{j} = w{j}" + (f" * W{j - 1}" if j else "")]
        for text in inside[j]:
            body.append(text)
            body += [check for name, check in checks.get(j, []) if text.startswith(name + " =")]
        body = [check for name, check in checks.get(j, []) if not any(t.startswith(name + " =") for t in inside[j])] + body
        if inside[j]:
            lines += [f"{pad}try:"] + [f"{pad}    {t}" for t in body] + [f"{pad}except (ZeroDivisionError, OverflowError):", f"{pad}    continue"]
        else:
            lines += [f"{pad}{t}" for t in body]
    lines += [f"{pad}now = W{n - 1} * {final}", f"{pad}total += now", f"{pad}now = abs(now)", f"{pad}size += now"]
    lines += [f"{pad}if now > seen{j}.get(i{j}, 0.0): seen{j}[i{j}] = now" for j in range(n)]
    lines += [f"    return total, size, [{', '.join(f'seen{j}' for j in range(n))}]"]
    return "\n".join(line for line in lines if not line.strip().startswith("part"))


def _grid(low, high, h, odd, limits):
    """Places and weights for one variable, from the double exponential rule: they get close to the ends very quickly, so that roots and
    logarithms there do no harm. Every place has a number, i for the place i h."""
    out = []
    first, last = limits
    for i in range(first, last + 1):
        if odd and i % 2 == 0:
            continue
        t = i * h
        s = floats.pi / 2 * floats.sinh(t)
        slope = floats.pi / 2 * floats.cosh(t) * h
        if abs(s) > 300:
            continue
        if low is not None and high is not None:
            q = 1 / (1 + floats.exp(2 * abs(s)))     # the share of the way from the near end
            x = low + (high - low) * q if s < 0 else high - (high - low) * q
            w = (high - low) * 2 * q * (1 - q) * slope
        else:
            u = floats.exp(s)
            x, w = (low + u if low is not None else high - u), u * slope
        if x != low and x != high:
            out.append((i, x, w))
    return out


def _box_integral(tree, cells, digits, conditions=()):
    """(the integral of the formula over a box, how wrong it can be), with a list of cells for each variable, whose ends are where the
    formula isn't smooth. The function is 0 where one of the conditions (formula, low, high) isn't met. None if the formula has other functions in it than the usual
    ones."""
    n = len(cells)
    most = 3_000_000 if n < 3 else 6_000_000 if n == 3 else 20_000_000
    if _variables(tree) - set(range(n)):
        raise ValueError("the formula has more variables than the box")
    for complex_ones in (False, True):
        try:
            space = {"abs": abs}
            space.update({v: getattr(floats, "complex_" * complex_ones + v) for v in (_PLAIN if complex_ones else _REAL).values()})
            exec(_program(tree, n, conditions, complex_ones), space)
            return _refined(space["add_up"], cells, digits, most)
        except _NotFast:
            continue
        except (ValueError, TypeError):           # a root of a negative number, for example
            continue
    return None


def _as_shown(total, size, digits):
    from ..core.precision import _round_to
    return _round_to(Num(total), Num(size), digits), Num(size) * Num(10)**-digits


def _digits_now(change, before, size):
    """How many digits of the last sum are right, from the last change, which shows the error of the sum before it, and the change before."""
    change, before = change / size, min(before / size, 1)
    if not change:
        return 15
    faster = floats.log(change) / floats.log(before) if before < 1 else 2
    if faster > 1.6:                              # each step has about twice as many right digits as the one before
        return int(-1.8 * floats.log10(change))
    return int(-floats.log10(change * max(change / before, 0.1)))      # corners: each step is better by about the same factor


def _refined(add_up, cells, digits, most):
    """The sum over all cells, with finer and finer grids until it doesn't change any more."""
    boxes = [[]]
    for some in cells:
        halves = []
        for low, high in some:
            halves += [(None, 0.0), (0.0, None)] if low is None and high is None else [tuple(None if v is None else float(v) for v in (low, high))]
        boxes = [b + [c] for b in boxes for c in halves]
    n = len(cells)
    limits = [[(-8, 8)] * n for _ in boxes]
    h, last, worst, previous = 0.5, None, None, None
    while True:
        total, size, new, count = 0.0, 0.0, [], 0
        for box, some in zip(boxes, limits):
            grids = [_grid(*ends, h, False, limit) for ends, limit in zip(box, some)]
            v, s, seen = add_up(grids)
            total, size = total + v, size + s
            new.append((s, seen))
        if last is not None:
            change = abs(total - last)
            if change <= 10.0**-digits * size * (0.1 if worst is None else 1) or not size:
                return _as_shown(total, size, digits)
            previous, worst = worst, change
        last, before = total, limits
        limits = []
        for (_, seen), old in zip(new, before):   # leave out what is far too small
            row = []
            for j in range(n):
                keep = [i for i, v in seen[j].items() if v > size * 10.0**-(digits + 4)]
                row.append((max(2 * min(keep) - 3, 2 * old[j][0]), min(2 * max(keep) + 3, 2 * old[j][1])) if keep else (0, -1))
            limits.append(row)
            cost = 1
            for a, b in row:
                cost *= max(b - a + 1, 0)
            count += cost
        h /= 2
        if count > most:
            if worst is not None and worst <= (1e-3 if n < 4 else 2e-2) * size:
                return _as_shown(total, size, max(1, min(digits, _digits_now(worst, size if previous is None else previous, size))))
            raise ArithmeticError("couldn't get this integral. The test function may be too steep or too narrow, or the integral infinite")


def _box_integral_of(tree, free, cells, digits, conditions=()):
    """The same for a formula in which only some variables are free."""
    where = [Expr("x", free.index(i)) if i in free else _K(0) for i in range(max([*free, *_variables(tree)]) + 1)]
    return _box_integral(_put(tree, where, {}), cells, digits, conditions)
