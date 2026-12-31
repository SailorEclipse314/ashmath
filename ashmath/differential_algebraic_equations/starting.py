"""Starting values that obey all equations, also the hidden ones."""

from ..core.expressions import _CantWrite, _evaluate, _simplify, _text, Expr
from ..core.num import Num
from ..core.vector import Vector
from ..probability_theory.formulas import _ids
from .stepping import _FloatLU, _free_columns, _Stepper
from .structure import _float

__all__ = []


def _read(values, structure, what):
    """{number of the variable: Num} from a list in the order of f's inputs, or from a dict by their names. None means not known."""
    S = structure
    if values is None:
        return {}
    if isinstance(values, dict):
        out = {}
        for name, v in values.items():
            if name not in S.names[1:]:
                raise ValueError(f"there is no {name} here, only {', '.join(S.names[1:])}")
            out[S.names.index(name)] = v
    else:
        values = list(values) if isinstance(values, (list, tuple, Vector)) else [values]
        if len(values) >= len(S.names):
            raise ValueError(f"{what} has {len(values)} numbers, but there are only {', '.join(S.names[1:])}")
        out = {k: v for k, v in enumerate(values, 1)}
    found = {}
    for k, v in out.items():
        if v is None:
            continue
        if isinstance(v, Expr):
            raise _CantWrite
        v = Num(v)
        if not v.is_real():
            raise ValueError(f"{what} must have real numbers")
        found[k] = v
    return found


def _shown(tree, structure):
    """A formula as text."""
    count = 1 + max(_ids(tree), default=0)
    return _text(_simplify(tree), [structure.name(v) for v in range(count)])[0]


def _consistent(structure, t0, given, near, digits):
    """z at t0 with these values."""
    S = structure.set_up()
    later = [v for v in given if v not in S.place]
    if later:
        raise ValueError(f"{S.name(later[0])} can't be given at the start. It is only the slope of {S.name(later[0] - S.n)}, which follows from the equations")
    _check_given(S, t0, given)
    helper = _Stepper(S, t0, [Num(0)] * len(S.vars), digits, 1)
    fixed = {S.place[v]: x for v, x in given.items()}
    free = [k for k in range(len(S.vars)) if k not in fixed]
    first = [fixed.get(k, near.get(v, Num(0))) for k, v in enumerate(S.vars)]
    unknown = [k for k in free if S.vars[k] not in near]
    best = None
    for turn in range(40):
        z = list(first)
        if turn:                                           # other places, further and further away
            for m, k in enumerate(unknown or free):
                part = (turn * (m * 0.38196601125 + 0.61803398875)) % 1
                z[k] = z[k] + Num(round((2 * part - 1) * 10 ** (turn % 4 - 1), 6))
        z, off = _downhill(helper, t0, z, free)
        if off < 1e-9:
            break
        best = off if best is None else min(best, off)
    else:
        raise ValueError(f"no starting values were found that fit. {'These may contradict the equations' if given else 'The equations may have no solution'}"
                         ", or give values close to the right ones with near=")
    try:
        rows = helper.matrix(t0, z)
        states, independent = _free_columns(rows, S.top, len(z), keep=sorted(fixed))
        open_, known = _free_columns([[row[k] for k in free] for row in rows], {free.index(k) for k in S.top if k in free}, len(free), 1e-5)
    except (ArithmeticError, ValueError):
        raise ValueError("the equations have no slopes at the start") from None
    if independent < len(S.levels) or S.top & set(states):
        raise ValueError("at this start the equations don't say how the solution goes on")
    if known < len(free):
        names = [S.name(S.vars[free[k]]) for k in open_]
        if len(given) >= S.freedom:                        # for example y in x**2 + y**2 = 1 at x = 1
            raise ValueError(f"these starting values don't fix {' and '.join(names)}, so give {'them' if len(names) > 1 else 'it'} too")
        raise ValueError(f"{len(names)} more starting value{'s are' if len(names) > 1 else ' is'} needed, for example {' and '.join(names)}")
    helper.largest = [abs(v) for v in z]
    try:
        z, _ = helper.settle(t0, z, states)
    except ArithmeticError:
        raise ValueError("no starting values were found that fit all equations") from None
    for k, v in fixed.items():
        if abs(z[k] - v) > Num("1e-8") * (1 + abs(v)):
            raise ValueError(f"these starting values don't fit together: {S.name(S.vars[k])} would have to be {float(z[k]):.8g}")
    # given values stay exactly as they are, if they fit
    if all(abs(z[k] - v) <= Num(10) ** -(digits + 5) * (1 + abs(v)) for k, v in fixed.items()):
        z = [fixed.get(k, v) for k, v in enumerate(z)]
    return z


def _check_given(S, t0, given):
    """Is there an equation in which all values are given, and which they don't obey?"""
    x = [t0] + [given.get(v, Num(0)) for v in range(1, S.width)]
    for i, k in S.levels:
        tree = S.derived(i, k)
        if _ids(tree) - {0} <= set(given):
            v = Num(_evaluate(tree, x, {}))
            if abs(v) > Num("1e-8") * (1 + max((abs(a) for a in given.values()), default=0)) ** 2:
                raise ValueError(f"the starting values don't obey the {'equations' if not k else 'hidden conditions'}: {_shown(tree, S)} is {float(v):.6g}, not 0")


def _downhill(helper, t, z, free):
    """Levenberg and Marquardt's method for the free ones. It gives z and how far off the equations are."""
    def look(z):
        try:
            r = [_float(v) for v in helper.residual(t, z)]
            return r, sum(v * v for v in r)
        except (ArithmeticError, ValueError):
            return None, float("inf")
    r, size = look(z)
    if r is None:
        return z, float("inf")
    push, move = 1e-6, 1.0
    for _ in range(80):
        if size == 0.0:
            return z, 0.0
        try:
            J = [[row[k] for k in free] for row in helper.matrix(t, z)]
        except (ArithmeticError, ValueError):
            return z, float("inf")
        weights = [sum(v * v for v in row) or 1.0 for row in J]
        for _ in range(25):
            m = len(J)
            square = [[sum([a * b for a, b in zip(J[i], J[j])]) + (push * weights[i] + 1e-14 * weights[i] if i == j else 0.0) for j in range(m)] for i in range(m)]
            try:
                part = _FloatLU(square).solve([-v for v in r])
            except ZeroDivisionError:
                push = max(push, 1e-9) * 10
                continue
            moves = [sum([row[c] * p for row, p in zip(J, part)]) for c in range(len(free))]
            new = list(z)
            for k, v in zip(free, moves):
                new[k] = new[k] + Num(v)
            r2, size2 = look(new)
            if size2 < size:
                break
            push = max(push, 1e-9) * 10
        else:
            break
        move = max((abs(v) for v in moves), default=0.0)
        z, r, size, push = new, r2, size2, push / 10
        if size < 1e-26 or move < 1e-15 * (1 + float(max(map(abs, z)))):
            break
    scale = max([1.0] + [float(abs(v)) for v in z])
    return z, size ** 0.5 / scale
