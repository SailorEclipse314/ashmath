"""Several equations with several unknowns: what find_root does with them."""

from ..core.state import _wanted
from ..core.num import Num
from ..core.dual import _Dual, _primal
from ..core.flows import _depth, _newest, _plain, _rounded_slopes, _sampled
from ..core.compiled import _Compiled, Formula
from ..core.expressions import _arity, _CantWrite, Expr
from ..core.matrix import Matrix, solve
from ..core.precision import _round_to
from ..core.vector import Vector, _is_function
from .derivatives import _slope_of
from .roots import _NoRoot

__all__ = []


# ---------------------------------------------------------------------------
# Newton's method for n equations F(x) = 0 with n unknowns: x -> x - d, where
# J d = F(x) and J holds the slopes, one row for each equation.
#
# The step is halved until the next one would be shorter. That test doesn't
# care how large the equations' numbers are, so it doesn't matter if one of them
# is written in millimetres and another in light years. As in find_root, the
# answer is found again with more digits until two agree.
# ---------------------------------------------------------------------------

def _is_system(f, start):
    """Is find_root(f, start) about several unknowns?"""
    if isinstance(start, Vector) or not _is_function(f):
        return True                            # a list of equations, or of guesses
    if not isinstance(start, (list, tuple)):
        return False
    from .vector_calculus import VectorField
    defaults = getattr(f, "__defaults__", None) or ()
    return isinstance(f, VectorField) or _arity(f) - len(defaults) > 1


class _System:
    """The equations, as numbers or with their slopes."""

    def __init__(self, f, n):
        self.f, self.n = f, n
        self.fast = None
        if Formula is not None:
            try:                               # row by row, in C++
                values = [_Compiled(lambda *x, i=i: self.outputs(*x)[i], n) for i in range(n)]
                slopes = [[_Compiled(self._slope(i, j), n) for j in range(n)] for i in range(n)]
                self.fast = values, slopes
            except Exception:
                pass

    def outputs(self, *x):
        f = self.f
        out = [g(*x) for g in f] if isinstance(f, (list, tuple)) else f(*x)
        if not isinstance(out, (list, tuple, Vector)):
            out = [out]
        if len(out) != self.n:
            raise ValueError(f"find_root needs as many equations as unknowns, but there are "
                             f"{len(out)} equations and {self.n} unknowns")
        return list(out)

    def _slope(self, i, j):
        from .optimization import _slope
        return _slope(lambda *x: self.outputs(*x)[i], j)

    def values(self, x):
        if self.fast:
            return [Num(g(*x)) for g in self.fast[0]]
        return [Num(v) for v in self.outputs(*x)]

    def slopes(self, x):
        if self.fast:
            return [[Num(g(*x)) for g in row] for row in self.fast[1]]
        columns = []
        for j in range(self.n):
            _Dual.count += 1
            tag = _Dual.count
            moving = list(x)
            moving[j] = _Dual(tag, x[j], Num(1))
            columns.append([Num(_slope_of(v, tag)) for v in self.outputs(*moving)])
        return [list(row) for row in zip(*columns)]


def _largest(v):
    return max(abs(c) for c in v)


def _steepest(J, F):
    """A step for where J can't be solved: down the slope of the sum of squares."""
    n = len(F)
    rows = [_largest(row) for row in J]        # so that every equation counts the same
    J = [[c / s if s else c for c in row] for row, s in zip(J, rows)]
    F = [v / s if s else v for v, s in zip(F, rows)]
    A = [[sum((row[i].conjugate() * row[j] for row in J), Num(0)) for j in range(n)]
         for i in range(n)]
    g = [sum((row[i].conjugate() * v for row, v in zip(J, F)), Num(0)) for i in range(n)]
    shift = max(abs(A[i][i]) for i in range(n)) / 1000
    if not shift or not any(g):
        return None
    for i in range(n):
        A[i][i] = A[i][i] + shift
    return list(solve(Matrix(A), Vector(g)))


def _newton(system, x, wp, start_size):
    """Newton's method from x with wp digits, until it settles."""
    Num.precision = wp
    x = [c + 0 for c in x]
    F = system.values(x)
    small, previous, ratio = Num(10) ** -(wp - 5), None, None
    for _ in range(300):
        if not any(F):
            return x
        J = system.slopes(x)
        try:
            step = list(solve(Matrix(J), Vector(F)))
            solved = True
        except ZeroDivisionError:
            if previous is not None and previous <= Num(10) ** -(wp // 3) * _largest(x):
                return x                       # at a root where the slopes are level
            step, solved = _steepest(J, F), False
            if step is None:
                raise _NoRoot("the slopes are 0 there, so it can't tell which way to go") from None
        length = _largest(step)
        size = _largest(x) or start_size
        if solved and length <= small * size:
            return [a - b for a, b in zip(x, step)]
        if solved and previous is not None and length < size / 1000:
            # At a root that counts double, each step covers the same part of
            # what is left. So go all the way at once.
            old_ratio, ratio = ratio, length / previous
            if old_ratio is not None and Num("0.4") < ratio < Num("0.95") \
                    and abs(ratio - old_ratio) < Num("0.01"):
                step = [c / (1 - ratio) for c in step]
                ratio = None
            elif ratio >= 1 and length <= Num(10) ** -(wp // 3) * size:
                return x                       # down to the rounding
            previous = length
            x = [a - b for a, b in zip(x, step)]
            F = system.values(x)
            continue
        previous, t = length, Num(1)
        before = sum((abs(v) ** 2 for v in F), Num(0))
        for _ in range(60):
            new = [a - t * b for a, b in zip(x, step)]
            try:
                F_new = system.values(new)
                if solved:
                    better = _largest(solve(Matrix(J), Vector(F_new))) <= (1 - t / 4) * length
                else:
                    better = sum((abs(v) ** 2 for v in F_new), Num(0)) < before
            except (ZeroDivisionError, ValueError, OverflowError):
                better = False                 # F can't be worked out there
            if better:
                break
            t /= 2
        else:
            raise _NoRoot("it got stuck, perhaps where the equations come closest to 0 "
                          "without reaching it")
        x, F = new, F_new
    raise _NoRoot("it didn't settle on a root from this starting point")


def _find_root_of_system(f, start, p):
    from .vector_calculus import VectorField
    start = list(start) if isinstance(start, (list, tuple, Vector)) else [start]
    n = len(start)
    if isinstance(f, (list, tuple, Vector)):
        f = list(f)
        if not all(_is_function(g) for g in f):
            raise TypeError("f must be a function, or a list of functions")
    for g in f if isinstance(f, list) else [f]:
        variables = len(g) if isinstance(g, VectorField) else _arity(g)
        if variables not in (0, n):            # 0: lambda *x
            raise ValueError(f"f has {variables} variables, but start has {n} numbers")
    start = [_primal(c) for c in start]
    sample = _sampled((lambda *x: [g(*x) for g in f]) if isinstance(f, list) else f, *[Num(c) for c in start], near=True)
    if sample is not None and not isinstance(sample, (list, tuple, Vector)):
        sample = [sample]
    if any(isinstance(v, Expr) for v in sample or []):
        raise _CantWrite("find_root can't be part of a formula")
    tag = None if sample is None else _newest(sample)
    if tag is not None:
        g = [_plain(h, tag) for h in f] if isinstance(f, list) else _plain(f, tag)
        return _with_slopes(_System(f, n), _find_root_of_system(g, start, p), _depth(list(sample)))
    old, wanted_before = Num.precision, _wanted[0]
    _wanted[0] = max(_wanted[0] or 0, p + 5)   # digits asked of solutions inside
    wp = p + 15
    try:
        Num.precision = wp
        x = [Num(c) for c in start]
        start_size = _largest(x) or Num(1)
        system = _System(f, n)
        system.outputs(*x)                     # says so if the number of equations is wrong
        first = _largest(system.values(x))
        try:
            x = _newton(system, x, wp, start_size)
            while True:
                wp *= 2
                if wp > 40 * p + 400:
                    raise _NoRoot("its digits won't settle: the root may be very sensitive "
                                  "to rounding")
                better = _newton(system, x, wp, start_size)
                gaps, x = [abs(a - b) for a, b in zip(better, x)], better
                nothing = (_largest(x) or start_size) * Num(10) ** -(wp // 3)
                if all(gap <= abs(c) * Num(10) ** -(p + 2) or abs(c) <= nothing
                       for gap, c in zip(gaps, x)):
                    break
        except (_NoRoot, ZeroDivisionError) as problem:
            if isinstance(problem, ZeroDivisionError):
                problem = "f couldn't be worked out along the way"
            raise ArithmeticError(f"couldn't find a root: {problem}. Try a different starting "
                                  f"point (a complex one if the roots aren't real).") from None
        if _largest(system.values(x)) > max(first, Num(1)) * Num(10) ** -p:
            raise ArithmeticError("couldn't find a root: it settled where f isn't 0. "
                                  "Try a different starting point.")
        zeroed = [c if abs(c) > nothing else Num(0) for c in x]
        if zeroed != x:                        # are those really 0, or only tiny?
            try:
                off = _largest(system.values(zeroed))
                if off <= max(_largest(system.values(x)), first * Num(10) ** -(wp - 15)):
                    x = zeroed
            except (ValueError, ZeroDivisionError):
                pass
    finally:
        Num.precision = old
        _wanted[0] = wanted_before
    return Vector([_round_to(c, abs(c), p) for c in x])


def _with_slopes(system, x, depth):
    """A solution x of equations that have numbers in them that carry slopes. A step of Newton's method gives x the right ones."""
    old = Num.precision
    Num.precision = old + 10
    try:
        for _ in range(depth):
            x = x - solve(Matrix(system.slopes(list(x))), Vector(system.values(list(x))))
    finally:
        Num.precision = old
    return Vector([_rounded_slopes(c) for c in x])
