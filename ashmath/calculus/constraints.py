"""The lowest point of a function when only some points are allowed."""

from ..core.num import Num
from ..core.compiled import _compiled
from ..core.expressions import Expr, _arity
from ..core.matrix import Matrix, solve
from ..core.precision import _round_to
from ..core.state import _tracing
from ..core.vector import Vector, _is_function
from .optimization import _Bowl, _LOW, _Problem, _slope, _value

__all__ = []


# ---------------------------------------------------------------------------
# Constraints
#
# First it gets close with the augmented Lagrangian method: f plus a penalty for
# breaking the rules has a lowest point without any rules, and _Bowl finds that.
# Each rule also has a multiplier, a force that pushes back at its edge. After
# every round the forces are corrected, until the rules hold.
#
# Then it is known which rules hold f back, so those can be taken as equations:
#     slopes of f + sum of force * slopes of rule = 0,   each rule = 0
# Newton's method solves these for the point and the forces, to all the digits.
#
# Rules are g(x) = 0 or h(x) >= 0. The force of an h is 0 or less here.
# ---------------------------------------------------------------------------

class _Smooth:
    """A function with its slopes and second derivatives."""

    def __init__(self, f, n):
        slopes = [_slope(f, j) for j in range(n)]
        self.n = n
        self.f = _compiled(f, n)
        self.first = [_compiled(s, n) for s in slopes]
        self.second = [[_compiled(_slope(slopes[j], k), n) for k in range(j + 1)]
                       for j in range(n)]

    def value(self, x):
        return _value(self.f, *x)

    def _all(self, functions, x):
        try:
            return [Num(s(*x)).real for s in functions]
        except (ArithmeticError, ValueError, TypeError, AttributeError):
            where = Vector([_round_to(c, max(abs(v) for v in x), 10) for c in x])
            raise _Problem(f"f or a constraint has no slope at {where}. With constraints, "
                           f"they must be smooth") from None

    def slopes(self, x):
        return self._all(self.first, x)

    def bends(self, x):
        return [self._all(row, x) for row in self.second]


def _rules(given, n, name):
    """The functions in zero= or nonnegative=, one for each rule."""
    if given is None:
        return []
    out = []
    for g in given if isinstance(given, (list, tuple)) else [given]:
        if not _is_function(g):
            raise TypeError(f"{name} needs a function, or a list of functions")
        if _arity(g) not in (0, n):
            raise ValueError(f"a function in {name} has {_arity(g)} variables, "
                             f"but start has {n} numbers")
        _tracing[0] += 1
        try:                                   # does it return a list of values?
            sample = g(*[Expr("x", k) for k in range(n)])
        except Exception:
            sample = None
        finally:
            _tracing[0] -= 1
        if isinstance(sample, (list, tuple, Vector)):
            out += [lambda *x, g=g, i=i: g(*x)[i] for i in range(len(sample))]
        else:
            out.append(g)
    return out


class _Penalized(_Bowl):
    """f plus the penalties, for _Bowl to find the lowest point of."""

    def __init__(self, f, equal, above, start_size):
        self.target, self.equal, self.above = f, equal, above
        self.start_size = start_size
        self.push_equal, self.push_above = [Num(0)] * len(equal), [Num(0)] * len(above)
        self.weight = Num(10)

    def f(self, *x):
        total = self.target.value(x)
        if total is None:
            return None
        for g, push in zip(self.equal, self.push_equal):
            v = g.value(x)
            if v is None:
                return None
            total += v * (push + self.weight * v / 2)
        for h, push in zip(self.above, self.push_above):
            v = h.value(x)
            if v is None:
                return None
            pull = min(push + self.weight * v, Num(0))
            total += (pull * pull - push * push) / (2 * self.weight)
        return total

    def forces(self, x):
        """[(rule, force, its value)] at x: what the multipliers should become."""
        out = [(g, push + self.weight * g.value(x), g.value(x))
               for g, push in zip(self.equal, self.push_equal)]
        for h, push in zip(self.above, self.push_above):
            out.append((h, min(push + self.weight * h.value(x), Num(0)), h.value(x)))
        return out

    def shape(self, x):
        g, H = self.target.slopes(x), self.target.bends(x)
        n = len(g)
        for k, (rule, force, _) in enumerate(self.forces(x)):
            if k >= len(self.equal) and not force:
                continue
            slopes, bends = rule.slopes(x), rule.bends(x)
            for i in range(n):
                g[i] = g[i] + force * slopes[i]
                for j in range(i + 1):
                    H[i][j] = H[i][j] + force * bends[i][j] + self.weight * slopes[i] * slopes[j]
        return g, H

    def correct(self, x):
        """Update the forces. Returns how badly the rules are broken."""
        found, k = self.forces(x), len(self.equal)
        broken = [abs(v) for _, _, v in found[:k]]
        for (_, force, v), push in zip(found[k:], self.push_above):
            broken.append(abs(force - push) / self.weight)
        self.push_equal = [force for _, force, _ in found[:k]]
        self.push_above = [force for _, force, _ in found[k:]]
        return max(broken)


def _independent(rules, x):
    """Rules whose slopes don't follow from those of the ones before."""
    kept, directions = [], []
    for rule in rules:
        v = rule.slopes(x)
        length = max(abs(c) for c in v)
        if not length:
            continue
        v = [c / length for c in v]
        for d in directions:
            part = sum((a * b for a, b in zip(v, d)), Num(0))
            v = [a - part * b for a, b in zip(v, d)]
        size = sum((c * c for c in v), Num(0)).sqrt()
        if size > Num("1e-6") and len(kept) < len(x):
            kept.append(rule)
            directions.append([c / size for c in v])
    return kept


def _equations(f, rules, x, forces, soft):
    """One step of Newton's method for the point and the forces."""
    n, m = len(x), len(rules)
    slopes = [r.slopes(x) for r in rules]
    right, H = f.slopes(x), f.bends(x)
    for r, s, force in zip(rules, slopes, forces):
        right = [a + force * b for a, b in zip(right, s)]
        H = [[a + force * b for a, b in zip(row, other)] for row, other in zip(H, r.bends(x))]
    big = max([abs(c) for row in H for c in row] + [Num(0)]) or Num(1)
    A = [[H[max(i, j)][min(i, j)] + (soft * big if i == j else 0) for j in range(n)]
         + [s[i] for s in slopes] for i in range(n)]
    A += [s + [Num(0)] * m for s in slopes]
    values = [r.value(x) for r in rules]
    if None in values:
        raise ZeroDivisionError
    step = list(solve(Matrix(A), Vector(right + values)))
    return step[:n], step[n:]


def _exactly(f, rules, x, forces, size, p):
    """All the digits, or None if Newton's method doesn't settle near x."""
    n, start, soft = len(x), x, Num(0)
    wp, before = 2 * p + 20, None
    while wp <= 40 * p + 400:
        Num.precision = wp
        settled = False
        for _ in range(60):
            try:
                dx, df = _equations(f, rules, x, forces, soft)
            except ZeroDivisionError:
                dx = None
            if dx is None or max(abs(c) for c in dx) > size / 100:
                if soft:
                    return None
                # Many points are equally low. A tiny bowl added makes it stay
                # close to where it is.
                soft, x = Num("1e-15"), start
                continue
            x = [a - b for a, b in zip(x, dx)]
            forces = [a - b for a, b in zip(forces, df)]
            if max(abs(c) for c in dx) <= size * Num(10) ** -(p + 8):
                settled = True
                break
        if not settled:
            return None
        if before and max(abs(a - b) for a, b in zip(x, before)) <= size * Num(10) ** -(p + 3):
            return x, forces
        before, wp = x, 2 * wp
    return None


def _constrained(f, x, p, zero, nonnegative):
    """The lowest point of f near x that obeys the rules."""
    n = len(x)
    Num.precision = _LOW
    target = _Smooth(f, n)
    equal = [_Smooth(g, n) for g in _rules(zero, n, "zero")]
    above = [_Smooth(h, n) for h in _rules(nonnegative, n, "nonnegative")]
    for rule, what in [(target, "f")] + [(r, "a constraint") for r in equal + above]:
        if rule.value(x) is None:
            raise ValueError(f"{what} has no real value at the starting point {Vector(x)}")
    start_size = max([abs(c) for c in x if c], default=Num(1))
    bowl = _Penalized(target, equal, above, start_size)
    previous, trouble = None, None
    for _ in range(60):
        try:
            for _ in range(20):
                x_new = bowl.descend(x, Num(10) ** -12)
                lower = bowl.look_around(x_new)
                if lower is None:
                    break
                x = lower
        except _Problem as problem:            # the penalty is too weak to hold f
            trouble = problem
            bowl.weight *= 10
            if bowl.weight > Num(10) ** 14:
                break
            continue
        x = x_new
        broken = bowl.correct(x)
        if broken <= Num("1e-6") * max(Num(1), bowl.size(x)):
            answer = _finished(bowl, x, p)
            if answer is not None:
                return answer
        if previous is not None and broken > previous / 4 and bowl.weight < Num(10) ** 12:
            bowl.weight *= 10
        previous = broken
    Num.precision = _LOW
    if previous is not None and previous > Num("1e-6") * max(Num(1), bowl.size(x)):
        raise _Problem("no point near there obeys all the constraints. Try another start")
    raise trouble or _Problem("it didn't settle anywhere from this starting point")


def _finished(bowl, x, p):
    """The point near x to all its digits, or None if that isn't one yet."""
    Num.precision = _LOW
    size, near = bowl.size(x), x
    k = len(bowl.equal)
    held = sorted((pair for pair in zip(bowl.above, bowl.push_above) if pair[1]),
                  key=lambda pair: pair[1])    # the strongest first
    pushes = {id(r): push for r, push in list(zip(bowl.equal, bowl.push_equal)) + held}
    rules = _independent(bowl.equal + [r for r, _ in held], x)
    found = _exactly(bowl.target, rules, x, [pushes[id(r)] for r in rules], size, p)
    if found is None:
        return None
    x, forces = found
    if max(abs(a - b) for a, b in zip(x, near)) > size * Num("1e-3"):
        return None
    # every rule must hold, and no edge may pull f towards it
    def slack(rule):
        steep = max(abs(c) for c in rule.slopes(x))
        return (steep * size + 1) * Num(10) ** -(p + 3)
    strongest = max([abs(c) for c in forces], default=Num(0))
    for rule in bowl.equal:
        v = rule.value(x)
        if v is None or abs(v) > slack(rule):
            return None
    for rule in bowl.above:
        v = rule.value(x)
        if v is None or v < -slack(rule):
            return None
    for rule, force in zip(rules, forces):
        if not any(rule is g for g in bowl.equal[:k]) and force > strongest * Num("1e-6"):
            return None
    value = bowl.target.value(x)
    if value is None:
        return None
    x = [c if abs(c) > size * Num(10) ** -(p + 3) else Num(0) for c in x]
    steep = max([abs(c) for c in bowl.target.slopes(x)] + [Num(0)])
    if abs(value) <= (steep * size + abs(value)) * Num(10) ** -(p + 3):
        value = Num(0)                         # that's just rounding
    return Vector([_round_to(c, size, p) for c in x]), _round_to(value, abs(value), p)
