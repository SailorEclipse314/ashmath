"""What is hidden in differential-algebraic equations: how often each must be differentiated until all derivatives are known."""

from ..calculus.float_code import _float_function, _NoCode
from ..core.compiled import _steps, Formula
from ..core.expressions import _diff, _evaluate, _K, _put, _simplify, Expr
from ..core.num import Num
from ..differential_equations.ode_engines import _FastLU
from ..probability_theory.formulas import _ids
from ..stochastic_calculus.ito_formulas import _is_zero

__all__ = []

_MISSING = 10 ** 6
_PLACES = ("0.3137", "0.7391", "1.2713", "0.5819", "2.1177", "0.9341", "1.6180", "0.4142", "1.0907", "0.6673", "1.8391")


# ---------------------------------------------------------------------------
# The variables in a formula are numbered: 0 is t, and 1 + j + n*l is the l-th derivative of the j-th of n unknown functions.
#
# J. D. Pryce's method: with s[i][j] the highest derivative of unknown j in equation i, find the smallest c[i] and d[j] with
# d[j] - c[i] >= s[i][j], and equality for one j in each i. Equation i is differentiated c[i] times. Then the derivatives of order
# d[j] follow from the lower ones, if the matrix of the slopes of equation i by derivative d[j] - c[i] of unknown j can be inverted.
# If it never can, one equation is replaced by a combination in which the highest derivatives cancel, and it starts again.
# ---------------------------------------------------------------------------

def _total(tree, n):
    """The derivative of a formula by the time, where the unknown functions change too."""
    out = _diff(tree, {}, 0)
    for v in sorted(_ids(tree)):
        if v:
            out = out + _diff(tree, {}, v) * Expr("x", v + n)
    return _simplify(out)


class _Numbers:
    """Several formulas as a function of a list of Nums, in C++ if possible."""

    def __init__(self, trees, count):
        self.trees, self.fast = trees, None
        if Formula is not None:
            try:
                self.fast = [Formula(*_steps([t]), count) for t in trees]
            except Exception:                              # a special function, which it doesn't know
                pass

    def __call__(self, x):
        if self.fast is not None:
            return [f(*x) for f in self.fast]
        memo = {}
        return [Num(_evaluate(t, x, memo)) for t in self.trees]


class _Floats:
    """The same for floats. It gives a list of floats too."""

    def __init__(self, trees, count):
        self.slow = None
        try:
            self.fast = _float_function(trees, count)
        except _NoCode:
            self.fast, self.slow = None, _Numbers(trees, count)
        self.trees, self.count = trees, count

    def __call__(self, x):
        if self.fast is not None:
            try:
                return self.fast(*x)
            except (ArithmeticError, ValueError):          # maybe only floats can't do it
                if self.slow is None:
                    self.slow = _Numbers(self.trees, self.count)
        return [_float(v) for v in self.slow([Num(v) for v in x])]


def _float(v):
    """A Num as a float. OverflowError if it is no ordinary one."""
    if not v.is_real():
        raise ArithmeticError("the equations give complex numbers")
    out = float(v)
    if out - out != 0:
        raise OverflowError
    return out


def _matched(s):
    """Which unknown goes with each equation, so that the sum of s[i][j] is as large as possible. None if there is no way."""
    n = len(s)
    cost = [[_MISSING if v is None else -v for v in row] for row in s]
    u, v, owner = [0] * (n + 1), [0] * (n + 1), [0] * (n + 1)      # the Hungarian method, counting from 1
    for i in range(1, n + 1):
        owner[0], j0 = i, 0
        least, before, used = [float("inf")] * (n + 1), [0] * (n + 1), [False] * (n + 1)
        while owner[j0]:
            used[j0] = True
            i0, step, j1 = owner[j0], float("inf"), 0
            for j in range(1, n + 1):
                if not used[j]:
                    now = cost[i0 - 1][j - 1] - u[i0] - v[j]
                    if now < least[j]:
                        least[j], before[j] = now, j0
                    if least[j] < step:
                        step, j1 = least[j], j
            for j in range(n + 1):
                if used[j]:
                    u[owner[j]] += step
                    v[j] -= step
                else:
                    least[j] -= step
            j0 = j1
        while j0:
            owner[j0] = owner[before[j0]]
            j0 = before[j0]
    out = [0] * n
    for j in range(1, n + 1):
        out[owner[j] - 1] = j - 1
    return None if any(s[i][out[i]] is None for i in range(n)) else out


def _offsets(s, chosen):
    """The smallest c and d."""
    n = len(s)
    c = [0] * n
    while True:
        d = [max(s[i][j] + c[i] for i in range(n) if s[i][j] is not None) for j in range(n)]
        new = [d[chosen[i]] - s[i][chosen[i]] for i in range(n)]
        if new == c:
            return c, d
        c = new


def _dependence(rows, small):
    """{row: factor} for the first few rows of a matrix of Nums that add up to 0, and columns in which all but one of them are independent. None if there are none."""
    kept = []                                              # (the row after elimination, its pivot, {row: factor})
    for i, row in enumerate(rows):
        row, made = list(row), {i: Num(1)}
        size = max(map(abs, row), default=Num(0)) or Num(1)
        for other, p, parts in kept:
            f = row[p] / other[p]
            if f:
                row = [a - f * b for a, b in zip(row, other)]
                for k, v in parts.items():
                    made[k] = made.get(k, Num(0)) - f * v
        p = max(range(len(row)), key=lambda j: abs(row[j]))
        if abs(row[p]) <= small * size:
            made = {k: v for k, v in made.items() if abs(v) > small}
            return made
        kept.append((row, p, made))
    return None


def _symbolic_det(rows):
    if not rows:
        return _K(1)
    if len(rows) == 1:
        return rows[0][0]
    out = _K(0)
    for j, v in enumerate(rows[0]):
        if v.op == "c" and not v.args[0]:
            continue
        part = v * _symbolic_det([row[:j] + row[j + 1:] for row in rows[1:]])
        out = out - part if j % 2 else out + part
    return _simplify(out)


class _Structure:
    """n equations with n unknown functions, and what must be differentiated. names are those of f's inputs."""

    def __init__(self, trees, names):
        self.n, self.names = len(trees), names
        self.given = trees
        self.trees = [_simplify(t) for t in trees]
        self.depth = [0] * self.n                          # how many derivatives of the given equations are in each one now
        self.changed = set()                               # those that are combinations
        self._derived, self._slopes = {}, {}
        for _ in range(60):
            self._offsets()
            made = self._always_singular()
            if made is None:
                break
            self._combine(made)
        else:
            raise ValueError("the hidden conditions in these equations weren't found")
        n, c, d = self.n, self.c, self.d
        self.freedom = sum(d) - sum(c)
        self.index = max(k + e for k, e in zip(c, self.depth)) + (min(d) == 0)
        self.levels = [(i, k) for i in range(n) for k in range(c[i] + 1)]
        self.vars = [1 + j + n * level for j in range(n) for level in range(d[j] + 1)]
        self.place = {v: k for k, v in enumerate(self.vars)}
        self.top = {self.place[1 + j + n * d[j]] for j in range(n)}
        self.after = [self.place.get(v + n) for v in self.vars]    # where the derivative of each one is
        self.width = 1 + n * (max(d) + 1)
        self._ready = False

    def set_up(self):
        """The formulas as programs."""
        if self._ready:
            return self
        rows = [self.derived(i, k) for i, k in self.levels]
        self.values = _Numbers(rows, self.width)
        self.cells = [(r, self.place[v]) for r, t in enumerate(rows) for v in sorted(_ids(t)) if v]
        self.slopes = _Floats([_simplify(_diff(rows[r], {}, self.vars[k])) for r, k in self.cells], self.width)
        self._ready = True
        return self

    # ----- which derivatives are there -----

    def _offsets(self):
        n = self.n
        s = [[None] * n for _ in range(n)]
        for i, t in enumerate(self.trees):
            for v in _ids(t):
                if v:
                    j, level = (v - 1) % n, (v - 1) // n
                    s[i][j] = level if s[i][j] is None else max(level, s[i][j])
        chosen = _matched(s)
        if chosen is None:
            nowhere = [self.names[1 + j] for j in range(n) if all(row[j] is None for row in s)]
            raise ValueError("these equations don't determine the solution: " + (f"{', '.join(nowhere)} can be anything" if nowhere else
                             "some of them say the same or contradict each other, and leave something open"))
        self.s = s
        self.c, self.d = _offsets(s, chosen)

    def derived(self, i, k):
        """Equation i, differentiated k times."""
        if not k:
            return self.trees[i]
        if (i, k) not in self._derived:
            self._derived[i, k] = _total(self.derived(i, k - 1), self.n)
        return self._derived[i, k]

    def slope(self, i, v):
        if (i, v) not in self._slopes:
            self._slopes[i, v] = _simplify(_diff(self.trees[i], {}, v))
        return self._slopes[i, v]

    def _highest(self):
        """The matrix that gives the highest derivatives, as formulas."""
        n = self.n
        return [[self.slope(i, 1 + j + n * (self.d[j] - self.c[i])) if self.d[j] >= self.c[i] else _K(0) for j in range(n)] for i in range(n)]

    def _some_points(self):
        width = 1 + self.n * (max(self.d) + 1)
        return [[Num(_PLACES[(k * 3 + s) % len(_PLACES)]) + Num(k) / 97 + Num(s) / 89 for k in range(width)] for s in range(8)]

    def _always_singular(self):
        """The first few equations whose highest derivatives aren't independent, {equation: factor or None if it changes}, or None."""
        J, small, found = self._highest(), Num(10) ** (15 - Num.precision), []
        for x in self._some_points():
            try:
                memo = {}
                rows = [[Num(_evaluate(t, x, memo)) for t in row] for row in J]
            except (ArithmeticError, ValueError):
                continue
            made = _dependence(rows, small)
            if made is None:
                return None
            last = max(made)
            found.append({k: v / made[last] for k, v in made.items()})
            if len(found) == 3:
                break
        if not found:
            raise ValueError("these equations have no values in the places that were tried")
        first = found[0]
        if any(set(f) != set(first) for f in found):
            first = max(found, key=len)
            return dict.fromkeys(first)
        same = all(abs(f[k] - v) <= small * 1000 * (1 + abs(v)) for f in found for k, v in first.items())
        return first if same else dict.fromkeys(first)

    def _combine(self, made):
        """Replaces one equation by a combination in which the highest derivatives cancel."""
        n, c, d = self.n, self.c, self.d
        rows = sorted(made)
        if None in made.values():
            made = self._factors(rows)
        else:
            made = {k: _simplify(_K(v)) for k, v in made.items()}
        low = min(c[i] for i in rows)
        for factor in made.values():
            if any(v and (v - 1) // n >= d[(v - 1) % n] - low for v in _ids(factor)):
                raise ValueError("these equations hide a condition in a way that isn't known here. Write them in other unknowns, or replace one equation by a combination")
        fixed = [i for i in rows if c[i] == low]
        i0 = max(fixed, key=lambda i: (made[i].op == "c", self.depth[i] == 0, i))
        new, deep = _K(0), 0
        for i in rows:
            new = new + made[i] * self.derived(i, c[i] - low)
            deep = max(deep, self.depth[i] + c[i] - low)
        new = _simplify(new)
        new = self._without_ghosts(new, d, low)
        if not _ids(new) - {0}:
            raise ValueError("these equations don't determine the solution: one of them follows from the others or contradicts them")
        self.trees[i0], self.depth[i0] = new, deep
        self.changed.add(i0)
        self._derived = {k: t for k, t in self._derived.items() if k[0] != i0}
        self._slopes = {k: t for k, t in self._slopes.items() if k[0] != i0}

    def _without_ghosts(self, tree, d, low):
        """The formula without the variables that cancel in it, up to rounding."""
        n, count = self.n, 1 + max(_ids(tree), default=0)
        slopes = {v: _simplify(_diff(tree, {}, v)) for v in sorted(_ids(tree)) if v}
        small = Num(10) ** (15 - Num.precision) * max([abs(s.args[0]) for s in slopes.values() if s.op == "c"] + [Num(1)])
        for v, slope in slopes.items():
            j, level = (v - 1) % n, (v - 1) // n
            if abs(slope.args[0]) <= small if slope.op == "c" else _is_zero(slope, count):
                for value in (0, 1):
                    try:
                        tree = _simplify(_put(tree, [_K(value) if k == v else Expr("x", k) for k in range(count)], {}))
                        break
                    except ArithmeticError:
                        continue
            elif level >= d[j] - low:
                raise ValueError("the hidden conditions in these equations weren't found")
        return tree

    def _factors(self, rows):
        """Formulas for the factors with which these rows of the matrix add up to 0, by Cramer's rule."""
        if len(rows) > 6:
            raise ValueError("these equations hide a condition that takes too many of them at once")
        J = self._highest()
        for x in self._some_points():
            try:
                memo = {}
                values = [[Num(_evaluate(J[i][j], x, memo)) for j in range(self.n)] for i in rows]
                break
            except (ArithmeticError, ValueError):
                continue
        columns, left = [], [list(r) for r in values[:-1]]  # columns in which all but the last are independent
        for k in range(len(left)):
            p = max(range(self.n), key=lambda j: abs(left[k][j]) if j not in columns else Num(-1))
            columns.append(p)
            for m in range(k + 1, len(left)):
                f = left[m][p] / left[k][p]
                left[m] = [a - f * b for a, b in zip(left[m], left[k])]
        out = {}
        for k, i in enumerate(rows):
            minor = _symbolic_det([[J[m][j] for j in columns] for m in rows if m != i])
            out[i] = _simplify(-minor) if k % 2 else minor
        return out

    # ----- names -----

    def name(self, v):
        """What variable number v is called."""
        if v < len(self.names):
            return self.names[v]
        return self.names[1 + (v - 1) % self.n] + "_" + "t" * ((v - 1) // self.n)

    def values_at(self, t, z):
        """The list of all variables, from those in z."""
        x = [t] + [Num(0)] * (self.width - 1)
        for v, a in zip(self.vars, z):
            x[v] = a
        return x

    def higher(self, t, z, order):
        """[the derivatives of order d[j] + m] for m = 1 to order."""
        n, x = self.n, self.values_at(t, z)
        memo = {}
        J = [[Num(_evaluate(v, x + [Num(0)] * n, memo)) for v in row] for row in self._highest()]
        lu, out = _FastLU(J, Num.precision + 10), []
        x += [Num(0)] * (n * (order + 1))
        for m in range(1, order + 1):
            memo = {}
            right = [-Num(_evaluate(self.derived(i, self.c[i] + m), x, memo)) for i in range(n)]
            new = lu.solve(right)
            for j, v in enumerate(new):
                x[1 + j + n * (self.d[j] + m)] = v
            out.append(new)
        return out
