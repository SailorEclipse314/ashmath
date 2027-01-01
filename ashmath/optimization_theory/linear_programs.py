"""Linear and whole-number programs, solved exactly with the simplex method."""

import heapq

from ..core.float_functions import ceil, floor, gcd, lcm
from ..core.fraction import Fraction
from ..core.precision import _whole_number
from .reading import _exact, _Reader, _shown, _written

__all__ = ["linear_program", "LinearProgram", "OptimalSolution", "knapsack", "assignment"]


# ---------------------------------------------------------------------------
# The simplex method, in whole numbers
#
# Every row says how a basic variable depends on the others. All entries have the same denominator d, which is the last pivot,
# and each new entry (a*p - b*c)/d is a whole number again (Edmonds, Bareiss). So nothing is rounded, and no fractions have to be
# reduced.
#
# Columns: the unknowns, then one for each row that starts as its basic variable: a slack, or an artificial variable that must
# become 0 in the first phase. From the bottom row below those one reads the prices of the rows.
# ---------------------------------------------------------------------------

class _Tableau:
    def __init__(self, rows, right, width):
        """rows of whole numbers with right sides that aren't negative. Unit columns come from the caller."""
        self.T = [list(r) + [b] for r, b in zip(rows, right)]
        self.d, self.basis, self.width = 1, [], width
        self.bottom = None

    def pivot(self, r, c):
        T, d = self.T, self.d
        row = T[r]
        p = row[c]
        for i, other in enumerate(T + [self.bottom]):
            if i != r and other is not None:
                f = other[c]
                if f:
                    other[:] = [(a * p - f * b) // d for a, b in zip(other, row)]
                elif p != d:
                    other[:] = [a * p // d for a in other]
        self.d = p
        if p < 0:
            for other in T + [self.bottom]:
                other[:] = [-a for a in other]
            self.d = -p
        self.basis[r] = c

    def start_goal(self, costs):
        """The bottom row for making the sum of costs times variables small: its entries are d times (cost - what the basis pays)."""
        self.bottom = [self.d * c for c in costs] + [0]
        for r, b in enumerate(self.basis):
            c = costs[b]
            if c:
                self.bottom = [a - c * v for a, v in zip(self.bottom, self.T[r])]

    def run(self, allowed):
        """Pivot until no allowed column makes it better. Returns the column that can grow without end, or None."""
        T, last, calm = self.T, None, 0
        while True:
            z = self.bottom
            better = [c for c in allowed if z[c] < 0]
            if not better:
                return None
            # The steepest one is quick. After many steps on the spot, the first one can't go in circles (Bland).
            c = better[0] if calm > 20 else min(better, key=z.__getitem__)
            r = None
            for i, row in enumerate(T):
                if row[c] > 0:
                    if r is None:
                        r = i
                        continue
                    a, b = row[-1] * T[r][c], T[r][-1] * row[c]
                    if a < b or a == b and self.basis[i] < self.basis[r]:
                        r = i
            if r is None:
                return c
            self.pivot(r, c)
            value = Fraction(self.bottom[-1], self.d)
            calm = calm + 1 if value == last else 0
            last = value

    def values(self):
        x = [Fraction(0)] * self.width
        for row, b in zip(self.T, self.basis):
            x[b] = Fraction(row[-1], self.d)
        return x


class _Standard:
    """A problem as rows for the simplex method: which columns belong to which name and condition."""

    def __init__(self, names, signed, rows):
        """names in order; signed has those that are at least 0; rows are (sum, "<=" or ">=" or "=", number)."""
        self.names, self.rows = names, rows
        self.columns = {}                              # {name: (column, column for its negative part or None)}
        n = 0
        for name in names:
            self.columns[name] = (n, None) if name in signed else (n, n + 1)
            n += 1 if name in signed else 2
        self.unknowns = n
        self.scale, table, right = [], [], []
        slack = {}
        for i, (form, op, number) in enumerate(rows):
            if op != "=":
                slack[i] = n + len(slack)
        total = n + len(slack)
        units = []                                     # (column, sign) that shows the price of each row
        extra = 0
        for i, (form, op, number) in enumerate(rows):
            size = Fraction(lcm(number.denominator, *(v.denominator for v in form.values())))
            size = size / (gcd(int(number * size), *(int(v * size) for v in form.values())) or 1)
            if number < 0 or number == 0 and op == ">=":
                size = -size
            row = [0] * total
            for name, v in form.items():
                a, b = self.columns[name]
                row[a] = int(v * size)
                if b is not None:
                    row[b] = -row[a]
            if i in slack:
                row[slack[i]] = 1 if (op == "<=") == (size > 0) else -1
            if i in slack and row[slack[i]] == 1:
                units.append(slack[i])
            else:
                units.append(total + extra)
                extra += 1
            table.append(row)
            right.append(int(number * size))
            self.scale.append(size)
        for i, row in enumerate(table):
            row += [0] * extra
            row[units[i]] = 1
        self.slack, self.units, self.artificial, self.total = slack, units, range(total, total + extra), total + extra
        self.tableau = _Tableau(table, right, self.total)
        self.tableau.basis = list(units)
        self.weights = None

    def possible(self):
        """The first phase. If the conditions can't all hold, .weights has a reason."""
        t = self.tableau
        if not self.artificial:
            return True
        t.start_goal([1 if c in self.artificial else 0 for c in range(self.total)])
        t.run(range(self.artificial.start))
        if t.bottom[-1]:
            costs = [1 if c in self.artificial else 0 for c in range(self.total)]
            self.weights = self.prices(costs)
            return False
        for r in range(len(t.T)):                      # artificial ones that are 0 leave if they can
            if t.basis[r] in self.artificial:
                c = next((c for c in range(self.artificial.start) if t.T[r][c]), None)
                if c is not None:
                    t.pivot(r, c)
        return True

    def costs(self, goal):
        out = [Fraction(0)] * self.total
        for name, v in goal.items():
            a, b = self.columns[name]
            out[a] = v
            if b is not None:
                out[b] = -v
        self.unit = lcm(*(v.denominator for v in out)) if out else 1
        return [int(v * self.unit) for v in out]

    def prices(self, costs, unit=1):
        """How much the lowest value changes for each unit more on the right of each row."""
        t = self.tableau
        return [Fraction(costs[c] * t.d - t.bottom[c], t.d) * s / unit for c, s in zip(self.units, self.scale)]

    def solve(self, goal):
        """None, or the direction (a dict) in which the goal falls without end."""
        t = self.tableau
        self.goal = self.costs(goal)
        t.start_goal(self.goal)
        c = t.run(range(self.artificial.start))
        if c is None:
            return None
        way = [Fraction(0)] * self.total
        way[c] = Fraction(1)
        for row, b in zip(t.T, t.basis):
            way[b] = Fraction(-row[c], t.d)
        return self.named(way)

    def named(self, x):
        return {name: x[a] - (x[b] if b is not None else 0) for name, (a, b) in self.columns.items()}

    def values(self):
        return self.named(self.tableau.values())


# ---------------------------------------------------------------------------
# What people see
# ---------------------------------------------------------------------------

def _total(form, values):
    return sum((v * values[name] for name, v in form.items()), Fraction(0))


def _numbers_text(values):
    return ", ".join(f"{name} = {_shown(v) if isinstance(v, Fraction) else v}" for name, v in values.items())


class OptimalSolution:
    """The answer of a linear or quadratic program.

    Parameters
    ----------
    status : str
        "optimal", "impossible" if the conditions can't all hold, or "unbounded" if the goal gets better without end.
    value : int or Fraction, optional
        The best value of the goal.
    values : dict, optional
        The best place: a value for each name.
    prices : list, optional
        One for each condition, see Notes.
    reason : list or dict, optional
        Why there is no answer, see Notes.

    See Also
    --------
    linear_program, quadratic_program, LinearProgram : Give these.

    Notes
    -----
    You can also ask for one value: ``solution["x"]``.

    The price of a condition says how fast the best value changes when the number on its right side grows. It is 0 for a condition
    that has room left. Prices are also called dual values, shadow prices or Lagrange multipliers. With whole numbers there are none.

    If it's impossible, reason has a factor for each condition. Take each condition that often, and the sum says something false,
    like 0 <= -1. This is Farkas' lemma. If it's unbounded, reason is the direction to go.

    Examples
    --------
    >>> s = linear_program("x + y", ["x + 2*y <= 4", "3*x + y <= 6", "x >= 0", "y >= 0"], maximize=True)
    >>> s.value, s["x"], s.prices
    (Fraction(14, 5), Fraction(8, 5), [Fraction(2, 5), Fraction(1, 5), 0, 0])
    >>> linear_program("x", ["x >= 3", "x <= 1"])
    <impossible: the conditions contradict each other>
    """

    def __init__(self, status, value=None, values=None, prices=None, reason=None):
        self.status, self.value, self.values, self.prices, self.reason = status, value, values, prices, reason

    def __getitem__(self, name):
        if self.values is None:
            raise ValueError(f"there is no answer: {self.status}")
        return self.values[name]

    def __repr__(self):
        if self.status == "impossible":
            return "<impossible: the conditions contradict each other>"
        if self.status == "unbounded":
            return "<unbounded: the goal gets better without end>"
        return f"<best value {self.value} at {_numbers_text(self.values)}>"


class LinearProgram:
    """A linear program: make a sum as small or large as possible, while linear conditions hold.

    Parameters
    ----------
    goal : str
        What should be small, such as ``"3*x + 5*y"``.
    conditions : str or list of str
        Such as ``"x + 2*y <= 4"``, with <=, >= or =. ``"0 <= x <= 3"`` counts as two. A name can be negative, unless a condition says
        otherwise.
    maximize : bool, optional
        Should the goal be large instead?
    integers : str, list of str or True, optional
        The names that must be whole numbers, or True for all.

    Raises
    ------
    ValueError
        If something isn't linear or can't be read.

    See Also
    --------
    linear_program : Only the answer.
    quadratic_program : A goal with squares.
    solve_conditions : Any numbers that satisfy conditions, also with "or" and "not".

    Notes
    -----
    Everything is worked out with fractions, so nothing is rounded.

    Examples
    --------
    >>> P = LinearProgram("3*x + 5*y", ["x <= 4", "2*y <= 12", "3*x + 2*y <= 18", "x >= 0", "y >= 0"], maximize=True)
    >>> P.solve()
    <best value 36 at x = 2, y = 6>
    >>> print(P.dual())
    minimize 4*p1 + 12*p2 + 18*p3
      p1 + 3*p3 >= 3
      2*p2 + 2*p3 >= 5
      p1 >= 0
      p2 >= 0
      p3 >= 0
    >>> P.corners()
    [{'x': 0, 'y': 0}, {'x': 0, 'y': 6}, {'x': 2, 'y': 6}, {'x': 4, 'y': 0}, {'x': 4, 'y': 3}]
    """

    def __init__(self, goal, conditions, maximize=False, integers=()):
        reader = _Reader()
        parts = reader.goal(goal)
        if any(len(key) > 1 for key in parts):
            raise ValueError(f"{goal!r} isn't linear. quadratic_program can have squares and products in its goal")
        self.constant = parts.pop((), Fraction(0))
        self.goal = {key[0]: v for key, v in parts.items()}
        conditions = [conditions] if isinstance(conditions, str) else list(conditions)
        self.conditions = [c for text in conditions for c in reader.conditions(text)]
        self._set(reader.names, maximize, integers)

    def _set(self, names, maximize, integers):
        self.names, self.maximize = tuple(names), bool(maximize)
        if integers is True:
            integers = names
        elif isinstance(integers, str):
            integers = integers.replace(",", " ").split()
        self.integers = tuple(integers or ())
        for name in self.integers:
            if name not in self.names:
                raise ValueError(f"{name!r} isn't in the goal or the conditions")

    @classmethod
    def from_matrix(cls, c, A, b, maximize=False, integers=False):
        """The program with the goal c x and the conditions A x <= b and x >= 0. The names are x1, x2 and so on.

            LinearProgram.from_matrix([1, 1], [[1, 2], [3, 1]], [4, 6], maximize=True).solve()

        integers=True allows only whole numbers."""
        A = [list(row) for row in getattr(A, "entries", A)]
        c, b = [_exact(v) for v in c], [_exact(v) for v in b]
        if len(A) != len(b) or any(len(row) != len(c) for row in A):
            raise ValueError("A needs a row for each number in b, and a column for each number in c")
        names = [f"x{k + 1}" for k in range(len(c))]
        out = cls.__new__(cls)
        out.constant, out.goal = Fraction(0), {name: v for name, v in zip(names, c) if v}
        out.conditions = [({name: v for name, v in zip(names, map(_exact, row)) if v}, "<=", limit) for row, limit in zip(A, b)]
        out.conditions += [({name: Fraction(1)}, ">=", Fraction(0)) for name in names]
        out._set(names, maximize, integers)
        return out

    # ----- solving -----

    def _signs(self):
        """{name: number of the condition that says name >= 0}"""
        out = {}
        for i, (form, op, number) in enumerate(self.conditions):
            if len(form) == 1 and not number:
                (name, v), = form.items()
                if op == (">=" if v > 0 else "<="):
                    out.setdefault(name, i)
        return out

    def _standard(self, more=()):
        """(the tableau, which conditions are its rows, the signs)"""
        signs = self._signs()
        kept = [i for i in range(len(self.conditions)) if i not in signs.values()]
        return _Standard(self.names, signs, [self.conditions[i] for i in kept] + list(more)), kept, signs

    def solve(self):
        """The best place, as an OptimalSolution."""
        if self.integers:
            return self._whole()
        return self._plain()[0]

    def _plain(self, more=()):
        S, kept, signs = self._standard(more)
        sign = -1 if self.maximize else 1
        prices = [Fraction(0)] * len(self.conditions)
        if not S.possible():
            for i, w in zip(kept, S.weights):
                prices[i] = w
            for name, i in signs.items():              # what is left over is covered by name >= 0
                rest = sum((w * form.get(name, 0) for w, (form, _, _) in zip(S.weights, S.rows)), Fraction(0))
                prices[i] = -rest / self.conditions[i][0][name]
            return OptimalSolution("impossible", reason=[_shown(-w) if op != ">=" else _shown(w) for w, (_, op, _) in zip(prices, self.conditions)]), S
        way = S.solve({name: sign * v for name, v in self.goal.items()})
        if way is not None:
            return OptimalSolution("unbounded", reason={name: _shown(v) for name, v in way.items()}), S
        for i, w in zip(kept, S.prices(S.goal, S.unit)):
            prices[i] = w
        for name, i in signs.items():
            form = self.conditions[i][0]
            rest = sign * self.goal.get(name, 0) - sum((prices[k] * self.conditions[k][0].get(name, 0) for k in kept), Fraction(0))
            prices[i] = rest / form[name]
        x = S.values()
        return OptimalSolution("optimal", _shown(_total(self.goal, x) + self.constant), {name: _shown(v) for name, v in x.items()},
                               [_shown(sign * w) for w in prices]), S

    def _whole(self, steps=20000):
        """Branch and bound: if x should be whole but is 2.5, the answer has x <= 2 or x >= 3."""
        sign = -1 if self.maximize else 1
        first, _ = self._plain()
        if first.status != "optimal":
            if first.status == "impossible":
                return first
            raise ArithmeticError("without whole numbers the goal gets better without end, so there is no best place to start from")
        whole_goal = set(self.goal) <= set(self.integers) and all(v.denominator == 1 for v in self.goal.values())
        queue, best, count = [(sign * first.value, 0, {}, first)], None, 0
        while queue:
            bound, _, limits, s = heapq.heappop(queue)
            if best is not None and bound >= sign * best.value:
                break
            split = [(abs(s[name] - floor(s[name]) - Fraction(1, 2)), name) for name in self.integers if s[name] != int(s[name])]
            if not split:
                best = s
                continue
            name = min(split)[1]
            low, high = limits.get(name, (None, None))
            for new in ((low, floor(s[name])), (ceil(s[name]), high)):
                count += 1
                if count > steps:
                    raise ArithmeticError(f"it didn't find the best whole numbers in {steps} steps. Conditions that keep all numbers in a small range help")
                now = {**limits, name: new}
                more = [({n: Fraction(1)}, op, Fraction(v)) for n, ends in now.items() for op, v in zip((">=", "<="), ends) if v is not None]
                t, _ = self._plain(more)
                if t.status == "optimal":
                    value = sign * t.value
                    if whole_goal and self.constant.denominator == 1:
                        value = ceil(value)            # with whole numbers it can't be better than this
                    if best is None or value < sign * best.value:
                        heapq.heappush(queue, (value, -count, now, t))
        if best is None:
            return OptimalSolution("impossible")
        return OptimalSolution("optimal", best.value, best.values)

    def is_unique(self):
        """Is there only one best place? False also if there is none. Only without whole numbers."""
        if self.integers:
            raise ValueError("this doesn't work with whole numbers")
        s = self.solve()
        if s.status != "optimal":
            return False
        for name in self.names:                        # how far can each go without losing anything?
            for maximize in (False, True):
                other = LinearProgram.__new__(LinearProgram)
                other.goal, other.constant = {name: Fraction(1)}, Fraction(0)
                other.conditions = self.conditions + [(self.goal, "=", Fraction(s.value) - self.constant)] * bool(self.goal)
                other._set(self.names, maximize, ())
                t = other.solve()
                if t.status != "optimal" or t.value != s[name]:
                    return False
        return True

    def right_side_ranges(self):
        """For each condition, the (lowest, highest) number on its right side for which its price stays the same. None is no limit."""
        if self.integers:
            raise ValueError("this doesn't work with whole numbers")
        s, S = self._plain()
        if s.status != "optimal":
            raise ArithmeticError(f"there is no best place: it's {s.status}")
        _, kept, signs = self._standard()
        t, out = S.tableau, [None] * len(self.conditions)
        for i, unit, scale in zip(kept, S.units, S.scale):
            low, high = None, None
            for row, b in zip(t.T, t.basis):           # the basic variables must stay at 0 or more
                rate, now = Fraction(row[unit], t.d) * scale, Fraction(row[-1], t.d)
                if b in S.artificial and rate:
                    low = high = Fraction(0)
                elif rate > 0:
                    low = max(low, -now / rate) if low is not None else -now / rate
                elif rate < 0:
                    high = min(high, -now / rate) if high is not None else -now / rate
            number = self.conditions[i][2]
            out[i] = tuple(None if v is None else _shown(number + v) for v in (low, high))
        for name, i in signs.items():                  # move x >= 0 to x >= t, by moving everything else back
            form, _, number = self.conditions[i]
            low, high = None, None
            v = form[name]
            column = S.columns[name][0]
            if column in t.basis:
                high = Fraction(t.T[t.basis.index(column)][-1], t.d)
            else:
                for row, b in zip(t.T, t.basis):
                    rate, now = -Fraction(row[column], t.d), Fraction(row[-1], t.d)
                    if rate > 0:
                        low = max(low, -now / rate) if low is not None else -now / rate
                    elif rate < 0:
                        high = min(high, -now / rate) if high is not None else -now / rate
            ends = [None if w is None else _shown(w * v) for w in (low, high)]
            out[i] = tuple(ends if v > 0 else ends[::-1])
        return out

    # ----- other views -----

    def dual(self):
        """The dual program. It has a price p1, p2, ... for each condition, and the same best value."""
        if self.integers:
            raise ValueError("this doesn't work with whole numbers")
        signs = self._signs()
        kept = [i for i in range(len(self.conditions)) if i not in signs.values()]
        names = [f"p{k + 1}" for k in range(len(kept))]
        while set(names) & set(self.names):
            names = ["p" + name for name in names]
        good = "<=" if self.maximize else ">="         # a condition of this kind has a price that isn't negative
        out = LinearProgram.__new__(LinearProgram)
        out.constant = self.constant
        out.goal = {p: self.conditions[i][2] for p, i in zip(names, kept) if self.conditions[i][2]}
        out.conditions = []
        for name in self.names:
            form = {p: self.conditions[i][0][name] for p, i in zip(names, kept) if name in self.conditions[i][0]}
            out.conditions.append((form, ("=" if name not in signs else ">=" if self.maximize else "<="), self.goal.get(name, Fraction(0))))
        for p, i in zip(names, kept):
            op = self.conditions[i][1]
            if op != "=":
                out.conditions.append(({p: Fraction(1)}, ">=" if op == good else "<=", Fraction(0)))
        out._set(names, not self.maximize, ())
        return out

    def corners(self):
        """All corners of the set where the conditions hold, as a list of dictionaries. It tries all ways to choose conditions, so only
        for small programs."""
        from itertools import combinations
        n, found = len(self.names), []
        rows = [([form.get(name, Fraction(0)) for name in self.names], number) for form, _, number in self.conditions]
        for chosen in combinations(range(len(rows)), n):
            x = _solve_exactly([rows[i][0] for i in chosen], [rows[i][1] for i in chosen])
            if x is not None and x not in found and self.holds(dict(zip(self.names, x))):
                found.append(x)
        return [dict(zip(self.names, map(_shown, x))) for x in sorted(found)]

    def holds(self, values):
        """Do all conditions hold for these values, given as a dictionary?"""
        values = {name: _exact(values[name]) for name in self.names}
        for form, op, number in self.conditions:
            total = _total(form, values)
            if op == "=" and total != number or op == "<=" and total > number or op == ">=" and total < number:
                return False
        return all(values[name].denominator == 1 for name in self.integers)

    def __repr__(self):
        return f"<linear program with {len(self.names)} unknowns and {len(self.conditions)} conditions>"

    def __str__(self):
        lines = [f"{'maximize' if self.maximize else 'minimize'} {_written(self.goal, self.constant)}"]
        lines += [f"  {_written(form)} {op} {_shown(number)}" for form, op, number in self.conditions]
        if self.integers:
            lines.append(f"  whole numbers: {', '.join(self.integers)}")
        return "\n".join(lines)


def _solve_exactly(A, b):
    """x with A x = b in fractions, or None if there isn't exactly one."""
    n = len(b)
    rows = [list(r) + [v] for r, v in zip(A, b)]
    for k in range(n):
        p = next((i for i in range(k, n) if rows[i][k]), None)
        if p is None:
            return None
        rows[k], rows[p] = rows[p], rows[k]
        pivot = rows[k][k]
        rows[k] = [v / pivot for v in rows[k]]
        for i in range(n):
            f = rows[i][k]
            if i != k and f:
                rows[i] = [u - f * v for u, v in zip(rows[i], rows[k])]
    return [r[-1] for r in rows]


def linear_program(goal, conditions, maximize=False, integers=()):
    """Make a sum as small or as large as possible, while linear conditions hold.

    Parameters
    ----------
    goal : str
        What should be small, such as ``"3*x + 5*y"``.
    conditions : str or list of str
        Such as ``"x + 2*y <= 4"``, with <=, >= or =. ``"0 <= x <= 3"`` counts as two. A name can be negative, unless a condition says
        otherwise.
    maximize : bool, optional
        Should the goal be large instead?
    integers : str, list of str or True, optional
        The names that must be whole numbers, or True for all.

    Returns
    -------
    OptimalSolution
        With .value, .values, .status and the .prices of the conditions, as exact ints and Fractions.

    Raises
    ------
    ValueError
        If something isn't linear or can't be read.
    ArithmeticError
        If it doesn't find the best whole numbers in 20,000 steps, or the goal has no limit without them.

    See Also
    --------
    LinearProgram : Also the dual program, the corners, and how far the prices hold.
    minimize : Any smooth function, near a guess.
    quadratic_program : A goal with squares.

    Notes
    -----
    This is the simplex method. For whole numbers it splits the problem in two again and again (branch and bound), which can take long
    with many of them.

    Examples
    --------
    Tables bring 30 and chairs 20. There are 40 boards and 60 hours:

    >>> s = linear_program("30*table + 20*chair", ["2*table + chair <= 40", "table + 2*chair <= 60", "table >= 0", "chair >= 0"], maximize=True)
    >>> s
    <best value 2200/3 at table = 20/3, chair = 80/3>
    >>> s.prices
    [Fraction(40, 3), Fraction(10, 3), 0, 0]

    So another board is worth 40/3. Only whole ones:

    >>> linear_program("30*t + 20*c", ["2*t + c <= 40", "t + 2*c <= 60", "t >= 0", "c >= 0"], maximize=True, integers="t, c")
    <best value 730 at t = 7, c = 26>
    """
    return LinearProgram(goal, conditions, maximize, integers).solve()


# ---------------------------------------------------------------------------
# Two problems with whole numbers that have a quicker way
# ---------------------------------------------------------------------------

def knapsack(values, weights, capacity, copies=1):
    """Choose things that are worth the most and aren't too heavy together.

    Parameters
    ----------
    values : list of number
        What each thing is worth.
    weights : list of int
        How heavy each is. Whole numbers above 0.
    capacity : int
        The most that they can weigh together.
    copies : int or None, optional
        How many there are of each thing. None is as many as you like.

    Returns
    -------
    (int or Fraction, list of int)
        The best value, and how many of each thing to take.

    Raises
    ------
    ValueError
        If the lists differ in length, or a weight isn't above 0.

    See Also
    --------
    linear_program : Any other conditions, with integers=True.

    Examples
    --------
    >>> knapsack([60, 100, 120], [10, 20, 30], 50)
    (220, [0, 1, 1])
    >>> knapsack([60, 100, 120], [10, 20, 30], 50, copies=None)
    (300, [5, 0, 0])
    """
    values, weights = [_exact(v) for v in values], [_whole_number(w, "a weight") for w in weights]
    capacity = _whole_number(capacity, "capacity")
    if len(values) != len(weights):
        raise ValueError("there must be a weight for each value")
    if any(w < 1 for w in weights) or capacity < 0:
        raise ValueError("weights must be above 0, and the capacity not below 0")
    if copies is not None and _whole_number(copies, "copies") < 0:
        raise ValueError("copies can't be negative")
    scale = lcm(*(v.denominator for v in values)) if values else 1
    worth = [int(v * scale) for v in values]
    # best[c] is the most for a capacity of c with the things so far, and taken[k][c] how many of thing k that needs
    best, taken = [0] * (capacity + 1), []
    for v, w in zip(worth, weights):
        most = capacity // w if copies is None else min(copies, capacity // w)
        if v <= 0 or not most:
            taken.append(None)
            continue
        new, count = list(best), [0] * (capacity + 1)
        for rest in range(w):                          # c = rest + j*w: the largest of best[rest + i*w] + (j - i)*v
            line = []                                  # (i, best - i*v), falling
            head = 0
            for j, c in enumerate(range(rest, capacity + 1, w)):
                height = best[c] - j * v
                while len(line) > head and line[-1][1] <= height:
                    line.pop()
                line.append((j, height))
                if line[head][0] < j - most:
                    head += 1
                i, height = line[head]
                new[c], count[c] = height + j * v, j - i
        best = new
        taken.append(count)
    c, chosen = capacity, []
    for k in range(len(worth) - 1, -1, -1):
        many = taken[k][c] if taken[k] else 0
        chosen.append(many)
        c -= many * weights[k]
    return _shown(Fraction(best[capacity], scale)), chosen[::-1]


def assignment(costs, maximize=False):
    """Give each row its own column, so that the sum of the chosen entries is smallest.

    Parameters
    ----------
    costs : list of list or Matrix
        costs[i][j] is what it costs if row i gets column j. There must be at least as many columns as rows.
    maximize : bool, optional
        Should the sum be largest instead?

    Returns
    -------
    (int or Fraction, list of int)
        The sum, and the column of each row. The first column is 0.

    Raises
    ------
    ValueError
        If the rows differ in length, or there are more rows than columns.

    See Also
    --------
    stable_matching : When each side has its own wishes.
    linear_program : Any other conditions.

    Notes
    -----
    This is the Hungarian method. It takes about n**3 steps.

    Examples
    --------
    Three workers and three jobs, with the hours that each would need:

    >>> assignment([[4, 1, 3], [2, 0, 5], [3, 2, 2]])
    (5, [1, 0, 2])
    """
    rows = [[_exact(v) for v in row] for row in getattr(costs, "entries", costs)]
    n, m = len(rows), len(rows[0]) if len(rows) else 0
    if any(len(row) != m for row in rows):
        raise ValueError("all rows must have the same length")
    if n > m:
        raise ValueError(f"there are {n} rows but only {m} columns")
    if not n:
        return 0, []
    scale = lcm(*(v.denominator for row in rows for v in row)) * (-1 if maximize else 1)
    cost = [[int(v * scale) for v in row] for row in rows]
    # Prices u for rows and v for columns with cost >= u + v, where the chosen entries have cost = u + v.
    u, v, owner, before = [0] * (n + 1), [0] * (m + 1), [n] * (m + 1), [0] * (m + 1)
    for i in range(n):
        owner[m], j = i, m
        least, seen = [None] * m, [False] * (m + 1)
        while owner[j] != n:
            seen[j] = True
            here, step, following = owner[j], None, None
            for k in range(m):
                if not seen[k]:
                    extra = cost[here][k] - u[here] - v[k]
                    if least[k] is None or extra < least[k]:
                        least[k], before[k] = extra, j
                    if step is None or least[k] < step:
                        step, following = least[k], k
            for k in range(m + 1):
                if seen[k]:
                    u[owner[k]] += step
                    v[k] -= step
                elif k < m:
                    least[k] -= step
            j = following
        while j != m:
            owner[j], j = owner[before[j]], before[j]
        owner[m] = n
    chosen = [0] * n
    for k in range(m):
        if owner[k] < n:
            chosen[owner[k]] = k
    return _shown(sum((rows[i][k] for i, k in enumerate(chosen)), Fraction(0))), chosen
