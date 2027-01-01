"""Numbers that satisfy conditions such as "x + 2*y < 5 and (x > y or f(x) = 3)", or the certainty that there are none."""

from ..core.float_functions import ceil, floor, gcd, lcm
from ..core.fraction import Fraction
from .first_order import _all_names, _write, _write_term, FirstOrderFormula
from .solver import _Solver

__all__ = ["solve_conditions"]

# ---------------------------------------------------------------------------
# This is what is called an SMT solver. The SAT solver only sees which
# comparisons are true, as if they had nothing to do with each other. When it
# has a choice for all of them, Bounds looks for numbers that fit. If there are
# none, it says which few comparisons can't be true together. That is a new
# clause for the SAT solver, which tries something else then.
#
# Everything is brought to comparisons "e <= c", where e is a sum such as
# 2x - 3y without a number. The opposite is e > c.
#
#     s = t      is   s - t <= 0 and s - t >= 0
#     f(x), P(x)      are unknown numbers and unknown statements. For each two of
#                     them there is a condition: if x = y then f(x) = f(y)
# ---------------------------------------------------------------------------


class _Bounds:
    """Finds numbers for unknowns with bounds on sums of them, by the simplex method of Dutertre and de Moura.

    Numbers are pairs (a, b) for a + b*tiny, so that x > 3 is x >= 3 + tiny."""

    def __init__(self, count, whole):
        self.whole = whole                            # which unknowns are whole numbers
        self.value = [(Fraction(0), Fraction(0))] * count
        self.rows = {}                                # {unknown: {others: factor}}, as unknown = sum of the others
        self.low, self.high = {}, {}                  # {unknown: (number, reason)}
        self.sums = {}                                # {sum: its unknown}

    def unknown_for(self, form):
        """An unknown that is equal to this sum, given as ((unknown, factor), ...)."""
        if len(form) == 1 and form[0][1] == 1:
            return form[0][0]
        if form not in self.sums:
            new = self.sums[form] = len(self.value)
            row = {}
            for x, a in form:
                for y, b in self.rows[x].items() if x in self.rows else [(x, 1)]:
                    row[y] = row.get(y, 0) + a * b
            self.rows[new] = {y: b for y, b in row.items() if b}
            self.value.append(self.worked_out(new))
        return self.sums[form]

    def worked_out(self, x):
        row = self.rows[x].items()
        return sum((a * self.value[y][0] for y, a in row), Fraction(0)), sum((a * self.value[y][1] for y, a in row), Fraction(0))

    def limit(self, x, number, reason, above):
        """Set x <= number or x >= number. Gives the reasons if that can't be."""
        ours, other = (self.high, self.low) if above else (self.low, self.high)
        if x in ours and (ours[x][0] <= number if above else ours[x][0] >= number):
            return None
        if x in other and (other[x][0] > number if above else other[x][0] < number):
            return other[x][1] | reason
        ours[x] = number, reason
        if x not in self.rows and (self.value[x] > number if above else self.value[x] < number):
            self.move(x, number)
        return None

    def move(self, x, number):
        """Give another value to an unknown that isn't in front of a row."""
        a, b = number[0] - self.value[x][0], number[1] - self.value[x][1]
        self.value[x] = number
        for y, row in self.rows.items():
            if x in row:
                p, q = self.value[y]
                self.value[y] = p + row[x] * a, q + row[x] * b

    def solve(self):
        """Get all values between their bounds. Gives the reasons if that can't be, else None."""
        while True:
            x = min((x for x in self.rows if x in self.low and self.value[x] < self.low[x][0]
                     or x in self.high and self.value[x] > self.high[x][0]), default=None)
            if x is None:
                return None
            up = x in self.low and self.value[x] < self.low[x][0]
            goal, reasons = self.low[x] if up else self.high[x]
            for y in sorted(self.rows[x]):            # always the first one that fits, so that it can't go in circles
                a = self.rows[x][y]
                bounds = self.high if (a > 0) == up else self.low
                if y not in bounds or self.value[y] != bounds[y][0]:
                    self.trade(x, y)
                    self.move(x, goal)
                    break
                reasons = reasons | bounds[y][1]
            else:
                return reasons

    def trade(self, x, y):
        """Put y in front of the row of x."""
        row = self.rows.pop(x)
        a = row.pop(y)
        new = {z: -b / a for z, b in row.items()}
        new[x] = Fraction(1) / a
        for other, theirs in self.rows.items():
            if y in theirs:
                b = theirs.pop(y)
                for z, c in new.items():
                    total = theirs.get(z, 0) + b * c
                    if total:
                        theirs[z] = total
                    else:
                        theirs.pop(z, None)
        self.rows[y] = new

    def solve_near_or_far(self, tries):
        """The same with whole numbers. If that seems to go on forever, look only for numbers close to 0."""
        low, high, rows, value = dict(self.low), dict(self.high), {x: dict(row) for x, row in self.rows.items()}, list(self.value)
        try:
            return self.solve_whole([tries])
        except (ArithmeticError, RecursionError):     # which can stop it halfway through a step
            self.low, self.high, self.rows, self.value = low, high, rows, value
        only_near = frozenset(["near"])
        for x in self.whole:
            for above, bound in ((True, 60), (False, -60)):
                if self.limit(x, (Fraction(bound), Fraction(0)), only_near, above) is not None:
                    raise ArithmeticError("they aren't close to 0")
        reasons = self.solve_whole([tries])
        if reasons is not None and "near" in reasons:
            raise ArithmeticError("there are none close to 0")
        return reasons

    def solve_whole(self, left):
        """The same with whole numbers. left is a list with how many more tries there are."""
        reasons = self.solve()
        if reasons is not None:
            return reasons
        x = next((x for x in self.whole if self.value[x][0].denominator != 1 or self.value[x][1]), None)
        if x is None:
            return None
        left[0] -= 1
        if left[0] < 0:
            raise ArithmeticError("couldn't find out if there are whole numbers like this")
        (number, more), found = self.value[x], frozenset()
        under = ceil(number) - 1 if more < 0 else floor(number)       # the last whole number that isn't above it
        for above, bound in ((True, under), (False, under + 1)):
            low, high = dict(self.low), dict(self.high)
            mark = frozenset([("try", left[0], above)])
            reasons = self.limit(x, (Fraction(bound), Fraction(0)), mark, above)
            if reasons is None:
                reasons = self.solve_whole(left)
            if reasons is None:
                return None
            self.low, self.high = low, high
            if not reasons & mark:
                return reasons
            found |= reasons - mark
        return found


def _whole_solution(equations, fresh):
    """All solutions of equations between whole numbers. They are ({unknown: factor}, number, reason), and new unknowns get
    numbers from fresh on. Gives the reasons if there is none, and otherwise {unknown: ({other: factor}, number)}, where
    the others can be any whole numbers."""
    equations = [(dict(form), number, reason) for form, number, reason in equations]
    found = {}
    while equations:
        form, number, reason = equations.pop()
        form = {x: a for x, a in form.items() if a}
        if not form:
            if number:
                return reason
            continue
        divisor = gcd(*form.values())
        if number % divisor:
            return reason
        form, number = {x: a // divisor for x, a in form.items()}, number // divisor
        x = min(form, key=lambda x: (abs(form[x]), x))
        a = form.pop(x)
        if abs(a) == 1:                               # x = a*(number - rest), so it can go out of the others
            instead, extra = {y: -a * b for y, b in form.items()}, a * number
        else:                                         # x = new - sum of (b // a)*y, which makes the factors smaller
            instead, extra = {fresh: 1, **{y: -(b // a) for y, b in form.items()}}, 0
            equations.append(({fresh: a, **{y: b % a for y, b in form.items()}}, number, reason))
            fresh += 1
        for y, (other, right) in found.items():
            if x in other:
                found[y] = _put_in(other, right, x, instead, extra)
        found[x] = instead, extra
        for k, (other, right, why) in enumerate(equations):
            if x in other:
                other, less = _put_in(other, 0, x, instead, extra)
                equations[k] = other, right - less, why | reason
    return found


def _put_in(form, number, x, instead, extra):
    """A sum with another one in place of x."""
    rest = {y: a for y, a in form.items() if y != x}
    return _added((rest, number), (instead, extra), form[x])


class _Conditions:
    """Reads a formula, and has the clauses for the SAT solver."""

    def __init__(self, whole):
        self.names_of_whole = whole
        self.unknowns, self.shown = {}, []            # {what: its number}
        self.whole = []                               # is it a whole number?
        self.count, self.clauses = 0, []              # variables of the SAT solver, from 0
        self.bounds = {}                              # {(sum, number, is it "<"): variable} for "sum <= number"
        self.calls, self.relations = {}, {}           # {(name, how many): [(inputs as sums, what it is)]}
        self.known = {}
        self.joined = {}                              # {variable: literals}, where it says that all of them are true

    # ----- numbers -----

    def unknown(self, what, shown, whole):
        if what not in self.unknowns:
            self.unknowns[what] = len(self.shown)
            self.shown.append(shown)
            self.whole.append(whole)
        return self.unknowns[what]

    def sum_of(self, t):
        """A term as ({unknown: factor}, number)."""
        if t[0] == "name":
            if t[1].isdigit():
                return {}, Fraction(int(t[1]))
            whole = self.names_of_whole is True or t[1] in self.names_of_whole
            return {self.unknown(("name", t[1]), t[1], whole): Fraction(1)}, Fraction(0)
        name, parts = t[1], [self.sum_of(part) for part in t[2:]]
        if name in ("+", "-") and len(parts) == 2:
            return _added(parts[0], parts[1], 1 if name == "+" else -1)
        if name == "-":
            return _added(({}, Fraction(0)), parts[0], -1)
        if name in ("*", "/", "^"):
            a, b = parts
            if name == "*" and not a[0]:
                a, b = b, a
            if not b[0]:
                if name == "*":
                    return {x: c * b[1] for x, c in a[0].items() if b[1]}, a[1] * b[1]
                if name == "/" and b[1]:
                    return {x: c / b[1] for x, c in a[0].items()}, a[1] / b[1]
                if name == "^" and not a[0] and b[1].denominator == 1 and (a[1] or b[1] >= 0) and abs(b[1]) < 10000:
                    return {}, a[1] ** int(b[1])
                if name == "^" and b[1] == 1:
                    return a
            if name == "/" and not b[1] and not b[0]:
                raise ValueError(f"{_write_term(t)!r} divides by 0")
            raise ValueError(f"{_write_term(t)!r} isn't a sum of multiples, which is all that solve_conditions can do")
        inputs = tuple(_frozen(part) for part in parts)
        whole = self.names_of_whole is True or name in self.names_of_whole
        new = (name, inputs) not in self.unknowns
        x = self.unknown((name, inputs), None, whole)
        if new:
            for others, y in self.calls.setdefault((name, len(inputs)), []):
                same = [self.equal(p, q) for p, q in zip(inputs, others)]
                self.clauses.append([v ^ 1 for v in same] + [self.equal(({x: Fraction(1)}, Fraction(0)), ({y: Fraction(1)}, Fraction(0)))])
            self.calls[name, len(inputs)].append((inputs, x))
        return {x: Fraction(1)}, Fraction(0)

    def at_most(self, form, strict=False):
        """The literal for "sum <= 0", or "sum < 0"."""
        factors, number = form
        factors = {x: a for x, a in factors.items() if a}
        if not factors:
            return self.fixed(number < 0 if strict else number <= 0)
        x = min(factors)
        scale = Fraction(lcm(*(a.denominator for a in factors.values())), gcd(*(a.numerator for a in factors.values())))
        turned = factors[x] < 0
        scale = -scale if turned else scale
        key = tuple(sorted((y, a * scale) for y, a in factors.items()))
        number = -number * scale                      # key <= number, or key >= number if it is turned around
        if all(self.whole[y] for y in factors):
            if turned:
                number, strict = (Fraction(floor(number)) if strict else Fraction(ceil(number) - 1)), True
            else:
                number, strict = (Fraction(ceil(number) - 1) if strict else Fraction(floor(number))), False
        if turned:                                    # key >= number is the opposite of key < number
            return self.bound(key, number, False if all(self.whole[y] for y in factors) else not strict) ^ 1
        return self.bound(key, number, strict)

    def bound(self, key, number, strict):
        found = self.bounds.get((key, number, strict))
        if found is None:
            found = self.bounds[key, number, strict] = self.new()
        return found

    def equal(self, a, b):
        a, b = _thawed(a), _thawed(b)
        return self.all_of([self.at_most(_added(a, b, -1)), self.at_most(_added(b, a, -1))])

    # ----- statements -----

    def new(self):
        self.count += 1
        return 2 * (self.count - 1)

    def fixed(self, holds):
        if "true" not in self.known:
            self.known["true"] = self.new()
            self.clauses.append([self.known["true"]])
        return self.known["true"] ^ (not holds)

    def all_of(self, parts):
        parts = tuple(sorted(set(parts)))
        if len(parts) == 1:
            return parts[0]
        if parts not in self.known:
            new = self.known[parts] = self.new()
            self.joined[new] = parts
            self.clauses += [[new ^ 1, part] for part in parts] + [[new] + [part ^ 1 for part in parts]]
        return self.known[parts]

    def literal(self, tree):
        op = tree[0]
        if op in ("true", "false"):
            return self.fixed(op == "true")
        if op == "not":
            return self.literal(tree[1]) ^ 1
        if op == "and":
            return self.all_of([self.literal(part) for part in tree[1:]])
        if op == "or":
            return self.all_of([self.literal(part) ^ 1 for part in tree[1:]]) ^ 1
        if op == "->":
            return self.all_of([self.literal(tree[1]), self.literal(tree[2]) ^ 1]) ^ 1
        if op in ("<->", "xor"):
            result = self.literal(tree[1])
            for part in tree[2:]:
                other = self.literal(part)
                either = self.all_of([result ^ 1, other ^ 1]) ^ 1
                result = self.all_of([either, self.all_of([result, other]) ^ 1])
            return result ^ (op == "<->")
        if op == "=":
            return self.equal(self.sum_of(tree[1]), self.sum_of(tree[2]))
        if op != "rel":
            raise ValueError(f"solve_conditions can't use \"for all\" and \"there exists\", as in {_write(tree)!r}")
        name = tree[1]
        parts = [self.sum_of(t) for t in tree[2:]]
        if name in ("<", "<=", ">", ">=") and len(parts) == 2:
            a, b = parts if name[0] == "<" else reversed(parts)
            return self.at_most(_added(a, b, -1), strict=len(name) == 1)
        inputs = tuple(map(_frozen, parts))
        known = self.relations.setdefault((name, len(inputs)), [])
        for others, v in known:
            if others == inputs:
                return v
        new = self.new()
        for others, v in known:
            same = [self.equal(p, q) ^ 1 for p, q in zip(inputs, others)]
            self.clauses += [same + [new ^ 1, v], same + [new, v ^ 1]]
        known.append((inputs, new))
        return new

    # ----- solving -----

    def solve(self, tries, most=None):
        """The values of the unknowns and of the variables of the SAT solver, or None.

        With most it only looks at the comparisons that are needed to make everything true, which is faster, and gives up with an
        ArithmeticError after so many choices."""
        order, clauses = {}, list(self.clauses)
        for (key, number, strict), v in self.bounds.items():
            order.setdefault(key, []).append((number, not strict, v))
        for bounds in order.values():                 # x <= 3 gives x <= 5
            bounds.sort()
            self.clauses += [[a[2] ^ 1, b[2]] for a, b in zip(bounds, bounds[1:])]
        solver = _Solver(self.count)
        for clause in self.clauses:
            solver.add(clause)
        unsure = None
        while solver.solve():
            some = None if most is None else self.needed(clauses, solver.value)
            if most is not None:
                most -= 1
                if most < 0:
                    raise ArithmeticError("there are too many cases")
            found = self.numbers(solver.value, tries, some)
            if found is None:                         # not clear for this choice, so look for another one
                unsure = True
                solver.add([v ^ (solver.value[v] == 1) for v in self.bounds.values() if some is None or v in some])
            elif isinstance(found, list):
                return found, solver.value
            else:
                solver.add([x ^ 1 for x in found])
        if unsure:
            raise ArithmeticError("couldn't find out if there are whole numbers like this. Bounds such as \"x < 1000\" can help")
        return None

    def needed(self, clauses, value):
        """Variables of the SAT solver whose values are enough to make all clauses true."""
        found = set()

        def add(x):
            """What makes a literal true, which it is."""
            todo = [x]
            while todo:
                x = todo.pop()
                v = x & ~1
                if v in found:
                    continue
                found.add(v)
                if v in self.joined:
                    parts = self.joined[v]
                    if x == v:
                        todo += parts
                    else:                             # not all of them, so one that is false is enough
                        false = [part for part in parts if value[part] == -1]
                        todo.append(next((part ^ 1 for part in false if part & ~1 in found), false[0] ^ 1))
        for clause in clauses:
            # Those that say what "all of them" means come along with what is in them.
            if clause[0] & ~1 in self.joined and self.is_meaning(clause):
                continue
            true = [x for x in clause if value[x] == 1]
            if not any(x & ~1 in found for x in true):
                add(true[0])
        return found

    def is_meaning(self, clause):
        v = clause[0] & ~1
        parts = self.joined[v]
        return len(clause) == 2 and clause[0] == v ^ 1 and clause[1] in parts or \
            clause[0] == v and clause[1:] == [part ^ 1 for part in parts]

    def numbers(self, value, tries, some=None):
        """The numbers as a list, or the literals that can't be true together, or None if that isn't clear. some are the only
        variables that matter."""
        rows = _Bounds(len(self.shown), [x for x, whole in enumerate(self.whole) if whole])
        limits = {}
        for (key, number, strict), v in self.bounds.items():
            if some is not None and v not in some:
                continue
            holds = value[v] == 1
            if holds:
                limit = number, Fraction(-1 if strict else 0)
            elif all(self.whole[x] for x, _ in key):
                limit = number + 1, Fraction(0)
            else:
                limit = number, Fraction(0 if strict else 1)
            reason = frozenset([v if holds else v ^ 1])
            limits.setdefault(key, {True: [], False: []})[holds].append((limit, reason))
            reasons = rows.limit(rows.unknown_for(key), limit, reason, holds)
            if reasons is not None:
                return reasons
        reasons = rows.solve()
        if reasons is not None:
            return reasons
        if any(self.whole):
            equations = self.equations(limits)
            if isinstance(equations, frozenset):
                return equations
            solution = _whole_solution(equations, len(self.shown))
            if isinstance(solution, frozenset):
                return solution
            try:
                if not solution:
                    reasons = rows.solve_near_or_far(tries)
                else:
                    rows, reasons = self.with_solution(solution, limits, frozenset().union(*(why for *_, why in equations)), tries)
            except (ArithmeticError, RecursionError):
                return None
            if reasons is not None:
                return reasons
        tiny = Fraction(1)                            # small enough for all bounds
        for x, (a, b) in enumerate(rows.value):
            for bounds, sign in ((rows.low, 1), (rows.high, -1)):
                if x in bounds:
                    (c, d), _ = bounds[x]
                    room, need = sign * (a - c), sign * (d - b)
                    if need > 0:
                        tiny = min(tiny, room / need)
        values = [a + b * tiny for a, b in rows.value]
        if any(self.whole):
            for x, (form, number) in solution.items():
                if x < len(self.shown):
                    values[x] = sum((a * values[y] for y, a in form.items()), Fraction(number))
        return values[:len(self.shown)]

    def equations(self, limits):
        """The sums of whole numbers that can have only one value, as ({unknown: factor}, number, reason). Or the reasons why there can't
        be such numbers. Once an unknown is known, it is put into the other sums, which can show more."""
        known, whole = {}, [key for key in limits if all(self.whole[x] for x, _ in key)]
        while True:
            bounds = {}                               # {sum: [highest, lowest]}, each with its reason
            for key in whole:
                form, number, why = {}, Fraction(0), frozenset()
                for x, a in key:
                    if x in known:
                        number += a * known[x][0]
                        why |= known[x][1]
                    else:
                        form[x] = a
                by = Fraction(gcd(*(int(a) for a in form.values()))) if form else Fraction(1)
                if form and form[min(form)] < 0:
                    by = -by
                form = tuple(sorted((x, a / by) for x, a in form.items()))
                best = bounds.setdefault(form, [None, None])
                for above, found in limits[key].items():
                    for (a, _), reason in found:
                        a = (a - number) / by
                        high = above == (by > 0)
                        a = Fraction(floor(a) if high else ceil(a))
                        old = best[0 if high else 1]
                        if old is None or (a < old[0] if high else a > old[0]):
                            best[0 if high else 1] = a, reason | why
            equations, more = [], False
            for form, (high, low) in bounds.items():
                if form and (high is None or low is None):
                    continue
                if not form:                          # the sum is 0 then
                    if high is not None and high[0] < 0:
                        return high[1]
                    if low is not None and low[0] > 0:
                        return low[1]
                elif high[0] < low[0]:
                    return high[1] | low[1]
                elif high[0] == low[0]:
                    if len(form) == 1:
                        known[form[0][0]] = high[0], high[1] | low[1]
                        more = True
                    else:
                        equations.append(({x: int(a) for x, a in form}, int(high[0]), high[1] | low[1]))
            if not more:
                return equations + [({x: 1}, int(a), why) for x, (a, why) in known.items()]

    def with_solution(self, solution, limits, why, tries):
        """Look for whole numbers again, after the equations between them are solved. Without that it could go on forever."""
        count = max([len(self.shown)] + [y + 1 for form, _ in solution.values() for y in form])
        whole = [x for x in range(count) if x not in solution and (x >= len(self.shown) or self.whole[x])]
        rows = _Bounds(count, whole)
        for key, sides in limits.items():
            form, number = {}, Fraction(0)
            for x, a in key:
                form, number = _added((form, number), solution[x] if x in solution else ({x: 1}, 0), a)
            for above, found in sides.items():
                for (a, b), reason in found:
                    a -= number
                    if not form:
                        if (a, b) < (0, 0) if above else (a, b) > (0, 0):
                            return rows, reason | why
                        continue
                    reasons = rows.limit(rows.unknown_for(tuple(sorted(form.items()))), (a, b), reason | why, above)
                    if reasons is not None:
                        return rows, reasons
        return rows, rows.solve_near_or_far(tries)


def _added(a, b, factor):
    found = dict(a[0])
    for x, c in b[0].items():
        found[x] = found.get(x, 0) + factor * c
    return {x: c for x, c in found.items() if c}, a[1] + factor * b[1]


def _frozen(form):
    return tuple(sorted(form[0].items())), form[1]


def _thawed(form):
    return dict(form[0]), form[1]


def solve_conditions(conditions, integers=()):
    """Numbers that satisfy conditions, or None if it is certain that there are none.

    Parameters
    ----------
    conditions : str, FirstOrderFormula or list of them
        What must hold, such as ``"x + 2*y < 5 and (x > y or f(x) = 3)"``. It can use + and -, multiples such as ``2*x`` or
        ``x/3``, ``= != < <= > >=``, unknown functions such as f(x), unknown statements such as p or P(x), and
        ``not and or xor -> <->``. In a list, all of them must hold.
    integers : str or list of str, or True, optional
        The unknowns that must be whole numbers, or True for all of them. A function in it, such as ``"f"``, has only values
        that are whole. All others are real numbers.

    Returns
    -------
    dict or None
        The value of each unknown: an int or an exact Fraction, or True or False for a statement. A function has one for
        each input that matters, such as ``"f(3)"``.

    Raises
    ------
    ValueError
        If a condition has "for all" or "there exists", or something like x*y.
    ArithmeticError
        If it couldn't find out, which only happens with whole numbers.

    See Also
    --------
    solve_clauses : Only statements that are true or false.
    Theory : Proves statements with "for all" and "there exists".

    Notes
    -----
    To show that something always follows, ask for a case where it doesn't: if x > 3 and y > x and not y > 3 have no
    solution, then the first two give the third.

    This is an SMT solver: a SAT solver chooses which comparisons are true, and the simplex method looks for the numbers. It
    calculates with fractions, so nothing is rounded.

    Examples
    --------
    >>> solve_conditions("x + y = 10 and x - y = 3")
    {'x': Fraction(13, 2), 'y': Fraction(7, 2)}
    >>> print(solve_conditions("x + y = 10 and x - y = 3", integers="x, y"))
    None

    Does f(f(x)) = x and f(f(f(x))) = x give f(x) = x? Yes, because there is no other case:

    >>> print(solve_conditions(["f(f(x)) = x", "f(f(f(x))) = x", "f(x) != x"]))
    None

    Coins of 6, 10 and 15 that make 29:

    >>> print(solve_conditions("6*a + 10*b + 15*c = 29 and a >= 0 and b >= 0 and c >= 0", integers=True))
    None
    >>> solve_conditions("6*a + 10*b + 15*c = 31 and a >= 0 and b >= 0 and c >= 0", integers=True)
    {'a': 1, 'b': 1, 'c': 1}
    """
    if isinstance(conditions, (str, FirstOrderFormula)):
        conditions = [conditions]
    trees = [FirstOrderFormula(condition)._tree for condition in conditions]
    if integers is not True:
        integers = integers or ()
        integers = set(integers.replace(",", " ").split()) if isinstance(integers, str) else set(integers)
        unknown = integers - set().union(*map(_all_names, trees)) if trees else integers
        if unknown:
            raise ValueError(f"{min(unknown)!r} isn't in the conditions")
    problem = _Conditions(integers)
    for tree in trees:
        for part in tree[1:] if tree[0] == "and" else [tree]:
            problem.clauses.append([problem.literal(part)])
    found = problem.solve(2000)
    if found is None:
        return None
    values, truth = found

    def of(form):
        return sum((c * values[x] for x, c in form[0]), form[1])
    result, called = {}, {}
    for what, x in problem.unknowns.items():
        if what[0] == "name" and isinstance(what[1], str):
            result[what[1]] = _exact(values[x])
        else:
            shown = f"{what[0]}({', '.join(str(_exact(of(form))) for form in what[1])})"
            called[shown] = _exact(values[x])
    for (name, count), known in problem.relations.items():
        for inputs, v in known:
            shown = f"({', '.join(str(_exact(of(form))) for form in inputs)})" if count else ""
            called[name + shown] = truth[v] == 1
    return {**result, **called}


def _exact(number):
    return int(number) if number.denominator == 1 else number
