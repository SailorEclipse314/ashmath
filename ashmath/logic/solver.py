"""A SAT solver: finds values that make a list of clauses true, or shows that there are none."""

from heapq import heapify, heappop, heappush

__all__ = ["solve_clauses"]


# ---------------------------------------------------------------------------
# This is conflict-driven clause learning. The solver guesses the value of a
# variable and follows everything that must then be so. When a clause can't be
# true anymore, it works out which guesses are to blame, keeps that as a new
# clause, and goes back to the latest guess that matters. When no guess is left
# to go back to, there is no solution.
#
# Variable v (from 0) has two literals: 2v for true and 2v + 1 for false, so
# x ^ 1 is the opposite of x. In each clause the first two literals are watched:
# only when one of them becomes false does the clause have to be looked at.
# ---------------------------------------------------------------------------

def _luby(i):
    """Term i, from 1, of 1, 1, 2, 1, 1, 2, 4, ...: how long to go on before starting over."""
    while True:
        k = i.bit_length()
        if i == (1 << k) - 1:
            return 1 << (k - 1)
        i -= (1 << (k - 1)) - 1


class _Solver:

    def __init__(self, count):
        self.value = [0] * (2 * count)              # of each literal: 1 true, -1 false, 0 open
        self.level = [0] * count                    # how many guesses there were when it got its value
        self.reason = [None] * count                # the clause that forced it
        self.last = [1] * count                     # the literal to guess: 1 is false
        self.activity = [0.0] * count
        self.bump = 1.0
        self.order = [(0.0, v) for v in range(count)]       # a heap, where old entries can stay
        self.watches = [[] for _ in range(2 * count)]
        self.trail, self.starts, self.done = [], [], 0
        self.learned = []                           # (how many levels it joins, clause)
        self.possible = True

    def add(self, clause):
        """Add a clause, given as literals. Everything guessed is forgotten."""
        self._back_to(0)
        clause = set(clause)
        if any(x ^ 1 in clause or self.value[x] == 1 for x in clause):
            return                                  # always true
        clause = sorted(x for x in clause if not self.value[x])
        if not clause:
            self.possible = False
        elif len(clause) == 1:
            self._set(clause[0], None)
        else:
            self._watch(clause)

    def _watch(self, clause):
        self.watches[clause[0]].append(clause)
        self.watches[clause[1]].append(clause)

    def _set(self, x, reason):
        self.value[x], self.value[x ^ 1] = 1, -1
        v = x >> 1
        self.level[v], self.reason[v] = len(self.starts), reason
        self.trail.append(x)

    def _back_to(self, level):
        if len(self.starts) <= level:
            return
        start = self.starts[level]
        for x in self.trail[start:]:
            v = x >> 1
            self.value[x] = self.value[x ^ 1] = 0
            self.last[v] = x & 1
            heappush(self.order, (-self.activity[v], v))
        del self.trail[start:], self.starts[level:]
        self.done = start

    def _follow(self):
        """Set all that must be so. Returns a clause that can't be true, if there is one."""
        value, watches, trail = self.value, self.watches, self.trail
        while self.done < len(trail):
            wrong = trail[self.done] ^ 1
            self.done += 1
            old, kept = watches[wrong], []
            for i, clause in enumerate(old):
                if not clause:                      # it was thrown away
                    continue
                if clause[0] == wrong:
                    clause[0], clause[1] = clause[1], wrong
                first = clause[0]
                if value[first] == 1:
                    kept.append(clause)
                    continue
                for k in range(2, len(clause)):
                    x = clause[k]
                    if value[x] != -1:
                        clause[1], clause[k] = x, wrong
                        watches[x].append(clause)
                        break
                else:
                    kept.append(clause)
                    if value[first] == -1:
                        kept.extend(old[i + 1:])
                        watches[wrong] = kept
                        return clause
                    self._set(first, clause)
            watches[wrong] = kept
        return None

    def _learn(self, clause):
        """What went wrong, as a new clause whose first literal becomes true, and the level to go back to."""
        level, reason, trail = self.level, self.reason, self.trail
        now, seen, learned = len(self.starts), set(), []
        open_ones, place, x = 0, len(trail) - 1, None
        while True:
            for y in clause:
                v = y >> 1
                if y != x and v not in seen and level[v]:
                    seen.add(v)
                    self._raise_activity(v)
                    if level[v] == now:
                        open_ones += 1
                    else:
                        learned.append(y)
            while trail[place] >> 1 not in seen:
                place -= 1
            x = trail[place]
            place -= 1
            open_ones -= 1
            if not open_ones:
                break
            clause = reason[x >> 1]
        # Leave out what the rest of the clause already says.
        learned = [y for y in learned if reason[y >> 1] is None
                   or any(z >> 1 not in seen and level[z >> 1] for z in reason[y >> 1])]
        if not learned:
            return [x ^ 1], 0
        learned.sort(key=lambda y: -level[y >> 1])
        return [x ^ 1] + learned, level[learned[0] >> 1]

    def _raise_activity(self, v):
        activity = self.activity
        activity[v] += self.bump
        if activity[v] > 1e100:
            activity[:] = [a * 1e-100 for a in activity]
            self.bump *= 1e-100
            self.order = [(-a, u) for u, a in enumerate(activity)]
            heapify(self.order)
        elif not self.value[2 * v]:
            heappush(self.order, (-activity[v], v))

    def _throw_away(self):
        """Forget half of the learned clauses, those that join the most levels."""
        self.learned.sort(key=lambda pair: (pair[0], len(pair[1])))
        half = len(self.learned) // 2
        kept = self.learned[:half]
        for pair in self.learned[half:]:
            levels, clause = pair
            if levels <= 2 or self.reason[clause[0] >> 1] is clause:
                kept.append(pair)
            else:
                clause.clear()
        self.learned = kept

    def solve(self):
        """Is there a solution? If so, value has it."""
        conflicts, run, left, most = 0, 1, 100, 4000
        while self.possible:
            clause = self._follow()
            if clause is not None:
                if not self.starts:
                    self.possible = False
                    break
                conflicts += 1
                left -= 1
                clause, level = self._learn(clause)
                levels = len({self.level[x >> 1] for x in clause})
                self._back_to(level)
                if len(clause) > 1:
                    self._watch(clause)
                    self.learned.append((levels, clause))
                    self._set(clause[0], clause)
                else:
                    self._set(clause[0], None)
                self.bump /= 0.95
                continue
            if left <= 0:
                run += 1
                left = 100 * _luby(run)
                self._back_to(0)
                continue
            if len(self.learned) > most:
                self._throw_away()
                most += 500
            v = self._next()
            if v is None:
                return True
            self.starts.append(len(self.trail))
            self._set(2 * v + self.last[v], None)
        return False

    def _next(self):
        while self.order:
            _, v = heappop(self.order)
            if not self.value[2 * v]:
                return v
        return None


def solve_clauses(clauses):
    """Values that make every clause true, or None if there are none.

    A clause is a list of numbers, and it is true if at least one of them is. The number 3 stands for
    variable 3 and -3 for its opposite. This is the usual form for SAT solvers, and good for large puzzles.

    Parameters
    ----------
    clauses : list of lists of int
        The clauses. Variables are whole numbers from 1.

    Returns
    -------
    list of int or None
        For each variable its number, with a minus if it is false. None means it is certain that
        there is no solution.

    Raises
    ------
    ValueError
        If a clause has a 0.
    TypeError
        If a clause has something other than whole numbers.

    See Also
    --------
    Proposition.solve : The same for a statement with names.

    Notes
    -----
    It uses conflict-driven clause learning. Thousands of variables can be quick, but some small problems
    are hard for every known method, and then it can run for a very long time.

    Examples
    --------
    >>> solve_clauses([[1, 2], [-1, 2], [-2, 3]])
    [-1, 2, 3]
    >>> print(solve_clauses([[1, 2], [-1], [-2]]))
    None
    """
    clauses = [list(clause) for clause in clauses]
    for clause in clauses:
        for x in clause:
            if isinstance(x, bool) or not isinstance(x, int):
                raise TypeError(f"a clause needs whole numbers, not {type(x).__name__}")
            if not x:
                raise ValueError("a clause can't have a 0, because it has no opposite")
    names = sorted({abs(x) for clause in clauses for x in clause})
    place = {name: v for v, name in enumerate(names)}
    solver = _Solver(len(names))
    for clause in clauses:
        solver.add([2 * place[abs(x)] + (x < 0) for x in clause])
    if not solver.solve():
        return None
    return [name if solver.value[2 * v] == 1 else -name for v, name in enumerate(names)]
