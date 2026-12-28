"""Processes that jump at random times: Markov chains in continuous time, births and deaths."""

from fractions import Fraction

from ..core.matrix import Matrix
from ..core.num import Num
from .chances import _alike_rows, _as_number, _count_of, _Digits, _done, _null_chances, _Picker, _positive_number, _randomness, _solve, _to_num
from .markov_chains import _equal, _States, MarkovChain

__all__ = ["MarkovProcess", "BirthDeathProcess"]


class MarkovProcess(_States):
    """Something that jumps between states at random times, where the future depends only on where it is now.

    Parameters
    ----------
    rates : Matrix, list of list or dict
        rates[i][j] is how often it jumps from i to j for each unit of time that it is at i. The diagonal doesn't matter. Or ``{state: {next state: rate}}``.
    states : list, optional
        Names for the rows. The numbers from 0 if you leave them out.

    Raises
    ------
    ValueError
        If the matrix isn't square, or a rate is below 0.

    See Also
    --------
    MarkovChain : The same in steps.
    BirthDeathProcess : Endlessly many states in a row.
    Queue : Customers who come and go.

    Notes
    -----
    With the rate r, the time until the jump is exponential with the mean 1/r. The long run and the hitting times are exact fractions if the rates are. The chances
    after a time t are ``expm(generator*t)``.

    Examples
    --------
    A machine breaks twice a year, and a repair takes a twentieth of a year:

    >>> machine = MarkovProcess({"works": {"broken": 2}, "broken": {"works": 20}})
    >>> machine.stationary()
    {'works': Fraction(10, 11), 'broken': Fraction(1, 11)}
    >>> round(machine.after("0.1", "works")["works"], 10)
    Num('0.9191639235')
    """

    def __init__(self, rates, states=None):
        if isinstance(rates, dict):
            names = list(rates)
            for row in rates.values():
                names += [s for s in row if s not in names]
            names = names if states is None else list(states)
            if not set(rates) <= set(names):
                raise ValueError("states must have the names in the dict")
            rates, states = [[rates.get(a, {}).get(b, 0) for b in names] for a in names], names
        rows = [[_as_number(v, "a rate") for v in row] for row in getattr(rates, "entries", rates)]
        if not rows or any(len(row) != len(rows) for row in rows):
            raise ValueError("the matrix must be square")
        for i, row in enumerate(rows):
            row[i] = Fraction(0)
            if any(v < 0 for v in row):
                raise ValueError("a rate can't be below 0")
        self._name(states, len(rows))
        self._rows = _alike_rows(rows)
        self._out = [sum(row[1:], row[0]) for row in self._rows]
        self._follow = [[j for j, v in enumerate(row) if v] for row in self._rows]

    @property
    def generator(self):
        """The Matrix with the rates, and on the diagonal minus the sum of its row."""
        return Matrix([[_to_num(v - self._out[i] if i == j else v) for j, v in enumerate(row)] for i, row in enumerate(self._rows)])

    def jump_chain(self):
        """The MarkovChain of the states one after the other, without the times. A state that is never left leads to itself."""
        n = range(len(self.states))
        return MarkovChain([[self._rows[i][j] / self._out[i] if self._out[i] else int(i == j) for j in n] for i in n], self.states)

    def transitions(self, time):
        """The Matrix with the chances to go from i to j in this time."""
        from ..linear_algebra.decompositions import expm
        time = _positive_number(time, "the time", zero=True)
        with _Digits(10 + len(str(int(time * max(map(_to_num, self._out)) + 1)))):
            P = expm(self.generator * time)
        return Matrix([[_done(v) for v in row] for row in P.entries])

    def after(self, time, start):
        """The chances of all states after this time, as a dict. start is a state, or a dict with the chances of several."""
        begin = [_to_num(v) for v in self._beginning(start)]
        P = self.transitions(time).entries
        return self._named([sum((v * row[j] for v, row in zip(begin, P)), Num(0)) for j in range(len(begin))])

    def stationary(self):
        """How much of the time it spends in each state in the long run, as a dict. There must be only one closed class."""
        closed = self._closed()
        if len(closed) > 1:
            raise ValueError("there are several closed classes, so the long run depends on the start")
        out, part = [self._rows[0][0] * 0] * len(self.states), closed[0]
        with _Digits():
            for k, v in zip(part, _null_chances([[self._rows[i][j] for j in part] for i in part])):
                out[k] = v
        return self._named(out)

    def is_reversible(self):
        """Does a film of the process in the long run look the same backward?"""
        pi, n = list(self.stationary().values()), len(self.states)
        return all(_equal(pi[i] * self._rows[i][j], pi[j] * self._rows[j][i]) for i in range(n) for j in range(i))

    def hitting_chances(self, targets):
        """The chance to ever get to a state, or to one of several, from every start, as a dict."""
        return self.jump_chain().hitting_chances(targets)

    def hitting_times(self, targets):
        """How long it takes on average to get to a state, or to one of several, from every start. None where it may never get there."""
        targets = self._places(targets)
        sure, _ = self._sure(targets)
        rest = [i for i in range(len(self.states)) if i in sure and i not in targets]
        zero = self._rows[0][0] * 0
        out = [None if i not in sure else zero for i in range(len(self.states))]
        with _Digits():
            if rest:
                A = [[(self._out[i] if i == j else zero) - self._rows[i][j] for j in rest] for i in rest]
                for i, v in zip(rest, _solve(A, [zero + 1] * len(rest))):
                    out[i] = v
        return self._named(out)

    def simulate(self, start, time, seed=None):
        """A random path until this time: a list of (time, state), one for the start and one for each jump. The times are floats."""
        rng, time, now, out = _randomness(seed), float(_positive_number(time, "the time")), 0.0, []
        k = _Picker(self._beginning(start))(rng)
        pickers = [_Picker(row) if any(row) else None for row in self._rows]
        speed = [float(_to_num(v)) for v in self._out]
        while now < time:
            out.append((now, self.states[k]))
            if pickers[k] is None:
                break
            now += rng.expovariate(speed[k])
            k = pickers[k](rng)
        return out

    def __repr__(self):
        n = len(self.states)
        return f"<Markov process with {n} state{'s' * (n > 1)}>"


# ---------------------------------------------------------------------------
# Births and deaths
# ---------------------------------------------------------------------------

def _settled_sum(terms, what):
    """The sum of positive terms that get smaller at a steady rate in the end. None if it grows without end."""
    total, last, calm, small = Num(0), None, 0, Num(10) ** -(Num.precision + 3)
    ratio = None
    for k, t in enumerate(terms):
        total = total + t
        if not t:
            return total
        if last is not None:
            before, ratio = ratio, t / last
            if ratio < 1 and (before is None or ratio <= before or k > 50) and t * ratio / (1 - ratio) < small * total:
                return total
            calm = calm + 1 if ratio >= 1 else 0
            if calm >= 500:
                return None
        last = t
        if k > 20000:
            break
    else:
        return total
    raise ArithmeticError(f"{what} settles too slowly to be added up")


class BirthDeathProcess:
    """A number that goes up and down by 1 at random times, such as how many animals or customers there are.

    Parameters
    ----------
    birth : number or function
        How often it goes up: a rate, or a function of the number now, such as ``lambda n: 2*n``.
    death : number or function
        How often it goes down. It never goes below 0.
    most : int, optional
        Where it can't go up any more.

    See Also
    --------
    MarkovProcess : Any jumps between finitely many states.
    Queue : Customers with formulas for what they wait.
    BranchingProcess : Everyone has children, one generation after the other.

    Notes
    -----
    What needs endlessly many states is added up until nothing changes. That can fail if the rates for large numbers are almost the same.

    Examples
    --------
    Each animal has young at the rate 1 and dies at the rate 2, and one more comes every now and then:

    >>> herd = BirthDeathProcess(lambda n: n + 1, lambda n: 2*n)
    >>> herd.chance(0), herd.mean()
    (Num('0.5'), Num('1'))

    Without newcomers it can die out:

    >>> BirthDeathProcess(lambda n: 3*n, lambda n: n).extinction_chance(2)
    Num('0.11111111111111111111111111111111111111111111111111')
    """

    def __init__(self, birth, death, most=None):
        self._birth, self._death = birth, death
        self.most = None if most is None else _count_of(most, "most", 1)

    def _rate(self, f, n):
        v = Num(f(n) if callable(f) else f)
        if not v.is_real() or v < 0:
            raise ValueError(f"the rate at {n} is {v}, but it must be real and 0 or more")
        return v

    def birth(self, n):
        """How often it goes up from n."""
        return Num(0) if n == self.most else self._rate(self._birth, n)

    def death(self, n):
        """How often it goes down from n."""
        return Num(0) if n == 0 else self._rate(self._death, n)

    def _weights(self):
        """1, b0/d1, b0 b1/(d1 d2), ...: the chances in the long run, but for a factor."""
        w, n = Num(1), 0
        yield w
        while True:
            up = self.birth(n)
            if not up:
                return
            down = self.death(n + 1)
            if not down:
                raise ValueError(f"it never comes back from {n + 1}, so there is no long run")
            w, n = w * up / down, n + 1
            yield w

    def _total(self):
        with _Digits():
            total = _settled_sum(self._weights(), "the long run")
        if total is None:
            raise ValueError("it grows without end, so there is no long run")
        return total

    def chance(self, n):
        """How much of the time there are exactly n in the long run."""
        n = _count_of(n, "n")
        total = self._total()
        with _Digits():
            w = Num(0)
            for k, v in enumerate(self._weights()):
                if k == n:
                    w = v
                    break
            out = w / total
        return out + 0

    def mean(self):
        """How many there are on average in the long run."""
        total = self._total()
        with _Digits():
            weights = (k * v for k, v in enumerate(self._weights()) if k)
            out = _settled_sum(weights, "the mean")
            if out is None:
                raise ValueError("the mean is infinite")
            out = out / total
        return out + 0

    def _back(self):
        """1, d1/b1, d1 d2/(b1 b2), ..."""
        w, n = Num(1), 1
        while True:
            yield w
            up = self.birth(n)
            if not up:
                yield None
                return
            w, n = w * self.death(n) / up, n + 1

    def extinction_chance(self, start=1):
        """The chance to get to 0 some time from this many."""
        start = _count_of(start, "start")
        if not start:
            return Num(1)
        with _Digits():
            first, terms = Num(0), []

            def checked():
                for v in self._back():
                    if v is None:
                        raise _Sure
                    terms.append(v)
                    yield v
            try:
                total = _settled_sum(checked(), "the chance to die out")
            except _Sure:
                total = None
            if total is None:
                return Num(1)
            for k, v in enumerate(self._back()):
                if k >= start:
                    break
                first += v
            out = 1 - first / total
        return out + 0

    def extinction_time(self, start=1):
        """How long it takes on average to get to 0 from this many. ValueError if it may never get there."""
        start = _count_of(start, "start")
        if self.extinction_chance(max(start, 1)) != 1:
            raise ValueError("it may never die out")
        with _Digits():
            out = Num(0)
            for n in range(1, start + 1):
                def terms():
                    v, k = 1 / self.death(n), n
                    yield v
                    while self.birth(k):
                        v, k = v * self.birth(k) / self.death(k + 1), k + 1
                        yield v
                one = _settled_sum(terms(), "the time to die out")
                if one is None:
                    raise ValueError("it dies out for sure, but the time for it is infinite on average")
                out += one
        return out + 0

    def truncated(self, most):
        """The same as a MarkovProcess with the states 0 to most, where it can't go up from the last one."""
        most = _count_of(most, "most", 1)
        most = most if self.most is None else min(most, self.most)
        rows = [[0] * (most + 1) for _ in range(most + 1)]
        for n in range(most + 1):
            if n < most:
                rows[n][n + 1] = self.birth(n)
            if n:
                rows[n][n - 1] = self.death(n)
        return MarkovProcess(rows)

    def simulate(self, start, time, seed=None, jumps=100000):
        """A random path until this time, but not more than this many jumps: a list of (time, number), one for the start and one for each jump."""
        rng, time, now, n = _randomness(seed), float(_positive_number(time, "the time")), 0.0, _count_of(start, "start")
        out, rates = [], {}
        while now < time and len(out) <= jumps:
            out.append((now, n))
            if n not in rates:
                rates[n] = float(self.birth(n)), float(self.death(n))
            up, down = rates[n]
            if not up + down:
                break
            now += rng.expovariate(up + down)
            n += 1 if rng.random() * (up + down) < up else -1
        return out

    def __repr__(self):
        return f"<birth and death process{'' if self.most is None else f' up to {self.most}'}>"


class _Sure(Exception):
    """It can't go up any more, so it gets down for sure."""
