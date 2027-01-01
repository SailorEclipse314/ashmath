"""Markov chains: what comes next depends only on where you are."""

from collections import Counter

from ..core.float_functions import gcd
from ..core.fraction import Fraction
from ..core.functions import ln
from ..core.matrix import Matrix
from ..core.num import Num
from .chances import (_alike, _alike_rows, _as_number, _checked_chances, _count_of, _Digits, _done, _null_chances, _Picker, _randomness,
                      _reached_from, _solve, _strong_parts, _to_num)

__all__ = ["MarkovChain", "optimal_stopping", "StoppingRule"]


class _States:
    """Names for the places of a chain, shared with processes in continuous time."""

    def _name(self, states, n):
        self.states = list(states) if states is not None else list(range(n))
        if len(self.states) != n:
            raise ValueError(f"there are {n} rows, but {len(self.states)} names")
        self._index = {s: k for k, s in enumerate(self.states)}
        if len(self._index) != n:
            raise ValueError("every state needs its own name")

    def _place(self, state):
        try:
            return self._index[state]
        except (KeyError, TypeError):
            raise ValueError(f"there is no state {state!r}") from None

    def _places(self, states):
        """A set of places, from one state or a list of them."""
        try:
            if states in self._index:
                return {self._index[states]}
        except TypeError:
            pass
        if isinstance(states, (str, int)):
            return {self._place(states)}
        found = {self._place(s) for s in states}
        if not found:
            raise ValueError("give at least one state")
        return found

    def _beginning(self, start):
        """The chances at the start, from a state or a dict {state: chance}."""
        if isinstance(start, dict):
            values = _checked_chances([_as_number(v) for v in start.values()])
            out = [Fraction(0)] * len(self.states)
            for s, v in zip(start, values):
                out[self._place(s)] = v
            return _alike(out)
        k = self._place(start)
        return [Fraction(int(i == k)) for i in range(len(self.states))]

    def _named(self, values):
        return {s: _done(v) for s, v in zip(self.states, values)}

    def classes(self):
        """The states in groups. From each state of a group you can get to all others in it, and back."""
        return [[self.states[k] for k in part] for part in _strong_parts(len(self.states), self._follow)]

    def closed_classes(self):
        """Those groups that are never left again."""
        return [[self.states[k] for k in part] for part in self._closed()]

    def _closed(self):
        parts = _strong_parts(len(self.states), self._follow)
        return [part for part in parts if all(j in part for i in part for j in self._follow[i])]

    def is_irreducible(self):
        """Can every state be reached from every other?"""
        return len(_strong_parts(len(self.states), self._follow)) == 1

    def absorbing_states(self):
        """The states that are never left."""
        return [self.states[part[0]] for part in self._closed() if len(part) == 1]

    def _sure(self, targets):
        """The places from which the targets are reached for sure."""
        n = len(self.states)
        back = [[] for _ in range(n)]
        for i in range(n):
            if i not in targets:
                for j in self._follow[i]:
                    back[j].append(i)
        can = _reached_from(targets, back)
        return set(range(n)) - _reached_from(set(range(n)) - can, back), can


class MarkovChain(_States):
    """Something that jumps between states, where the next one depends only on where it is now.

    Parameters
    ----------
    P : Matrix, list of list or dict
        P[i][j] is the chance to go from state i to state j, so every row adds up to 1. Or ``{state: {next state: chance}}``.
    states : list, optional
        Names for the rows. The numbers from 0 if you leave them out.

    Raises
    ------
    ValueError
        If the matrix isn't square, or a row doesn't add up to 1.

    See Also
    --------
    MarkovProcess : Jumps at any time, not in steps.
    RandomWalk : Endlessly many states in a row.
    HiddenMarkovModel : A chain that you only see through its traces.
    optimal_stopping : When to stop, if each state pays something.

    Notes
    -----
    Fractions stay exact. Write 1/3 as text, "1/3", or as a Fraction, because Python rounds 1/3 to 16 digits. The answers are fractions then too. If a chance
    is a Num with many digits, such as exp(-1), they are Nums.

    Some chains are ready: ``MarkovChain.gamblers_ruin(n, p)``, ``.ehrenfest(n)``, ``.random_walk(graph)``, and ``.from_sequence(data)``, which counts what
    follows what.

    Examples
    --------
    >>> weather = MarkovChain({"sun": {"sun": "0.8", "rain": "0.2"}, "rain": {"sun": "0.4", "rain": "0.6"}})
    >>> weather.after(2, "sun")
    {'sun': Fraction(18, 25), 'rain': Fraction(7, 25)}
    >>> weather.stationary()
    {'sun': Fraction(2, 3), 'rain': Fraction(1, 3)}
    >>> weather.hitting_times("rain")["sun"]
    Fraction(5, 1)

    A player with 3 coins plays until there are 10 or none:

    >>> game = MarkovChain.gamblers_ruin(10)
    >>> game.hitting_chances(10)[3], game.hitting_times([0, 10])[3]
    (Fraction(3, 10), Fraction(21, 1))
    """

    def __init__(self, P, states=None):
        if isinstance(P, dict):
            names = list(P)
            for row in P.values():
                names += [s for s in row if s not in names]
            missing = [s for s in names if s not in P]
            if missing:
                raise ValueError(f"where does {missing[0]!r} lead? It needs a row too")
            names = names if states is None else list(states)
            if set(names) != set(P):
                raise ValueError("states must have the same names as the dict")
            P, states = [[P[a].get(b, 0) for b in names] for a in names], names
        rows = [[_as_number(v) for v in row] for row in getattr(P, "entries", P)]
        if not rows or any(len(row) != len(rows) for row in rows):
            raise ValueError("the matrix must be square")
        self._name(states, len(rows))
        self._rows = _alike_rows([_checked_chances(row, f"the chances from {s!r}") for row, s in zip(rows, self.states)])
        self._follow = [[j for j, v in enumerate(row) if v] for row in self._rows]
        self._pickers = None

    @classmethod
    def from_sequence(cls, data):
        """The chain that fits a list of states best: it counts how often each one follows each other. The last state must also occur earlier."""
        data = list(data)
        pairs = Counter(zip(data, data[1:]))
        names = list(dict.fromkeys(data))
        totals = Counter(data[:-1])
        if len(data) < 2 or any(not totals[s] for s in names):
            raise ValueError("every state must be followed by another one at least once")
        return cls([[Fraction(pairs[a, b], totals[a]) for b in names] for a in names], names)

    @classmethod
    def random_walk(cls, graph):
        """Someone who takes a random edge at each vertex of a Graph or DirectedGraph. Weights make an edge more likely."""
        names = list(graph.vertices)
        A = [[_as_number(v, "a weight") for v in row] for row in graph.adjacency_matrix().entries]
        for name, row in zip(names, A):
            if not any(row):
                raise ValueError(f"no edge leaves {name!r}")
        return cls([[v / sum(row[1:], row[0]) for v in row] for row in A], names)

    @classmethod
    def gamblers_ruin(cls, n, p="1/2"):
        """A player with 0 to n coins who wins one with the chance p and loses one otherwise, and stops at 0 and at n."""
        n, p = _count_of(n, "n", 1), _as_number(p)
        if not 0 <= p <= 1:
            raise ValueError("p must be from 0 to 1")
        rows = [[0] * (n + 1) for _ in range(n + 1)]
        rows[0][0] = rows[n][n] = 1
        for k in range(1, n):
            rows[k][k + 1], rows[k][k - 1] = p, 1 - p
        return cls(rows)

    @classmethod
    def ehrenfest(cls, n):
        """n balls in two boxes. A random one changes its box at each step, and the state is how many are in the first."""
        n = _count_of(n, "n", 1)
        return cls([[Fraction(n - i, n) if j == i + 1 else Fraction(i, n) if j == i - 1 else 0 for j in range(n + 1)] for i in range(n + 1)])

    @property
    def matrix(self):
        """The chances as a Matrix."""
        return Matrix([[_to_num(v) for v in row] for row in self._rows])

    def chance(self, a, b, steps=1):
        """The chance to be at b this many steps after a."""
        self._place(b)
        return self.after(steps, a)[b]

    def after(self, steps, start):
        """The chances of all states after this many steps, as a dict. start is a state, or a dict with the chances of several."""
        steps, now = _count_of(steps, "steps"), self._beginning(start)
        with _Digits():
            if not isinstance(self._rows[0][0], Fraction):
                now = [_to_num(v) for v in now]
            for _ in range(min(steps, 60)):
                now = self._step(now)
            if steps > 60:                                # with squares of the matrix, in Nums: the fractions get endlessly long
                now, P, k = [_to_num(v) for v in now], self.matrix, steps - 60
                while k:
                    if k % 2:
                        now = [sum((v * row[j] for v, row in zip(now, P.entries)), Num(0)) for j in range(len(now))]
                    P, k = P @ P if k > 1 else P, k // 2
        return self._named(now)

    def _step(self, now):
        out = [now[0] * 0] * len(now)
        for v, row, follow in zip(now, self._rows, self._follow):
            if v:
                for j in follow:
                    out[j] = out[j] + v * row[j]
        return out

    # ----- in the long run -----

    def stationary(self):
        """The chances that stay the same from step to step, as a dict. They say how much of the time the chain spends in each state in the long run. There must be
        only one closed class."""
        closed = self._closed()
        if len(closed) > 1:
            raise ValueError("there are several closed classes, so the long run depends on the start. See .limit(start)")
        return self._named(self._stationary(closed[0]))

    def _stationary(self, part):
        out = [self._rows[0][0] * 0] * len(self.states)
        with _Digits():
            for k, v in zip(part, _null_chances([[self._rows[i][j] for j in part] for i in part])):
                out[k] = v
        return out

    def limit(self, start):
        """How much of the time it spends in each state in the long run from a start, as a dict."""
        begin = self._beginning(start)
        with _Digits():
            zero = self._rows[0][0] * 0
            total = [zero] * len(self.states)
            for part in self._closed():
                reach = self._reach(set(part))
                much = sum((_same(v, zero) * r for v, r in zip(begin, reach) if v), zero)
                if much:
                    total = [a + much * b for a, b in zip(total, self._stationary(part))]
        return self._named(total)

    def period(self, state=None):
        """The greatest number that divides the length of every way back to the state. 1 means that there is no rhythm."""
        k = 0 if state is None else self._place(state)
        if state is None and not self.is_irreducible():
            raise ValueError("the chain has several classes, so say for which state")
        level, waiting, found = {k: 0}, [k], 0
        part = next(p for p in _strong_parts(len(self.states), self._follow) if k in p)
        for i in waiting:
            for j in self._follow[i]:
                if j in part:
                    if j not in level:
                        level[j] = level[i] + 1
                        waiting.append(j)
                    found = gcd(found, level[i] + 1 - level[j])
        if not found:
            raise ValueError(f"the chain never comes back to {self.states[k]!r}")
        return found

    def is_reversible(self):
        """Does a film of the chain in the long run look the same backward: is pi[i]*P[i][j] = pi[j]*P[j][i]?"""
        pi, n = list(self.stationary().values()), len(self.states)
        return all(_equal(pi[i] * self._rows[i][j], pi[j] * self._rows[j][i]) for i in range(n) for j in range(i))

    def reversed(self):
        """The chain that you see if you play a film of it backward, in the long run."""
        if not self.is_irreducible():
            raise ValueError("this needs a chain where every state can be reached from every other")
        n = range(len(self.states))
        with _Digits():
            pi = self._stationary(list(n))
            rows = [[pi[j] * self._rows[j][i] / pi[i] for j in n] for i in n]
        return MarkovChain([[_done(v) for v in row] for row in rows], self.states)

    def distance(self, steps, start=None):
        """How far the chances after some steps are from those of the long run: the total variation, from 0 to 1. Without a start, for the worst one."""
        long_run = list(self.stationary().values())
        starts = self.states if start is None else [start]
        out = []
        for s in starts:
            now = [v for v in self.after(steps, s).values()]
            now, right = (_alike_rows([now, long_run]))
            out.append(_done(sum((abs(a - b) for a, b in zip(now, right)), now[0] * 0) / 2))
        return max(out)

    def mixing_time(self, close="1/4"):
        """After how many steps the chances are this close to the long run from every start. ValueError if they never are."""
        if len(self._closed()) > 1 or self.period(self.states[self._closed()[0][0]]) > 1:
            raise ValueError("this chain never forgets its start, because it has a rhythm or several closed classes")
        close = float(_as_number(close))
        if not 0 < close < 1:
            raise ValueError("close must be between 0 and 1")
        from ..core.floats import Floats
        long_run = [float(_to_num(v)) for v in self.stationary().values()]
        powers = [Floats([[float(_to_num(v)) for v in row] for row in self._rows])]

        def far(P):
            return max(sum(abs(a - b) for a, b in zip(row, long_run)) / 2 for row in P.rows())
        if max(1 - v for v in long_run) <= close:
            return 0
        while far(powers[-1]) > close:
            if len(powers) > 60:
                raise ArithmeticError("it takes more than 10**18 steps")
            powers.append(powers[-1].multiply(powers[-1]))
        steps, now = 0, None                             # the largest number of steps that isn't enough
        for k in range(len(powers) - 2, -1, -1):
            new = powers[k] if now is None else now.multiply(powers[k])
            if far(new) > close:
                steps, now = steps + 2 ** k, new
        return steps + 1

    def entropy_rate(self):
        """How much is new in each step on average, in nats: what you can't know before, even with the whole past."""
        with _Digits():
            pi = self._stationary(self._closed()[0]) if len(self._closed()) == 1 else self.stationary()
            total = Num(0)
            for v, row in zip(pi, self._rows):
                for p in row:
                    if p and v:
                        total -= _to_num(v) * _to_num(p) * ln(_to_num(p))
        return total + 0

    # ----- when does it get somewhere? -----

    def _reach(self, targets):
        """The chance to get to the targets from every place."""
        n, zero = len(self.states), self._rows[0][0] * 0
        sure, can = self._sure(targets)
        rest = [i for i in range(n) if i in can and i not in sure]
        out = [zero + (i in sure) for i in range(n)]
        if rest:
            A = [[(i == j) - self._rows[i][j] for j in rest] for i in rest]
            for i, v in zip(rest, _solve(A, [sum((self._rows[i][j] for j in self._follow[i] if j in sure), zero) for i in rest])):
                out[i] = v
        return out

    def hitting_chances(self, targets):
        """The chance to ever get to a state, or to one of several, from every start, as a dict."""
        with _Digits():
            out = self._reach(self._places(targets))
        return self._named(out)

    def hitting_times(self, targets):
        """How many steps it takes on average to get to a state, or to one of several, from every start. None where it may never get there."""
        targets = self._places(targets)
        sure, _ = self._sure(targets)
        rest = [i for i in range(len(self.states)) if i in sure and i not in targets]
        out = [None if i not in sure else self._rows[0][0] * 0 for i in range(len(self.states))]
        with _Digits():
            if rest:
                one = self._rows[0][0] * 0 + 1
                for i, v in zip(rest, _solve([[(i == j) - self._rows[i][j] for j in rest] for i in rest], [one] * len(rest))):
                    out[i] = v
        return self._named(out)

    def return_times(self):
        """How many steps it takes on average to come back to each state, as a dict. None for those that are left for good."""
        out = [None] * len(self.states)
        with _Digits():
            for part in self._closed():
                pi = self._stationary(part)
                for k in part:
                    out[k] = 1 / pi[k]
        return self._named(out)

    def absorption_chances(self, start):
        """Where it ends: the chance of every state that is never left, as a dict."""
        k = self._place(start)
        ends = self.absorbing_states()
        if not ends:
            raise ValueError("every state is left again some time")
        with _Digits():
            values = [self._reach({self._place(s)})[k] for s in ends]
        return {s: _done(v) for s, v in zip(ends, values)}

    def expected_visits(self, start):
        """How often it is in each state on average before it stays in a closed class, as a dict. The start counts as a visit."""
        k = self._place(start)
        closed = {i for part in self._closed() for i in part}
        rest = [i for i in range(len(self.states)) if i not in closed]
        if k not in rest:
            return {self.states[i]: self._rows[0][0] * 0 for i in rest}
        with _Digits():
            zero = self._rows[0][0] * 0
            values = _solve([[(i == j) - self._rows[j][i] for j in rest] for i in rest], [zero + (i == k) for i in rest])
        return {self.states[i]: _done(v) for i, v in zip(rest, values)}

    def first_passage(self, start, targets, steps):
        """The chance to get to the targets for the first time after exactly 1, 2, ... steps, as a list. If the start is a target itself, this is the way back."""
        targets, now, out = self._places(targets), self._beginning(start), []
        now = [_same(v, self._rows[0][0]) for v in now]
        with _Digits():
            for _ in range(_count_of(steps, "steps", 1)):
                now = self._step(now)
                out.append(sum((now[j] for j in targets), now[0] * 0))
                now = [v * 0 if j in targets else v for j, v in enumerate(now)]
        return [_done(v) for v in out]

    # ----- martingales -----

    def expected_next(self, f):
        """The average of f(state) one step later, as a dict {state now: average}. f can also be a dict."""
        values = self._worth(f)
        with _Digits():
            zero = values[0] * 0
            out = [sum((_mixed(p, values[j]) for j, p in enumerate(row) if p), zero) for row in self._rows]
        return self._named(out)

    def _worth(self, f):
        return _alike(_as_number(f[s] if isinstance(f, dict) else f(s), "a value") for s in self.states)

    def is_martingale(self, f):
        """Is f(state) a fair game: is its average one step later always what it is now?"""
        return all(_equal(a, b) for a, b in zip(self.expected_next(f).values(), self._worth(f)))

    def poisson_equation(self, f):
        """A function h with h(x) - (average of h one step later) = f(x) - (average of f in the long run), as a dict. Then the sum of f along the way, minus its
        average, plus h of where you are, is a martingale."""
        if not self.is_irreducible():
            raise ValueError("this needs a chain where every state can be reached from every other")
        values, n = self._worth(f), len(self.states)
        with _Digits():
            pi = self._stationary(list(range(n)))
            zero = _mixed(pi[0], values[0]) * 0
            mean = sum((_mixed(p, v) for p, v in zip(pi, values)), zero)
            A = [[(i == j) - _same(self._rows[i][j], zero) + _same(pi[j], zero) for j in range(n)] for i in range(n)]
            out = _solve(A, [_same(v, zero) - mean for v in values])
        return self._named(out)

    # ----- the rest -----

    def simulate(self, start, steps, seed=None):
        """A random path: the start and this many states after it, as a list."""
        rng, k = _randomness(seed), _Picker(self._beginning(start))
        if self._pickers is None:
            self._pickers = [_Picker(row) for row in self._rows]
        k = k(rng)
        out = [k]
        for _ in range(_count_of(steps, "steps")):
            k = self._pickers[k](rng)
            out.append(k)
        return [self.states[k] for k in out]

    def graph(self):
        """The chain as a DirectedGraph, with an arrow for each step that can happen."""
        from ..graph_theory.directed import DirectedGraph
        return DirectedGraph([(self.states[i], self.states[j]) for i, row in enumerate(self._follow) for j in row], vertices=self.states)

    def __repr__(self):
        n, closed = len(self.states), len(self._closed())
        kind = "irreducible" if self.is_irreducible() else f"{closed} closed class{'es' * (closed > 1)}"
        return f"<Markov chain with {n} state{'s' * (n > 1)}, {kind}>"


def _same(v, like):
    """v as a Fraction or a Num, whatever like is."""
    return _to_num(v) if isinstance(like, Num) and not isinstance(v, Num) else v


def _mixed(a, b):
    return a * b if isinstance(a, Fraction) == isinstance(b, Fraction) else _to_num(a) * _to_num(b)


def _equal(a, b):
    if isinstance(a, Fraction) and isinstance(b, Fraction):
        return a == b
    a, b = _to_num(a), _to_num(b)
    return abs(a - b) <= Num(10) ** (8 - Num.precision) * max(abs(a), abs(b), Num(1))


# ---------------------------------------------------------------------------
# When to stop
# ---------------------------------------------------------------------------

class StoppingRule:
    """When to stop, as optimal_stopping finds it.

    Parameters
    ----------
    values : dict
        What you get on average from each state if you always do the right thing.
    stop : list
        The states where you should stop.

    See Also
    --------
    optimal_stopping : Finds it.

    Examples
    --------
    >>> rule = optimal_stopping(MarkovChain.gamblers_ruin(3), {0: 0, 1: 4, 2: 1, 3: 2})
    >>> rule.values[2], rule.stop
    (Fraction(3, 1), [0, 1, 3])
    """

    def __init__(self, values, stop):
        self.values, self.stop = values, stop

    def __repr__(self):
        shown = ", ".join(map(str, self.stop[:12])) + ", ..." * (len(self.stop) > 12)
        return f"<stop at {shown}>"


def optimal_stopping(chain, reward, cost=0, discount=1):
    """Find out when to stop, if you get something that depends on where you stop.

    Parameters
    ----------
    chain : MarkovChain
        How it goes on if you don't stop.
    reward : dict or function
        What you get if you stop in each state.
    cost : number, dict or function, optional
        What another step costs, for all states or for each one.
    discount : number, optional
        What 1 is worth one step later, from 0 to 1.

    Returns
    -------
    StoppingRule
        .values has what each state is worth, and .stop the states where you should stop.

    Raises
    ------
    ValueError
        If you can get more and more without an end, or the numbers don't make sense.

    See Also
    --------
    MarkovChain.hitting_chances : For a rule that is fixed.
    american_option : When to use an option.

    Notes
    -----
    The values are the smallest ones that are at least the reward and that don't grow on average (Snell's envelope). They are found by trying better and better rules
    (Howard), so they are exact if the chances are. If stopping and going on are worth the same, it says stop.

    Examples
    --------
    You throw a die and get as much as it shows, or pay 1 to throw again:

    >>> die = MarkovChain([["1/6"]*6]*6, range(1, 7))
    >>> rule = optimal_stopping(die, lambda k: k, cost=1)
    >>> rule
    <stop at 3, 4, 5, 6>
    >>> rule.values[1]
    Fraction(3, 1)
    """
    n = len(chain.states)
    gain = chain._worth(reward)
    costs = chain._worth(cost if callable(cost) or isinstance(cost, dict) else lambda s: cost)
    much = _as_number(discount, "the discount")
    if not 0 <= much <= 1:
        raise ValueError("the discount must be from 0 to 1")
    rows = chain._rows
    if not all(isinstance(v, Fraction) for v in [*gain, *costs, much, rows[0][0]]):
        gain, costs, much, rows = [_to_num(v) for v in gain], [_to_num(v) for v in costs], _to_num(much), [[_to_num(v) for v in r] for r in rows]
    zero = gain[0] * 0
    small = Fraction(0) if isinstance(zero, Fraction) else Num(10) ** (5 - Num.precision)
    with _Digits():
        # Without a discount it must be possible to stop, so the first rule stops everywhere, and each new one is better.
        value, stop = list(gain), [True] * n

        def later(i):
            return much * sum((rows[i][j] * value[j] for j in chain._follow[i]), zero) - costs[i]
        for _ in range(100 + 10 * n):
            old = list(stop)
            for i in range(n):
                now, go = value[i], later(i)
                if stop[i] and go > now + small:
                    stop[i] = False
                elif not stop[i] and gain[i] > now + small:
                    stop[i] = True
            if stop == old:
                break
            rest = [i for i in range(n) if not stop[i]]
            ends = {i for i in range(n) if stop[i]}
            sure = _reached_from(ends, [[i for i in rest if j in chain._follow[i]] for j in range(n)])
            if much == 1 and len(sure) < n:
                raise ValueError("you can get more and more without an end")
            A = [[(i == j) - much * rows[i][j] for j in rest] for i in rest]
            b = [much * sum((rows[i][j] * gain[j] for j in chain._follow[i] if stop[j]), zero) - costs[i] for i in rest]
            try:
                found = _solve(A, b)
            except ZeroDivisionError:
                raise ValueError("you can get more and more without an end") from None
            value = list(gain)
            for i, v in zip(rest, found):
                value[i] = v
    return StoppingRule(chain._named(value), [s for s, k in zip(chain.states, stop) if k])
