"""Chains that you can't see, only what they leave behind."""

from ..core.functions import ln
from ..core.num import Num
from .chances import _as_number, _checked_chances, _count_of, _Digits, _done, _Picker, _randomness, _to_num
from .markov_chains import MarkovChain

__all__ = ["HiddenMarkovModel"]


class HiddenMarkovModel:
    """A Markov chain that you can't see. In each state it gives a random signal, and you only see that.

    Parameters
    ----------
    chain : MarkovChain or dict
        How the hidden state changes.
    signals : dict
        ``{state: {signal: chance}}``.
    start : state or dict, optional
        Where it begins, or the chances for it. The long run of the chain if you leave it out.

    Raises
    ------
    ValueError
        If the chances don't add up to 1, or a state has no signals.

    See Also
    --------
    MarkovChain : If you see the states.
    particle_filter : If the state is any number.
    bayes : One step of it.

    Examples
    --------
    You see if someone carries an umbrella, but not the weather:

    >>> model = HiddenMarkovModel({"sun": {"sun": "0.7", "rain": "0.3"}, "rain": {"sun": "0.3", "rain": "0.7"}},
    ...                           {"sun": {"umbrella": "0.2", "none": "0.8"}, "rain": {"umbrella": "0.9", "none": "0.1"}})
    >>> seen = ["umbrella", "umbrella", "none", "umbrella", "umbrella"]
    >>> model.most_likely_path(seen)
    ['rain', 'rain', 'sun', 'rain', 'rain']
    >>> round(model.now(seen)["rain"], 6)
    0.867339
    >>> model.chance(seen[:2])
    0.3515
    """

    def __init__(self, chain, signals, start=None):
        self.chain = chain if isinstance(chain, MarkovChain) else MarkovChain(chain)
        states = self.chain.states
        if set(signals) != set(states):
            raise ValueError("signals must have a dict of chances for each state")
        self.signals = {}
        for s in states:
            chances = _checked_chances([_as_number(p) for p in signals[s].values()], f"the chances of the signals from {s!r}")
            self.signals[s] = {o: _to_num(p) for o, p in zip(signals[s], chances)}
        begin = self.chain.stationary() if start is None else dict(zip(states, self.chain._beginning(start)))
        self.start = {s: _to_num(p) for s, p in begin.items()}
        self._rows = [[_to_num(v) for v in row] for row in self.chain._rows]

    def _given(self, seen):
        """The chance of each signal from each state, as a list of rows."""
        seen = list(seen)
        known = {o for table in self.signals.values() for o in table}
        if not seen:
            raise ValueError("give at least one signal")
        for o in seen:
            if o not in known:
                raise ValueError(f"no state gives the signal {o!r}")
        return [[self.signals[s].get(o, Num(0)) for s in self.chain.states] for o in seen]

    def _forward(self, given):
        """The chances of the states after each signal, and how likely each signal was."""
        now, rows, sizes = list(self.start.values()), [], []
        for k, row in enumerate(given):
            if k:
                now = [sum((v * r[j] for v, r in zip(now, self._rows)), Num(0)) for j in range(len(now))]
            now = [v * g for v, g in zip(now, row)]
            size = sum(now, Num(0))
            if not size:
                raise ValueError(f"these signals can't happen: number {k + 1} doesn't fit with those before")
            now = [v / size for v in now]
            rows.append(now)
            sizes.append(size)
        return rows, sizes

    def _backward(self, given, sizes):
        later = [Num(1)] * len(self._rows)
        out = [later]
        for row, size in zip(reversed(given[1:]), reversed(sizes[1:])):
            later = [sum((p * g * b for p, g, b in zip(r, row, later)), Num(0)) / size for r in self._rows]
            out.append(later)
        return out[::-1]

    def chance(self, seen):
        """The chance to see exactly these signals."""
        with _Digits():
            out = Num(1)
            for v in self._forward(self._given(seen))[1]:
                out *= v
        return out + 0

    def log_chance(self, seen):
        """The logarithm of that chance."""
        with _Digits():
            out = sum((ln(v) for v in self._forward(self._given(seen))[1]), Num(0))
        return out + 0

    def now(self, seen):
        """The chances of the states at the last signal, as a dict."""
        with _Digits():
            row = self._forward(self._given(seen))[0][-1]
        return {s: _done(v) for s, v in zip(self.chain.states, row)}

    def states(self, seen):
        """The chances of the states at each signal, if you know all of them, also those that come later. A list of dicts."""
        with _Digits():
            given = self._given(seen)
            rows, sizes = self._forward(given)
            later = self._backward(given, sizes)
            out = [[a * b for a, b in zip(r, l)] for r, l in zip(rows, later)]
        return [{s: _done(v) for s, v in zip(self.chain.states, row)} for row in out]

    def next_signal(self, seen):
        """The chances of the next signal, as a dict."""
        now, out = self.now(seen), {}
        with _Digits():
            for (s, v), row in zip(now.items(), self._rows):
                for t, p in zip(self.chain.states, row):
                    for o, q in self.signals[t].items():
                        out[o] = out.get(o, Num(0)) + v * p * q
        return {o: _done(v) for o, v in out.items()}

    def most_likely_path(self, seen):
        """The one path of the hidden states that is most likely (Viterbi)."""
        given = self._given(seen)
        n = range(len(self._rows))
        with _Digits():
            best, came = [p * g for p, g in zip(self.start.values(), given[0])], []
            for row in given[1:]:
                size = max(best)
                if not size:
                    raise ValueError("these signals can't happen")
                before = [max(n, key=lambda i, j=j: best[i] * self._rows[i][j]) for j in n]
                best = [best[i] * self._rows[i][j] * row[j] / size for j, i in zip(n, before)]
                came.append(before)
        k = max(n, key=best.__getitem__)
        if not best[k]:
            raise ValueError("these signals can't happen")
        path = [k]
        for before in reversed(came):
            k = before[k]
            path.append(k)
        return [self.chain.states[k] for k in reversed(path)]

    def fit(self, seen, steps=100):
        """A model that fits the signals better, with the method of Baum and Welch. It starts from this one and makes this many steps at most, in 16 digits. It finds
        a good model close to the start, but there can be a better one far away."""
        states, seen = self.chain.states, list(seen)
        n, m = range(len(states)), len(self._given(seen))
        if m < 2:
            raise ValueError("this needs at least two signals")
        names = list(dict.fromkeys(o for table in self.signals.values() for o in table))
        place = {o: k for k, o in enumerate(names)}
        found = [place[o] for o in seen]
        A = [[float(v) for v in row] for row in self._rows]
        B = [[float(self.signals[s].get(o, 0)) for o in names] for s in states]
        start, last = [float(v) for v in self.start.values()], None
        for _ in range(_count_of(steps, "steps", 1)):
            now, rows, sizes = [p * B[i][found[0]] for i, p in enumerate(start)], [], []
            for k in range(m):
                if k:
                    now = [sum(now[i] * A[i][j] for i in n) * B[j][found[k]] for j in n]
                size = sum(now)
                now = [v / size for v in now]
                rows.append(now)
                sizes.append(size)
            later, moves = [1.0] * len(states), [[0.0] * len(states) for _ in n]
            seen_at, stay = [[0.0] * len(names) for _ in n], [0.0] * len(states)
            for k in range(m - 1, -1, -1):
                here = [a * b for a, b in zip(rows[k], later)]
                for i in n:
                    seen_at[i][found[k]] += here[i]
                    stay[i] += here[i] if k < m - 1 else 0.0
                if k:
                    push = [B[j][found[k]] * later[j] / sizes[k] for j in n]
                    for i in n:
                        for j in n:
                            moves[i][j] += rows[k - 1][i] * A[i][j] * push[j]
                    later = [sum(A[i][j] * push[j] for j in n) for i in n]
            start = here
            A = [[v / sum(row) for v in row] if sum(row) else A[i] for i, row in enumerate(moves)]
            B = [[v / sum(row) for v in row] if sum(row) else B[i] for i, row in enumerate(seen_at)]
            from ..core.float_functions import log
            size = sum(map(log, sizes))
            if last is not None and size - last < 1e-9 * abs(size):
                break
            last = size

        def tidy(row):
            row = [v if v > 1e-12 else 0.0 for v in row]
            return [Num(f"{v / sum(row):.15g}") for v in row]
        chain = MarkovChain([tidy(row) for row in A], states)
        return HiddenMarkovModel(chain, {s: dict(zip(names, tidy(row))) for s, row in zip(states, B)}, dict(zip(states, tidy(start))))

    def simulate(self, steps, seed=None):
        """Random states and their signals, as two lists."""
        rng, states = _randomness(seed), self.chain.states
        steps = _count_of(steps, "steps", 1)
        first = states[_Picker(self.start.values())(rng)]
        path = self.chain.simulate(first, steps - 1, seed=rng.getrandbits(60))
        pick = {s: (list(table), _Picker(table.values())) for s, table in self.signals.items()}
        return path, [pick[s][0][pick[s][1](rng)] for s in path]

    def __repr__(self):
        signals = {o for table in self.signals.values() for o in table}
        return f"<hidden Markov model with {len(self.chain.states)} states and {len(signals)} signals>"
