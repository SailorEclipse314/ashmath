"""Quantum Turing machines, where different ways to the same place can add up or cancel each other."""

from ..automata_theory.words import _count
from ..core.num import Num
from .branching_machines import _after, _Branching, _first, _tape
from .turing import _MOVES

__all__ = ["QuantumTuringMachine"]


class QuantumRun:
    """What you find if you look whether a quantum machine has halted, after each step."""

    __slots__ = {"accepted": "The probability that it halted in an accepting state.", "rejected": "The probability that it halted in another "
                 "state.", "running": "The probability that it is still running.",
                 "tapes": "The probability of everything that can be on the tape when it halts, as a dict, the likeliest first.",
                 "steps": "The steps that were looked at.", "amplitudes": "For what is still running, a dict {(state, head, tape): amplitude}. "
                 "The first sign of the input is at 0."}

    def __init__(self, accepted, rejected, running, tapes, steps, amplitudes):
        self.accepted, self.rejected, self.running, self.steps = accepted, rejected, running, steps
        self.tapes = dict(sorted(tapes.items(), key=lambda pair: -pair[1]))
        self.amplitudes = amplitudes

    def places(self):
        """How likely it is to find the head at each place, for what is still running, as a dict."""
        found = {}
        for (_, head, _), a in self.amplitudes.items():
            found[head] = found.get(head, Num(0)) + _size(a)
        return {head: _tidy_number(found[head]) for head in sorted(found)}

    def __repr__(self):
        return f"<accepted: {self.accepted}, rejected: {self.rejected}, still running: {self.running}>"


def _size(a):
    return a.real*a.real + a.imag*a.imag


def _tiny():
    return Num(10) ** (5 - Num.precision)


def _tidy_number(x):
    """Without the last few digits, which the steps have made wrong."""
    return round(x, Num.precision - 5)


class QuantumTuringMachine(_Branching):
    """A Turing machine that can do several things at once, with amplitudes in place of probabilities.

    Parameters
    ----------
    rules : dict or iterable of tuples
        ``{(state, sign): [(amplitude, write, move, next_state), ...]}``, or a list of (state, sign, amplitude, write, move, next_state).
        Amplitudes are real or complex numbers.
    start : state, optional
        Where it starts. Without it, it is the state of the first rule.
    accept : iterable of states, optional
        The states in which it accepts if it halts there.
    blank : optional
        What is in all other cells of the tape.

    Raises
    ------
    ValueError
        If a rule can't be read, or the rules aren't possible in quantum mechanics: then the probabilities wouldn't always add up to 1.

    See Also
    --------
    ProbabilisticTuringMachine : With probabilities, which can't cancel each other.
    QuantumSimulation : A quantum particle that you can watch.

    Notes
    -----
    If two ways lead to the same state, place and tape, their amplitudes add up, and the probability is the square of the size of what comes out. So
    two ways can cancel each other, which is what quantum computers use.

    Different situations must stay different in the sense that their amplitudes stay at right angles. This is checked for all pairs of rules and all places of
    the head at once (the conditions of Bernstein and Vazirani).

    Where no rule fits the machine halts. After each step one looks if that has happened. So what halts at different times can't cancel.

    Amplitudes have Num.precision digits, and the last few can be wrong. Such machines can't compute more than ordinary ones, but maybe more quickly.

    Examples
    --------
    To throw a coin twice gives heads or tails, each with a probability of 1/2. To do a quantum coin (a Hadamard gate) twice brings back what was there:

    >>> h = 1/sqrt(2)
    >>> rules = []
    >>> for state, later in [("once", "twice"), ("twice", "done")]:
    ...     rules += [(state, "0", h, "0", "N", later), (state, "0", h, "1", "N", later),
    ...               (state, "1", h, "0", "N", later), (state, "1", -h, "1", "N", later)]
    >>> coin = QuantumTuringMachine(rules, accept="done")
    >>> for place, amplitude in coin.after(1, "1").amplitudes.items():
    ...     print(place, round(amplitude, 10))
    ('twice', 0, '0') 0.7071067812
    ('twice', 0, '1') -0.7071067812
    >>> coin.after(2, "0").tapes
    {'0': 1}
    """

    __slots__ = ()
    _SIZE, _RULE = 4, "(amplitude, write, move, next state)"

    def __init__(self, rules, start=None, accept=(), blank="_"):
        super().__init__(rules, start, accept, blank)
        self._check()

    def _joined(self, p, a, several):
        found = {}
        for amplitude, *rest in several:
            found[tuple(rest)] = found.get(tuple(rest), Num(0)) + Num(amplitude)
        return tuple((amplitude, *rest) for rest, amplitude in found.items() if amplitude != 0)

    def _check(self):
        small = _tiny()
        rules = {key: {(b, _MOVES[move], q): x for x, b, move, q in several} for key, several in self.rules.items()}
        keys = list(rules)
        for (p, a), rule in rules.items():
            size = sum((_size(x) for x in rule.values()), Num(0))
            if abs(size - 1) > small:
                raise ValueError(f"for the state {p} and the sign {a}, the squares of the amplitudes add up to {size}, not 1")
        # The same place of the head, and another state or sign.
        for i, one in enumerate(keys):
            for other in keys[:i]:
                total = sum((x.conjugate()*rules[other][to] for to, x in rules[one].items() if to in rules[other]), Num(0))
                if abs(total) > small:
                    raise ValueError(f"the rules for {other[0]}, {other[1]} and {one[0]}, {one[1]} aren't at right angles")
        # Two heads that are 1 or 2 cells apart, where both can come to the same place. Each one leaves behind what the other one has there.
        by_sign = {}
        for key, rule in rules.items():
            for (b, move, q), x in rule.items():
                by_sign.setdefault((key, b), []).append((move, q, x))
        for (one, b), first in by_sign.items():
            for (other, c), second in by_sign.items():
                for apart in (1, 2):
                    total = sum((x.conjugate()*y for m, q, x in first for n, r, y in second if q == r and m - n == apart), Num(0))
                    if abs(total) > small:
                        raise ValueError(f"the rules for {one[0]}, {one[1]} and {other[0]}, {other[1]} aren't at right angles when the head "
                                         f"is {apart} cell{'s' * (apart > 1)} further")

    def after(self, steps, tape=""):
        """What you find after so many steps: how likely it is that it has accepted or not, or is still running, what is then on the tape, and the
        amplitudes of what is still running."""
        now, halted, small = {(_first(self.start, tape, self.blank), 0): Num(1)}, {}, _tiny()**2
        for k in range(_count(steps, "steps") + 1):
            later = {}
            for (moment, head), a in now.items():
                several = self.rules.get((moment[0], moment[2]))
                if several is None:
                    halted[moment] = halted.get(moment, Num(0)) + _size(a)
                elif k == steps:
                    later[moment, head] = a
                else:
                    for x, b, move, q in several:
                        new = _after(moment, b, move, q, self.blank), head + _MOVES[move]
                        later[new] = later[new] + a*x if new in later else a*x
            now = {new: a for new, a in later.items() if _size(a) > small}
            if not now:
                break
        accepted, total, tapes = Num(0), Num(0), {}
        for moment, p in halted.items():
            accepted += p if moment[0] in self.accept else 0
            total += p
            word = _tape(moment, self.blank)
            tapes[word] = tapes.get(word, Num(0)) + p
        running = sum((_size(a) for a in now.values()), Num(0))
        amplitudes = {(moment[0], head, _tape(moment, self.blank)): a for (moment, head), a in now.items()}
        return QuantumRun(*map(_tidy_number, (accepted, total - accepted, running)), {word: _tidy_number(p) for word, p in tapes.items()},
                          steps, amplitudes)

    def _arrows(self):
        return [(p, q, f"{a} → {b}, {move} ({Num(x).real:.3g}{f' + {x.imag:.3g}i' if x.imag else ''})")
                for p, a, x, b, move, q in self._list()], [self.start], self.accept

    def __str__(self):
        return "\n".join(f"{p}, {a} → {b}, {move}, {q}   ({x})" for p, a, x, b, move, q in self._list())

    def __repr__(self):
        return f"<quantum Turing machine with {len(self.states)} states and {len(self.signs)} signs>"
