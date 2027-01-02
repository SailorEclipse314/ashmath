"""Many reactions at once: how amounts change with time, where they end, and the same one molecule at a time."""

from ..core import float_functions as floats
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.vector import Vector
from ..measure_theory.integrating import _real, _rounded
from ..molecular_physics.rotation import kelvin
from ..stochastic_processes.chances import _count_of, _positive_number, _randomness

__all__ = ["ReactionNetwork", "ReactionCourse"]


def _side(text, whole):
    """{name: how many} of one side of a reaction."""
    out = {}
    for part in text.split(" + "):
        part = part.strip()
        if part in ("0", ""):
            continue
        words = part.split(None, 1)
        if len(words) == 2 and words[0].isdigit():
            count, name = int(words[0]), words[1].strip()
        else:
            digits = len(part) - len(part.lstrip("0123456789"))
            count, name = int(part[:digits] or 1), part[digits:].strip()
        if not name or " " in name or not count:
            raise ValueError(f"can't read {part!r} in the reaction {whole!r}")
        out[name] = out.get(name, 0) + count
    return out


class ReactionNetwork:
    """Reactions that share molecules, with the law of mass action: the rate of A + 2 B -> C is k*[A]*[B]^2.

    Parameters
    ----------
    reactions : dict
        {"A + 2 B -> C": k, "A <-> B": (k there, k back), ...}. A rate can be a number, or a function of the temperature such as an `ArrheniusRate`. "0" stands for nothing, for molecules that
        come from outside or go away.
    temperature : number, optional
        In kelvins, for rates that depend on it.

    Raises
    ------
    ValueError
        If a reaction can't be read, or a rate is below 0.

    See Also
    --------
    solve_ode : Any differential equations.
    MarkovProcess : Jumps between finitely many states.
    ArrheniusRate : Rates that depend on the temperature.

    Notes
    -----
    Amounts can have any unit, if the rates fit to it. With few molecules, as in a cell, chance matters: ``simulate`` follows each single reaction (Gillespie, 1977).

    Examples
    --------
    >>> network = ReactionNetwork({"A -> B": 2, "B -> C": 1})
    >>> end = network.solve({"A": 1}, 1)
    >>> [round(end[name], 6) for name in network.species]                       # exact: exp(-2), 2*(exp(-1) - exp(-2)), ...
    [0.135335, 0.465088, 0.399576]
    >>> dimers = ReactionNetwork({"2 NO2 <-> N2O4": (3, 1)})
    >>> dimers.conserved(), {name: round(c, 6) for name, c in dimers.equilibrium({"NO2": 1}).items()}
    ([{'NO2': 1, 'N2O4': 2}], {'NO2': 0.333333, 'N2O4': 0.333333})
    """

    def __init__(self, reactions, temperature=None):
        self.reactions, self.species, self.temperature = [], [], None if temperature is None else kelvin(temperature)
        for text, rate in reactions.items():
            both = "<->" in text
            sides = text.split("<->" if both else "->")
            if len(sides) != 2:
                raise ValueError(f"the reaction {text!r} isn't like 'A + B -> C'")
            left, right = (_side(s, text) for s in sides)
            for name in (*left, *right):
                if name not in self.species:
                    self.species.append(name)
            if both:
                if not isinstance(rate, (tuple, list)) or len(rate) != 2:
                    raise ValueError(f"{text!r} goes both ways, so it needs two rates")
                self.reactions += [(left, right, self._rate(rate[0])), (right, left, self._rate(rate[1]))]
            else:
                self.reactions.append((left, right, self._rate(rate)))
        if not self.reactions:
            raise ValueError("there are no reactions")
        place = {name: k for k, name in enumerate(self.species)}
        self._terms = [([(place[n], c) for n, c in left.items()], [(place[n], right.get(n, 0) - left.get(n, 0)) for n in {**left, **right} if right.get(n, 0) != left.get(n, 0)], k)
                       for left, right, k in self.reactions]

    def _rate(self, rate):
        if callable(rate):
            if self.temperature is None:
                raise ValueError("these rates depend on the temperature, so give temperature=")
            rate = rate(self.temperature)
        return _positive_number(rate, "a rate", zero=True)

    def __repr__(self):
        return f"<{len(self.reactions)} reaction{'s' if len(self.reactions) > 1 else ''} of {', '.join(self.species)}>"

    def stoichiometry(self):
        """How much each reaction changes: a row for each kind of molecule and a column for each reaction.

        >>> ReactionNetwork({"2 H2 + O2 -> 2 H2O": 1}).stoichiometry()
        Matrix([[-2],
                [-1],
                [ 2]])
        """
        rows = [[0] * len(self._terms) for _ in self.species]
        for j, (_, changes, _) in enumerate(self._terms):
            for i, c in changes:
                rows[i][j] = c
        return Matrix(rows)

    def conserved(self):
        """Sums of amounts that no reaction changes, as a list of {name: factor}."""
        from ..linear_algebra.row_reduction import null_space
        out = []
        for v in null_space(self.stoichiometry().T).basis:
            values = [Num(c) for c in v]
            for n in range(1, 1000):                                            # as whole numbers
                if all(abs(n * c - round(n * c)) < Num("1e-20") for c in values):
                    values = [int(round(n * c)) for c in values]
                    break
            if all(c <= 0 for c in values):
                values = [-c for c in values]
            out.append({name: c for name, c in zip(self.species, values) if c})
        return out

    def deficiency(self):
        """Feinberg's number: the kinds of sides, minus the groups they form, minus the rank of the stoichiometry. If it's 0, no amounts can go up and down forever.

        >>> ReactionNetwork({"A <-> B": (1, 2), "B + C <-> D": (1, 1)}).deficiency()
        0
        """
        from ..linear_algebra.row_reduction import rank
        sides, links = [], []
        for left, right, _ in self.reactions:
            pair = []
            for side in (left, right):
                if side not in sides:
                    sides.append(side)
                pair.append(sides.index(side))
            links.append(pair)
        group = list(range(len(sides)))
        for a, b in links:
            x, y = group[a], group[b]
            group = [x if g == y else g for g in group]
        return len(sides) - len(set(group)) - rank(self.stoichiometry())

    # ----- amounts -----

    def _start(self, amounts):
        for name in amounts:
            if name not in self.species:
                raise ValueError(f"{name!r} isn't in these reactions")
        out = [_real(amounts.get(name, 0), "an amount") for name in self.species]
        if min(out) < 0:
            raise ValueError("amounts can't be below 0")
        return out

    def _change(self, y):
        out = [0] * len(self.species)
        for left, changes, k in self._terms:
            speed = k
            for i, c in left:
                speed = speed * (y[i] if c == 1 else y[i] ** c)
            for i, c in changes:
                out[i] = out[i] + c * speed
        return out

    def rates(self, amounts):
        """How fast each amount changes, as {name: change for each time}.

        >>> ReactionNetwork({"2 A -> B": 3}).rates({"A": 2})
        {'A': -24, 'B': 12}
        """
        return dict(zip(self.species, [Num(c) for c in self._change(self._start(amounts))]))

    def solve(self, amounts, time=None, precision=10):
        """How the amounts change from a start, as a `ReactionCourse`, or the amounts at one time.

        Parameters
        ----------
        amounts : dict
            {name: amount} at the time 0. Those left out are 0.
        time : number, optional
            Give only the amounts at this time, as a dict.
        precision : int, optional
            How many digits.
        """
        out = ReactionCourse(self, self._start(amounts), precision)
        return out if time is None else out(time)

    def equilibrium(self, amounts):
        """Where the amounts end, as {name: amount}.

        Raises
        ------
        ArithmeticError
            If they don't settle down, for example because they go up and down forever.
        """
        start = y = [float(c) for c in self._start(amounts)]
        n, size = len(y), max(map(max, [[1e-300], y]))
        moving = max(1e-300, max(abs(float(c)) for c in self._change(y)))
        h, t = 1e-3 * size / moving, 0.0
        quiet = 0
        for _ in range(5000):                                                   # steps of Euler's method from the other side, which get longer
            z, good = list(y), False
            for _ in range(12):
                F = [a - b - h * float(c) for a, b, c in zip(z, y, self._change(z))]
                J = self._jacobian(z)
                step = _solved([[float(i == j) - h * J[i][j] for j in range(n)] for i in range(n)], F)
                if step is None:
                    break
                z = [a - b for a, b in zip(z, step)]
                if max(map(abs, step)) < 1e-14 * max(size, max(map(abs, z))):
                    good = True
                    break
            if not good or min(z) < -1e-9 * max(map(abs, z)) or max(map(abs, z)) > 2 * max(size, max(y)) + 1e-300 and h * moving > size:
                h /= 4
                if h < 1e-300:
                    break
                continue
            z = [max(c, 0.0) for c in z]
            change = max(abs(a - b) for a, b in zip(z, y))
            t, y = t + h, z
            size = max(size, max(y))
            quiet = quiet + 1 if change < 1e-13 * size else 0
            if quiet > 12:
                return dict(zip(self.species, [_rounded(Num(c), 10, Num(size) / 1000) if c > 1e-12 * size else Num(0) for c in y]))
            if max(y) > 1e12 * max(1.0, max(start)):
                break
            h *= 2
        raise ArithmeticError("the amounts don't settle down")

    def _jacobian(self, y):
        n = len(self.species)
        out = [[0.0] * n for _ in range(n)]
        for left, changes, k in self._terms:
            for j, c in left:
                slope = float(k) * c * y[j] ** (c - 1)
                for i, d in left:
                    if i != j:
                        slope *= y[i] ** d
                for i, d in changes:
                    out[i][j] += d * slope
        return out

    def is_stable(self, amounts):
        """Does the network come back to these amounts after a small push, if nothing that is conserved changes?

        >>> brusselator = ReactionNetwork({"0 -> X": 1, "2 X + Y -> 3 X": 1, "X -> Y": 3, "X -> 0": 1})
        >>> brusselator.is_stable({"X": 1, "Y": 3})                             # it goes around forever instead
        False
        """
        from ..linear_algebra.eigen import eigenvalues
        y = [float(c) for c in self._start(amounts)]
        speed = max([abs(float(c)) for c in self._change(y)])
        size = max(float(k) * floats.prod([y[i] ** c for i, c in left]) for left, _, k in self._terms)
        if speed > 1e-6 * (size or 1.0):
            raise ValueError("the amounts still change there")
        J = self._jacobian(y)
        values = [v.real for v in eigenvalues(Matrix(J, fast=True))]
        top = max([abs(v) for v in values] + [Num("1e-300")])
        free = len(self.species) - len(self.conserved())
        return sorted(values)[:free] == [v for v in sorted(values)[:free] if v < -Num("1e-9") * top]

    # ----- one molecule at a time -----

    def simulate(self, counts, time, seed=None, steps=1_000_000):
        """One way it can go with few molecules, where each reaction happens by chance (Gillespie, 1977).

        Parameters
        ----------
        counts : dict
            {name: how many molecules} at the start.
        time : number
            When to stop.
        seed : int, optional
            The same seed gives the same way.
        steps : int, optional
            How many reactions at most.

        Returns
        -------
        list
            [(time, {name: count})] after each reaction, and at the end.

        Examples
        --------
        >>> decay = ReactionNetwork({"A -> B": 1}).simulate({"A": 1000}, 1, seed=1)
        >>> decay[0], 300 < decay[-1][1]["A"] < 440                                # about 1000/e = 368
        ((0, {'A': 1000, 'B': 0}), True)
        """
        y = [_count_of(counts.get(name, 0), "a count") for name in self.species]
        self._start(counts)
        end, random = float(_positive_number(time, "time")), _randomness(seed)
        terms = [(left, changes, float(k)) for left, changes, k in self._terms]
        t, out = 0.0, [(Num(0), dict(zip(self.species, y)))]
        for _ in range(steps):
            speeds = []
            for left, _, k in terms:                                           # k*n*(n - 1)... : the ways to choose the molecules, as for large numbers
                for i, c in left:
                    for j in range(c):
                        k *= max(y[i] - j, 0)
                speeds.append(k)
            total = sum(speeds)
            if not total:
                break
            t -= floats.log(1 - random.random()) / total
            if t > end:
                break
            pick = random.random() * total
            for speed, (_, changes, _) in zip(speeds, terms):
                pick -= speed
                if pick < 0:
                    break
            for i, c in changes:
                y[i] += c
            out.append((Num(t), dict(zip(self.species, y))))
        else:
            raise ArithmeticError(f"there were more than {steps} reactions. Give a shorter time or steps=")
        out.append((Num(end), dict(zip(self.species, y))))
        return out


class ReactionCourse:
    """How the amounts of a `ReactionNetwork` change with time. `ReactionNetwork.solve` makes it, and calling it with a time gives {name: amount}.

    Parameters
    ----------
    network : ReactionNetwork
        The reactions.
    start : list
        The amounts at the time 0, in the order of network.species.
    precision : int
        How many digits.

    See Also
    --------
    ReactionNetwork.solve : Makes it.

    Examples
    --------
    >>> course = ReactionNetwork({"A -> B": 1}).solve({"A": 1})
    >>> round(course(2)["A"], 8), round(course.half_life("A"), 8)                 # exp(-2) and ln(2)
    (0.13533528, 0.69314718)
    """

    def __init__(self, network, start, precision):
        from ..differential_equations.ode import solve_ode
        self.network, self.start, self.precision = network, start, _count_of(precision, "precision", 1)

        def change(t, *y):
            return Vector(*[Num(c) if isinstance(c, int) else c for c in network._change(y)])
        change._names = ["t", *network.species]                                 # solve_ode counts them
        self._solution = solve_ode(change, 0, list(start), precision=self.precision)

    def __repr__(self):
        return f"<the course of {self.network!r}>"

    def __call__(self, time):
        t = _real(time, "the time")
        found = self._solution(t)
        values = list(found) if isinstance(found, Vector) else [found]
        return dict(zip(self.network.species, [Num(v) for v in values]))

    def half_life(self, name):
        """When half of the amount at the start is left."""
        if name not in self.network.species:
            raise ValueError(f"{name!r} isn't in these reactions")
        k = self.network.species.index(name)
        goal = self.start[k] / 2
        speed = abs(Num(self.network._change(self.start)[k]))
        if not goal or not speed:
            raise ValueError(f"{name!r} doesn't go away from the start")
        low, high = Num(0), goal / speed
        for _ in range(60):
            if self(high)[name] < goal:
                break
            low, high = high, 2 * high
        else:
            raise ArithmeticError("it never gets down to a half")
        a, b = self(low)[name] - goal, self(high)[name] - goal
        for step in range(200):
            middle = (a * high - b * low) / (a - b) if step % 3 != 2 else (low + high) / 2
            c = self(middle)[name] - goal
            if abs(high - low) < Num(10) ** -self.precision * high or not c:
                break
            if c > 0:
                low, a = middle, c
            else:
                high, b = middle, c
        return _rounded(middle, self.precision)


def _solved(A, b):
    from ..molecular_quantum_chemistry.hartree_fock import _solved
    size = [max(map(abs, row)) or 1.0 for row in A]
    return _solved([[c / s for c in row] for row, s in zip(A, size)], [c / s for c, s in zip(b, size)])
