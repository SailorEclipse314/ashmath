"""Processes and engines: the heat and work of each step."""

from ..core.num import Num
from .equations import _with_units
from .potentials import UNITS, ThermodynamicPotential, _in_si
from .quantities import Quantity
from .unit_table import read

__all__ = ["ThermodynamicCycle"]

STEPS = {"T": "isothermal", "p": "isobaric", "V": "isochoric", "S": "adiabatic"}


class ThermodynamicCycle:
    """A gas that goes through some steps, such as the cycle of an engine.

    Parameters
    ----------
    gas : ThermodynamicPotential
        What goes through the steps, for example ideal_gas("1 mol", C_V="20.8 J/(mol K)").
    start : dict
        Two values of the first state, like ``{"T": "300 K", "V": "1 L"}``.
    *steps : tuple or str
        For each step the letter that stays the same, T, p, V or S, and one value at its end:
        ``("S", {"V": "0.1 L"})``. Only the letter, like ``"V"``, goes back to the start.

    Raises
    ------
    ValueError
        If there is no such state, or a step can't get back to the start.

    See Also
    --------
    ideal_gas, van_der_waals_gas : What to put through it.
    ThermodynamicPotential.state : A single state.

    Notes
    -----
    All steps are slow and without friction, so S stays the same if no heat goes in or out.

    .states has every state, and .heat and .work one number for each step. Heat is positive when it
    goes in, and work is positive when the gas does it. .names says what kind of step each one is.

    Examples
    --------
    An Otto cycle, as in a gasoline engine, with a tenth of the volume. Its efficiency is
    1 - 10**(-2/5):

    >>> air = ideal_gas("0.04 mol", C_V="20.8 J/(mol K)")
    >>> otto = ThermodynamicCycle(air, {"T": "300 K", "V": "1 L"},
    ...     ("S", {"V": "0.1 L"}), ("V", {"T": "2000 K"}), ("S", {"V": "1 L"}), "V")
    >>> f"{otto.efficiency:.3}, {otto.total_work:.4}"
    '0.602, 624.2 J'
    >>> [f"{q:.4}" for q in otto.heat]
    ['0 J', '1037 J', '0 J', '-413.3 J']
    >>> print(otto)
    adiabatic   T = 753.104 K, p = 2504660 Pa, V = 0.0001 m^3, heat 0 J, work -376.983 J
    isochoric   T = 2000 K, p = 6651570 Pa, V = 0.0001 m^3, heat 1037.42 J, work 0 J
    adiabatic   T = 796.703 K, p = 264966 Pa, V = 0.001 m^3, heat 0 J, work 1001.14 J
    isochoric   T = 300 K, p = 99773.6 Pa, V = 0.001 m^3, heat -413.257 J, work 0 J
    """

    def __init__(self, gas, start, *steps):
        if not isinstance(gas, ThermodynamicPotential):
            raise TypeError("the gas must be a ThermodynamicPotential, like ideal_gas()")
        self.gas, self.names, self.states = gas, [], [gas.state(**start)]
        self._letters = []
        self._units = isinstance(self.states[0].T, Quantity)
        amount = {gas.amount: self.states[0][gas.amount]} if gas.amount else {}
        for k, step in enumerate(steps):
            letter, end = (step, None) if isinstance(step, str) else step
            if letter not in STEPS:
                raise ValueError(f"what stays the same must be T, p, V or S, not {letter!r}")
            last, first = self.states[-1], self.states[0]
            if end is None:
                a, b = _in_si(letter, last[letter])[0], _in_si(letter, first[letter])[0]
                if abs(a - b) > (abs(a) + abs(b)) * Num("1e-20"):
                    raise ValueError(f"step {k + 1} can't go back to the start, because {letter} is "
                                     f"{last[letter]:.6} and was {first[letter]:.6} there")
                new = first
            else:
                if len(end) != 1 or letter in end:
                    raise ValueError(f"step {k + 1} needs one value at its end, and {letter} stays "
                                     "the same")
                new = self._state({letter: last[letter], **end, **amount}, last)
            self.names.append(STEPS[letter])
            self._letters.append(letter)
            self.states.append(new)

    def _state(self, known, near):
        try:
            state = self.gas.state(near=near if not set(known) & set(self.gas.variables[:2])
                                   else None, **known)
        except ValueError:
            state = self.gas.state(**known)
        if self._units and not isinstance(state.T, Quantity):
            state = self.gas.state(**{n: _with_units(x, read(UNITS[n])) if UNITS[n] else x
                                      for n, x in state.items()
                                      if n in ("T", "V", self.gas.amount)})
        return state

    def _each(self, rule):
        return [rule(letter, a, b) for letter, a, b in
                zip(self._letters, self.states, self.states[1:])]

    @property
    def heat(self):
        """The heat that goes in during each step."""
        def rule(letter, a, b):
            if letter == "S":
                return 0 * a.U
            if letter == "T":
                return _joules(a.T * (b.S - a.S))
            return b.U - a.U if letter == "V" else b.H - a.H
        return self._each(rule)

    @property
    def work(self):
        """The work that the gas does in each step."""
        def rule(letter, a, b):
            if letter == "V":
                return 0 * a.U
            if letter == "p":
                return _joules(a.p * (b.V - a.V))
            return a.U - b.U if letter == "S" else a.F - b.F
        return self._each(rule)

    @property
    def total_work(self):
        """The work of all steps together. It is negative for a refrigerator."""
        return sum(self.work[1:], self.work[0]) if self._letters else 0 * self.states[0].U

    @property
    def is_closed(self):
        """Does it end where it started?"""
        first, last = self.states[0], self.states[-1]
        return all(abs(first[n] - last[n]) <= abs(first[n]) * Num("1e-20") for n in "TV")

    def _heat_in(self):
        if not self.is_closed:
            raise ValueError("only a cycle that ends where it started has an efficiency")
        return sum((q for q in self.heat if q > 0), 0 * self.states[0].U)

    @property
    def efficiency(self):
        """The part of the heat put in that an engine turns into work."""
        heat, work = self._heat_in(), self.total_work
        if work <= 0:
            raise ValueError("this cycle needs work, so it is a refrigerator. Use .performance")
        return work / heat

    @property
    def performance(self):
        """The heat that a refrigerator takes out of the cold for each joule of work."""
        heat, work = self._heat_in(), self.total_work
        if work >= 0:
            raise ValueError("this cycle gives work, so it is an engine. Use .efficiency")
        return heat / -work

    def __str__(self):
        wide = max(map(len, self.names), default=0)
        return "\n".join(
            f"{name:{wide}}   T = {s.T:.6}, p = {s.p:.6}, V = {s.V:.6}, heat {q:.6}, work {w:.6}"
            for name, s, q, w in zip(self.names, self.states[1:], self.heat, self.work))

    def __repr__(self):
        return f"<{'cycle' if self.is_closed else 'process'}: {', '.join(self.names)}>"

    def curve(self, x="V", y="p", points=24):
        """Points along all steps, for a drawing.

        Parameters
        ----------
        x, y : str, optional
            What goes to the right and up, such as V and p, or S and T.
        points : int, optional
            How many for each step.

        Returns
        -------
        list of tuple
            The points (x, y) as plain numbers in SI units, to about 20 digits.

        Examples
        --------
        >>> cycle = ThermodynamicCycle(ideal_gas(R=1), {"T": 1, "V": 1}, ("T", {"V": 2}))
        >>> [(round(float(v), 3), round(float(p), 3)) for v, p in cycle.curve(points=2)]
        [(1.0, 1.0), (1.414, 0.707), (2.0, 0.5)]
        """
        def plain(state):
            return {n: _in_si(n, value)[0] for n, value in state.items()}
        digits = Num.precision
        states = [plain(s) for s in self.states]
        found = [(states[0][x], states[0][y])]
        try:
            Num.precision = 20
            for letter, a, b in zip(self._letters, states, states[1:]):
                along = "T" if letter == "V" else "V"
                more = {self.gas.amount: a[self.gas.amount]} if self.gas.amount else {}
                last = a
                for k in range(1, points):
                    here = a[along] * (b[along] / a[along]) ** (Num(k) / points)
                    last = self._state({letter: a[letter], along: here, **more}, last) \
                        if not self._units else self.gas.state(
                            **{letter: a[letter], along: here, **more})
                    found.append((last[x], last[y]))
                found.append((b[x], b[y]))
        finally:
            Num.precision = digits
        return found

    def diagram(self, x="V", y="p", **settings):
        """A drawing of the cycle.

        Parameters
        ----------
        x, y : str, optional
            What goes to the right and up. V and p by default, and S and T show the heat.
        **settings
            Passed on to Plot, such as title.

        Returns
        -------
        Plot
            The drawing. Show it with .show(), or add more to it.

        Examples
        --------
        >>> cycle = ThermodynamicCycle(ideal_gas(R=1), {"T": 1, "V": 1}, ("T", {"V": 2}),
        ...     ("V", {"T": 0.5}), ("T", {"V": 1}), "V")
        >>> cycle.diagram("S", "T").show()          # doctest: +SKIP
        """
        from ..plotting.plot import Plot
        curve = self.curve(x, y, points=48)
        corners = [(_in_si(x, s[x])[0], _in_si(y, s[y])[0]) for s in self.states]
        ranges = {}
        for name, values in (("x", [p[0] for p in curve]), ("y", [p[1] for p in curve])):
            low, high = min(values), max(values)
            edge = (high - low) / 6 or abs(high) / 2 or 1
            ranges[name] = low - edge, high + edge
        settings = {**ranges, "x_label": f"{x} ({UNITS[x]})", "y_label": f"{y} ({UNITS[y]})",
                    **settings} if self._units else {**ranges, "x_label": x, "y_label": y, **settings}
        p = Plot(**settings)
        p.points(curve, line=True, size=1, width=3, label="steps")
        p.points(corners[:-1] if self.is_closed else corners, label="states")
        return p


def _joules(q):
    return q.to("J") if isinstance(q, Quantity) else q
