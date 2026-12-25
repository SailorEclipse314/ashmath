"""Everything that follows from one thermodynamic potential, such as F(T, V)."""

from ..calculus.antiderivatives import antiderivative
from ..calculus.derivatives import _Unprintable, partial
from ..constants import physical
from ..core.expressions import (
    Expr, _as_expr, _call, _CantWrite, _evaluate, _Formula, _K, _simplify, _text, _trace, _var_names)
from ..core.functions import exp, ln
from ..core.num import Num
from ..core.precision import _log10_size
from ..variations.euler_lagrange import _shortest
from . import formulas
from .equations import _with_units
from .quantities import Quantity, _more_digits, kind_of
from .unit_table import dimension, read

__all__ = ["ThermodynamicPotential", "ThermodynamicState", "ideal_gas", "van_der_waals_gas"]

UNITS = {"T": "K", "p": "Pa", "V": "m^3", "S": "J/K", "U": "J", "H": "J", "F": "J", "G": "J",
         "mu": "J/mol", "n": "mol", "N": ""}
_NATURAL = {"U": ("S", "V"), "H": ("S", "p"), "F": ("T", "V"), "G": ("T", "p"), "S": ("U", "V")}
_POSITIVE = ("T", "p", "V")


def _combined(rule, names, *parts):
    """rule(*values of the parts) as a function of these variables, as a formula if possible."""
    def f(*x):
        return rule(*(part(*x) for part in parts))
    f._names = list(names)
    tree, _ = _trace(f)
    if tree is None:
        g = _Unprintable(f, "the potential", "combination", _trace.why)
        g._names = list(names)
        return g
    ways = [_simplify(tree)]
    try:
        ways.append(_shortest(tree, len(names), names))
    except (_CantWrite, ArithmeticError, ValueError, TypeError):
        pass
    return _Formula(min(ways, key=lambda way: len(_text(way, names)[0])), names)


class ThermodynamicState(dict):
    """The state of something in equilibrium: its temperature, pressure, volume and so on.

    It is a dict with the letters T, p, V, S, U, H, F and G, and state.T is short for state["T"].
    ThermodynamicPotential.state makes them.

    Parameters
    ----------
    values : dict
        Each letter with its value.

    See Also
    --------
    ThermodynamicPotential : Works out states.

    Examples
    --------
    >>> state = ideal_gas("1 mol").state(T="300 K", p="1 bar")
    >>> f"{state.V.to('L'):.5}"
    '24.943 L'
    >>> state["T"]
    Quantity('300 K')
    """

    def __init__(self, values):
        super().__init__(values)

    def __getattr__(self, letter):
        try:
            return self[letter]
        except KeyError:
            raise AttributeError(f"the state has no {letter}, only {', '.join(self)}") from None

    def __repr__(self):
        return f"<state: {', '.join(f'{letter} = {value:.6}' for letter, value in self.items())}>"


class ThermodynamicPotential:
    """A potential as a function of its own variables, from which everything else follows.

    Parameters
    ----------
    f : function
        The potential. The names of its variables say which one it is: the internal energy U of
        ``S, V``, the enthalpy H of ``S, p``, the free energy F of ``T, V``, the Gibbs energy G of
        ``T, p``, or the entropy S of ``U, V``. The amount can be a third variable: n in moles, or N
        as a number of molecules.

    Raises
    ------
    ValueError
        If the variables are not one of these pairs.

    See Also
    --------
    ideal_gas, van_der_waals_gas : Ready-made ones.
    ThermodynamicCycle : Heat and work of a process or an engine.
    physics_equations : The equations of the topic "potentials".

    Notes
    -----
    .T, .p, .V, .S, .U, .H, .F and .G are functions of the potential's own variables, and print as
    formulas. So are .C_V, .C_p, .expansion, .compressibility, .joule_thomson and the like. With an
    amount as the third variable there is also .mu, the chemical potential.

    Numbers are in SI units: K, Pa, m^3, J and J/K, for the whole amount and not for each mole. Any
    other system of units that fits together works as well.

    Examples
    --------
    The energy of radiation in a box, with a constant a, gives its pressure and entropy:

    >>> light = ThermodynamicPotential(lambda T, V: -T**4*V/3)
    >>> light.p
    lambda T, V: T**4/3
    >>> light.S
    lambda T, V: 4*T**3*V/3
    >>> light.U
    lambda T, V: T**4*V

    Any derivative, such as that of V by T while p stays the same:

    >>> gas = ideal_gas(R=1)
    >>> gas.derivative("V", "T", constant="p")
    lambda T, V: V/T
    >>> gas.derivative("T", "V", constant="S")
    lambda T, V: -2*T/(3*V)

    A state from any two of its values:

    >>> ideal_gas("1 mol").state(T="300 K", V="25 L").p
    Quantity('99773.55141783888 Pa')
    """

    def __init__(self, f):
        if isinstance(f, ThermodynamicPotential) or not callable(f):
            raise TypeError("a potential must be a function, like lambda T, V: ...")
        names = _var_names(f)
        self.kind = next((k for k, pair in _NATURAL.items() if set(pair) == set(names[:2])), None)
        self.amount = names[2] if len(names) == 3 else None
        if self.kind is None or len(names) > 3 or self.amount not in (None, "n", "N"):
            raise ValueError("the variables must be S, V for the internal energy, S, p for the "
                             "enthalpy, T, V for the free energy, T, p for the Gibbs energy, or "
                             f"U, V for the entropy, and then n or N. Not {', '.join(names)}")
        self.variables = tuple(names)
        self._functions = self._all(_combined(lambda y: y, names, f))
        self._slopes = {}

    @classmethod
    def from_equation_of_state(cls, p, C_V):
        """The free energy F(T, V) from the pressure, which is all that is known of many gases.

        Parameters
        ----------
        p : function
            The pressure, as a function of ``T, V``.
        C_V : function or number
            The heat capacity at constant volume when it is very thin, as a function of T or a
            number.

        Returns
        -------
        ThermodynamicPotential
            Its free energy. The entropy is only right up to a constant.

        Raises
        ------
        ValueError
            If p isn't a sum of products like f(T)*g(V), or no formula is found for its integral.

        Examples
        --------
        The Redlich-Kwong equation, with numbers that keep it short:

        >>> gas = ThermodynamicPotential.from_equation_of_state(
        ...     lambda T, V: T/(V - 1) - 5/(sqrt(T)*V*(V + 1)), C_V=1.5)
        >>> gas.p(2, 3)
        Num('0.7053721745056051981663148491229795669646516926298')
        >>> f"{gas.critical_point().T:.5}"
        '1.0089'
        """
        names = _var_names(p)
        if set(names) != {"T", "V"}:
            raise ValueError(f"the pressure must be a function of T, V, not {', '.join(names)}")
        tree, _ = _trace(p)
        if tree is None:
            raise ValueError(f"the pressure can't be written as a formula: {_trace.why}")
        t, v = names.index("T"), names.index("V")
        total = _K(0)
        for with_t, with_v in _products(tree, t, v):
            area = antiderivative(_Formula(_evaluate(with_v, [Expr("x", 0)] * 2, {}), ["V"]))
            total = total + with_t * _evaluate(area.tree, [Expr("x", v)], {})
        if not callable(C_V):
            c = Num(C_V)
            energy, entropy = (lambda T: c * T), (lambda T: c * ln(T))
        else:
            energy, entropy = antiderivative(C_V), antiderivative(lambda T: C_V(T) / T)
        work = _Formula(_simplify(total), names)
        return cls(lambda T, V: energy(T) - T * entropy(T) - work(*(T, V)[::1 if t == 0 else -1]))

    def _all(self, f):
        names = self.variables
        own = {v: _Formula(Expr("x", k), names) for k, v in enumerate(names)}

        def make(rule, *letters):
            return _combined(rule, names, *(own[letter] for letter in letters))
        own[self.kind] = f
        slope = {v: partial(f, v) for v in names}
        own.update({f"d{v}": slope[v] for v in names})
        if self.kind == "S":
            own["T"] = make(lambda a: 1 / a, "dU")
            own["p"] = make(lambda a, b: b / a, "dU", "dV")
        elif "S" in names:
            own["T"] = slope["S"]
        else:
            own["S"] = make(lambda a: -a, "dT")
        if self.kind in "UF":
            own["p"] = make(lambda a: -a, "dV")
        elif self.kind in "HG":
            own["V"] = slope["p"]
        if self.kind == "H":
            own["U"] = make(lambda h, p, v: h - p * v, "H", "p", "V")
        elif self.kind == "F":
            own["U"] = make(lambda f, t, s: f + t * s, "F", "T", "S")
        elif self.kind == "G":
            own["U"] = make(lambda g, t, s, p, v: g + t * s - p * v, "G", "T", "S", "p", "V")
        for letter, rule, needs in (
                ("H", lambda u, p, v: u + p * v, "UpV"), ("F", lambda u, t, s: u - t * s, "UTS"),
                ("G", lambda u, t, s, p, v: u - t * s + p * v, "UTSpV")):
            if letter not in own:
                own[letter] = make(rule, *needs)
        if self.amount:
            own["mu"] = slope[self.amount] if self.kind != "S" else \
                make(lambda a, b: -b / a, "dU", f"d{self.amount}")
        order = ["T", "p", "V", "S", "U", "H", "F", "G", "mu", self.amount]
        return {letter: own[letter] for letter in order if letter in own}

    def __repr__(self):
        return f"<{self.kind}({', '.join(self.variables)}) = " + (
            f"{self._functions[self.kind].text}>" if isinstance(
                self._functions[self.kind], _Formula) else "...>")

    # ---- functions ----

    def __getitem__(self, letter):
        if letter not in self._functions:
            raise ValueError(f"there is no {letter!r} here, only {', '.join(self._functions)}")
        return self._functions[letter]

    @property
    def T(self):
        """The temperature, as a function of the potential's own variables."""
        return self["T"]

    @property
    def p(self):
        """The pressure, which is the equation of state if the variables are T and V."""
        return self["p"]

    @property
    def V(self):
        """The volume."""
        return self["V"]

    @property
    def S(self):
        """The entropy."""
        return self["S"]

    @property
    def U(self):
        """The internal energy."""
        return self["U"]

    @property
    def H(self):
        """The enthalpy, U + p*V."""
        return self["H"]

    @property
    def F(self):
        """The (Helmholtz) free energy, U - T*S."""
        return self["F"]

    @property
    def G(self):
        """The Gibbs energy, U - T*S + p*V."""
        return self["G"]

    @property
    def mu(self):
        """The chemical potential. It needs the amount, n or N, as the third variable."""
        if self.amount is None:
            raise ValueError("the chemical potential needs the amount n or N as a third variable of "
                             "the potential")
        return self["mu"]

    def derivative(self, y, x, constant):
        """How y changes with x while something else stays the same.

        Parameters
        ----------
        y, x, constant : str
            Any of the letters T, p, V, S, U, H, F and G. The amount stays the same too.

        Returns
        -------
        function
            The partial derivative of y by x, as a function of the potential's own variables.

        Raises
        ------
        ValueError
            If a letter doesn't exist, or x and constant are the same.

        Examples
        --------
        One of Maxwell's relations. The derivative of S by V at constant T is that of p by T at
        constant V:

        >>> gas = van_der_waals_gas(a=3, b=1, R=1)
        >>> gas.derivative("S", "V", constant="T")
        lambda T, V: 1/(V - 1)
        >>> gas.derivative("p", "T", constant="V")
        lambda T, V: 1/(V - 1)
        """
        if x == constant:
            raise ValueError(f"{x} can't change and stay the same")
        key = y, x, constant
        if key not in self._slopes:
            by = [partial(self[letter], k) for letter in key for k in (0, 1)]
            self._slopes[key] = _combined(
                lambda ya, yb, xa, xb, za, zb: (ya * zb - yb * za) / (xa * zb - xb * za),
                self.variables, *by)
        return self._slopes[key]

    def _response(self, rule, y, x, constant, *letters):
        key = rule.__qualname__, y, x, constant
        if key not in self._slopes:
            slope = self.derivative(y, x, constant)
            self._slopes[key] = _combined(rule, self.variables, slope, *(self[n] for n in letters))
        return self._slopes[key]

    @property
    def C_V(self):
        """The heat capacity at constant volume, of the whole amount."""
        return self.derivative("U", "T", constant="V")

    @property
    def C_p(self):
        """The heat capacity at constant pressure, of the whole amount."""
        return self.derivative("H", "T", constant="p")

    @property
    def heat_capacity_ratio(self):
        """C_p/C_V."""
        if "gamma" not in self._slopes:
            self._slopes["gamma"] = _combined(lambda a, b: a / b, self.variables, self.C_p, self.C_V)
        return self._slopes["gamma"]

    @property
    def expansion(self):
        """The coefficient of volume expansion, (dV/dT)/V at constant pressure."""
        return self._response(lambda slope, v: slope / v, "V", "T", "p", "V")

    @property
    def compressibility(self):
        """How much it can be squeezed at constant temperature, -(dV/dp)/V."""
        return self._response(lambda slope, v: -slope / v, "V", "p", "T", "V")

    @property
    def adiabatic_compressibility(self):
        """How much it can be squeezed if no heat gets out, -(dV/dp)/V at constant entropy."""
        return self._response(lambda slope, v: -slope / v, "V", "p", "S", "V")

    @property
    def joule_thomson(self):
        """The Joule-Thomson coefficient, dT/dp at constant enthalpy. Where it is positive, a gas
        gets colder when it goes through a valve."""
        return self.derivative("T", "p", constant="H")

    # ---- other potentials ----

    def to(self, kind):
        """The same thing, described by another potential.

        Parameters
        ----------
        kind : str
            "U", "H", "F", "G" or "S", for the internal energy U(S, V), the enthalpy H(S, p), the
            free energy F(T, V), the Gibbs energy G(T, p) or the entropy S(U, V).

        Returns
        -------
        ThermodynamicPotential
            The other potential, as a formula. This is a Legendre transform.

        Raises
        ------
        ValueError
            If there is no simple formula for it. .state still works then, with numbers.

        Examples
        --------
        >>> gas = ideal_gas(R=1)
        >>> gas.to("U")
        <U(S, V) = 1.5*exp(2*(S - ln(V))/3)>
        >>> gas.to("G").V
        lambda T, p: T/p
        """
        if kind not in _NATURAL:
            raise ValueError(f"the potentials are U, H, F, G and S, not {kind!r}")
        if kind == self.kind:
            return self
        old, new = self.variables[:2], _NATURAL[kind]
        found = {v: Expr("x", new.index(v)) for v in old if v in new}
        if self.amount:
            found[self.amount] = Expr("x", 2)
        try:
            lost = [v for v in old if v not in found]
            if len(lost) == 1:
                v, = (v for v in new if v not in old)
                found[lost[0]] = self._turned(self[v].tree, self.variables, lost[0], v, new, found)
            else:
                self._turn_both(lost, new, found)
            known = [found[v] for v in self.variables]
            names = [*new, *self.variables[2:]]
            tree = _simplify(_evaluate(self[kind].tree, known, {}))
            ways = [tree, _simplify(_with_split_logs(tree))]
            shortest = min(ways, key=lambda way: len(_text(way, names)[0]))
            return ThermodynamicPotential(_Formula(shortest, names))
        except (ValueError, KeyError, _CantWrite, ArithmeticError):
            raise ValueError(f"found no formula for {kind}({', '.join(new)}). "
                             ".state(...) works with numbers instead") from None

    def _turned(self, tree, letters, lost, v, new, found):
        """The variable lost as an Expr, from v = tree. All others in the tree must be found."""
        others = {name: e for name, e in found.items() if name != lost}
        goal = ("name", "_new")
        split = _simplify(_with_split_logs(tree))
        for way, y in ((tree, goal), (split, goal), (_log_of(split), ("call", "ln", goal))):
            plain = _plain_tree(_simplify(_with_split_logs(way)) if y != goal else way, letters)
            if formulas.names(plain).count(lost) != 1:
                continue
            for back in formulas.turn_around(plain, lost, y):
                x = _as_formula(back, {**others, "_new": Expr("x", new.index(v))})
                if self._undoes(x, plain, lost, v, new, others, y != goal):
                    return x
        raise ValueError

    def _turn_both(self, lost, new, found):
        """The same if neither of the two is known: turn one equation around, and put that into the
        other."""
        for v, w in (new, new[::-1]):
            for a, b in (lost, lost[::-1]):
                try:
                    unknown = {**found, b: Expr("x", 3)}
                    x = self._turned(self[v].tree, self.variables, a, v, new, unknown)
                    tree = _evaluate(self[w].tree, [{**unknown, a: x}[n] for n in self.variables],
                                     {})
                    known = {new[0]: Expr("x", 0), new[1]: Expr("x", 1), "_amount": Expr("x", 2)}
                    found[b] = self._turned(tree, [*new, "_amount", b], b, w, new, known)
                    found[a] = _evaluate(x, [*known.values(), found[b]], {})
                    return
                except (ValueError, KeyError, _CantWrite, ArithmeticError):
                    continue
        raise ValueError

    def _undoes(self, x, tree, lost, v, new, found, is_log):
        """Does x give a possible value, that belongs to v?"""
        for some in ("0.7", "1.9", "3.1"):
            at = [Num(some), Num(some) + 1, Num(1), Num(some) + 2]
            try:
                values = {name: Num(_evaluate(e, at, {})) for name, e in found.items()}
                values[lost] = Num(_evaluate(x, at, {}))
                back = formulas.value(tree, values)
                back = exp(back) if is_log else back
            except (ValueError, ArithmeticError):
                continue
            if values[lost].is_real() and (values[lost] > 0 or lost not in _POSITIVE) and \
                    abs(back - at[new.index(v)]) < Num("1e-20"):
                return True
        return False

    # ---- states ----

    def state(self, near=None, **known):
        """The state with these values.

        Parameters
        ----------
        near : dict, optional
            A state close to the one you want. It helps if none is found, or if there are several.
        **known : str, Quantity, PhysicalConstant or number
            Any two of T, p, V, S, U, H, F and G, and the amount if it is one of the variables.
            Plain numbers are in SI units.

        Returns
        -------
        ThermodynamicState
            All of its values. They have units if one of yours has a unit, or else are plain
            numbers.

        Raises
        ------
        ValueError
            If there is no such state, or you give too few or too many values.

        Notes
        -----
        If several states fit, such as a liquid and a gas with the same pressure and temperature, you
        get the stable one, with the lowest Gibbs energy.

        Examples
        --------
        >>> gas = ideal_gas("1 mol")
        >>> before = gas.state(T="300 K", V="25 L")
        >>> after = gas.state(S=before.S, V="5 L")           # squeezed quickly
        >>> f"{after.T:.5}"
        '877.21 K'
        """
        numbers, units = {}, False
        for letter, given in known.items():
            self[letter]
            numbers[letter], has_unit = _in_si(letter, given)
            units = units or has_unit
        amount = ()
        if self.amount:
            if self.amount not in numbers:
                raise ValueError(f"also give the amount {self.amount}")
            amount = (numbers.pop(self.amount),)
        if len(numbers) != 2:
            raise ValueError("give two of T, p, V, S, U, H, F and G")
        if any(letter in _POSITIVE and value <= 0 for letter, value in numbers.items()):
            raise ValueError("T, p and V must be positive")
        if near is not None:
            near = [_in_si(v, near[v])[0] for v in self.variables[:2]]
        at = self._find(numbers, amount, near)
        if at is None:
            raise ValueError(f"found no state with {' and '.join(numbers)} like this")
        return self._state(at, amount, units, numbers)

    def _state(self, at, amount, units, numbers=()):
        values = {letter: f(*at, *amount) for letter, f in self._functions.items()}
        values.update(numbers)                            # as given, without rounding
        if units:
            values = {letter: _with_units(x, read(UNITS[letter] if letter != "mu" or
                                                  self.amount == "n" else "J"))
                      if UNITS[letter] else x for letter, x in values.items()}
        return ThermodynamicState(values)

    def _value(self, letter, at, amount):
        """The value of a letter there, or None if it isn't a real number."""
        try:
            x = Num(self._functions[letter](*at, *amount))
        except (ValueError, ArithmeticError):
            return None
        return x if x.is_real() else None

    def _find(self, numbers, amount, near=None):
        """The variables of the state with these two values, or None."""
        pair = self.variables[:2]
        if all(v in numbers for v in pair):
            at = [numbers[v] for v in pair]
            return at if self._value(self.kind, at, amount) is not None else None
        if not any(v in numbers for v in pair) or near is not None:
            return self._find_both(numbers, amount, near)
        k = 0 if pair[1] in numbers else 1                # which of the two is unknown
        fixed = numbers[pair[1 - k]]
        (letter, goal), = ((n, x) for n, x in numbers.items() if n != pair[1 - k])

        def place(x):
            return [x, fixed] if k == 0 else [fixed, x]

        def gap(x):
            y = self._value(letter, place(x), amount)
            return None if y is None else y - goal

        def noise(x):
            return abs(goal) * Num(10) ** (8 - Num.precision)
        low = Num(0) if pair[k] in _POSITIVE else None
        found = []
        for x in formulas._searched(gap, noise, low, None):
            y = gap(x)
            if y is not None and abs(y) <= abs(goal) * Num(10) ** (-Num.precision // 3) + \
                    Num(10) ** (-Num.precision // 2):
                found.append(place(x))
        return self._best(found, amount)

    def _best(self, places, amount):
        """The stable one of some states."""
        good = [at for at in places if self._is_possible(at, amount)]
        if len(good) > 1:
            stable = [at for at in good if self._is_stable(at, amount)] or good
            good = [min(stable, key=lambda at: self._value("G", at, amount))]
        return good[0] if good else None

    def _is_possible(self, at, amount):
        T, V = (self._value(letter, at, amount) for letter in "TV")
        return T is not None and V is not None and T > 0 and V > 0 \
            and self._value("G", at, amount) is not None

    def _is_stable(self, at, amount):
        """Does the pressure go down when it gets larger, and the temperature up with heat?"""
        try:
            return self.derivative("p", "V", "T")(*at, *amount) < 0 \
                and self.C_V(*at, *amount) > 0
        except (ValueError, ArithmeticError):
            return False

    def _find_both(self, numbers, amount, near):
        """The same if none of the variables is known, with Newton's method."""
        (a, x), (b, y) = numbers.items()

        def gaps(at):
            found = self._value(a, at, amount), self._value(b, at, amount)
            return None if None in found or not self._is_possible(at, amount) else \
                (found[0] - x, found[1] - y)

        slopes = [[partial(self[letter], k) for k in (0, 1)] for letter in (a, b)]
        logs = [v in _POSITIVE for v in self.variables[:2]]
        found = _newton_from(gaps, lambda at: [[s(*at, *amount) for s in row] for row in slopes],
                             logs, (x, y), [near] if near else None)
        return self._best(found, amount)

    # ---- liquid and gas ----

    def _need_volume(self, what):
        if self.kind != "F":
            raise ValueError(f"{what} needs the free energy F(T, V)")
        if self.amount:
            raise ValueError(f"{what} needs a fixed amount, without {self.amount} as a variable")

    def critical_point(self):
        """The highest temperature at which there is a liquid and a gas.

        Returns
        -------
        ThermodynamicState
            The state there, in plain SI numbers.

        Raises
        ------
        ValueError
            If there is none, as for an ideal gas, or if this isn't a free energy F(T, V).

        Examples
        --------
        >>> water = van_der_waals_gas("0.5537 Pa m^6/mol^2", "30.49 cm^3/mol")
        >>> f"{water.critical_point().T:.4}"
        '647.2'
        """
        self._need_volume("the critical point")
        names = self.variables
        k = names.index("V")
        flat = [_combined(lambda y, push, *x: y / push, names,       # both 0 there, without units
                          lambda *x, f=partial(self.p, *["V"] * power), power=power:
                          f(*x) * x[k] ** power,
                          lambda *x, f=partial(self.p, "T"): f(*x) * x[1 - k])
                for power in (1, 2)]
        slopes = [[partial(f, j) for j in (0, 1)] for f in flat]

        def gaps(at):
            if not self._is_possible(at, ()):
                return None
            try:
                found = [f(*at) for f in flat]
            except (ValueError, ArithmeticError):
                return None
            return found if all(x.is_real() for x in found) else None
        found = _newton_from(gaps, lambda at: [[s(*at) for s in row] for row in slopes],
                             (True, True), (1, 1))
        found = [at for at in found if self._value("p", at, ()) > 0]
        if not found:
            raise ValueError("found no critical point")
        return self._state(max(found, key=lambda at: at[1 - k]), (), False)

    def coexistence(self, T):
        """The liquid and the gas that are in balance at one temperature.

        Parameters
        ----------
        T : str, Quantity or number
            The temperature, in K if it is a plain number.

        Returns
        -------
        tuple of ThermodynamicState
            The liquid and the gas. They have the same T, p and G. The heat that boils the liquid is
            the difference of their H.

        Raises
        ------
        ValueError
            If there is no liquid at this temperature.

        Examples
        --------
        >>> gas = van_der_waals_gas(a=3, b=1, R=1)
        >>> liquid, vapor = gas.coexistence(0.8)
        >>> f"{liquid.V:.6}, {vapor.V:.6}, {liquid.p:.6}, {vapor.p:.6}"
        '1.81021, 7.04653, 0.0718887, 0.0718887'
        """
        self._need_volume("the balance of liquid and gas")
        T, units = _in_si("T", T)
        if T <= 0:
            raise ValueError("T must be positive")
        if self.variables[0] == "V":
            return ThermodynamicPotential(_swapped(self["F"])).coexistence(Quantity(T, "K") if units else T)
        slope = partial(self.p, "V")
        digits = Num.precision

        def real(f):
            def g(V):
                try:
                    y = f(V) if self._is_possible([T, V], ()) else None
                except (ValueError, ArithmeticError):
                    return None
                return y if y is not None and y.is_real() else None
            return g

        def nothing(x):
            return Num(0)
        turns = sorted(formulas._searched(real(lambda V: slope(T, V)), nothing, Num(0), None))
        if len(turns) < 2:
            raise ValueError("there is no liquid that is in balance with its gas at this "
                             "temperature")
        first, last = turns[0], turns[-1]
        lowest = next((k for k in range(1, 400) if real(self._at(T, "p"))(
            first * Num("0.98") ** k) is None), 400)
        small = first * Num("0.98") ** (lowest - 1)

        def volumes(p):
            """Of the liquid and of the gas with this pressure."""
            over = real(lambda V: self["p"](T, V) - p)
            a, b = small, first
            if over(a) < 0:                               # p is nearer to the wall than that
                a = formulas._edge(over, small, small * Num("0.98"))[0]
            large = last
            while over(large) > 0:
                large *= 4
            return formulas._between(over, a, b), formulas._between(over, last, large)

        def tilt(p):
            liquid, gas = volumes(p)
            return self["G"](T, liquid) - self["G"](T, gas)
        try:
            Num.precision = 25
            top = self["p"](T, last)
            bottom = max(self["p"](T, first), top * Num("1e-40"))
            a, b = ln(bottom), ln(top)                    # tilt is positive at a, negative at b
            for _ in range(60):
                middle = (a + b) / 2
                if tilt(exp(middle)) > 0:
                    a = middle
                else:
                    b = middle
                if b - a < Num("1e-10"):
                    break
            at = volumes(exp((a + b) / 2))

            def gaps(at):
                p, q = (self._value("p", [T, V], ()) for V in at)
                g, h = (self._value("G", [T, V], ()) for V in at)
                return None if None in (p, q, g, h) else (p - q, g - h)

            def steps(at):
                down = [slope(T, V) for V in at]
                return [[down[0], -down[1]], [at[0] * down[0], -at[1] * down[1]]]
            pressure = self["p"](T, at[1])
            goal = pressure, abs(self["G"](T, at[1])) + pressure * at[1]
            Num.precision = digits + 20 + max(0, -2 * _log10_size(pressure / self["p"](T, last)))
            found = _newton(gaps, steps, (True, True), list(at), lambda gap: max(
                abs(g) / size for g, size in zip(gap, goal)), Num(10) ** (-digits - 3))
        finally:
            Num.precision = digits
        if found is None:
            raise ValueError("found no balance of liquid and gas at this temperature")
        found = [V + 0 for V in found]
        with _more_digits():
            pressure = self["p"](T, found[1])
        return tuple(self._state([T, V], (), units, {"T": T, "p": pressure + 0}) for V in found)

    def _at(self, T, letter):
        return lambda V: self[letter](T, V)


def _swapped(f):
    """F(V, T) as F(T, V)."""
    def g(T, V):
        return f(V, T)
    return g


def _products(tree, t, v):
    """A formula in two variables as a sum of products of one variable each: pairs of Exprs."""
    def variables(e):
        return {e.args[0]} if e.op == "x" else set().union(
            *(variables(a) for a in e.args if isinstance(a, Expr)))

    def split(e):
        used = variables(e)
        if v not in used:
            return [(e, _K(1))]
        if t not in used:
            return [(_K(1), e)]
        if e.op == "neg":
            return [(-a, b) for a, b in split(e.args[0])]
        if e.op in ("+", "-"):
            a, b = e.args
            return split(a) + split(b if e.op == "+" else -b)
        if e.op == "*":
            return [(a * c, b * d) for a, b in split(e.args[0]) for c, d in split(e.args[1])]
        if e.op == "/":
            below = split(e.args[1])
            if len(below) == 1:
                (c, d), = below
                return [(a / c, b / d) for a, b in split(e.args[0])]
        if e.op == "**" and not variables(e.args[1]) or e.op == "f" and e.args[0] == "sqrt":
            inside = split(e.args[0] if e.op == "**" else e.args[1])
            if len(inside) == 1:
                return [tuple(part ** e.args[1] if e.op == "**" else _call("sqrt", part)
                              for part in inside[0])]
        raise ValueError("the pressure must be a sum of products like f(T)*g(V)")
    return split(tree)


def _plain_tree(t, names):
    """An Expr as a tree of formulas.py."""
    if t.op == "x":
        return ("name", names[t.args[0]])
    if t.op == "c":
        return ("number", t.args[0])
    if t.op == "pi":
        return formulas.PI
    parts = [_plain_tree(a, names) if isinstance(a, Expr) else a for a in t.args]
    if t.op == "f" and parts[0] in formulas.FUNCTIONS:
        return ("call", *parts)
    if t.op in ("neg", "root", "+", "-", "*", "/", "**"):
        return (t.op, *parts)
    raise ValueError


def _with_split_logs(t):
    """ln(x*y) as ln(x) + ln(y) and so on, for positive x and y."""
    if not any(isinstance(a, Expr) for a in t.args):
        return t
    parts = [_with_split_logs(a) if isinstance(a, Expr) else a for a in t.args]
    if t.op == "f":
        inside = _simplify(parts[1])
        return _log_of(inside) if parts[0] == "ln" else \
            _exp_of(inside) if parts[0] == "exp" else _call(parts[0], inside)
    if t.op == "neg":
        return -parts[0]
    if t.op == "root":
        return Expr("root", *parts)
    a, b = parts
    return a + b if t.op == "+" else a - b if t.op == "-" else a * b if t.op == "*" else \
        a / b if t.op == "/" else a ** b


def _exp_of(t):
    """exp(x + 2*ln(y)) as exp(x)*y**2."""
    if t.op in "+-" and len(t.args) == 2:
        a, b = map(_exp_of, t.args)
        return a * b if t.op == "+" else a / b
    if t.op == "neg":
        return 1 / _exp_of(t.args[0])
    if t.op == "f" and t.args[0] == "ln":
        return t.args[1]
    if t.op == "*" and t.args[0].op == "c" and t.args[0].args[0].is_integer() \
            and t.args[1].op == "f" and t.args[1].args[0] == "ln":
        return t.args[1].args[1] ** t.args[0]
    return _call("exp", t)


def _log_of(t):
    if t.op in ("*", "/"):
        a, b = map(_log_of, t.args)
        return a + b if t.op == "*" else a - b
    if t.op == "**" and t.args[1].op == "c":
        return t.args[1] * _log_of(t.args[0])
    if t.op == "f" and t.args[0] in ("sqrt", "exp"):
        return _log_of(t.args[1]) / 2 if t.args[0] == "sqrt" else t.args[1]
    if t.op == "root":
        return _log_of(t.args[0]) / t.args[1]
    return _call("ln", t)


def _as_formula(tree, names):
    """A tree of formulas.py as an Expr, with these Exprs for its names."""
    kind = tree[0]
    if kind == "number":
        return _as_expr(tree[1])
    if kind == "name":
        return names[tree[1]] if tree[1] in names else Expr("pi")
    parts = [_as_formula(part, names) for part in tree[1:] if isinstance(part, tuple)]
    if kind == "call":
        return _call(tree[1], parts[0])
    if kind == "root":
        return Expr("root", parts[0], tree[2])
    if kind == "neg":
        return -parts[0]
    a, b = parts
    return a + b if kind == "+" else a - b if kind == "-" else a * b if kind == "*" else \
        a / b if kind == "/" else a ** b


def _in_si(letter, given):
    """(Num in SI units, does it have a unit?)"""
    if isinstance(given, str):
        try:
            given = Num(given)
        except ValueError:
            given = Quantity(given)
    elif isinstance(given, physical.PhysicalConstant):
        given = Quantity(given)
    if not isinstance(given, Quantity):
        value, unit = Num(given), False
    else:
        wanted = read(UNITS[letter])
        if dimension(given._units) != dimension(wanted):
            raise ValueError(f"{letter} must be in {UNITS[letter] or 'plain numbers'}, not "
                             f"{given.unit or 'a plain number'}, which is for "
                             f"{kind_of(given._units)}")
        with _more_digits():
            value = given._in_si()
        value, unit = value + 0, True
    if not value.is_real():
        raise TypeError(f"{letter} must be a real number")
    return value, unit


def _si(given, unit):
    """What someone gave for an input with this unit, as a Num in it."""
    if isinstance(given, str):
        try:
            return Num(given)
        except ValueError:
            pass
    if isinstance(given, (str, physical.PhysicalConstant)):
        given = Quantity(given)
    return given.to(unit).value if isinstance(given, Quantity) else Num(given)


def _newton_from(gaps, slopes, logs, goal, starts=None):
    """Places where both gaps are 0. slopes gives their 2 x 2 derivatives, and logs says which of the
    two unknowns are always positive, so that steps are taken in their logarithm."""
    size = [abs(g) or Num(1) for g in goal]
    if starts is None:
        ways = [[Num(10) ** (Num(k) / 2) for k in range(-14, 15)] if positive else
                [s * Num(10) ** k for k in range(-3, 7) for s in (-1, 1)] + [Num(0)]
                for positive in logs]
        starts = [[x, y] for x in ways[0] for y in ways[1]]
    digits = Num.precision

    def miss(gap):
        return max(abs(g) / s for g, s in zip(gap, size))
    try:
        Num.precision = 20
        places = [(miss(gap), k, at) for k, at in enumerate(starts) for gap in [gaps(at)] if gap]
        found = []
        for _, _, at in sorted(places)[:12]:
            Num.precision = 20
            at = _newton(gaps, slopes, logs, at, miss)
            if at is None:
                continue
            Num.precision = digits + 10
            at = _newton(gaps, slopes, logs, at, miss)
            if at and not any(max(abs(p - q) for p, q in zip(at, other)) <=
                              max(map(abs, at)) * Num("1e-12") for other in found):
                found.append(at)
            if found and len(starts) == 1:
                break
    finally:
        Num.precision = digits
    return [[x + 0 for x in at] for at in found]


def _newton(gaps, slopes, logs, at, miss, done=None):
    gap = gaps(at)
    done = done or Num(10) ** (6 - Num.precision)
    for _ in range(60):
        if gap is None:
            return None
        if miss(gap) <= done:
            return at
        try:
            (a, b), (c, d) = slopes(at)
            if logs[0]:
                a, c = a * at[0], c * at[0]
            if logs[1]:
                b, d = b * at[1], d * at[1]
            det = a * d - b * c
            step = (b * gap[1] - d * gap[0]) / det, (c * gap[0] - a * gap[1]) / det
        except (ArithmeticError, ValueError):
            return None
        part = min([Num(1)] + [2 / abs(s) for s, log in zip(step, logs) if log and abs(s) > 2])
        for _ in range(12):                               # a shorter step if it gets worse
            new = [x * exp(s * part) if log else x + s * part for x, s, log in zip(at, step, logs)]
            after = gaps(new)
            if after is not None and miss(after) < miss(gap):
                break
            part /= 3
        else:
            return at if miss(gap) <= done * 10 ** 6 else None
        at, gap = new, after
    return None


# ---------------------------------------------------------------------------
# Ready-made gases
# ---------------------------------------------------------------------------

def ideal_gas(n=1, C_V=None, R=None):
    """The thermodynamics of an ideal gas.

    Parameters
    ----------
    n : str, Quantity or number, optional
        The amount in moles, 1 by default. None makes it a third variable, which gives the chemical
        potential.
    C_V : str, Quantity or number, optional
        The molar heat capacity at constant volume. By default 3*R/2, as for single atoms. Air has
        5*R/2.
    R : number, optional
        The gas constant. R=1 gives short formulas, in units where nR is 1.

    Returns
    -------
    ThermodynamicPotential
        Its free energy F(T, V), in J, K and m^3.

    See Also
    --------
    van_der_waals_gas : For a gas that can become a liquid.
    QuantumGas : At very low temperatures.

    Notes
    -----
    The entropy is only fixed up to a constant. Here it is 0 at 1 K and 1 m^3 for each mole. Heat and
    work don't depend on that, but F and G at different temperatures do.

    Examples
    --------
    >>> gas = ideal_gas(R=1)
    >>> gas.p, gas.U, gas.S
    (lambda T, V: T/V, lambda T, V: 1.5*T, lambda T, V: ln(V) + 1.5*ln(T))
    >>> f"{ideal_gas('2 mol').state(T='0 degC', p='1 atm').V.to('L'):.5}"
    '44.828 L'
    >>> ideal_gas(n=None, R=1).mu
    lambda T, V, n: 2.5*T - T*ln(V/n) - 1.5*T*ln(T)
    """
    return van_der_waals_gas(0, 0, n, C_V, R)


def van_der_waals_gas(a, b, n=1, C_V=None, R=None):
    """The thermodynamics of a van der Waals gas, which can become a liquid.

    Parameters
    ----------
    a : str, Quantity or number
        How strongly the molecules attract each other, in Pa m^6/mol^2.
    b : str, Quantity or number
        The room that a mole of the molecules takes up, in m^3/mol.
    n : str, Quantity or number, optional
        The amount in moles, 1 by default. None makes it a third variable.
    C_V : str, Quantity or number, optional
        The molar heat capacity at constant volume. By default 3*R/2, as for single atoms.
    R : number, optional
        The gas constant. R=1 gives short formulas.

    Returns
    -------
    ThermodynamicPotential
        Its free energy F(T, V).

    See Also
    --------
    ideal_gas : Without a and b.
    ThermodynamicPotential.critical_point : Above it there is no liquid.
    ThermodynamicPotential.coexistence : Where a liquid and its vapor are in balance.

    Examples
    --------
    >>> gas = van_der_waals_gas(a=3, b=1, R=1)
    >>> gas.p
    lambda T, V: T/(V - 1) - 3/V**2
    >>> gas.critical_point().V
    Num('3')

    Carbon dioxide gets colder in a valve, by about this much for each bar:

    >>> gas = van_der_waals_gas("0.364 Pa m^6/mol^2", "42.67 cm^3/mol", C_V="28.5 J/(mol K)")
    >>> state = gas.state(T="300 K", p="1 bar")
    >>> f"{gas.joule_thomson(state.T.value, state.V.value) * 10**5:.3}"
    '0.68'
    """
    a, b = _si(a, "Pa m^6/mol^2"), _si(b, "m^3/mol")
    R = physical.gas_constant.value if R is None else Num(R)
    c = 3 * R / 2 if C_V is None else _si(C_V, "J/(mol K)")
    if a < 0 or b < 0 or R <= 0 or c <= 0:
        raise ValueError("a and b can't be negative, and C_V and R must be positive")

    def f(T, V, n):
        free = V / n - b if b else V / n
        y = -n * T * (R * ln(free) + c * ln(T) - c)
        return y - a * n ** 2 / V if a else y
    if n is None:
        return ThermodynamicPotential(f)
    n = _si(n, "mol")
    if n <= 0:
        raise ValueError("the amount must be positive")
    return ThermodynamicPotential(lambda T, V: f(T, V, n))
