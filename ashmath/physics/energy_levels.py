"""Statistical mechanics of energy levels: partition functions, and what follows from them."""

from ..calculus.derivatives import derivative
from ..constants import physical
from ..core.functions import exp, ln
from ..core.num import Num
from .equations import _with_units
from .formulas import _between
from .potentials import _combined, _si
from .quantities import Quantity
from .unit_table import read

__all__ = ["EnergyLevels", "StatisticalSystem"]

_MOST = 100_000       # levels
_KINDS = ("distinguishable", "bosons", "fermions")


def _kind(kind):
    if kind not in _KINDS:
        raise ValueError(f"the particles must be {', '.join(_KINDS[:2])} or {_KINDS[2]}, not {kind!r}")
    return kind


class StatisticalSystem:
    """A system at some temperature, with everything that follows from its partition function.

    EnergyLevels, adding two systems and .particles make them. Use from_partition_function for one
    of your own.

    See Also
    --------
    EnergyLevels : A system from its energy levels.

    Notes
    -----
    If the energies have a unit, the temperature is in kelvins and all answers have units. With
    plain numbers k_B is 1, so that temperatures and energies are in the same unit.

    Examples
    --------
    A spin and an oscillator that don't touch each other:

    >>> both = EnergyLevels([-1, 1]) + EnergyLevels.oscillator(1)
    >>> both.energy(2) == EnergyLevels([-1, 1]).energy(2) + EnergyLevels.oscillator(1).energy(2)
    True
    """

    def __init__(self, facts, unit):
        self._facts, self._unit = facts, unit     # facts(beta): ground, z, mean, variance
        # z = sum of exp(-beta*(E - ground)), and mean is that of E - ground

    @classmethod
    def from_partition_function(cls, Z, unit=None):
        """A system from a formula for its partition function.

        Parameters
        ----------
        Z : function
            The partition function, as a function of beta = 1/(k_B*T).
        unit : str, optional
            The unit of energy, such as "eV", if there is one. Then beta is in 1/eV.

        Returns
        -------
        StatisticalSystem
            The system.

        Examples
        --------
        >>> spin = StatisticalSystem.from_partition_function(lambda beta: 2*cosh(beta))
        >>> spin.energy(1) == -tanh(1)
        True
        """
        if unit is not None:
            _si("0 " + unit, "J")
        log = derivative(lambda beta: ln(Z(beta)))
        spread = derivative(log)
        return cls(lambda beta: (Num(0), Num(Z(beta)), -log(beta), spread(beta)), unit)

    def __repr__(self):
        return f"<{type(self).__name__}{' in ' + self._unit if self._unit else ''}>"

    # ---- units ----

    def _beta(self, T):
        T = _si(T, "K") if self._unit else Num(T)
        if not T.is_real() or T <= 0:
            raise ValueError("the temperature must be positive")
        return 1 / (self._k() * T)

    def _k(self):
        return Quantity(physical.boltzmann_constant).to(f"{self._unit}/K").value \
            if self._unit else Num(1)

    def _energy(self, x):
        return _with_units(x + 0, read(self._unit)) if self._unit else x + 0

    def _entropy(self, x):
        """x times k_B."""
        return Quantity(x * physical.boltzmann_constant.value, "J/K") if self._unit else x + 0

    def _at(self, T, rule):
        """rule(beta, ground, z, mean, variance), with extra digits."""
        digits = Num.precision
        try:
            Num.precision = digits + 15
            beta = self._beta(T)
            return rule(beta, *self._facts(beta))
        finally:
            Num.precision = digits

    # ---- answers ----

    def partition_function(self, T):
        """The sum of exp(-E/(k_B*T)) over all states.

        Parameters
        ----------
        T : str, Quantity or number
            The temperature.

        Returns
        -------
        Num
            The partition function Z.

        Examples
        --------
        >>> EnergyLevels([0, 1]).partition_function(1) == 1 + exp(-1)
        True
        """
        return self._at(T, lambda beta, ground, z, mean, spread: z * exp(-beta * ground)) + 0

    def energy(self, T):
        """The average energy.

        Parameters
        ----------
        T : str, Quantity or number
            The temperature.

        Returns
        -------
        Num or Quantity
            The energy U.

        Examples
        --------
        >>> f"{EnergyLevels(['0 meV', '10 meV']).energy('300 K'):.4}"
        '4.045 meV'
        """
        return self._energy(self._at(T, lambda beta, ground, z, mean, spread: ground + mean))

    def energy_spread(self, T):
        """How much the energy jumps around: its standard deviation.

        Parameters
        ----------
        T : str, Quantity or number
            The temperature.

        Returns
        -------
        Num or Quantity
            The square root of the average of (E - U)**2.

        Examples
        --------
        >>> f"{EnergyLevels([-1, 1]).energy_spread(1):.4}"
        '0.6481'
        """
        return self._energy(self._at(T, lambda beta, ground, z, mean, spread: spread.sqrt()))

    def free_energy(self, T):
        """The free energy, F = U - T*S = -k_B*T*ln(Z).

        Parameters
        ----------
        T : str, Quantity or number
            The temperature.

        Returns
        -------
        Num or Quantity
            The free energy.

        Examples
        --------
        >>> f"{EnergyLevels(['0 meV', '10 meV']).free_energy('300 K'):.4}"
        '-13.4 meV'
        """
        return self._energy(self._at(
            T, lambda beta, ground, z, mean, spread: ground - ln(z) / beta))

    def entropy(self, T):
        """The entropy.

        Parameters
        ----------
        T : str, Quantity or number
            The temperature.

        Returns
        -------
        Num or Quantity
            In J/K if the levels have a unit, or else in units of k_B.

        Examples
        --------
        When it is warm, all 4 states are equally likely:

        >>> f"{EnergyLevels([0, 1], [1, 3]).entropy(1000):.5}, {ln(4):.5}"
        '1.3863, 1.3863'
        """
        return self._entropy(self._at(
            T, lambda beta, ground, z, mean, spread: beta * mean + ln(z)))

    def heat_capacity(self, T):
        """The heat capacity dU/dT.

        Parameters
        ----------
        T : str, Quantity or number
            The temperature.

        Returns
        -------
        Num or Quantity
            In J/K if the levels have a unit, or else in units of k_B.

        Examples
        --------
        A warm oscillator has k_B:

        >>> f"{EnergyLevels.oscillator(1).heat_capacity(100):.8f}"
        '0.99999167'
        """
        return self._entropy(self._at(
            T, lambda beta, ground, z, mean, spread: beta ** 2 * spread))

    def __add__(self, other):
        if not isinstance(other, StatisticalSystem):
            return NotImplemented
        if (self._unit is None) != (other._unit is None):
            raise ValueError("one of the systems has a unit and the other has none")
        scale = Num(1) if self._unit == other._unit else \
            Quantity(1, other._unit).to(self._unit).value

        def facts(beta):
            a, b = self._facts(beta), other._facts(beta * scale)
            return (a[0] + b[0] * scale, a[1] * b[1], a[2] + b[2] * scale,
                    a[3] + b[3] * scale ** 2)
        return StatisticalSystem(facts, self._unit)


class EnergyLevels(StatisticalSystem):
    """Energy levels, and their statistical mechanics.

    Parameters
    ----------
    energies : list or function
        The energy of each level, as numbers or with units, like ``["0 meV", "10 meV"]``. For levels
        without an end, a function of n = 0, 1, 2, ... that grows.
    degeneracies : list or function, optional
        How many states each level has. By default 1.

    Raises
    ------
    ValueError
        If the lists don't fit together. A function that doesn't grow raises it at the first use.

    See Also
    --------
    QuantumGas : Bosons and fermions that move freely.
    IsingModel : Spins that turn each other around.

    Notes
    -----
    If the energies have a unit, the temperature is in kelvins and all answers have units. With
    plain numbers k_B is 1, so that temperatures and energies are in the same unit.

    Levels without an end are added up until one is so high that the rest is too small to matter. So
    the energies must grow past every limit, which those of a hydrogen atom don't. It gets slow if
    very many levels are in use, and stops with an error at 100,000.

    Examples
    --------
    Two levels, 10 meV apart:

    >>> pair = EnergyLevels(["0 meV", "10 meV"])
    >>> [f"{p:.4}" for p in pair.probabilities("300 K")]
    ['0.5955', '0.4045']
    >>> f"{pair.heat_capacity('40 K').to('eV/K'):.4}"
    '0.00003582 eV/K'

    A molecule that turns, with the states 2n + 1 at each level:

    >>> rotor = EnergyLevels(lambda n: n*(n + 1), lambda n: 2*n + 1)
    >>> f"{rotor.partition_function(10):.8}"
    '10.34013'

    With plain numbers it can also give formulas:

    >>> EnergyLevels([-1, 1]).formula("energy")
    lambda T: -(exp(2/T) - 1)/(exp(2/T) + 1)
    """

    def __init__(self, energies, degeneracies=None):
        self._list = None if callable(energies) else list(energies)
        if self._list is not None and not self._list:
            raise ValueError("there must be at least one level")
        first = energies(0) if self._list is None else self._list[0]
        first = _read(first)
        unit = first.unit if isinstance(first, Quantity) else None
        if unit is not None:
            first.to("J")                                 # is it an energy?

        def energy(E):
            E = _read(E)
            if isinstance(E, Quantity) != (unit is not None):
                raise ValueError("either all energies have a unit or none")
            E = E.to(unit).value if unit else Num(E)
            if not E.is_real():
                raise ValueError("the energies must be real")
            return E
        if self._list is not None:
            counts = [1] * len(self._list) if degeneracies is None else \
                [degeneracies(n) for n in range(len(self._list))] if callable(degeneracies) \
                else list(degeneracies)
            if len(counts) != len(self._list):
                raise ValueError(f"there are {len(self._list)} energies but {len(counts)} "
                                 "degeneracies")
            self._list = [(energy(E), _count(g)) for E, g in zip(self._list, counts)]
        elif degeneracies is not None and not callable(degeneracies):
            raise ValueError("if the energies are a function, the degeneracies must be one too")
        self._rule = lambda n: (energy(energies(n)),
                                1 if degeneracies is None else _count(degeneracies(n)))
        super().__init__(self._one, unit)

    @classmethod
    def oscillator(cls, spacing):
        """A quantum oscillator, with the levels spacing*(n + 1/2).

        Parameters
        ----------
        spacing : str, Quantity or number
            The distance of the levels, h*f.

        Returns
        -------
        EnergyLevels
            Its levels, n = 0, 1, 2, ...

        Examples
        --------
        >>> f"{EnergyLevels.oscillator('0.2 eV').energy('300 K'):.4}"
        '0.1001 eV'
        """
        spacing = _positive(spacing, "the spacing")
        return cls(lambda n: spacing * (2 * n + 1) / 2)

    @classmethod
    def rotor(cls, B):
        """A molecule that turns, with the levels B*n*(n + 1) of 2n + 1 states each.

        Parameters
        ----------
        B : str, Quantity or number
            The rotational constant hbar**2/(2*I).

        Returns
        -------
        EnergyLevels
            Its levels, n = 0, 1, 2, ...

        Examples
        --------
        Carbon monoxide at room temperature:

        >>> f"{EnergyLevels.rotor('0.2394 meV').partition_function('300 K'):.5}"
        '108.32'
        """
        B = _positive(B, "B")
        return cls(lambda n: B * (n * (n + 1)), lambda n: 2 * n + 1)

    @classmethod
    def box(cls, lowest):
        """A particle in a box in one dimension, with the levels lowest*n**2 for n = 1, 2, 3, ...

        Parameters
        ----------
        lowest : str, Quantity or number
            The lowest energy, h**2/(8*m*L**2).

        Returns
        -------
        EnergyLevels
            Its levels.

        Examples
        --------
        >>> EnergyLevels.box(1).energy("0.01")
        Num('1')
        """
        lowest = _positive(lowest, "the lowest energy")
        return cls(lambda n: lowest * (n + 1) ** 2)

    @classmethod
    def spin(cls, j, splitting):
        """A spin in a magnetic field, with the 2j + 1 levels from -j*splitting to j*splitting.

        Parameters
        ----------
        j : number
            The spin: 0, 1/2, 1, 3/2, ...
        splitting : str, Quantity or number
            The distance of the levels, such as g*mu_B*B.

        Returns
        -------
        EnergyLevels
            Its levels.

        Examples
        --------
        >>> EnergyLevels.spin(1, 2).levels()
        [(Num('-2'), 1), (Num('0'), 1), (Num('2'), 1)]
        """
        twice = 2 * Num(j)
        if not (twice.is_real() and twice.is_integer() and twice >= 0):
            raise ValueError("a spin must be 0, 1/2, 1, 3/2, ...")
        splitting = _positive(splitting, "the splitting")
        return cls([splitting * (Num(2 * k) - twice) / 2 for k in range(int(twice) + 1)])

    # ---- the sums ----

    def levels(self, count=None):
        """The levels.

        Parameters
        ----------
        count : int, optional
            How many. By default all of them, or 10 if they have no end.

        Returns
        -------
        list of tuple
            The energy and the number of states of each.

        Examples
        --------
        >>> EnergyLevels.rotor(1).levels(3)
        [(Num('0'), 1), (Num('2'), 3), (Num('6'), 5)]
        """
        found = self._list[:count] if self._list is not None else \
            [self._rule(n) for n in range(10 if count is None else count)]
        return [(self._energy(E), g) for E, g in found]

    def _needed(self, beta, full=1):
        """All levels that matter at this temperature, if the lowest `full` states can be full."""
        if self._list is not None:
            return self._list
        found, inside, top = [], 0, None
        small = (Num.precision + 5) * Num(10).ln()
        for n in range(_MOST):
            E, g = self._rule(n)
            if top is None and inside + g >= full:
                top = E
            inside += g
            if top is not None and beta * (E - top) > small + ln(Num(max(g, 1))) + ln(Num(n + 1)):
                return found
            found.append((E, g))
        raise ValueError("the sum over the levels has no end, or needs more than "
                         f"{_MOST} levels at this temperature")

    def _one(self, beta):
        """The facts of one particle. See StatisticalSystem."""
        levels = self._needed(beta)
        ground = min(E for E, g in levels if g)
        weights = [(E - ground, g * exp(beta * (ground - E))) for E, g in levels if g]
        z = sum((w for _, w in weights), Num(0))
        mean = sum((E * w for E, w in weights), Num(0)) / z
        spread = sum(((E - mean) ** 2 * w for E, w in weights), Num(0)) / z
        return ground, z, mean, spread

    def probabilities(self, T, count=None):
        """The chance to find the system in each level.

        Parameters
        ----------
        T : str, Quantity or number
            The temperature.
        count : int, optional
            How many levels. By default all of them, or 10 if they have no end.

        Returns
        -------
        list of Num
            The chance of each level, with all of its states together.

        Examples
        --------
        >>> [f"{p:.3}" for p in EnergyLevels.oscillator(1).probabilities(1, count=4)]
        ['0.632', '0.233', '0.0855', '0.0315']
        """
        levels = self._list[:count] if self._list is not None else \
            [self._rule(n) for n in range(10 if count is None else count)]
        return self._at(T, lambda beta, ground, z, mean, spread: [
            g * exp(beta * (ground - E)) / z for E, g in levels])

    def formula(self, what="partition_function"):
        """A formula in T, for a list of levels without units.

        Parameters
        ----------
        what : str, optional
            "partition_function", "energy", "free_energy", "entropy" or "heat_capacity".

        Returns
        -------
        function
            It prints as a formula, where k_B is 1.

        Raises
        ------
        ValueError
            If the levels have no end or have units.

        Examples
        --------
        >>> pair = EnergyLevels([0, 1])
        >>> pair.formula()
        lambda T: 1 + exp(-1/T)
        >>> pair.formula("heat_capacity")(1) == pair.heat_capacity(1)
        True
        """
        if self._list is None or self._unit:
            raise ValueError("a formula needs a list of levels without units")
        levels = self._list

        def Z(T):
            return sum((g * exp(-E / T) for E, g in levels), 0)

        def F(T):
            return -T * ln(Z(T))
        rules = {"partition_function": Z, "free_energy": F,
                 "energy": lambda T: sum((g * E * exp(-E / T) for E, g in levels), 0) / Z(T)}
        rules["entropy"] = lambda T: (rules["energy"](T) - F(T)) / T
        rules["heat_capacity"] = lambda T: derivative(rules["energy"])(T)
        if what not in rules:
            raise ValueError(f"there are formulas for {', '.join(rules)}, not {what!r}")
        f = derivative(rules["energy"]) if what == "heat_capacity" else rules[what]
        return _combined(lambda y: y, ["T"], f)

    # ---- many particles ----

    def particles(self, N, kind="distinguishable"):
        """N particles in these levels, which don't push each other.

        Parameters
        ----------
        N : int
            How many.
        kind : str, optional
            "distinguishable", "bosons" or "fermions". Only one fermion fits in each state.

        Returns
        -------
        StatisticalSystem
            All of them together, with exactly N particles.

        Raises
        ------
        ValueError
            If the fermions don't fit in the levels.

        Examples
        --------
        Three particles in an oscillator at absolute zero. The fermions have to use three levels:

        >>> one = EnergyLevels.oscillator(1)
        >>> one.particles(3, "bosons").energy("0.001"), one.particles(3, "fermions").energy("0.001")
        (Num('1.5'), Num('4.5'))
        """
        _kind(kind)
        if isinstance(N, bool) or N != int(N) or N < 1:
            raise ValueError("N must be a whole number, 1 or more")
        N = int(N)
        if kind == "distinguishable":
            def facts(beta):
                ground, z, mean, spread = self._one(beta)
                return N * ground, z ** N, N * mean, N * spread
            return StatisticalSystem(facts, self._unit)
        if kind == "fermions" and self._list is not None and sum(g for _, g in self._list) < N:
            raise ValueError(f"{N} fermions don't fit in {sum(g for _, g in self._list)} states")
        return StatisticalSystem(lambda beta: self._together(beta, N, kind == "fermions"),
                                 self._unit)

    def _together(self, beta, N, fermions):
        # Adds one state after another, from the lowest. sums[k] has the sums of 1, E and E**2
        # over all ways to put k particles in the states so far, where E is counted from the lowest
        # energy of k particles.
        states = [E for E, g in sorted(self._needed(beta, N if fermions else 1), key=lambda x: x[0])
                  for _ in range(g)]
        lowest = [Num(0)]
        for k in range(N):
            lowest.append(lowest[-1] + states[k if fermions else 0])
        nothing = (Num(0),) * 3
        sums = [(Num(1), Num(0), Num(0))] + [nothing] * N
        for i, E in enumerate(states):
            for k in range(min(i + 1, N), 0, -1) if fermions else range(1, N + 1):
                a, b, c = sums[k - 1]
                if a:
                    gap = E + lowest[k - 1] - lowest[k]
                    x = exp(-beta * gap)
                    p, q, r = sums[k]
                    sums[k] = (p + x * a, q + x * (b + gap * a),
                               r + x * (c + gap * (2 * b + gap * a)))
        z, first, second = sums[N]
        mean = first / z
        return lowest[N], z, mean, second / z - mean ** 2

    def occupations(self, T, mu, kind="fermions", count=None):
        """How many particles are in each level on average, if they can come and go.

        Parameters
        ----------
        T : str, Quantity or number
            The temperature.
        mu : str, Quantity or number
            The chemical potential.
        kind : str, optional
            "fermions", "bosons" or "distinguishable".
        count : int, optional
            How many levels. By default all of them, or 10 if they have no end.

        Returns
        -------
        list of Num
            The average number in each level, in all of its states together.

        Raises
        ------
        ValueError
            For bosons, if mu isn't below the lowest level.

        Examples
        --------
        >>> [f"{n:.3}" for n in EnergyLevels([0, 1, 2]).occupations(0.2, mu=1)]
        ['0.993', '0.5', '0.00669']
        """
        _kind(kind)
        beta = self._beta(T)
        mu = _si(mu, self._unit) if self._unit else Num(mu)
        levels = self._list[:count] if self._list is not None else \
            [self._rule(n) for n in range(10 if count is None else count)]
        return [n + 0 for n in _filled(levels, beta, mu, kind)]

    def chemical_potential(self, T, N, kind="fermions"):
        """The chemical potential at which there are N particles on average.

        Parameters
        ----------
        T : str, Quantity or number
            The temperature.
        N : number
            The average number of particles.
        kind : str, optional
            "fermions", "bosons" or "distinguishable".

        Returns
        -------
        Num or Quantity
            The chemical potential mu.

        Raises
        ------
        ValueError
            If the fermions don't fit in the levels.

        Examples
        --------
        >>> EnergyLevels([0, 1]).chemical_potential(0.1, N=1)
        Num('0.5')
        """
        _kind(kind)
        N = Num(N)
        room = sum(g for _, g in self._list) if self._list is not None else None
        if N <= 0 or kind == "fermions" and room is not None and N >= room:
            raise ValueError("N must be positive, and fermions need more states than particles")
        digits = Num.precision
        try:
            Num.precision = digits + 10
            beta = self._beta(T)
            levels = self._needed(beta, N + 1 if kind == "fermions" else 1)
            ground = min(E for E, g in levels if g)
            z = sum((g * exp(beta * (ground - E)) for E, g in levels), Num(0))

            def missing(mu):
                return sum(_filled(levels, beta, mu, kind), Num(0)) - N
            # The number grows with mu. For bosons mu is below the lowest level.
            if kind == "distinguishable":
                low = high = ln(N / z)
                at = lambda x: ground + x / beta                  # noqa: E731
            elif kind == "bosons":
                at = lambda x: ground - exp(x) / beta             # noqa: E731
                low, high = ln(1 + z / N), -ln(N + 1) - 1
            else:
                at = lambda x: ground + x / beta                  # noqa: E731
                low, high = ln(N / z), Num(1)
            if low != high:
                while missing(at(low)) > 0:
                    low = low + 1 if kind == "bosons" else low - 1
                while missing(at(high)) < 0:
                    high = high - 1 if kind == "bosons" else 2 * high + 1
                low = _between(lambda x: missing(at(x)), low, high)
            mu = at(low)
        finally:
            Num.precision = digits
        return self._energy(mu)


def _filled(levels, beta, mu, kind):
    if kind == "bosons" and any(E <= mu for E, g in levels if g):
        raise ValueError("for bosons, mu must be below the lowest level")
    add = {"fermions": 1, "bosons": -1, "distinguishable": 0}[kind]
    return [g / (exp(beta * (E - mu)) + add) for E, g in levels]


def _read(E):
    """A Num, or a Quantity if it has a unit."""
    if isinstance(E, (str, physical.PhysicalConstant)):
        E = Quantity(E)
        return E if E.unit else E.value
    return E if isinstance(E, Quantity) else Num(E)


def _positive(x, what):
    x = _read(x)
    if (x.value if isinstance(x, Quantity) else x) <= 0:
        raise ValueError(f"{what} must be positive")
    return x


def _count(g):
    if isinstance(g, bool) or g != int(g) or g < 0:
        raise ValueError("a level must have a whole number of states")
    return int(g)
