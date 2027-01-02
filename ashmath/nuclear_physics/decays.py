"""Radioactive decay: chains of it, and where half-lives come from."""

from functools import lru_cache

from ..core.functions import acos, exp, ln, pi, sqrt
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..physics.quantities import Quantity
from ..special import gamma
from ..stochastic_processes.chances import _count_of
from .nuclides import Nuclide
from .units import coulomb, electron, hbar_c, light_speed, mass_unit, mev, positive, seconds, shown

__all__ = ["DecayChain", "decay_age", "alpha_half_life", "BetaDecay", "gamma_decay_rate"]


class DecayChain:
    """Nuclei that decay into others that decay too, solved exactly (Bateman, 1910), also with several ways at once.

    Parameters
    ----------
    decays : str, Nuclide or dict
        The name of a nuclide such as "U-238", and everything that comes after it is looked up. Or ``{name: (half-life, {what it becomes: fraction})}``. A half-life is in seconds or has a unit, such as "5.27 yr". The fractions may add up to less than 1. One name
        alone instead of the dict of fractions means all of it. Names without an entry are stable.
    least : number, optional
        Ways that happen less often than this aren't looked up.

    Raises
    ------
    ValueError
        If a half-life isn't known.
        If a fraction is below 0, they add up to more than 1, or something becomes itself again.

    See Also
    --------
    Nuclide.decays : What is looked up.
    decay_age : How old a rock is.
    ReactionNetwork : Reactions where particles meet.
    physics_equation : Has "half life" and "activity".

    Notes
    -----
    The table doesn't say how often a decay ends in an isomer, so the chains that are looked up go through ground states only. Nuclei that split in two end there, and nuclides
    whose fractions aren't known take the first way in the table.

    Examples
    --------
    Uranium ends as lead. In old ore everything in between decays as often as the uranium:

    >>> chain = DecayChain("U-238")
    >>> len(chain.names), chain.names[:5], chain.half_life("Ra-226")
    (21, ['U-238', 'Th-234', 'Pa-234', 'U-234', 'Th-230'], Quantity('1.6 kyr'))

    Molybdenum-99 for hospitals. After a day the technetium decays as fast as it's made:

    >>> chain = DecayChain({"Mo-99": ("65.9 h", {"Tc-99m": "0.875", "Tc-99": "0.125"}), "Tc-99m": ("6.01 h", "Tc-99")})
    >>> activity = chain.activity({"Mo-99": 1e15}, "24 h")
    >>> round(activity["Tc-99m"].value / activity["Mo-99"].value, 3)
    0.885
    >>> {name: round(count / 10**15, 4) for name, count in chain.amounts({"Mo-99": 1e15}, "24 h").items()}
    {'Mo-99': 0.7769, 'Tc-99m': 0.0627, 'Tc-99': 0.1604}
    """

    def __init__(self, decays, least="1e-6"):
        self._rates, self._into, self._half = {}, {}, {}
        if isinstance(decays, (str, Nuclide)):
            decays = _looked_up(Nuclide(decays), _real(least, "the least fraction"))
        for name, (half, ends) in decays.items():
            name, ends = str(name), ends if isinstance(ends, dict) else {ends: 1}
            self._rates[name] = None if half is None else positive(seconds(half, "a half-life"), "a half-life")
            self._half[name] = half if isinstance(half, Quantity) else self._rates[name]
            self._into[name] = {str(end): _real(x, "a fraction") for end, x in ends.items()}
            if any(x < 0 for x in self._into[name].values()) or sum(self._into[name].values(), Num(0)) > 1 + Num(10) ** -12:
                raise ValueError(f"the fractions of {name} must be 0 or more and add up to at most 1")
        for ends in list(self._into.values()):
            for end in ends:
                self._rates.setdefault(end, None)
                self._into.setdefault(end, {})
        self._order = self._sorted()

    def _sorted(self):
        """The names so that everything comes after what it's made from."""
        order, state = [], {}
        for first in self._into:
            stack = [(first, iter(self._into[first]))] if first not in state else []
            state.setdefault(first, 1)
            while stack:
                name, left = stack[-1]
                for end in left:
                    if state.get(end) == 1:
                        raise ValueError(f"{end} can't come from itself")
                    if end not in state:
                        state[end] = 1
                        stack.append((end, iter(self._into[end])))
                        break
                else:
                    state[name] = 2
                    order.append(name)
                    stack.pop()
        return order[::-1]

    def __repr__(self):
        return f"<DecayChain: {', '.join(self._order)}>"

    @property
    def names(self):
        """Everything in the chain, each after what it's made from."""
        return list(self._order)

    def half_life(self, name):
        """The half-life of one of them, or None if it's stable."""
        self._rates[str(name)]
        half = self._half.get(str(name))
        return half if half is None or isinstance(half, Quantity) else Quantity(half, "s")

    def _solved(self, start, t, digits):
        """The amounts with this many digits in between. Each is a sum of exp(-rate*t), one for everything that it can come from."""
        old, Num.precision = Num.precision, digits
        try:
            rate, used = {}, set()
            for name in self._order:                       # equal rates are moved apart a little
                half = self._rates[name]
                r = Num(0) if half is None else ln(Num(2)) / half
                while r and r in used:
                    r *= 1 + Num(10) ** -25
                used.add(r)
                rate[name] = r
            parts = {name: {} for name in self._order}
            out = {}
            for name in self._order:
                own = parts[name]
                own[name] = start.get(name, Num(0)) - sum(own.values(), Num(0))
                out[name] = sum((c * exp(-rate[k] * t) for k, c in own.items()), Num(0))
                for end, fraction in self._into[name].items():
                    for k, c in own.items():
                        if c and rate[name]:
                            parts[end][k] = parts[end].get(k, Num(0)) + fraction * rate[name] * c / (rate[end] - rate[k])
            return out
        finally:
            Num.precision = old

    def amounts(self, start, time):
        """How much there is of each after some time.

        Parameters
        ----------
        start : dict
            ``{name: how much there is at the beginning}``, as numbers of nuclei or in moles. Mass doesn't work, since each has its own.
        time : number, str or Quantity
            In seconds, or with a unit.

        Returns
        -------
        dict
            ``{name: amount}``.

        Examples
        --------
        >>> DecayChain({"A": (1, "B"), "B": (1, "C")}).amounts({"A": 8}, 1)["A"]
        4
        """
        start = {str(name): _real(x, "an amount") for name, x in start.items()}
        for name in start:
            if name not in self._rates:
                raise ValueError(f"{name} isn't in this chain")
        t = seconds(time)
        if t < 0:
            raise ValueError("the time must be 0 or more")
        total, digits = sum(map(abs, start.values()), Num(0)), 60
        before = self._solved(start, t, digits)
        while True:                                         # long chains cancel a lot, so the digits are doubled until nothing changes
            digits *= 2
            now = self._solved(start, t, digits)
            if all(abs(now[k] - before[k]) <= Num(10) ** -18 * abs(now[k]) + Num(10) ** -60 * total for k in now) or digits > 4000:
                return {name: _rounded(x, 15) if x > Num(10) ** -60 * total else Num(0) for name, x in now.items()}
            before = now

    def activity(self, start, time):
        """How many nuclei of each kind decay in a second.

        >>> DecayChain({"A": ("10 s", "B")}).activity({"A": 1000}, "10 s")
        {'A': Quantity('34.6573590279973 Bq'), 'B': Quantity('0 Bq')}
        """
        out = {}
        for name, x in self.amounts(start, time).items():
            half = self._rates[name]
            out[name] = Quantity(Num(0) if half is None else _rounded(x * ln(Num(2)) / half, 15), "Bq")
        return out


def _looked_up(first, least):
    """What DecayChain takes, for everything that comes after a nuclide."""
    out, left = {}, [first]
    while left:
        x = left.pop()
        if str(x) in out:
            continue
        if x.half_life is None and not x.stable:
            raise ValueError(f"the half-life of {x} isn't known")
        ways, ends = {} if x.stable else x.decays, {}
        known = sum((f for f in ways.values() if f), Num(0))
        unknown = next((way for way, f in ways.items() if f is None), None)
        if unknown and 1 - known > Num("0.01"):
            ways[unknown] = 1 - known
        for way, fraction in ways.items():
            if fraction and fraction >= least and "fission" not in way:
                end = x.after(way)
                ends[str(end)] = ends.get(str(end), Num(0)) + fraction
                left.append(end)
        out[str(x)] = (x.half_life, ends)
    return out


def decay_age(half_life, ratio, start=0):
    """How old something is, from how much of it has decayed.

    Parameters
    ----------
    half_life : number, str or Quantity
        Of the nuclide that decays. The age has the same unit.
    ratio : number
        How much there is now of what it becomes, divided by how much there is left of it.
    start : number, optional
        How much of the end product there was at the beginning, divided by what is left of the other now.

    Returns
    -------
    Num or Quantity
        half_life*log2(1 + ratio - start).

    Raises
    ------
    ValueError
        If the half-life isn't above 0, or the ratio is below the one at the start.

    See Also
    --------
    DecayChain : How much there is after some time.

    Examples
    --------
    A zircon with 0.5 atoms of lead-206 for each of uranium-238, and wood with 30 % of its carbon-14 left:

    >>> f"{decay_age('4.463 Gyr', 0.5):.4}"
    '2.611 Gyr'
    >>> round(decay_age(5700, 0.7/0.3), 0)
    9901
    """
    half = Quantity(half_life) if isinstance(half_life, str) else half_life
    value = half.value if isinstance(half, Quantity) else _real(half, "the half-life")
    positive(value, "the half-life")
    grown = _real(ratio, "the ratio") - _real(start, "the start")
    if grown < 0:
        raise ValueError("the ratio can't be below the one at the start")
    age = _rounded(value * ln(1 + grown) / ln(Num(2)), 15)
    return Quantity(age, half.unit) if isinstance(half, Quantity) else age


def alpha_half_life(nuclide, energy=None, l=0, method="tunneling"):
    """About how long a nucleus lives until it throws out an alpha particle.

    Parameters
    ----------
    nuclide : Nuclide or str
        What decays.
    energy : number, str or Quantity, optional
        The energy that is set free, in MeV. By default from the masses.
    l : int, optional
        The angular momentum that the particle takes along, for "tunneling".
    method : {"tunneling", "viola-seaborg"}, optional
        Gamow's tunneling through the electric wall, or a formula that was fitted to heavy nuclei (Sobiczewski and others, 1989).

    Returns
    -------
    Quantity
        The half-life in seconds, or None if there is no energy for it.

    Raises
    ------
    ValueError
        If the method is another one.

    See Also
    --------
    transmission : Any wall.
    Nuclide.decay_energy : The energy.

    Notes
    -----
    The chance to get through is exp(-2*integral of sqrt(2m(V - E))/hbar). The particle hits the wall v/(2R) times each second, where R is 1.2 fm times the sum of
    the cube roots of both mass numbers, and it's said to be ready all the time. The energy matters most: 1 MeV more makes uranium decay a million times faster. Expect
    the right power of ten only within two or so, and half-lives of nuclei with an odd number are often longer.

    Examples
    --------
    Uranium-238 (measured: 4.5 billion years) and polonium-212 (measured: 0.3 microseconds):

    >>> [f"{alpha_half_life('U-238', 4.27, method=method).to('Gyr'):.2}" for method in ("tunneling", "viola-seaborg")]
    ['4.5 Gyr', '7 Gyr']
    >>> f"{alpha_half_life('Po-212', 8.954).to('us'):.1}"
    '0.06 us'
    """
    nuclide = Nuclide(nuclide)
    if method not in ("tunneling", "viola-seaborg"):
        raise ValueError('the method must be "tunneling" or "viola-seaborg"')
    Q = nuclide._released("alpha") if energy is None else mev(energy)
    if Q <= 0:
        return None
    if method == "viola-seaborg":
        Z, odd = nuclide.Z, (nuclide.Z % 2, nuclide.N % 2)
        more = {(0, 0): "0", (1, 0): "0.772", (0, 1): "1.066", (1, 1): "1.114"}[odd]
        power = (Num("1.66175") * Z - Num("8.5166")) / sqrt(Q) - Num("0.20228") * Z - Num("33.9069") + Num(more)
        return Quantity(_rounded(Num(10) ** power, 12), "s")
    z, A = nuclide.Z - 2, nuclide.A - 4
    R = Num("1.2") * (Num(A).root(3) + Num(4).root(3))
    m = Num(4) * A / (A + 4) * mass_unit()
    speed = light_speed() * sqrt(2 * Q / m)
    chance = exp(-2 * barrier_action(2 * z * coulomb(), m, Q, R, _count_of(l, "l")))
    return Quantity(_rounded(ln(Num(2)) * 2 * R / (speed * chance), 12), "s")


def barrier_action(strength, m, E, R, l=0):
    """The integral of sqrt(2m(strength/r + hbar^2(l + 1/2)^2/(2m r^2) - E))/hbar from R to where the root is 0. m and E in MeV, lengths in fm."""
    far = strength / E
    if not l:
        x = R / far
        return Num(0) if x >= 1 else sqrt(2 * m * E) / hbar_c() * far * (acos(sqrt(x)) - sqrt(x * (1 - x)))
    from ..calculus.integrals import integral
    turn = hbar_c() ** 2 * (l + Num(1) / 2) ** 2 / (2 * m)                     # Langer's (l + 1/2)^2
    end = far / 2 + sqrt(far ** 2 / 4 + turn / E)
    if R >= end:
        return Num(0)
    # r = end - (end - R)*u^2 takes the root away
    def f(u):
        r = end - (end - R) * u * u
        return sqrt(abs(strength / r + turn / r ** 2 - E)) * 2 * (end - R) * u
    old, Num.precision = Num.precision, 20
    try:
        return sqrt(2 * m) / hbar_c() * integral(0, 1, f)
    finally:
        Num.precision = old


class BetaDecay:
    """The electrons or positrons of a beta decay, with the pull of the nucleus.

    Parameters
    ----------
    parent : Nuclide, str or int
        What decays, or the number of protons of what is left. The energy must then be given.
    energy : number, str or Quantity, optional
        The largest kinetic energy, in MeV. By default from the masses.
    kind : {"beta-", "beta+"}, optional
        Electrons or positrons.

    Raises
    ------
    ValueError
        If there is no energy for it.

    See Also
    --------
    Nuclide.decay_energy : The energy.
    golden_rule : Where the spectrum comes from.

    Notes
    -----
    The spectrum is ``p*W*(Q - T)^2*F``, where p is the momentum, W the energy with the mass, and Q - T goes to the neutrino. Fermi's function F says how much more often an
    electron is at the edge of a charged nucleus. This is for allowed decays, and without the small corrections for the other electrons and for the light that is sent out.

    Examples
    --------
    The neutron, and tritium. Electrons that are pulled back are slower on average than a third of the energy:

    >>> neutron = BetaDecay("n")
    >>> f"{neutron.energy.to('keV'):.5}", round(neutron.log_ft("611 s"), 2)
    ('782.35 keV', 3.01)
    >>> f"{BetaDecay('t').mean_energy().to('keV'):.3}"                           # measured: 5.7
    '5.7 keV'
    """

    def __init__(self, parent, energy=None, kind="beta-"):
        if kind not in ("beta-", "beta+"):
            raise ValueError('the kind must be "beta-" or "beta+"')
        self._parent = None
        if isinstance(parent, int):
            if energy is None:
                raise ValueError("this needs the energy")
            self._Z = _count_of(parent, "the number of protons")
            self._A = max(1, round(2 * self._Z + 0.015 * self._Z ** (5 / 3)))
        else:
            parent = self._parent = Nuclide(parent)
            left = parent.after(kind)
            self._Z, self._A = left.Z, left.A
        self._Q = parent._released(kind) if energy is None else mev(energy)
        if self._Q <= 0:
            raise ValueError("there is no energy for this decay")
        self.kind = kind

    def __repr__(self):
        return f"<BetaDecay: {self.kind} with up to {self.energy:.5}>"

    @property
    def energy(self):
        """The largest kinetic energy."""
        return shown(self._Q, digits=10)

    def fermi_function(self, energy):
        """How much the nucleus pulls electrons to itself, or pushes positrons away.

        >>> round(BetaDecay(83, 1).fermi_function(0.5), 1) > 10, BetaDecay(83, 1, "beta+").fermi_function(0.5) < 1
        (True, True)
        """
        return _rounded(self._fermi(positive(mev(energy), "the energy")), 12)

    def _fermi(self, T):
        m = electron()
        W = T / m + 1
        p = sqrt(W * W - 1)
        a = self._Z * coulomb() / hbar_c()
        g = sqrt(1 - a * a)
        y = a * W / p * (1 if self.kind == "beta-" else -1)
        R = Num("1.2") * Num(self._A).root(3) * m / hbar_c()
        if not self._Z:
            return Num(1)
        return 2 * (1 + g) * (2 * p * R) ** (2 * g - 2) * exp(pi() * y) * abs(gamma(Num(g, y))) ** 2 / gamma(2 * g + 1) ** 2

    def _weight(self, T):
        m = electron()
        W = T / m + 1
        return sqrt(W * W - 1) * W * ((self._Q - T) / m) ** 2 * self._fermi(T) if 0 < T < self._Q else Num(0)

    @lru_cache(maxsize=None)
    def _moments(self):
        """The integral over the spectrum, in units of the electron's mass, and the one with the energy. With T = Q*u^2 it's smooth at 0."""
        old, Num.precision = Num.precision, 20
        try:
            zero = one = Num(0)
            for x, w in _points(60):
                T = self._Q * x * x
                part = w * 2 * x * self._Q * self._weight(T)
                zero, one = zero + part, one + part * T
            return zero / electron(), one / electron()
        finally:
            Num.precision = old

    def spectrum(self, energy):
        """How likely a kinetic energy is, for each MeV. Together it's 1.

        >>> decay = BetaDecay("n")
        >>> [round(decay.spectrum(T), 2) for T in (0.1, 0.4, 0.78)]
        [1.69, 1.75, 0]
        """
        return _rounded(self._weight(mev(energy)) / (self._moments()[0] * electron()), 12)

    def mean_energy(self):
        """The average kinetic energy."""
        zero, one = self._moments()
        return shown(one / zero, digits=10)

    def phase_space(self):
        """Fermi's integral f: how much room there is for the electron and the neutrino.

        >>> round(BetaDecay("n").phase_space(), 2)
        1.69
        """
        return _rounded(self._moments()[0], 10)

    def log_ft(self, half_life=None):
        """The logarithm with base 10 of f times the half-life in seconds: about 3 to 4 if the nuclei before and after look alike, and more if not.

        Without a half-life it's the measured one, as if all decays ended in the ground state.

        >>> round(BetaDecay("t").log_ft(), 2), round(BetaDecay("C-14").log_ft(), 2)
        (3.05, 9.04)
        """
        if half_life is None:
            fraction = self._parent and self._parent.decays.get(self.kind)
            if not fraction or self._parent.half_life is None:
                raise ValueError("this needs the half-life")
            half_life = self._parent.half_life / fraction
        return _rounded(ln(self._moments()[0] * positive(seconds(half_life, "the half-life"), "the half-life")) / ln(Num(10)), 10)


@lru_cache(maxsize=None)
def _points(n):
    """Places and weights of Gauss and Legendre from 0 to 1."""
    from ..calculus import gauss_rule
    return [((1 + x) / 2, w / 2) for x, w in zip(*gauss_rule("legendre", n))]


def gamma_decay_rate(energy, kind, A):
    """About how fast a nucleus sends out light, if only one proton changes its orbit (Weisskopf, 1951).

    Parameters
    ----------
    energy : number, str or Quantity
        Of the light, in MeV.
    kind : str
        "E1", "M1", "E2" and so on: electric or magnetic, and the angular momentum of the light.
    A : int
        How many protons and neutrons the nucleus has.

    Returns
    -------
    Quantity
        The chance per second. The half-life is ln(2) over it.

    Raises
    ------
    ValueError
        If the kind can't be read, or the energy isn't above 0.

    See Also
    --------
    einstein_coefficients : The same for atoms.
    RotatingNucleus.transition_strength : If many protons move together.

    Notes
    -----
    Measured rates of E1 are often 10^5 times slower, and those of E2 in deformed nuclei 100 times faster. Electrons that are thrown out instead of light make it faster too.

    Examples
    --------
    Each step of angular momentum makes it about 10^5 times slower. That's why isomers live so long:

    >>> [f"{1 / gamma_decay_rate(1, kind, 100):.1}" for kind in ("E1", "M1", "E2", "M2")]
    ['5e-16 s', '3e-14 s', '3e-11 s', '2e-9 s']
    """
    kind = str(kind).strip()
    if kind[:1] not in ("E", "M") or not kind[1:].isdigit() or kind[1:] == "0":
        raise ValueError(f'{kind!r} isn\'t a kind such as "E1" or "M2"')
    L, A, E = int(kind[1:]), _count_of(A, "A", 1), positive(mev(energy), "the energy")
    R, k = Num("1.2") * Num(A).root(3), E / hbar_c()
    odd = Num(1)
    for i in range(3, 2 * L + 2, 2):
        odd *= i
    if kind[0] == "E":                                                          # B/e^2, or B/(e/c)^2 for magnetic ones, in fm^(2L)
        B = (Num(3) / (L + 3)) ** 2 * R ** (2 * L) / (4 * pi())
    else:
        from ..constants import atomic_mass, proton_mass
        small = hbar_c() / (2 * proton_mass.value / atomic_mass.value * mass_unit())
        B = Num(10) / pi() * (Num(3) / (L + 3)) ** 2 * R ** (2 * L - 2) * small ** 2
    return shown(8 * pi() * (L + 1) / (L * odd ** 2) * coulomb() / hbar_c() * k ** (2 * L + 1) * B * light_speed(), "1/s")
