"""Lines of atoms: which ones there are, and how strong."""

from functools import lru_cache

from ..atomic_physics.atoms import LETTERS, TermSymbol
from ..constants import (atomic_mass, electron_mass, elementary_charge, fine_structure_constant, planck_constant, rydberg_constant,
                         speed_of_light, vacuum_permittivity)
from ..core.fraction import Fraction
from ..core.functions import pi
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..physics.quantities import Quantity
from ..stochastic_processes.chances import _count_of, _positive_number
from .shapes import LineSpectrum

__all__ = ["broken_rules", "allowed_transition", "einstein_coefficients", "oscillator_strength", "hydrogen_oscillator_strength",
           "hydrogen_lifetime", "hydrogen_spectrum"]


def broken_rules(first, second, kind="E1"):
    """Which selection rules forbid that an atom goes from one level to another by light.

    Parameters
    ----------
    first, second : TermSymbol or str
        The levels, such as "2P3/2o". Mark odd parity with an "o". For "E1" a pair without any "o" counts as not marked.
    kind : str, optional
        "E1" for the electric dipole, which makes all strong lines, "M1" for the magnetic dipole, or "E2" for the electric quadrupole.

    Returns
    -------
    list of str
        The rules that are broken. An empty list if it's allowed.

    Raises
    ------
    ValueError
        If the kind or a symbol isn't known.

    See Also
    --------
    allowed_transition : Only yes or no.

    Notes
    -----
    The rules for J and the parity are exact. Those for S and L hold for light atoms, where the spin and the orbit are nearly free of each other. In heavy atoms
    lines that change S are weak but there, such as that of mercury at 253.7 nm.

    Examples
    --------
    >>> broken_rules("2P3/2o", "2S1/2")                                    # the yellow line of sodium
    []
    >>> broken_rules("3P1o", "1S0")                                        # mercury at 253.7 nm
    ['S must stay the same']
    >>> broken_rules("1S0", "1D2")                                         # the green line of oxygen in northern lights
    ['J can change by at most 1', 'L can change by at most 1']
    >>> broken_rules("1S0", "1D2", "E2")
    []
    """
    a, b = (t if isinstance(t, TermSymbol) else TermSymbol(t) for t in (first, second))
    if kind not in ("E1", "M1", "E2"):
        raise ValueError("the kind must be 'E1', 'M1' or 'E2'")
    out, reach = [], 2 if kind == "E2" else 1
    if kind == "E1":
        if a.odd and b.odd:
            out.append("the parity must change")
    elif a.odd != b.odd:
        out.append("the parity must stay the same")
    if a.J is not None and b.J is not None:
        if abs(a.J - b.J) > reach:
            out.append(f"J can change by at most {reach}")
        elif a.J + b.J < reach:
            out.append("J can't go from 0 to 0" if a.J == b.J == 0 else f"the two J must add up to at least {reach}")
    if a.S != b.S:
        out.append("S must stay the same")
    if kind == "M1":
        if a.L != b.L:
            out.append("L must stay the same")
    elif abs(a.L - b.L) > reach:
        out.append(f"L can change by at most {reach}")
    elif a.L + b.L < reach:
        out.append("L can't go from 0 to 0" if a.L == b.L == 0 else f"the two L must add up to at least {reach}")
    return out


def allowed_transition(first, second, kind="E1"):
    """Does an atom go from one level to another by light?

    Parameters
    ----------
    first, second : TermSymbol or str
        The levels, such as "2P3/2o".
    kind : str, optional
        "E1", "M1" or "E2", see `broken_rules`.

    Returns
    -------
    bool

    Raises
    ------
    ValueError
        If the kind or a symbol isn't known.

    See Also
    --------
    broken_rules : Why not.

    Examples
    --------
    >>> allowed_transition("2P1/2o", "2S1/2"), allowed_transition("2D5/2", "2P1/2o")
    (True, False)
    >>> allowed_transition("2D5/2", "2S1/2"), allowed_transition("2D5/2", "2S1/2", "E2")
    (False, True)
    """
    return not broken_rules(first, second, kind)


def _meters(wavelength):
    if isinstance(wavelength, Quantity):
        return wavelength.to("m").value
    return _positive_number(wavelength, "the wavelength") * Num("1e-9")


def einstein_coefficients(wavelength, strength, lower=1, upper=1):
    """How often atoms give off and take up light, from the oscillator strength of the line.

    Parameters
    ----------
    wavelength : Quantity or number
        A number is in nm.
    strength : number
        The oscillator strength f for taking up light.
    lower, upper : int, optional
        How many states the lower and the upper level have, 2J + 1 each.

    Returns
    -------
    dict
        "A" : how often an excited atom gives off light on its own, in 1/s. "B_down" and "B_up" : how often per density of the energy of light per frequency,
        in m^3/(J*s^2), if light makes it go down or up.

    Raises
    ------
    ValueError
        If a number isn't above 0.

    See Also
    --------
    oscillator_strength : The other way round.

    Examples
    --------
    >>> sodium = einstein_coefficients(589.158, 0.6405, 2, 4)
    >>> round(sodium["A"].value / 10**7, 3), round(sodium["B_up"].value / sodium["B_down"].value, 10)
    (6.154, 2)
    """
    x, f = _meters(wavelength), _positive_number(strength, "the strength")
    g, u = _count_of(lower, "lower", 1), _count_of(upper, "upper", 1)
    A = _per_strength(x) * f * g / u
    down = A * x ** 3 / (8 * pi() * planck_constant.value)
    return {"A": Quantity(A, "1/s"), "B_down": Quantity(down, "m^3/(J*s^2)"), "B_up": Quantity(down * u / g, "m^3/(J*s^2)")}


def _per_strength(x):
    return 2 * pi() * Num(elementary_charge.value) ** 2 / (vacuum_permittivity.value * electron_mass.value * speed_of_light.value * x * x)


def oscillator_strength(wavelength, rate, lower=1, upper=1):
    """How strongly a line takes up light, compared with one electron on a spring, from the rate of giving it off.

    Parameters
    ----------
    wavelength : Quantity or number
        A number is in nm.
    rate : Quantity or number
        Einstein's A, in 1/s.
    lower, upper : int, optional
        How many states the lower and the upper level have, 2J + 1 each.

    Returns
    -------
    Num

    Raises
    ------
    ValueError
        If a number isn't above 0.

    See Also
    --------
    einstein_coefficients : The other way round.
    hydrogen_oscillator_strength : Exactly for hydrogen.

    Examples
    --------
    >>> round(oscillator_strength(589.158, 61540000, 2, 4), 4)                           # the yellow line of sodium
    0.6405
    """
    A = _positive_number(rate.to("1/s").value if isinstance(rate, Quantity) else rate, "the rate")
    return A * _count_of(upper, "upper", 1) / (_count_of(lower, "lower", 1) * _per_strength(_meters(wavelength)))


# ----- hydrogen -----

def _factorial(n):
    out = 1
    for k in range(2, n + 1):
        out *= k
    return out


@lru_cache(maxsize=4096)
def _squared_radius(n, l, n2, l2):
    """The square of the integral of r^3*R1*R2, an exact fraction."""
    def wave(n, l):                                                             # R = sqrt(size)*sum(c*r^power)*exp(-r/n)
        size = Fraction(2, n) ** 3 * Fraction(_factorial(n - l - 1), 2 * n * _factorial(n + l))
        return size, [(l + k, Fraction((-1) ** k * _factorial(n + l), _factorial(n - l - 1 - k) * _factorial(2 * l + 1 + k) * _factorial(k)) * Fraction(2, n) ** (l + k))
                      for k in range(n - l)]
    (s, f), (t, g) = wave(n, l), wave(n2, l2)
    rate = Fraction(1, n) + Fraction(1, n2)
    total = sum(a * b * _factorial(p + q + 3) / rate ** (p + q + 4) for p, a in f for q, b in g)
    return s * t * total ** 2


def _shell(state):
    """(n, l) from "2p" or (2, 1)."""
    if isinstance(state, str):
        text = state.strip()
        if not text[:-1].isdigit() or text[-1] not in LETTERS:
            raise ValueError(f"{state!r} isn't a state like '2p'")
        n, l = int(text[:-1]), LETTERS.index(text[-1])
    else:
        n, l = (_count_of(k, "a quantum number") for k in state)
    if not 0 <= l < n:
        raise ValueError("l must be below n")
    return n, l


def _strength(a, b):
    """The oscillator strength from a to b as a fraction: below 0 if the atom gives off light."""
    (n, l), (n2, l2) = a, b
    if abs(l - l2) != 1:
        return Fraction(0)
    return Fraction(2, 3) * (Fraction(1, 2 * n * n) - Fraction(1, 2 * n2 * n2)) * Fraction(max(l, l2), 2 * l + 1) * _squared_radius(n, l, n2, l2)


def _whole(fraction):
    return Num(fraction.numerator) / fraction.denominator


def hydrogen_oscillator_strength(first, second):
    """The oscillator strength between two states of an atom with one electron, exactly.

    Parameters
    ----------
    first, second : str or (int, int)
        The states: "2p", or n and l.

    Returns
    -------
    Num
        Below 0 if the first one is the higher one, and 0 if l doesn't change by 1. It's the same for each charge of the nucleus.

    Raises
    ------
    ValueError
        If there is no such state.

    See Also
    --------
    HydrogenAtom.decay_rate : How often that happens.
    oscillator_strength : From a measured rate.

    Notes
    -----
    All strengths from one state, those to free electrons included, add up to 1, the number of electrons (Thomas, Reiche and Kuhn).

    Examples
    --------
    >>> round(hydrogen_oscillator_strength("1s", "2p"), 10)                       # 8192/19683
    0.416196718
    >>> round(hydrogen_oscillator_strength("2s", "3p"), 10), round(hydrogen_oscillator_strength("2p", "3d"), 10)
    (0.4348654387, 0.695784702)
    """
    return _whole(_strength(_shell(first), _shell(second)))


@lru_cache(maxsize=1)
def _rate_unit():
    """The rate of giving off light is unit*(energy in hartrees)^2*strength."""
    hartree = 4 * pi() * Num(rydberg_constant.value) * speed_of_light.value                     # 1/s
    return 2 * Num(fine_structure_constant.value) ** 3 * hartree


def _rate(upper, lower):
    gap = Fraction(1, 2 * lower[0] ** 2) - Fraction(1, 2 * upper[0] ** 2)
    return -_strength(upper, lower) * gap ** 2


def hydrogen_lifetime(state, charge=1):
    """How long a state of an atom with one electron lives on average until it gives off light.

    Parameters
    ----------
    state : str or (int, int)
        Such as "2p", or n and l.
    charge : int, optional
        The charge of the nucleus.

    Returns
    -------
    Quantity
        In ns.

    Raises
    ------
    ValueError
        If there is no such state, or no way down with one photon: "1s" and "2s" (which takes 0.12 s with two).

    See Also
    --------
    natural_width : How wide that makes the lines.
    HydrogenAtom.decay_rate : For one way down.

    Examples
    --------
    >>> [round(hydrogen_lifetime(state).value, 2) for state in ("2p", "3s", "3p", "3d")]
    [1.6, 158.3, 5.27, 15.46]
    """
    n, l = _shell(state)
    total = sum((_rate((n, l), (n2, l2)) for l2 in (l - 1, l + 1) if l2 >= 0 for n2 in range(l2 + 1, n)), Fraction(0))
    if not total:
        raise ValueError("this state has no way down with one photon")
    return Quantity(1 / (_rate_unit() * _whole(total) * _count_of(charge, "charge", 1) ** 4), "s").to("ns")


def hydrogen_spectrum(lower=None, highest=8, charge=1, mass=None):
    """The lines of hydrogen, or of another atom with one electron.

    Parameters
    ----------
    lower : int, optional
        Only lines that end at this n: 1 for Lyman's series, 2 for Balmer's, which one can see. Without it, all.
    highest : int, optional
        The largest n to start from.
    charge : int, optional
        The charge of the nucleus.
    mass : number, optional
        The mass of the nucleus in atomic mass units. That of the proton for charge 1, and else a nucleus that stands still.

    Returns
    -------
    LineSpectrum
        Labels such as "3-2". The strength is the mean rate in 1/s over all states of the upper n.

    Raises
    ------
    ValueError
        If no line is left.

    See Also
    --------
    fine_structure_shift : The small splitting, which isn't in here.
    HydrogenAtom : The states.

    Notes
    -----
    Rydberg's formula with the reduced mass: wave number = R*Z^2*(1/n1^2 - 1/n2^2).

    Examples
    --------
    >>> balmer = hydrogen_spectrum(2)
    >>> [(line.label, round(line.wavelength.value, 2)) for line in balmer.lines[:4]]
    [('3-2', 656.47), ('4-2', 486.27), ('5-2', 434.17), ('6-2', 410.29)]
    >>> round(balmer["3-2"].strength / 10**7, 3)
    4.413
    """
    top, Z = _count_of(highest, "highest", 2), _count_of(charge, "charge", 1)
    if mass is None:
        part = 1 / (1 + Num(electron_mass.value) / (Num("1.007276466621") * atomic_mass.value)) if Z == 1 else Num(1)
    else:
        part = 1 / (1 + Num(electron_mass.value) / (_real(mass, "mass") * atomic_mass.value))
    R = Num(rydberg_constant.value) / 100 * part * Z * Z
    lines = []
    for n1 in range(1, top) if lower is None else [_count_of(lower, "lower", 1)]:
        for n2 in range(n1 + 1, top + 1):
            total = sum((2 * l + 1) * _rate((n2, l), (n1, l2)) for l in range(n2) for l2 in (l - 1, l + 1) if 0 <= l2 < n1)
            lines.append((R * _whole(Fraction(1, n1 * n1) - Fraction(1, n2 * n2)), _rounded(_rate_unit() * _whole(total / (n2 * n2)) * Z ** 4, 10), f"{n2}-{n1}"))
    if not lines:
        raise ValueError("highest must be above lower")
    return LineSpectrum(lines)
