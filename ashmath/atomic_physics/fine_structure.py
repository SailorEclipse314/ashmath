"""One electron and a nucleus, with everything that Schrodinger's equation leaves out: relativity, spin, the field of light, and the nucleus."""

from ..constants import electron_moment_anomaly, fine_structure_constant, hartree_energy, planck_constant, proton_electron_ratio, proton_g_factor
from ..core.functions import ln, pi, sqrt
from ..core.num import Num
from ..measure_theory.integrating import _more_digits
from ..physics.quantities import Quantity
from ..stochastic_processes.chances import _count_of, _positive_number
from .atoms import LETTERS, _half

__all__ = ["dirac_energy", "fine_structure_shift", "lamb_shift", "hydrogen_hyperfine"]


def _alpha():
    return Num(fine_structure_constant.value)


def _numbers(n, l, j):
    n, l = _count_of(n, "n", 1), LETTERS.index(l) if isinstance(l, str) and l in LETTERS else _count_of(l, "l")
    twice = _half(j)
    if l >= n:
        raise ValueError("l must be below n")
    if abs(twice - 2 * l) != 1 or twice < 0:
        raise ValueError("j must be l + 1/2 or l - 1/2")
    return n, l, Num(twice) / 2


def _frequency(hartrees):
    """An energy as a frequency with a unit."""
    return Quantity(hartrees * hartree_energy.value / planck_constant.value / 10 ** 6, "MHz")


@_more_digits
def dirac_energy(n, j, charge=1, mass=1):
    """The energy of an electron at a point-like nucleus by Dirac's equation, without its rest energy.

    Parameters
    ----------
    n : int
        The shell.
    j : number or str
        The total angular momentum, from 1/2 to n - 1/2.
    charge : int, optional
        The charge of the nucleus, below 137.
    mass : number, optional
        The reduced mass in units of the electron's, which is right up to terms of the size alpha^2/(mass of the nucleus).

    Returns
    -------
    Num
        The energy in hartrees.

    Raises
    ------
    ValueError
        If there is no such state, or the charge is too large for a point-like nucleus.

    See Also
    --------
    HydrogenAtom : Without relativity.
    fine_structure_shift : The difference, to the lowest order.

    Notes
    -----
    States with the same n and j have the same energy. Only the field of light (`lamb_shift`) and the nucleus tell them apart.

    Examples
    --------
    >>> round(dirac_energy(1, "1/2"), 12)
    -0.500006656597
    >>> split = dirac_energy(2, "3/2") - dirac_energy(2, "1/2")
    >>> round(split * hartree_energy.value/planck_constant.value/10**9, 4)               # the 2p states, in GHz
    10.9496
    """
    n, twice, Z = _count_of(n, "n", 1), _half(j), _positive_number(charge, "the charge")
    if twice % 2 == 0 or not 0 < twice < 2 * n:
        raise ValueError("j must be one of 1/2, 3/2, ..., n - 1/2")
    k, a = Num(twice + 1) / 2, _alpha() * Z
    if a >= k:
        raise ValueError("the charge is too large for a nucleus without a size")
    x = a / (n - k + sqrt(k * k - a * a))
    root = sqrt(1 + x * x)
    return -_positive_number(mass, "mass") * (x / _alpha()) ** 2 / (root * (1 + root))            # 1/root - 1, without losing digits


@_more_digits
def fine_structure_shift(n, l, j, charge=1):
    """What relativity changes about a level of hydrogen, to the lowest order, in three parts.

    Parameters
    ----------
    n, l : int
        The quantum numbers. l can be a letter: "s", "p", "d", ...
    j : number or str
        The total angular momentum, l + 1/2 or l - 1/2.
    charge : int, optional
        The charge of the nucleus.

    Returns
    -------
    dict
        In hartrees: "speed", because a fast electron has more mass; "spin", because its magnet feels the field that it sees when it goes
        around; "contact" (Darwin's term), only for l = 0; and their "total".

    Raises
    ------
    ValueError
        If there is no such state.

    See Also
    --------
    dirac_energy : The exact energy.
    TermSymbol.spin_orbit_energy : Lande's rule for many electrons.

    Examples
    --------
    >>> parts = fine_structure_shift(2, "p", "3/2")
    >>> round(parts["total"] / (dirac_energy(2, "3/2") - HydrogenAtom().energy(2)), 4)
    1
    """
    n, l, j = _numbers(n, l, j)
    Z = _positive_number(charge, "the charge")
    size = _alpha() ** 2 * Z ** 4 / (2 * Num(n) ** 3)
    speed = size * (Num(3) / (4 * n) - 1 / (l + Num(1) / 2))
    spin = size * (j * (j + 1) - l * (l + 1) - Num(3) / 4) / (2 * l * (l + Num(1) / 2) * (l + 1)) if l else Num(0)
    contact = Num(0) if l else size
    return {"speed": speed, "spin": spin, "contact": contact, "total": speed + spin + contact}


# Bethe's logarithms (Drake and Swainson, 1990).
_BETHE = {(1, 0): "2.984128555765498", (2, 0): "2.811769893120563", (2, 1): "-0.030016708630213", (3, 0): "2.767663612491822",
          (3, 1): "-0.038190229385312", (3, 2): "-0.005232148140883", (4, 0): "2.749811840454057", (4, 1): "-0.041954894598086",
          (4, 2): "-0.006740938876975", (4, 3): "-0.001733661482126"}


def lamb_shift(n, l, j, charge=1):
    """How much the field of light itself moves a level of hydrogen away from Dirac's energy.

    Parameters
    ----------
    n, l : int
        The quantum numbers, up to n = 4. l can be a letter.
    j : number or str
        The total angular momentum.
    charge : int, optional
        The charge of the nucleus, a small one.

    Returns
    -------
    Quantity
        The shift as a frequency, in MHz. About 1 in 1000 of it isn't right, because only the first two orders are in it.

    Raises
    ------
    ValueError
        If there is no such state, or n is above 4.

    See Also
    --------
    dirac_energy : Where the shift starts from.
    hydrogen_hyperfine : The splitting by the nucleus, which is often larger.

    Notes
    -----
    The electron trembles in the field, which is there even without light, and so it feels the nucleus a bit less. In 1947 Lamb and Retherford
    measured that 2s is about 1058 MHz above 2p with j = 1/2.

    Examples
    --------
    >>> shift = lamb_shift(2, "s", "1/2") - lamb_shift(2, "p", "1/2")
    >>> round(shift.value)                                          # measured: 1057.85
    1058
    """
    n, l, j = _numbers(n, l, j)
    Z, a = _positive_number(charge, "the charge"), _alpha()
    if (n, l) not in _BETHE:
        raise ValueError("this is only known here for n up to 4")
    part, x = -Num(4) / 3 * Num(_BETHE[n, l]), Z * a
    mass = Num(proton_electron_ratio.value) / (1 + Num(proton_electron_ratio.value)) if Z == 1 else Num(1)
    if l == 0:
        part += Num(4) / 3 * ln(1 / (x * x * mass)) + Num(38) / 45 + 4 * pi() * x * (Num(139) / 128 + Num(5) / 192 - ln(Num(2)) / 2)
    else:                                                        # the spin is a bit stronger as a magnet than Dirac's equation says
        part += (Num(1) / (l + 1) if j > l else -Num(1) / l) / (2 * (2 * l + 1))
    return _frequency(mass ** 3 * a ** 3 * Z ** 4 / (pi() * Num(n) ** 3) * part)


def hydrogen_hyperfine(n=1, l=0, j="1/2", charge=1, g_nucleus=None, mass_ratio=None):
    """The constant A of the energy A*(I . J) between the electron and the magnet of the nucleus.

    Parameters
    ----------
    n, l : int, optional
        The quantum numbers. l can be a letter.
    j : number or str, optional
        The total angular momentum.
    charge : int, optional
        The charge of the nucleus.
    g_nucleus : number, optional
        The g factor of the nucleus in nuclear magnetons. Without it, the proton's.
    mass_ratio : number, optional
        The mass of the nucleus in units of the electron's. Without it, the proton's.

    Returns
    -------
    Quantity
        A as a frequency, in MHz. For a proton the two levels F = 0 and 1 of an s state are A apart.

    Raises
    ------
    ValueError
        If there is no such state.

    See Also
    --------
    CoupledLevels : What a field does to these levels.
    lamb_shift : Another small shift.

    Notes
    -----
    It is ``g_N*alpha^2*Z^3*(m_e/m_p)/(n^3*j(j+1)(2l+1))`` hartrees for an electron that counts as a magnet with g = 2. For s states the measured g and the
    first correction of light are in it. The size of the proton isn't, which makes about 30 parts in a million.

    Examples
    --------
    The line of hydrogen at 21 cm, which radio telescopes see, is at 1420.4 MHz:

    >>> A = hydrogen_hyperfine()
    >>> round(A.value, 1), round((speed_of_light() / A).to("cm").value, 2)
    (1420.5, 21.11)
    """
    n, l, j = _numbers(n, l, j)
    Z, a, ratio = _positive_number(charge, "the charge"), _alpha(), Num(proton_electron_ratio.value)
    g = Num(proton_g_factor.value) if g_nucleus is None else Num(g_nucleus)
    heavy = ratio if mass_ratio is None else _positive_number(mass_ratio, "mass_ratio")
    size = g * a * a * Z ** 3 / ratio * (heavy / (1 + heavy)) ** 3 / (Num(n) ** 3 * j * (j + 1) * (2 * l + 1))
    if l == 0:
        size *= 1 + Num(electron_moment_anomaly.value) + Num(3) / 2 * (Z * a) ** 2 - Z * a * a * (Num(5) / 2 - ln(Num(2)))
    return _frequency(size)
