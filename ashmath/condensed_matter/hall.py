"""Flat layers of electrons in a strong magnetic field: Landau's levels, and resistances that are the same in every laboratory."""

from ..constants import electron_mass, elementary_charge, reduced_planck_constant, bohr_magneton, von_klitzing_constant
from ..core import float_functions as floats
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..physics.quantities import Quantity
from ..solid_state_physics.electrons import _in
from ..stochastic_processes.chances import _count_of

__all__ = ["LandauLevels", "lattice_hall_numbers"]

Q, HBAR = float(elementary_charge.value), float(reduced_planck_constant.value)
KLITZING = von_klitzing_constant.value
FLUX = 2 * floats.pi * HBAR / Q                                                       # h/e


class LandauLevels:
    """A flat layer of electrons in a magnetic field, where the quantum Hall effect lives.

    Parameters
    ----------
    density : number, str or Quantity
        How many electrons the layer has. Plain numbers are for each cm^2. For graphene they are those above the point where the bands touch, and can be below 0.
    mass : number, optional
        The mass of an electron, in masses of a free one. By default 0.067 for gallium arsenide.
    velocity : number, str or Quantity, optional
        For electrons without mass, as in graphene, their speed in m/s. Then `mass` doesn't count.
    g : number, optional
        How strongly the field splits the two spins. 0 leaves both at the same energy.
    valleys : int, optional
        How many equal valleys the band has: 2 for graphene, and by default 1.
    width : number, optional
        How much disorder smears each level, in eV.

    Raises
    ------
    ValueError
        If the mass or the width isn't above 0.

    See Also
    --------
    landau_level : One level in units of your choice.
    DrudeMetal.hall_coefficient : The effect in weak fields.
    lattice_hall_numbers : Fields so strong that they feel the lattice.

    Notes
    -----
    Most states of a smeared level are stuck at some impurity, and only those in its middle carry current. So while the chemical potential moves through stuck states the resistance stays the same,
    and it's von Klitzing's constant divided by a whole number (1980). How the steps are rounded depends on the sample. Here the states that carry current have a tenth of `width`, and the electrons
    don't feel each other, so there are no fractions.

    Examples
    --------
    >>> layer = LandauLevels("3e11", g="0.4")
    >>> round(layer.filling(4), 3), [f"{E:.3}" for E in layer.energies(4, 2)]
    (3.102, ['3.41 meV', '3.5 meV'])
    >>> f"{layer.hall_resistance(6):.6}", f"{LandauLevels('3e11').hall_resistance(6):.6}"        # with and without split spins, and the filling 2
    ('12906.4 ohm', '12906.4 ohm')
    >>> graphene = LandauLevels("1e12", velocity=1e6, valleys=2)
    >>> f"{graphene.hall_resistance(7):.6}"                                              # 2, 6, 10, ... states
    '4302.13 ohm'
    """

    def __init__(self, density, mass="0.067", velocity=None, g=0, valleys=1, width="0.0005"):
        if isinstance(density, str):
            try:
                density = Num(density)
            except ValueError:
                density = Quantity(density)
        n = float(density.to("1/cm^2").value if isinstance(density, Quantity) else _real(density, "the density"))
        self._speed = None if velocity is None else float(_in(velocity, "m/s", "the velocity"))
        if n <= 0 and self._speed is None:
            raise ValueError("the density must be above 0")
        self._n, self._m = n * 1e4, float(_in(mass, "", "the mass")) * float(electron_mass.value)
        self._g, self._valleys, self._wide = float(_real(g, "g")), _count_of(valleys, "valleys", 1), float(_in(width, "", "the width"))

    def __repr__(self):
        return f"<LandauLevels: {self._n / 1e4:.3g} electrons/cm^2>"

    def _field(self, field):
        return float(_in(field, "T", "the field"))

    def magnetic_length(self, field):
        """The radius of the smallest circle that an electron can go, for a field in teslas.

        >>> f"{LandauLevels('3e11').magnetic_length(10):.3}"
        '8.11 nm'
        """
        return Quantity(_rounded(Num(floats.sqrt(HBAR / (Q * self._field(field))) * 1e9), 10), "nm")

    def degeneracy(self, field):
        """How many electrons fit in one level of one spin and one valley for each cm^2: one for each quantum of the magnetic flux."""
        return Quantity(_rounded(Num(self._field(field) / FLUX / 1e4), 10), "1/cm^2")

    def filling(self, field):
        """How many levels are full."""
        return _rounded(Num(self._n * FLUX / self._field(field)), 10)

    def _levels(self, B, reach):
        """[(energy in eV, how many levels are there together)] up to an energy. Without mass also those below 0, down to the same distance."""
        half = self._g * float(bohr_magneton.value) * B / Q / 2
        spins = [(-half, 1), (half, 1)] if half else [(0.0, 2)]
        if self._speed is None:
            step = HBAR * Q * B / self._m / Q
            plain = [(n + 0.5) * step for n in range(int(max(0.0, reach) / step) + 3)]
        else:
            step = self._speed * floats.sqrt(2 * Q * HBAR * B) / Q
            count = int((max(0.0, reach) / step) ** 2) + 3
            plain = [(1 if n > 0 else -1) * step * floats.sqrt(abs(n)) for n in range(-count, count + 1)]
        return sorted((E + s, many * self._valleys) for E in plain for s, many in spins)

    def energies(self, field, count=5):
        """The first different levels, from the lowest one, or without mass from the one at 0 up."""
        B, count = self._field(field), _count_of(count, "count", 1)
        reach = 1e-4
        while True:
            levels = [E for E, _ in self._levels(B, reach) if self._speed is None or E >= -abs(self._g) * B * 1e-4]
            if len(levels) >= count + 2:
                return [Quantity(_rounded(Num(E * 1000), 9, 1e-2), "meV") for E in levels[:count]]
            reach *= 2

    def _potential(self, B):
        """(chemical potential in eV, levels) for levels that are smeared as a bell."""
        nu = self._n * FLUX / B
        reach = self._reach(B, abs(nu))
        levels = self._levels(B, reach)
        sea = 0.0 if self._speed is None else sum(many for _, many in levels) / 2          # the full bands below count as nothing
        low, high = levels[0][0] - 10 * self._wide, levels[-1][0] + 10 * self._wide
        for _ in range(70):
            mu = (low + high) / 2
            if sum([many * floats.erfc((E - mu) / (floats.sqrt(2.0) * self._wide)) / 2 for E, many in levels]) - sea < nu:
                low = mu
            else:
                high = mu
        return mu, levels, sea

    def _reach(self, B, nu):
        """An energy above the last level that has electrons."""
        n = nu / (2 * self._valleys) + 2
        spin = abs(self._g) * float(bohr_magneton.value) * B / Q
        if self._speed is None:
            return (n + 1) * HBAR * B / self._m + spin
        return self._speed * floats.sqrt(2 * Q * HBAR * B * (n + 1)) / Q + spin

    def chemical_potential(self, field):
        """The energy up to which the states are full. With a growing field it follows a level up and then falls down to the one below."""
        return Quantity(_rounded(Num(self._potential(self._field(field))[0] * 1000), 8, 1e-2), "meV")

    def _conductances(self, field, temperature):
        """(across, along) in units of e^2/h."""
        B, T = self._field(field), float(_in(temperature, "K", "the temperature", True))
        mu, levels, sea = self._potential(B)
        # the middle of a level carries the current, and heat smears the step too
        narrow = self._wide / 10
        core = floats.sqrt(narrow ** 2 + (1.7 * 8.617333262e-5 * T) ** 2)
        across = along = 0.0
        for E, many in levels:
            x = (mu - E) / (floats.sqrt(2.0) * core)
            across += many * floats.erfc(-x) / 2
            order = E ** 2 / self._levels(B, 0.0)[-1][0] ** 2 if self._speed else E / (HBAR * B / self._m)
            along += many * narrow / core * max(0.5, order) * floats.exp(-min(x * x, 700.0)) / floats.pi
        return across - sea, along

    def hall_resistance(self, field, temperature=0):
        """The voltage across the layer over the current along it.

        Parameters
        ----------
        field : number, str or Quantity
            The magnetic field in T.
        temperature : number, str or Quantity, optional
            In K. Heat rounds the steps.

        Returns
        -------
        Quantity
            In ohm. On a step it's 25812.807 ohm over a whole number.

        Raises
        ------
        ValueError
            If the layer has as many holes as electrons, where nothing is left.

        Examples
        --------
        >>> layer = LandauLevels("3e11")
        >>> [round(layer.hall_resistance(B).value) for B in ("5.5", 6, "6.5", 3)]      # a step, and a smaller one
        [12906, 12906, 12906, 6453]
        """
        xy, xx = self._conductances(field, temperature)
        if not xy * xy + xx * xx:
            raise ValueError("there are no charges left that can move")
        return Quantity(_rounded(KLITZING * Num(xy) / Num(xy * xy + xx * xx), 10), "ohm")

    def resistance_along(self, field, temperature=0):
        """The resistance along the layer, for a square. It's almost 0 on the steps, and has a peak between them."""
        xy, xx = self._conductances(field, temperature)
        if not xy * xy + xx * xx:
            raise ValueError("there are no charges left that can move")
        return Quantity(_rounded(KLITZING * Num(xx) / Num(xy * xy + xx * xx), 8, 1), "ohm")


def lattice_hall_numbers(p, q):
    """The whole numbers of the quantum Hall effect on a square lattice in a field so strong that it feels the atoms (Thouless, Kohmoto, Nightingale and den Nijs, 1982).

    Parameters
    ----------
    p, q : int
        The magnetic flux through each square of the lattice is p/q quanta h/e, where p and q have no common factor.

    Returns
    -------
    list of int or None
        The energies fall into q bands. For each of the q - 1 gaps, from the lowest, the Hall conductance in units of e^2/h and for one spin. For even q the two middle bands touch, and there is None.

    Raises
    ------
    ValueError
        If p and q have a common factor or aren't above 0.

    See Also
    --------
    RotationAlgebra : The bands themselves, Hofstadter's butterfly.
    LandauLevels : Weaker fields.

    Notes
    -----
    With r full bands it's the t with ``r = q*s + p*t`` and ``|t| < q/2``. If the field points the other way, all signs change.

    Examples
    --------
    >>> lattice_hall_numbers(1, 5), lattice_hall_numbers(2, 5), lattice_hall_numbers(1, 4)
    ([1, 2, -2, -1], [-2, 1, -1, 2], [1, None, -1])
    """
    p, q = _count_of(p, "p", 1), _count_of(q, "q", 1)
    if floats.gcd(p, q) != 1:
        raise ValueError("p and q have a common factor")
    out = []
    for r in range(1, q):
        t = r * pow(p, -1, q) % q
        out.append(None if 2 * t == q else t if 2 * t < q else t - q)
    return out
