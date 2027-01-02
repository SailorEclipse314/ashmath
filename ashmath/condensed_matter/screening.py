"""How the electrons of a metal hide a charge, and how they swing together."""

from ..constants import bohr_radius, hartree_energy
from ..core import float_functions as floats
from ..core.functions import ln, sqrt
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..physics.quantities import Quantity
from ..solid_state_physics.electrons import _density, _in
from ..solid_state_physics.lattices import angstrom

__all__ = ["ElectronGas", "lindhard_function"]

BOHR, HARTREE = float(bohr_radius.to("angstrom").value), float(hartree_energy.to("eV").value)


def lindhard_function(x, dimension=3):
    """How strongly free electrons at absolute zero answer to a wave, compared with a very long one.

    Parameters
    ----------
    x : number
        The wave number over 2*k_F, where k_F is the one of the fastest electrons. 0 or more.
    dimension : int, optional
        1, 2 or 3.

    Returns
    -------
    Num
        1 for long waves, and falling to 0 for short ones. At x = 1 there is a corner: a kink in 2D, a slope without end in 3D, and infinity in 1D, where chains like to fall into pairs (Peierls).

    Raises
    ------
    ValueError
        If x is below 0, or it's 1 in one dimension.

    See Also
    --------
    ElectronGas.permittivity : Uses it.

    Examples
    --------
    >>> lindhard_function(1), lindhard_function(1, 2), lindhard_function("0.5", 2)
    (0.5, 1, 1)
    >>> round(lindhard_function("0.5"), 10), round(lindhard_function("0.5", 1), 10)
    (0.9119796083, 1.0986122887)
    """
    x = _real(x, "x")
    if x < 0:
        raise ValueError("x must be 0 or more")
    if dimension not in (1, 2, 3):
        raise ValueError("the dimension must be 1, 2 or 3")
    if not x:
        return Num(1)
    if dimension == 2:
        return Num(1) if x <= 1 else 1 - sqrt(1 - 1 / x ** 2)
    if x == 1:
        if dimension == 1:
            raise ValueError("this is infinite at x = 1 in one dimension")
        return Num(1) / 2
    old = Num.precision
    try:
        # for small and large x almost everything cancels
        Num.precision = old + 2 * abs(int(floats.log10(float(x)))) + 10 if 1e-300 < x < 1e300 else old
        L = ln(abs((1 + x) / (1 - x)))
        out = L / (2 * x) if dimension == 1 else (1 + (1 - x ** 2) / (2 * x) * L) / 2
    finally:
        Num.precision = old
    return out + 0


class ElectronGas:
    """Free electrons that feel each other's charge: screening and plasmons, by Lindhard's formula (1954).

    Parameters
    ----------
    metal : str, Quantity or number
        One of 23 metals such as "Cu", or the number of electrons in each m^3.
    mass : number, optional
        The mass of an electron in this material, in masses of a free one.
    background : number, optional
        The relative permittivity of everything else.

    Raises
    ------
    ValueError
        If there is no such metal.

    See Also
    --------
    SommerfeldMetal : Energies and heat of the same gas.
    lindhard_function : The static part without units.
    Plasma.debye_length : Screening in hot gases.

    Notes
    -----
    Each electron answers to the whole field (the random phase approximation). That's good for dense metals, and worse for thin ones such as cesium. The temperature is 0.

    Examples
    --------
    >>> aluminium = ElectronGas("Al")
    >>> f"{aluminium.screening_length:.3}", f"{aluminium.plasmon_energy():.3}"      # measured: 15.0 eV
    ('0.487 angstrom', '15.8 eV')
    """

    def __init__(self, metal, mass=1, background=1):
        n = float(_density(metal)) * 1e-30
        self._mass, self._back = float(_in(mass, "", "the mass")), float(_real(background, "the background"))
        if self._back <= 0:
            raise ValueError("the background must be above 0")
        self._n, self._k = n, (3 * floats.pi ** 2 * n) ** (1 / 3)
        self._swing = HARTREE * BOHR ** 2 / self._mass                            # hbar^2/m in eV*angstrom^2
        self._tf2 = 4 * self._k / (floats.pi * BOHR * self._back / self._mass)

    def __repr__(self):
        return f"<ElectronGas: {self._n * 1e30:.4g} electrons/m^3>"

    @property
    def fermi_wave_number(self):
        """k_F, the wave number of the fastest electrons."""
        return Quantity(_rounded(Num(self._k), 11), "1/angstrom")

    @property
    def screening_length(self):
        """How far the field of a charge gets that moves slowly or not at all, for gentle fields (Thomas and Fermi)."""
        return Quantity(_rounded(Num(1 / floats.sqrt(self._tf2)), 11), "angstrom")

    def _epsilon(self, q, E):
        z, u = q / (2 * self._k), E / (self._swing * self._k * q)
        if not E and z < 1e-3:
            real = 1 - z * z / 3
        elif z + 1 < 1e-2 * u:                                      # everything cancels, so a series for fast waves: -<(k.q)^2>/u^2...
            real = -(1 / (3 * u * u)) * (1 + 3 / (5 * u * u) + z * z / (u * u))
        else:
            real = 0.5
            for a in (z - u, z + u):
                if abs(abs(a) - 1) > 1e-15:
                    real += (1 - a * a) * floats.log(abs((a + 1) / (a - 1))) / (8 * z)
        low = abs(z - u)
        imag = floats.pi / 2 * u if z + u < 1 else floats.pi / (8 * z) * (1 - (z - u) ** 2) if low < 1 else 0.0
        c = self._tf2 / (q * q)
        return 1 + c * real, c * imag

    def permittivity(self, wave_number, energy=0):
        """The relative permittivity for a wave, without the background.

        Parameters
        ----------
        wave_number : number, str or Quantity
            In 1/angstrom, above 0.
        energy : number, str or Quantity, optional
            Its frequency times h, in eV.

        Returns
        -------
        Num
            A complex number if the wave can lift electrons out of the sea and gets weak by that.

        Examples
        --------
        >>> sodium = ElectronGas("Na")
        >>> [round(sodium.permittivity(q), 2) for q in ("0.1", 1, 3)]
        [222.7, 2.99, 1.03]
        """
        q, E = float(_in(wave_number, "1/angstrom", "the wave number")), _electronvolts(energy)
        real, imag = self._epsilon(q, E)
        return _rounded(Num(real), 11) + (_rounded(Num(0, imag), 11) if imag else 0)

    def plasmon_energy(self, wave_number=0):
        """The energy of a wave in which all electrons swing together.

        Parameters
        ----------
        wave_number : number, str or Quantity, optional
            In 1/angstrom. By default a very long wave.

        Returns
        -------
        Quantity
            In eV.

        Raises
        ------
        ValueError
            If the wave is so short that it falls apart into single electrons.

        Examples
        --------
        >>> [f"{ElectronGas('Al').plasmon_energy(q):.4}" for q in (0, "0.5", 1)]
        ['15.8 eV', '16.67 eV', '19.74 eV']
        """
        q = float(_in(wave_number, "1/angstrom", "the wave number", True))
        long = floats.sqrt(4 * floats.pi * self._n * HARTREE * BOHR * self._swing / self._back)
        if q < 1e-6 * self._k:
            return Quantity(_rounded(Num(long), 10), "eV")
        low = self._swing * (self._k * q + q * q / 2) * (1 + 1e-12)
        if self._epsilon(q, low)[0] >= 0:
            raise ValueError("so short waves fall apart into single electrons")
        high = low + 2 * long
        while self._epsilon(q, high)[0] < 0:
            high *= 2
        for _ in range(60):
            middle = (low + high) / 2
            if self._epsilon(q, middle)[0] < 0:
                low = middle
            else:
                high = middle
        return Quantity(_rounded(Num(middle), 9), "eV")

    def screened_potential(self, distance, charge=1):
        """The potential around a charge at rest in the gas, with the ripples that Friedel found.

        Parameters
        ----------
        distance : number, str or Quantity
            In angstrom.
        charge : number, optional
            In elementary charges.

        Returns
        -------
        Quantity
            In V. Far away it goes as cos(2*k_F*r)/r^3, as the electrons can't make waves that are shorter than their own.

        Examples
        --------
        >>> copper = ElectronGas("Cu")
        >>> [f"{copper.screened_potential(r).to('mV'):.3}" for r in (1, 3, "3.8")]
        ['2360 mV', '19.9 mV', '-6.07 mV']
        """
        from ..phonon_theory.vibrations import _gauss
        r, k = angstrom(distance, "the distance"), self._k
        # what the gas adds to 1/r: it falls as 1/q^5, with a corner at 2*k_F
        total, edge = 0.0, 2 * k
        wide = min(k / 2, 6.0 / r)
        for side, far in ((-1, edge), (1, 60 * k)):
            a, step = 0.0, 1e-7 * k
            while a < far * (1 - 1e-12):
                b = min(far, a + step)
                for t, w in _gauss(16):
                    q = edge + side * (a + (b - a) * (1 + t) / 2)
                    total += w * (b - a) / 2 * floats.sin(q * r) / q * (1 / self._epsilon(q, 0)[0] - 1)
                a, step = b, min(4 * step, wide if b < 10 * k else max(wide, min(6.0 / r, b / 2)))
        V = float(_real(charge, "the charge")) * HARTREE * BOHR / (self._back * r) * (1 + 2 / floats.pi * total)
        return Quantity(_rounded(Num(V), 7, 1e-7 / r), "V")


def _electronvolts(E):
    if isinstance(E, str):
        try:
            E = Num(E)
        except ValueError:
            E = Quantity(E)
    E = float(_in(E if isinstance(E, Quantity) else Quantity(Num(E), "eV"), "eV", "the energy", True))
    return E
