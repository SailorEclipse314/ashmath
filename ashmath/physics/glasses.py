"""How fast light is in real glasses and crystals, for every color."""

from ..calculus.derivatives import derivative
from ..constants.physical import speed_of_light
from ..core.functions import cos, pi, sin, sqrt
from ..core.num import Num
from .given import read_angle, to_si
from .quantities import Quantity

__all__ = ["OpticalMaterial", "optical_materials"]


# ---------------------------------------------------------------------------
# n**2 from s, the square of the wavelength in micrometers
# ---------------------------------------------------------------------------

def _sellmeier(first, *pairs):
    """first + the sum of B*s/(s - C)"""
    return lambda s: sum((Num(b) * s / (s - Num(c)) for b, c in pairs), Num(first))


def _short(a, b, c, d):
    """a + b/(s - c) - d*s"""
    return lambda s: Num(a) + Num(b) / (s - Num(c)) - Num(d) * s


def _kdp(a, b, c, d, e):
    return lambda s: Num(a) + Num(b) / (s - Num(c)) + Num(d) * s / (s - Num(e))


def _air(s):
    return (1 + Num("0.05792105") / (Num("238.0185") - 1 / s)
            + Num("0.00167917") / (Num("57.362") - 1 / s)) ** 2


# name: (what it is, shortest and longest wavelength in um, ordinary ray, extraordinary ray)
_MATERIALS = {
    "air": ("air at 15 degC and 1 atm, Ciddor 1996", "0.23", "1.69", _air, None),
    "water": ("water at 20 degC, Daimon and Masumura 2007", "0.182", "1.129", _sellmeier(
        1, ("0.5684027565", "0.005101829712"), ("0.1726177391", "0.01821153936"),
        ("0.02086189578", "0.02620722293"), ("0.1130748688", "10.69792721")), None),
    "fused silica": ("glass of pure SiO2, as in fibers, Malitson 1965", "0.21", "6.7", _sellmeier(
        1, ("0.6961663", "0.00467914826"), ("0.4079426", "0.01351206307"),
        ("0.8974794", "97.93400254")), None),
    "BK7": ("the most common glass for lenses, Schott N-BK7", "0.3", "2.5", _sellmeier(
        1, ("1.03961212", "0.00600069867"), ("0.231792344", "0.0200179144"),
        ("1.01046945", "103.560653")), None),
    "SF11": ("dense flint glass for prisms, Schott N-SF11", "0.37", "2.5", _sellmeier(
        1, ("1.73759695", "0.013188707"), ("0.313747346", "0.0623068142"),
        ("1.89878101", "155.23629")), None),
    "CaF2": ("calcium fluoride, Malitson 1963", "0.23", "9.7", _sellmeier(
        1, ("0.5675888", "0.00252642999"), ("0.4710914", "0.01007833280"),
        ("3.8484723", "1200.5559729")), None),
    "MgF2": ("magnesium fluoride, for thin films, Dodge 1984", "0.2", "7", _sellmeier(
        1, ("0.48755108", "0.00188217800"), ("0.39875031", "0.00895188847"),
        ("2.3120353", "566.13559")), _sellmeier(
        1, ("0.41344023", "0.00135737865"), ("0.50497499", "0.00823767167"),
        ("2.4904862", "565.10777")),),
    "sapphire": ("Al2O3, Malitson and Dodge 1972", "0.2", "5", _sellmeier(
        1, ("1.4313493", "0.0052799261"), ("0.65054713", "0.0142382647"), ("5.3414021", "325.017834")),
        _sellmeier(1, ("1.5039759", "0.00548026270"), ("0.55069141", "0.0147994281"),
                   ("6.5927379", "402.89514"))),
    "diamond": ("diamond, Peter 1923", "0.225", "5", _sellmeier(
        1, ("0.3306", "0.030625"), ("4.3356", "0.011236")), None),
    "quartz": ("crystal quartz, Ghosh 1999", "0.198", "2.05", _sellmeier(
        "1.28604141", ("1.07044083", "0.0100585997"), ("1.10202242", "100")), _sellmeier(
        "1.28851804", ("1.09509924", "0.0102101864"), ("1.15662475", "100"))),
    "calcite": ("CaCO3, which shows everything twice, Ghosh 1999", "0.204", "2.17", _sellmeier(
        "1.73358749", ("0.96464345", "0.0194325203"), ("1.82831454", "120")), _sellmeier(
        "1.35859695", ("0.8242783", "0.0106689543"), ("0.14429128", "120"))),
    "BBO": ("beta barium borate, a nonlinear crystal, Kato 1986", "0.22", "1.1", _short(
        "2.7359", "0.01878", "0.01822", "0.01354"), _short("2.3753", "0.01224", "0.01667", "0.01516")),
    "KDP": ("KH2PO4, a nonlinear crystal, Zernike 1964", "0.2", "1.5", _kdp(
        "2.259276", "0.01008956", "0.012942625", "13.00522", "400"), _kdp(
        "2.132668", "0.008637494", "0.012281043", "3.2279924", "400")),
    "LiNbO3": ("lithium niobate, a nonlinear crystal, Zelmon 1997", "0.4", "5", _sellmeier(
        1, ("2.6734", "0.01764"), ("1.229", "0.05914"), ("12.614", "474.6")), _sellmeier(
        1, ("2.9804", "0.02047"), ("0.5981", "0.0666"), ("8.9543", "416.08"))),
}


def optical_materials():
    """The materials that OpticalMaterial knows.

    Returns
    -------
    dict
        For each name what it is, and whose measurements ashmath uses.

    See Also
    --------
    OpticalMaterial : Their index of refraction.

    Examples
    --------
    >>> optical_materials()["BK7"]
    'the most common glass for lenses, Schott N-BK7'
    >>> list(optical_materials())
    ['air', 'water', 'fused silica', 'BK7', 'SF11', 'CaF2', 'MgF2', 'sapphire', 'diamond', 'quartz', 'calcite', 'BBO', 'KDP', 'LiNbO3']
    """
    return {name: row[0] for name, row in _MATERIALS.items()}


class _Radians:
    """An angle in radians, which can carry its slope."""

    def __init__(self, value):
        self.value = value


class OpticalMaterial:
    """A glass, crystal, liquid or gas, with its index of refraction for every color.

    Parameters
    ----------
    name : str
        Its name, such as "BK7", "water" or "calcite". optical_materials() lists them.

    Raises
    ------
    ValueError
        If there is no such material.

    See Also
    --------
    optical_materials : The list.
    phase_matching : Crystals that double the frequency of light.
    thin_films, OpticalSystem : They take the index of refraction.

    Notes
    -----
    Wavelengths are those in empty space. Plain numbers are in m.

    In some crystals light splits into two rays. The ordinary one, "o", has the same index in every
    direction. That of the extraordinary one, "e", depends on the angle between the ray's direction and
    the axis of the crystal. At 90 degrees it differs the most.

    The formulas are fits to measurements, so only about 4 or 5 digits mean something.

    Examples
    --------
    >>> glass = OpticalMaterial("BK7")
    >>> f"{glass.index('587.6 nm'):.5}"
    '1.5168'
    >>> f"{glass.abbe_number():.4}"
    '64.17'
    >>> calcite = OpticalMaterial("calcite")
    >>> [f"{calcite.index('589 nm', ray):.4}" for ray in "oe"]
    ['1.658', '1.486']
    """

    def __init__(self, name):
        found = [n for n in _MATERIALS if n.lower() == str(name).lower()]
        if not found:
            raise ValueError(f"no material is called {name!r}. There are {', '.join(_MATERIALS)}")
        self.name = found[0]
        self.about, low, high, self._o, self._e = _MATERIALS[self.name]
        self._low, self._high = Num(low), Num(high)

    def __repr__(self):
        return f"OpticalMaterial({self.name!r})"

    @property
    def has_two_rays(self):
        """Does it split light into an ordinary and an extraordinary ray?"""
        return self._e is not None

    def _um(self, wavelength):
        w = to_si(wavelength, "m", "the wavelength") * 10 ** 6
        if not self._low <= w <= self._high:
            raise ValueError(f"for {self.name}, wavelengths must be from {self._low} to {self._high} um, "
                             f"not {w:.6} um")
        return w

    def _function(self, ray, angle):
        """n as a function of the wavelength in um."""
        if ray not in ("o", "e"):
            raise ValueError('the ray is "o" for ordinary or "e" for extraordinary')
        if ray == "o":
            return lambda w: sqrt(self._o(w * w))
        if not self.has_two_rays:
            raise ValueError(f"{self.name} has only one ray")
        a = angle.value if isinstance(angle, _Radians) else read_angle(angle)
        c, s = cos(a) ** 2, sin(a) ** 2
        return lambda w: 1 / sqrt(c / self._o(w * w) + s / self._e(w * w))

    def index(self, wavelength, ray="o", angle=90):
        """The index of refraction: how many times slower than in empty space light is.

        Parameters
        ----------
        wavelength : str, Quantity or number
            The wavelength in empty space, in m.
        ray : {"o", "e"}, optional
            The ordinary or the extraordinary ray.
        angle : str, Quantity or number, optional
            For "e", the angle between the light's direction and the axis of the crystal, in degrees.

        Returns
        -------
        Num
            The index.

        Raises
        ------
        ValueError
            If the wavelength is outside of the measurements, or the material has no such ray.
        """
        return self._function(ray, angle)(self._um(wavelength))

    def group_index(self, wavelength, ray="o", angle=90):
        """How many times slower than light in empty space a pulse is.

        Parameters
        ----------
        wavelength, ray, angle
            As for index.

        Returns
        -------
        Num
            n - wavelength*dn/dwavelength.

        Examples
        --------
        >>> f"{OpticalMaterial('fused silica').group_index('1550 nm'):.5}"
        '1.4626'
        """
        n, w = self._function(ray, angle), self._um(wavelength)
        return n(w) - w * derivative(n)(w)

    def pulse_spreading(self, wavelength, ray="o", angle=90):
        """How much the material makes short pulses longer: the group velocity dispersion.

        Parameters
        ----------
        wavelength, ray, angle
            As for index.

        Returns
        -------
        Quantity
            The second derivative of the wave number by omega, in fs^2/mm. It is negative where blue
            light is faster than red.

        Examples
        --------
        >>> silica = OpticalMaterial("fused silica")
        >>> [f"{silica.pulse_spreading(w):.4}" for w in ("800 nm", "1550 nm")]
        ['36.16 fs^2/mm', '-27.95 fs^2/mm']
        """
        n, w = self._function(ray, angle), self._um(wavelength)
        meters = w / 10 ** 6
        value = meters ** 3 / (2 * pi() * speed_of_light.value ** 2) * derivative(n, 2)(w) * 10 ** 12
        return Quantity(value, "s^2/m").to("fs^2/mm")

    def abbe_number(self):
        """How little a glass splits white light into colors.

        Returns
        -------
        Num
            (n_d - 1)/(n_F - n_C), from yellow, blue and red light. It is below 50 for flint glass.
        """
        yellow, blue, red = (self.index(w) for w in ("587.5618 nm", "486.1327 nm", "656.2725 nm"))
        return (yellow - 1) / (blue - red)
