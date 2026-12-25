"""Metal pipes and boxes that hold electromagnetic waves."""

from ..core.functions import cos, pi, sin, sqrt
from ..core.num import Num
from ..core.vector import Vector
from .electromagnetism import ElectromagneticField, _medium
from .given import to_si, whole
from .quantities import Quantity

__all__ = ["Waveguide"]


class Waveguide:
    """A metal pipe with a rectangular inside, which guides microwaves.

    Parameters
    ----------
    width, height : str, Quantity or number
        The inside from 0 to width along x and from 0 to height along y, in m. The waves go along z.
    medium : Medium, optional
        What it is filled with, without a conductivity.

    Raises
    ------
    ValueError
        If a length isn't more than 0, or the medium conducts.

    See Also
    --------
    plane_wave : Waves in open space.
    ElectromagneticField : What .field gives.

    Notes
    -----
    A mode has a kind and two whole numbers, such as ("TE", 1, 0). TE modes have no electric field
    along the pipe, and TM modes no magnetic one. For TE one of the numbers can be 0, for TM none.

    Every mode has a lowest frequency, its cutoff. Below it the wave can't go through. The walls are
    taken to conduct perfectly.

    Examples
    --------
    The standard pipe for 8.2 to 12.4 GHz lets only one mode through at 10 GHz:

    >>> pipe = Waveguide("22.86 mm", "10.16 mm")
    >>> pipe.modes("10 GHz")
    [('TE', 1, 0)]
    >>> f"{pipe.cutoff(1, 0).to('GHz'):.4}"
    '6.557 GHz'
    >>> f"{pipe.wavelength('10 GHz', 1, 0).to('mm'):.4}"
    '39.71 mm'
    """

    def __init__(self, width, height, medium=None):
        self.medium = _medium(medium)
        if self.medium.conductivity:
            raise ValueError("the waveguide needs a filling that doesn't conduct")
        self._a, self._b = to_si(width, "m", "the width", above=0), to_si(height, "m", "the height", above=0)

    def __repr__(self):
        return f"Waveguide('{self._a} m', '{self._b} m')"

    def _kc(self, m, n):
        m, n = whole(m, "m"), whole(n, "n")
        if not m and not n:
            raise ValueError("m and n can't both be 0")
        return sqrt((m * pi() / self._a) ** 2 + (n * pi() / self._b) ** 2)

    def _kz(self, frequency, m, n):
        k = 2 * pi() * to_si(frequency, "Hz", "the frequency", above=0) / self.medium.speed
        kc = self._kc(m, n)
        if k <= kc:
            raise ValueError("this mode doesn't go through below its cutoff frequency")
        return sqrt(k * k - kc * kc)

    def cutoff(self, m, n):
        """The lowest frequency at which a mode goes through.

        Parameters
        ----------
        m, n : int
            How many half waves there are along the width and the height.

        Returns
        -------
        Quantity
            The frequency, in Hz.
        """
        return Quantity(self._kc(m, n) * self.medium.speed / (2 * pi()), "Hz")

    def modes(self, frequency):
        """The modes that go through at a frequency.

        Parameters
        ----------
        frequency : str, Quantity or number
            The frequency, in Hz.

        Returns
        -------
        list of tuple
            (kind, m, n) for each, the lowest cutoff first.

        Examples
        --------
        >>> Waveguide("2 cm", "1 cm").modes("17 GHz")
        [('TE', 1, 0), ('TE', 2, 0), ('TE', 0, 1), ('TE', 1, 1), ('TM', 1, 1)]
        """
        f = to_si(frequency, "Hz", "the frequency", above=0)
        most = 2 * f / self.medium.speed
        found = [(self.cutoff(m, n).value, kind, m, n)
                 for m in range(int(most * self._a) + 1) for n in range(int(most * self._b) + 1) if m or n
                 for kind in (("TE", "TM") if m and n else ("TE",))]
        low = Num(10) ** (5 - Num.precision)                     # two that are the same stay in order
        found = [mode for mode in found if mode[0] < f * (1 - low)]
        return [mode[1:] for mode in sorted(found, key=lambda x: (Num(f"{x[0]:.30}"), x[1], x[3], x[2]))]

    def wavelength(self, frequency, m, n):
        """The wavelength along the pipe. It is longer than in open space.

        Parameters
        ----------
        frequency : str, Quantity or number
            The frequency, in Hz.
        m, n : int
            The mode.

        Returns
        -------
        Quantity
            The wavelength, in m.
        """
        return Quantity(2 * pi() / self._kz(frequency, m, n), "m")

    def speeds(self, frequency, m, n):
        """How fast the crests go, and how fast a signal goes.

        Parameters
        ----------
        frequency : str, Quantity or number
            The frequency, in Hz.
        m, n : int
            The mode.

        Returns
        -------
        tuple of Quantity
            The phase velocity, which is above the speed of light, and the group velocity, which is
            below it. Their product is the speed of light squared.

        Examples
        --------
        >>> [f"{v.to('c'):.4}" for v in Waveguide("22.86 mm", "10.16 mm").speeds("10 GHz", 1, 0)]
        ['1.324 c', '0.755 c']
        """
        v = 2 * pi() * to_si(frequency, "Hz", "the frequency") / self._kz(frequency, m, n)
        return Quantity(v, "m/s"), Quantity(self.medium.speed ** 2 / v, "m/s")

    def impedance(self, frequency, kind, m, n):
        """The electric field divided by the magnetic field H, across the pipe.

        Parameters
        ----------
        frequency : str, Quantity or number
            The frequency, in Hz.
        kind : {"TE", "TM"}
            The kind of mode.
        m, n : int
            The mode.

        Returns
        -------
        Quantity
            The impedance, in ohms.

        Examples
        --------
        >>> f"{Waveguide('22.86 mm', '10.16 mm').impedance('10 GHz', 'TE', 1, 0):.4}"
        '499 ohm'
        """
        self._check(kind, m, n)
        w = 2 * pi() * to_si(frequency, "Hz", "the frequency")
        k = self._kz(frequency, m, n)
        return Quantity(w * self.medium.mu / k if kind == "TE" else k / (w * self.medium.epsilon), "ohm")

    @staticmethod
    def _check(kind, m, n):
        if kind not in ("TE", "TM"):
            raise ValueError('the kind of mode is "TE" or "TM"')
        if kind == "TM" and not (m and n):
            raise ValueError("for a TM mode, m and n must be 1 or more")

    def field(self, frequency, kind="TE", m=1, n=0, amplitude=1):
        """The fields of a mode.

        Parameters
        ----------
        frequency : str, Quantity or number
            The frequency, in Hz.
        kind : {"TE", "TM"}, optional
            The kind of mode.
        m, n : int, optional
            The mode.
        amplitude : number, optional
            The largest field along the pipe: B in T for TE, and E in V/m for TM.

        Returns
        -------
        ElectromagneticField
            The wave inside the pipe, which goes along z.

        Examples
        --------
        >>> pipe = Waveguide(2, 1, Medium.natural())
        >>> wave = pipe.field(1, "TM", 1, 1)
        >>> wave.obeys_maxwell()
        True
        >>> wave.E(0.5, 0, 0.3, 0.2)[0]                 # 0 along the wall
        Num('0')
        """
        self._check(kind, m, n)
        kz, kc = self._kz(frequency, m, n), self._kc(m, n)
        w, top = 2 * pi() * to_si(frequency, "Hz", "the frequency"), Num(amplitude)
        kx, ky, c2 = m * pi() / self._a, n * pi() / self._b, self.medium.speed ** 2
        side = top / (kc * kc)
        if kind == "TE":
            def E(x, y, z, t):
                s = sin(kz * z - w * t) * side * w
                return Vector(s * ky * cos(kx * x) * sin(ky * y), -s * kx * sin(kx * x) * cos(ky * y), 0)

            def B(x, y, z, t):
                s = sin(kz * z - w * t) * side * kz
                return Vector(s * kx * sin(kx * x) * cos(ky * y), s * ky * cos(kx * x) * sin(ky * y),
                              top * cos(kx * x) * cos(ky * y) * cos(kz * z - w * t))
        else:
            def E(x, y, z, t):
                s = sin(kz * z - w * t) * side * kz
                return Vector(-s * kx * cos(kx * x) * sin(ky * y), -s * ky * sin(kx * x) * cos(ky * y),
                              top * sin(kx * x) * sin(ky * y) * cos(kz * z - w * t))

            def B(x, y, z, t):
                s = sin(kz * z - w * t) * side * w / c2
                return Vector(s * ky * sin(kx * x) * cos(ky * y), -s * kx * cos(kx * x) * sin(ky * y), 0)
        return ElectromagneticField(E, B, self.medium)

    def resonances(self, length, count=5):
        """The lowest frequencies of a closed box made of a piece of this pipe.

        Parameters
        ----------
        length : str, Quantity or number
            How long the piece is, in m.
        count : int, optional
            How many frequencies.

        Returns
        -------
        list of tuple
            (frequency, m, n, p) for each, where p counts the half waves along the length. TE and TM
            modes with the same numbers have the same frequency and are listed once.

        Examples
        --------
        >>> [(f"{f.to('GHz'):.4}", m, n, p) for f, m, n, p in Waveguide("3 cm", "2 cm").resonances("4 cm", 2)]
        [('6.246 GHz', 1, 0, 1), ('8.379 GHz', 0, 1, 1)]
        """
        d, count, v = to_si(length, "m", "the length", above=0), whole(count, "count", 1), self.medium.speed
        sides, high = (self._a, self._b, d), 1
        longest = max(sides)
        while True:
            # every mode below this frequency has numbers up to `most`
            top, most = v * high / (2 * longest), [int(high * s / longest) for s in sides]
            found = [(v / 2 * sqrt((m / sides[0]) ** 2 + (n / sides[1]) ** 2 + (p / sides[2]) ** 2), m, n, p)
                     for m in range(most[0] + 1) for n in range(most[1] + 1) for p in range(most[2] + 1)
                     if (m > 0) + (n > 0) + (p > 0) >= 2]
            found = sorted(x for x in found if x[0] <= top)
            if len(found) >= count:
                return [(Quantity(f, "Hz"), m, n, p) for f, m, n, p in found[:count]]
            high *= 2
