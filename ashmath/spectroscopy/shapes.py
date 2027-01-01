"""The shape of a spectral line, and lists of lines."""

from functools import lru_cache

from ..constants import atomic_mass, boltzmann_constant, speed_of_light
from ..core import float_functions as floats
from ..core.functions import ln, pi, sqrt
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..molecular_physics.molecules import MASSES
from ..molecular_physics.rotation import kelvin
from ..physics.quantities import Quantity
from ..stochastic_processes.chances import _positive_number

__all__ = ["natural_width", "doppler_width", "voigt_profile", "voigt_width", "SpectralLine", "LineSpectrum"]


def natural_width(lifetime, lower_lifetime=None):
    """The width of a line because its states don't live forever: 1/(2*pi*lifetime), at half the height.

    Parameters
    ----------
    lifetime : Quantity or number
        How long the upper state lives, in seconds.
    lower_lifetime : Quantity or number, optional
        The same for the lower state, if it isn't the ground state.

    Returns
    -------
    Quantity
        In Hz.

    See Also
    --------
    doppler_width : The width from the motion of the atoms, which is mostly much larger.
    hydrogen_lifetime : For hydrogen.

    Examples
    --------
    >>> round(natural_width(Quantity(16.25, "ns")).to("MHz").value, 3)               # the yellow line of sodium
    9.794
    """
    total = Num(0)
    for t in (lifetime, lower_lifetime):
        if t is not None:
            total += 1 / _positive_number(t.to("s").value if isinstance(t, Quantity) else t, "a lifetime")
    return Quantity(total / (2 * pi()), "Hz")


def doppler_width(line, mass, temperature):
    """The width of a line because the atoms of a gas fly in all directions, at half the height.

    Parameters
    ----------
    line : Quantity or number
        Where the line is: a frequency, an energy, a wave number or a wavelength. The width comes in the same unit.
    mass : number or str
        The mass of one atom or molecule in atomic mass units, or the symbol of an element, such as "Na".
    temperature : Quantity or number
        In kelvins.

    Returns
    -------
    Quantity or Num
        The full width at half the height.

    Raises
    ------
    ValueError
        If the mass or the temperature isn't above 0.

    See Also
    --------
    natural_width : The width that is left without any motion.
    voigt_profile : Both together.

    Notes
    -----
    The shape is the bell curve of Maxwell's speeds, with the width ``line*sqrt(8*ln(2)*k*T/(m*c^2))``.

    Examples
    --------
    >>> round(doppler_width(Quantity(508.8, "THz"), "Na", 400).to("GHz").value, 3)           # the yellow line of sodium
    1.52
    >>> round(doppler_width(2143, 28, 300), 5)                                     # carbon monoxide, in 1/cm
    0.00502
    """
    if isinstance(mass, str):
        if mass not in MASSES:
            raise ValueError(f"the mass of {mass!r} isn't known")
        mass = MASSES[mass]
    m = _positive_number(mass, "the mass") * atomic_mass.value
    part = sqrt(8 * ln(Num(2)) * boltzmann_constant.value * kelvin(temperature) / m) / speed_of_light.value
    return line * part if isinstance(line, Quantity) else _positive_number(line, "the line") * part


@lru_cache(maxsize=1)
def _faddeeva_numbers():
    """Weideman's numbers for w(z) = exp(-z^2)*erfc(-i*z), from 1994."""
    N = 48
    L, M = floats.sqrt(N / floats.sqrt(2)), 2 * N
    values = []
    for k in range(-M + 1, M):
        t = L * floats.tan(k * floats.pi / M / 2)
        values.append((k, floats.exp(-t * t) * (L * L + t * t)))
    return L, [sum(f * floats.cos(n * k * floats.pi / M) for k, f in values) / (2 * M) for n in range(1, N + 1)]


def _faddeeva(x, y):
    """The real part of w(x + i*y) with y >= 0."""
    L, a = _faddeeva_numbers()
    z = complex(x, y)
    below = L - 1j * z
    Z, p = (L + 1j * z) / below, 0j
    for c in reversed(a):
        p = p * Z + c
    return (2 * p / below ** 2 + 1 / floats.sqrt(floats.pi) / below).real


def _profile(x, gauss, lorentz):
    """The height of the line at the distance x, as a float."""
    if not gauss:
        return lorentz / (2 * floats.pi) / (x * x + lorentz * lorentz / 4)
    s = gauss / (2 * floats.sqrt(2 * floats.log(2.0)))
    if not lorentz:
        return floats.exp(-x * x / (2 * s * s)) / (s * floats.sqrt(2 * floats.pi))
    r = s * floats.sqrt(2.0)
    return _faddeeva(x / r, lorentz / 2 / r) / (r * floats.sqrt(floats.pi))


def _widths(gauss, lorentz):
    a, b = (float(_real(w, "a width")) for w in (gauss, lorentz))
    if a < 0 or b < 0 or a + b == 0:
        raise ValueError("the widths can't be below 0, and one must be above 0")
    return a, b


def voigt_profile(x, gauss, lorentz, center=0):
    """The height of a spectral line whose area is 1: a bell curve from the motion, smeared by a Lorentz curve.

    Parameters
    ----------
    x : number
        Where.
    gauss : number
        The width at half the height of the bell curve, such as from `doppler_width`. 0 leaves only the Lorentz curve.
    lorentz : number
        The same for the Lorentz curve, from `natural_width` or from collisions. 0 leaves only the bell curve.
    center : number, optional
        Where the line is.

    Returns
    -------
    Num
        With about 12 digits.

    Raises
    ------
    ValueError
        If a width is below 0, or both are 0.

    See Also
    --------
    voigt_width : The width of both together.
    LineSpectrum.at : A sum of such lines.

    Examples
    --------
    >>> round(voigt_profile(0, 1, 1), 10), round(voigt_profile(3, 1, 1), 10)
    (0.4491109393, 0.0182762908)
    >>> round(voigt_profile(0, 0, 2), 10)                                        # Lorentz: 1/pi
    0.3183098862
    """
    a, b = _widths(gauss, lorentz)
    return _rounded(Num(_profile(float(_real(x, "x") - _real(center, "center")), a, b)), 12)


def voigt_width(gauss, lorentz):
    """The full width at half the height of a line with both widths.

    Parameters
    ----------
    gauss, lorentz : number
        The widths of the two curves.

    Returns
    -------
    Num
        With about 10 digits.

    Raises
    ------
    ValueError
        If a width is below 0, or both are 0.

    See Also
    --------
    voigt_profile : The curve.

    Examples
    --------
    >>> voigt_width(1, 0), voigt_width(0, 1), round(voigt_width(1, 1), 8)
    (1, 1, 1.63759536)
    """
    a, b = _widths(gauss, lorentz)
    half = _profile(0.0, a, b) / 2
    low, high = 0.0, a + b
    for _ in range(60):
        middle = (low + high) / 2
        if _profile(middle, a, b) > half:
            low = middle
        else:
            high = middle
    return _rounded(Num(low + high), 11)


class SpectralLine:
    """One line of a spectrum.

    Parameters
    ----------
    position : number
        The wave number in 1/cm.
    strength : number, optional
        How strong it is.
    label : str, optional
        A name, such as "R(3)".

    See Also
    --------
    LineSpectrum : Many of them.

    Examples
    --------
    >>> line = SpectralLine(15233, label="H-alpha")
    >>> round(line.wavelength.value, 2), line.label
    (656.47, 'H-alpha')
    """

    def __init__(self, position, strength=1, label=""):
        self.position, self.strength, self.label = _real(position, "the position"), _real(strength, "the strength"), label

    @property
    def wavelength(self):
        """The wavelength in vacuum."""
        return Quantity(Num(10 ** 7) / self.position, "nm")

    @property
    def frequency(self):
        """The frequency."""
        return Quantity(self.position * 100 * speed_of_light.value, "Hz")

    def __repr__(self):
        return f"<line {self.label + ' ' if self.label else ''}at {round(self.position, 4)} 1/cm>"


class LineSpectrum:
    """A list of spectral lines, and the curve that a spectrometer would draw.

    Parameters
    ----------
    lines : list
        Each a `SpectralLine`, or (wave number in 1/cm, strength) or (wave number, strength, label).

    See Also
    --------
    hydrogen_spectrum : The lines of an atom with one electron.
    vibrational_spectrum : Those of a molecule.
    voigt_profile : The shape of one line.

    Examples
    --------
    >>> spectrum = LineSpectrum([(100, 1, "a"), (103, 3, "b"), (110, 2, "c")])
    >>> [line.label for line in spectrum.strongest(2)], len(spectrum.between(99, 105))
    (['b', 'c'], 2)
    >>> round(spectrum.at(103, gauss=1, lorentz=0.5), 8)                          # the height of the curve there
    1.8763035
    """

    def __init__(self, lines):
        made = [line if isinstance(line, SpectralLine) else SpectralLine(*line) for line in lines]
        self.lines = sorted(made, key=lambda line: line.position)

    def __len__(self):
        return len(self.lines)

    def __iter__(self):
        return iter(self.lines)

    def __getitem__(self, label):
        """The line with this label, or with this number."""
        if isinstance(label, str):
            for line in self.lines:
                if line.label == label:
                    return line
            raise KeyError(label)
        return self.lines[label]

    def __repr__(self):
        return f"<spectrum with {len(self.lines)} lines>"

    @property
    def positions(self):
        """The wave numbers in 1/cm."""
        return [line.position for line in self.lines]

    @property
    def strengths(self):
        """How strong the lines are."""
        return [line.strength for line in self.lines]

    def strongest(self, count=1):
        """The strongest lines, the strongest first."""
        return sorted(self.lines, key=lambda line: -line.strength)[:count]

    def between(self, low, high):
        """Only the lines between two wave numbers, as a LineSpectrum."""
        return LineSpectrum([line for line in self.lines if low <= line.position <= high])

    def at(self, x, gauss=0, lorentz=0):
        """The height of the curve at the wave number x, if each line has these widths (see `voigt_profile`) and its strength as its area."""
        a, b = _widths(gauss, lorentz)
        x = float(_real(x, "x"))
        return _rounded(Num(sum(float(line.strength) * _profile(x - float(line.position), a, b) for line in self.lines)), 11)
