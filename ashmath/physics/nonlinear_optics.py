"""Light that is bright enough to change what it goes through: new colors, and solitons."""

from ..calculus.roots import find_root
from ..constants.physical import speed_of_light
from ..core import float_functions as floats
from ..core.functions import atan, cos, exp, pi, sin, sqrt, tan
from ..core.num import I, Num
from ..core.vector import Vector
from ..differential_equations.ode import solve_ode
from ..special.elliptic import ellipfun
from .given import degrees, read_angle, to_si, whole
from .glasses import OpticalMaterial, _Radians
from .quantities import Quantity

__all__ = ["phase_matching", "second_harmonic", "wave_mixing", "fiber_pulse"]


def _epsilon():
    from .electromagnetism import Medium
    return Medium().epsilon


def phase_matching(crystal, wavelength, second=None, kind=1):
    """How to cut a crystal so that it adds the frequencies of two beams.

    Parameters
    ----------
    crystal : str or OpticalMaterial
        The crystal, such as "BBO", "KDP" or "LiNbO3".
    wavelength : str, Quantity or number
        The wavelength of the light that goes in, in m.
    second : str, Quantity or number, optional
        The wavelength of the second beam. Without it that is the same as the first, and the crystal
        doubles the frequency.
    kind : {1, 2}, optional
        In kind 1 the two beams have the same polarization, in kind 2 they are at a right angle. The
        first beam is then the ordinary one.

    Returns
    -------
    dict
        ``"angle"``: between the light and the axis of the crystal. ``"wavelength"``: of the new light.
        ``"indices"``: of the first, the second and the new beam. ``"walk_off"``: the angle at which
        the energy of an extraordinary beam drifts away from the others.

    Raises
    ------
    ValueError
        If no angle works, or the crystal has only one ray.

    See Also
    --------
    second_harmonic : How much light gets doubled.
    OpticalMaterial : The indices.

    Notes
    -----
    New light only builds up if it stays in step with the old: n3/wavelength3 = n1/wavelength1 +
    n2/wavelength2. Blue light is slower than red, but as the extraordinary ray it can be as fast.

    Examples
    --------
    From infrared to green with a crystal of BBO, as in green lasers:

    >>> match = phase_matching("BBO", "1064 nm")
    >>> f"{match['wavelength'].to('nm')}", f"{match['angle']:.3}", f"{match['walk_off']:.3}"
    ('532 nm', '22.8 deg', '3.19 deg')
    >>> f"{phase_matching('KDP', '1064 nm', kind=2)['angle']:.3}"
    '59.1 deg'
    """
    if not isinstance(crystal, OpticalMaterial):
        crystal = OpticalMaterial(crystal)
    if not crystal.has_two_rays:
        raise ValueError(f"{crystal.name} has only one ray, so its beams can't stay in step")
    if kind not in (1, 2):
        raise ValueError("kind must be 1 or 2")
    w1 = to_si(wavelength, "m", "the wavelength", above=0)
    w2 = w1 if second is None else to_si(second, "m", "the second wavelength", above=0)
    w3 = 1 / (1 / w1 + 1 / w2)
    negative = crystal.index(w1, "e") < crystal.index(w1, "o")     # is the e ray the fast one?
    rays = ("oo" if kind == 1 else "oe") + "e" if negative else ("ee" if kind == 1 else "oe") + "o"

    def indices(a):
        return [crystal.index(w, ray, _Radians(a)) for w, ray in zip((w1, w2, w3), rays)]

    def gap(a):
        n1, n2, n3 = indices(a)
        return n3 / w3 - n1 / w1 - n2 / w2
    low, high = Num(0), pi() / 2
    if (gap(low) > 0) == (gap(high) > 0):
        raise ValueError(f"{crystal.name} can't do this: no angle keeps the beams in step")
    a = find_root(gap, [low, high])
    drift = [w for w, ray in zip((w1, w2, w3), rays) if ray == "e"][-1]
    o, e = crystal.index(drift, "o") ** 2, crystal.index(drift, "e") ** 2
    return {"angle": degrees(a), "wavelength": Quantity(w3, "m"), "indices": indices(a),
            "walk_off": degrees(abs(atan(o / e * tan(a)) - a))}


def second_harmonic(intensity, length, wavelength, d_eff, index=1, index_2=None, mismatch=0):
    """How much light a crystal turns into light of twice the frequency.

    Parameters
    ----------
    intensity : str, Quantity or number
        How bright the light is that goes in, in W/m^2.
    length : str, Quantity or number
        The length of the crystal, in m.
    wavelength : str, Quantity or number
        The wavelength of the light that goes in, in empty space, in m.
    d_eff : str, Quantity or number
        How strongly the crystal does this, in m/V. For BBO it is about 2 pm/V.
    index, index_2 : number
        The index of refraction for the old and for the new light. Without index_2 both are the same.
    mismatch : str, Quantity or number, optional
        How far the two get out of step: k_2 - 2 k_1, in 1/m.

    Returns
    -------
    Num
        The part of the light that is doubled, from 0 to 1. It is exact for wide beams, also where most
        of the light is used up.

    See Also
    --------
    phase_matching : How to get a mismatch of 0.
    wave_mixing : Three different beams.

    Examples
    --------
    >>> green = second_harmonic("1 GW/cm^2", "5 mm", "1064 nm", "2 pm/V", 1.655)
    >>> f"{green:.4}"
    '0.9681'

    If the light gets out of step, much less is left:

    >>> f"{second_harmonic('1 GW/cm^2', '5 mm', '1064 nm', '2 pm/V', 1.655, mismatch='10 1/cm'):.4}"
    '0.1524'
    """
    i, l = to_si(intensity, "W/m^2", "the intensity", low=0), to_si(length, "m", "the length", low=0)
    w, d = to_si(wavelength, "m", "the wavelength", above=0), to_si(d_eff, "m/V", "d_eff")
    n = to_si(index, "", "the index", above=0)
    n_2 = n if index_2 is None else to_si(index_2, "", "the second index", above=0)
    out = abs(to_si(mismatch, "1/m", "the mismatch"))
    rate = sqrt(8 * pi() ** 2 * d ** 2 * i / (_epsilon() * speed_of_light.value * n ** 2 * n_2 * w ** 2))
    if not rate or not l:
        return Num(0)
    quarter = out / rate / 4
    v = 1 / (quarter + sqrt(1 + quarter ** 2))
    return (v * ellipfun("sn", rate * l / v, v ** 4)) ** 2


def wave_mixing(intensities, wavelengths, indices, d_eff, length, mismatch=0, phase=0, precision=10):
    """Three beams in a crystal that give light to each other.

    Parameters
    ----------
    intensities : list
        How bright the three beams are at the start, in W/m^2. One of them can be 0.
    wavelengths : list
        The wavelengths of the first two beams in empty space, in m. The third has the sum of their
        frequencies.
    indices : list of number
        The index of refraction for each of the three.
    d_eff : str, Quantity or number
        How strongly the crystal does this, in m/V.
    length : str, Quantity or number
        The length of the crystal, in m.
    mismatch : str, Quantity or number, optional
        k_1 + k_2 - k_3, in 1/m.
    phase : str, Quantity or number, optional
        How far the third beam is ahead of the first two at the start, in degrees.
    precision : int, optional
        How many digits you want.

    Returns
    -------
    function
        The three intensities in W/m^2 as a Vector, a function of the place in the crystal, in m.

    Raises
    ------
    ValueError
        If the lists have the wrong length.

    See Also
    --------
    second_harmonic : If the first two beams are one and the same.
    phase_matching : How to cut the crystal.

    Notes
    -----
    With a strong third beam and a weak first one, this is an optical parametric amplifier: the third
    makes the first stronger, and the second is new.

    Examples
    --------
    A strong green beam makes a weak infrared one 23 times brighter:

    >>> beams = wave_mixing(["1 MW/cm^2", 0, "1 GW/cm^2"], ["800 nm", "1588 nm"],
    ...                     [1.66, 1.65, 1.66], "2 pm/V", "5 mm")
    >>> f"{beams('5 mm')[0] / beams(0)[0]:.3}"
    '23.5'
    """
    if len(intensities) != 3 or len(wavelengths) != 2 or len(indices) != 3:
        raise ValueError("give 3 intensities, 2 wavelengths and 3 indices")
    start = [to_si(i, "W/m^2", "an intensity", low=0) for i in intensities]
    n = [to_si(i, "", "an index", above=0) for i in indices]
    w1, w2 = (to_si(w, "m", "a wavelength", above=0) for w in wavelengths)
    c, d = speed_of_light.value, to_si(d_eff, "m/V", "d_eff")
    l, out = to_si(length, "m", "the length", above=0), to_si(mismatch, "1/m", "the mismatch")
    omega = [2 * pi() * c / w for w in (w1, w2, 1 / (1 / w1 + 1 / w2))]
    whole_i = sum(start)
    if not whole_i:
        raise ValueError("at least one beam must have light")
    # The unknowns are b with intensity = whole_i * omega/omega_3 * abs(b)**2, so that
    # abs(b)**2 counts photons, and all three have the same rate.
    rate = l * d * sqrt(2 * omega[0] * omega[1] * whole_i / (_epsilon() * c ** 3 * n[0] * n[1] * n[2]))
    b = [sqrt(i / whole_i * omega[2] / o) for i, o in zip(start, omega)]
    b[2] = b[2] * exp(I * read_angle(phase))
    turn = out * l

    def change(s, x1, y1, x2, y2, x3, y3):
        co, si = cos(turn * s), sin(turn * s)
        # i a3 conj(a2) e, i a3 conj(a1) e, i a1 a2 conj(e), where e = exp(-i turn s)
        u, v = x3 * co + y3 * si, y3 * co - x3 * si
        p, q = x1 * x2 - y1 * y2, x1 * y2 + y1 * x2
        return Vector([-(v * x2 - u * y2), u * x2 + v * y2, -(v * x1 - u * y1), u * x1 + v * y1,
                       -(q * co + p * si), p * co - q * si]) * rate
    first = [part for z in b for part in (z.real, z.imag)]
    found = solve_ode(change, 0, first, precision=precision)

    def beams(z):
        z = to_si(z, "m", "the place")
        values = list(found(z / l))
        return Vector([whole_i * o / omega[2] * (values[2 * k] ** 2 + values[2 * k + 1] ** 2)
                       for k, o in enumerate(omega)])
    return beams


# ---------------------------------------------------------------------------
# Pulses in a fiber
#
# dA/dz = -i beta_2/2 d2A/dt2 + i gamma |A|**2 A - loss/2 A, solved in small steps
# that take turns: the first part with a Fourier transform, the second directly.
# This works with 16-digit numbers.
# ---------------------------------------------------------------------------

def _fft(values, back=False):
    """The Fourier transform of a list of complex, whose length is a power of 2."""
    n = len(values)
    out, bits = list(values), n.bit_length() - 1
    for i in range(n):
        j = int(format(i, f"0{bits}b")[::-1], 2)
        if j > i:
            out[i], out[j] = out[j], out[i]
    size = 2
    while size <= n:
        half = size // 2
        turns = _turns(size, back)
        for start in range(0, n, size):
            for k in range(half):
                a, b = out[start + k], out[start + k + half] * turns[k]
                out[start + k], out[start + k + half] = a + b, a - b
        size *= 2
    return [v / n for v in out] if back else out


_TURNS = {}


def _turns(size, back):
    if (size, back) not in _TURNS:
        sign = 1 if back else -1
        _TURNS[size, back] = [floats.complex_exp(sign * 2j * floats.pi * k / size) for k in range(size // 2)]
    return _TURNS[size, back]


class _FiberPulse:
    """What fiber_pulse gives."""

    def __init__(self, times, values, second, colors):
        self._t, self._values, self._second = times, values, second
        self._f, self._colors = colors

    def __repr__(self):
        return f"<pulse with a peak of {self.peak_power:.4} and {self.energy:.4}>"

    @property
    def times(self):
        """The times where the pulse was worked out."""
        return [Num(t) for t in self._t]

    @property
    def powers(self):
        """The power at each of these times, in W."""
        return [Num(abs(v) ** 2) for v in self._values]

    @property
    def spectrum(self):
        """(frequency, brightness) pairs, where frequency 0 is the color that the pulse started with
        and the frequency counts swings in one unit of the pulse's time. The largest is 1."""
        return [(Num(f), Num(c)) for f, c in zip(self._f, self._colors)]

    @property
    def peak_power(self):
        """The largest power."""
        return Quantity(max(self.powers), "W")

    @property
    def energy(self):
        """The energy of the whole pulse."""
        step = self._t[1] - self._t[0]
        return Quantity(sum(abs(v) ** 2 for v in self._values) * step * self._second, "J")

    @property
    def duration(self):
        """How long the power is above half of its peak, in the unit of the pulse's time."""
        powers = [abs(v) ** 2 for v in self._values]
        half = max(powers) / 2
        above = [k for k, p in enumerate(powers) if p >= half]
        ends = []
        for k, step in ((above[0], -1), (above[-1], 1)):
            if not 0 <= k + step < len(powers):
                raise ValueError("the pulse is wider than the window")
            part = (powers[k] - half) / (powers[k] - powers[k + step])
            ends.append(self._t[k] + part * (self._t[k + step] - self._t[k]))
        return Num(ends[1] - ends[0])


def fiber_pulse(pulse, length, width="1 ps", spreading="-21.7 ps^2/km", gamma="1.3 1/(W km)", loss=0,
                window=20, points=512, steps=200):
    """What a glass fiber does to a pulse of light: it spreads it, and gives it new colors.

    Parameters
    ----------
    pulse : function
        The pulse at the start: the square root of the power in W, a function of the time in widths. It can
        be complex.
    length : str, Quantity or number
        The length of the fiber, in m.
    width : str, Quantity or number, optional
        How long one unit of the pulse's time is, in s.
    spreading : str, Quantity or number, optional
        The group velocity dispersion beta_2, in s^2/m. It is negative where solitons exist. The value
        without it is that of a normal fiber at 1550 nm.
    gamma : str, Quantity or number, optional
        How strongly the light changes the glass, in 1/(W m).
    loss : str, Quantity or number, optional
        How fast the power gets less, in 1/m.
    window : number, optional
        How many widths of time to look at, around 0.
    points : int, optional
        At how many times, a power of 2.
    steps : int, optional
        How many steps to take along the fiber.

    Returns
    -------
    result
        .times in widths and .powers in W, .spectrum, .peak_power, .energy and .duration, which is the
        width at half the peak.

    Raises
    ------
    ValueError
        If points isn't a power of 2, or a length isn't positive.

    See Also
    --------
    OpticalMaterial.pulse_spreading : The dispersion of a glass.
    physics_equation : "soliton peak power" and others.

    Notes
    -----
    This solves the nonlinear Schrodinger equation with 16-digit numbers. The error gets 4 times smaller
    with twice the steps. What leaves the window on one side comes back on the other, so take a larger
    one if the pulse gets that wide.

    Examples
    --------
    A soliton keeps its shape, because spreading and new colors cancel. Without the second the pulse
    gets longer:

    >>> peak = physics_equation("soliton peak power")(N=1, beta_2="21.7 ps^2/km", gamma="1.3 1/(W km)", tau="1 ps")
    >>> shape = lambda t: sqrt(peak.value)/cosh(t)
    >>> [f"{fiber_pulse(shape, '100 m', gamma=g).duration:.3}" for g in ("1.3 1/(W km)", 0)]
    ['1.76', '3.95']
    """
    points, steps = whole(points, "points", 4), whole(steps, "steps", 1)
    if points & (points - 1):
        raise ValueError("points must be a power of 2, like 512")
    l, second = to_si(length, "m", "the length", low=0), to_si(width, "s", "the width", above=0)
    b = float(to_si(spreading, "s^2/m", "the spreading") * l / second ** 2)
    g = float(to_si(gamma, "1/(W m)", "gamma") * l)
    a = float(to_si(loss, "1/m", "the loss", low=0) * l)
    window = float(to_si(window, "", "the window", above=0))
    times = [(k - points // 2) * window / points for k in range(points)]
    values = [complex(Num(pulse(Num(t)))) for t in times]
    places = [k if k < points // 2 else k - points for k in range(points)]
    h = 1 / steps
    half = [floats.complex_exp((0.5j * b * (2 * floats.pi * k / window) ** 2 - a / 2) * h / 2) for k in places]
    full = [v * v for v in half]
    if l:
        colors = [c * v for c, v in zip(_fft(values), half)]
        for step in range(steps):
            values = [v * floats.complex_exp(1j * g * h * (v.real ** 2 + v.imag ** 2)) for v in _fft(colors, True)]
            colors = [c * v for c, v in zip(_fft(values), full if step < steps - 1 else half)]
        values = _fft(colors, True)
    bright = [abs(c) ** 2 for c in _fft(values)]
    top = max(bright)
    if not top:
        raise ValueError("the pulse is 0 everywhere")
    # exp(-i omega t) is light, so the frequencies of the transform count backwards
    order = sorted(range(points), key=lambda k: -places[k])
    colors = [-places[k] / window for k in order], [bright[k] / top for k in order]
    return _FiberPulse(times, values, float(second), colors)
