"""Sound: decibels, notes, rooms, walls and air."""

import re

from ..core.functions import cos, exp, floor, ln, log, pi, real, sqrt
from ..core.num import Num
from .given import to_si, whole
from .optics import stack
from .quantities import Quantity

__all__ = ["add_sound_levels", "a_weighting", "note_frequency", "nearest_note", "Room", "sound_through_layers",
           "air_absorption"]


def add_sound_levels(*levels):
    """How loud several sounds are together.

    Parameters
    ----------
    *levels : number
        The level of each, in dB.

    Returns
    -------
    Num
        The level of all of them, in dB, if they are independent, like two machines.

    See Also
    --------
    physics_equation : "sound level" goes from intensity to decibels.
    a_weighting : How loud a tone seems.

    Examples
    --------
    Two of the same are 3 dB louder, not twice as loud:

    >>> f"{add_sound_levels(60, 60):.4}"
    '63.01'
    """
    if not levels:
        raise ValueError("give at least one level")
    return 10 * log(sum(Num(10) ** (Num(level) / 10) for level in levels))


def a_weighting(frequency):
    """How much quieter than its decibels a tone seems to people: the A in dB(A).

    Parameters
    ----------
    frequency : str, Quantity or number
        The frequency, in Hz.

    Returns
    -------
    Num
        What to add to the level, in dB.

    See Also
    --------
    add_sound_levels : Several sounds together.

    Examples
    --------
    >>> [f"{a_weighting(f):.1f}" for f in (50, 1000, 3000, 16000)]
    ['-30.3', '0.0', '1.2', '-6.7']
    """
    s = to_si(frequency, "Hz", "the frequency", above=0) ** 2
    a, b, c, d = (Num(x) ** 2 for x in ("20.598997", "107.65265", "737.86223", "12194.217"))
    return 20 * log(d * s * s / ((s + a) * sqrt((s + b) * (s + c)) * (s + d))) + 2


_NOTES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


def note_frequency(note, a4=440):
    """The frequency of a note, with 12 equal steps in each octave.

    Parameters
    ----------
    note : str
        The note and its octave, such as "A4", "C#5" or "Bb3". C4 is the C in the middle of a piano.
    a4 : str, Quantity or number, optional
        The frequency of A4, in Hz.

    Returns
    -------
    Quantity
        The frequency, in Hz.

    Raises
    ------
    ValueError
        If there is no such note.

    See Also
    --------
    nearest_note : The other way.

    Examples
    --------
    >>> note_frequency("A5")
    Quantity('880 Hz')
    >>> f"{note_frequency('C4'):.5}"
    '261.63 Hz'
    """
    found = re.fullmatch(r"([A-Ga-g])(#{0,2}|b{0,2})(-?\d+)", str(note).strip())
    if not found:
        raise ValueError(f"can't read the note {note!r}. Write it like 'A4', 'C#5' or 'Bb3'")
    letter, sign, octave = found.groups()
    steps = _NOTES[letter.upper()] + sign.count("#") - sign.count("b") + 12 * (int(octave) - 4) - 9
    whole_octaves, rest = divmod(steps, 12)
    f = to_si(a4, "Hz", "the frequency of A4", above=0) * Num(2) ** whole_octaves
    return Quantity(f * Num(2) ** (Num(rest) / 12) if rest else f, "Hz")


def nearest_note(frequency, a4=440):
    """The note that is nearest to a frequency.

    Parameters
    ----------
    frequency : str, Quantity or number
        The frequency, in Hz.
    a4 : str, Quantity or number, optional
        The frequency of A4, in Hz.

    Returns
    -------
    tuple
        The note, and how many cents the frequency is above it, from -50 to 50. 100 cents are the
        step to the next note.

    See Also
    --------
    note_frequency : The other way.

    Examples
    --------
    >>> note, cents = nearest_note("450 Hz")
    >>> note, f"{cents:.3}"
    ('A4', '38.9')
    """
    steps = 12 * ln(to_si(frequency, "Hz", "the frequency", above=0)
                    / to_si(a4, "Hz", "the frequency of A4", above=0)) / ln(2)
    nearest = int(floor(steps + Num("0.5")))
    octave, name = divmod(nearest + 9, 12)
    return f"{_NAMES[name]}{octave + 4}", 100 * (steps - nearest)


class Room:
    """The sound in a room with flat walls.

    Parameters
    ----------
    length, width, height : str, Quantity or number
        Its sides, in m.
    speed : str, Quantity or number, optional
        The speed of sound, in m/s. The value without it is for 20 degC.

    Raises
    ------
    ValueError
        If a side isn't more than 0.

    See Also
    --------
    physics_equation : "helmholtz resonator" and other equations of sound.
    Drum : The notes of a drum.

    Examples
    --------
    >>> room = Room("5 m", "4 m", "2.5 m")
    >>> [(f"{f:.3}", numbers) for f, numbers in room.modes(3)]
    [('34.3 Hz', (1, 0, 0)), ('42.9 Hz', (0, 1, 0)), ('54.9 Hz', (1, 1, 0))]

    How long an echo takes to get 60 dB quieter, if the walls take in a tenth of the sound:

    >>> f"{room.reverberation_time(0.1):.3}"
    '0.947 s'
    """

    def __init__(self, length, width, height, speed="343.2 m/s"):
        self._sides = [to_si(s, "m", name, above=0) for s, name in (
            (length, "the length"), (width, "the width"), (height, "the height"))]
        self._v = to_si(speed, "m/s", "the speed", above=0)

    def __repr__(self):
        return "Room(" + ", ".join(f"'{s} m'" for s in self._sides) + ")"

    @property
    def volume(self):
        """The volume."""
        a, b, c = self._sides
        return Quantity(a * b * c, "m^3")

    @property
    def wall_area(self):
        """The area of all walls, with the floor and the ceiling."""
        a, b, c = self._sides
        return Quantity(2 * (a * b + b * c + a * c), "m^2")

    def frequency(self, l, m, n):
        """The frequency of a mode.

        Parameters
        ----------
        l, m, n : int
            How many half waves there are along each side.

        Returns
        -------
        Quantity
            The frequency, in Hz.
        """
        numbers = [whole(k, "a number of half waves") for k in (l, m, n)]
        return Quantity(self._v / 2 * sqrt(sum((k / s) ** 2 for k, s in zip(numbers, self._sides))), "Hz")

    def modes(self, count=10):
        """The lowest modes, which make some deep notes too loud.

        Parameters
        ----------
        count : int, optional
            How many.

        Returns
        -------
        list of tuple
            (frequency, (l, m, n)) for each, the lowest first.
        """
        count, high = whole(count, "count", 1), 1
        longest = max(self._sides)
        while True:
            top, most = self._v * high / (2 * longest), [int(high * s / longest) for s in self._sides]
            found = [(self.frequency(l, m, n), (l, m, n)) for l in range(most[0] + 1)
                     for m in range(most[1] + 1) for n in range(most[2] + 1) if l or m or n]
            found = sorted((x for x in found if x[0].value <= top), key=lambda x: (x[0].value, x[1]))
            if len(found) >= count:
                return found[:count]
            high *= 2

    def shape(self, l, m, n):
        """Where a mode is loud and where it is silent.

        Parameters
        ----------
        l, m, n : int
            How many half waves there are along each side.

        Returns
        -------
        function
            The sound pressure from -1 to 1, a function of x, y, z in m from a corner.

        Examples
        --------
        >>> Room(4, 3, 2).shape(1, 0, 0)(4, 1, 1)
        Num('-1')
        """
        a, b, c = (whole(k, "a number of half waves") * pi() / s for k, s in zip((l, m, n), self._sides))
        return lambda x, y, z: cos(a * x) * cos(b * y) * cos(c * z)

    def reverberation_time(self, absorption, formula="sabine"):
        """How long a sound takes to get 60 dB quieter.

        Parameters
        ----------
        absorption : number or list
            The part of the sound that the walls take in, from 0 to 1. For different walls, a list of
            (area, part), with the area in m^2.
        formula : {"sabine", "eyring"}, optional
            Sabine's formula, or that of Eyring, which is better if a lot is absorbed.

        Returns
        -------
        Quantity
            The time, in s.

        Examples
        --------
        With a carpet and people:

        >>> f"{Room(5, 4, 2.5).reverberation_time([(20, 0.4), (65, 0.05), ('4 m^2', 0.9)]):.2}"
        '0.54 s'
        """
        if formula not in ("sabine", "eyring"):
            raise ValueError('the formula is "sabine" or "eyring"')
        walls = absorption if isinstance(absorption, (list, tuple)) else [(self.wall_area, absorption)]
        walls = [(to_si(s, "m^2", "an area", low=0), to_si(a, "", "the absorbed part", low=0)) for s, a in walls]
        if any(a > 1 for _, a in walls):
            raise ValueError("the absorbed part must be from 0 to 1")
        area, taken = sum(s for s, _ in walls), sum(s * a for s, a in walls)
        if not taken:
            raise ValueError("without any absorption the sound never ends")
        if formula == "eyring":
            taken = -area * ln(1 - taken / area) if taken < area else None
        return Quantity(24 * ln(10) * self.volume.value / (self._v * taken) if taken else Num(0), "s")


def sound_through_layers(layers, frequency, before=("1.204 kg/m^3", "343.2 m/s"), behind=None):
    """How much sound a wall lets through, or a layer that joins two materials.

    Parameters
    ----------
    layers : list of tuple
        (density, speed of sound, thickness) for each layer, in kg/m^3, m/s and m.
    frequency : str, Quantity or number
        The frequency, in Hz.
    before, behind : tuple, optional
        (density, speed of sound) in front and behind. Both are air if you leave them out, and behind is
        the same as before if you give only that.

    Returns
    -------
    tuple of Num
        The reflected part, the part that gets through, and how many dB quieter it is behind.

    See Also
    --------
    thin_films : The same for light.
    physics_equation : "mass law of walls" for a rough answer.

    Notes
    -----
    The sound comes straight at the layers, and they absorb nothing. Real walls are mostly worse,
    because sound comes from all sides and they bend.

    Examples
    --------
    10 cm of concrete, and two walls of half the thickness with air between them:

    >>> concrete = ("2300 kg/m^3", "3200 m/s")
    >>> f"{sound_through_layers([(*concrete, '10 cm')], '500 Hz')[2]:.3} dB"
    '58.8 dB'
    >>> air, half = ("1.204 kg/m^3", "343.2 m/s", "10 cm"), (*concrete, "5 cm")
    >>> f"{sound_through_layers([half, air, half], '500 Hz')[2]:.3} dB"
    '110 dB'
    """
    def give(density, speed):
        return 1 / (to_si(density, "kg/m^3", "a density", above=0) * to_si(speed, "m/s", "a speed", above=0))
    w = 2 * pi() * to_si(frequency, "Hz", "the frequency", above=0)
    first = give(*before)
    last = first if behind is None else give(*behind)
    r, t = stack(first, [(give(rho, v), w * to_si(d, "m", "a thickness", low=0) / to_si(v, "m/s", "a speed"))
                         for rho, v, d in layers], last)
    through = last / first * real(t * t.conjugate())
    return real(r * r.conjugate()), through, -10 * log(through)


def air_absorption(frequency, temperature="20 degC", humidity=50, pressure="1 atm"):
    """How much quieter the air makes a sound on its way, by the standard ISO 9613-1.

    Parameters
    ----------
    frequency : str, Quantity or number
        The frequency, in Hz.
    temperature : str, Quantity or number, optional
        The temperature of the air. A plain number is in K.
    humidity : number, optional
        The relative humidity, in percent.
    pressure : str, Quantity or number, optional
        The pressure of the air, in Pa.

    Returns
    -------
    Num
        The loss in dB for each meter. It comes on top of the loss because sound spreads out.

    Raises
    ------
    ValueError
        If the humidity isn't from 0 to 100.

    See Also
    --------
    physics_equation : "sound level at a distance" for the spreading.

    Examples
    --------
    Thunder far away is only a deep rumble, because the high notes are gone after 1 km:

    >>> [f"{1000 * air_absorption(f, '10 degC', 70):.3} dB" for f in (125, 1000, 8000)]
    ['0.406 dB', '3.66 dB', '118 dB']
    """
    f, t = to_si(frequency, "Hz", "the frequency", above=0), to_si(temperature, "K", "the temperature", above=0)
    p = to_si(pressure, "Pa", "the pressure", above=0) / 101325
    wet = to_si(humidity, "%", "the humidity", low=0)
    if wet > 100:
        raise ValueError("the humidity must be from 0 to 100 percent")
    warm = t / Num("293.15")
    h = wet * Num(10) ** (Num("-6.8346") * (Num("273.16") / t) ** Num("1.261") + Num("4.6151")) / p
    oxygen = p * (24 + 40400 * h * (Num("0.02") + h) / (Num("0.391") + h))
    nitrogen = p / sqrt(warm) * (9 + 280 * h * exp(Num("-4.17") * (warm ** (Num(-1) / 3) - 1)))
    lost = Num("1.84e-11") / p * sqrt(warm) + warm ** Num("-2.5") * (
        Num("0.01275") * exp(Num("-2239.1") / t) / (oxygen + f * f / oxygen)
        + Num("0.1068") * exp(Num(-3352) / t) / (nitrogen + f * f / nitrogen))
    return Num("8.686") * f * f * lost
