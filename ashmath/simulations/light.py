"""Waves of light in a plane, with glass and mirrors."""

from array import array

from ..core import float_functions as floats
from ..plotting.plot import Plot
from . import kernels
from .engine import _number, Simulation
from .flow import _apart
from .inputs import remembered
from .showing import _ColorsLayer

__all__ = ["LightSimulation"]

_C = 0.299792458              # um/fs
_NAN = float("nan")
_STEP = 0.7                   # how many cells light goes in a step
_SIDES = {"open": 3, "mirrors": 0, "around": 5}
_KINDS = "wave", "beam", "point"
_MICE = "glass", "mirror", "erase", "light"


class LightSimulation(Simulation):
    """Waves of light in a plane, that go through glass, around corners and back from mirrors.

    Parameters
    ----------
    things : function, optional
        The index of refraction at each place: lambda x, y: 1.5 if x > 6 else 1. 0 stands for a mirror.
    size : list, optional
        How wide and high it all is, in um (thousandths of a mm), or with a unit.
    cells : int, optional
        How many cells its longer side has. A wavelength needs at least 12 of them, also in glass, where it is shorter.
    wavelength : number, str or Quantity, optional
        Of the light in empty space, in um. It has a slider. We see 0.38 to 0.75.
    light : str, optional
        "wave": a flat wave from the left. "beam": a narrow one. "point": it comes from a place. Or None, for ``add_light``.
    at : list, optional
        Where the light starts, in um. Otherwise at the left, in the middle.
    angle : number, optional
        How far a wave or a beam is turned up, in degrees from -60 to 60.
    width : number, optional
        How far it is from the middle of a beam to where it is e times weaker, in um.
    pulse : number, str or Quantity, optional
        How long a flash takes, in fs. Without it the light goes on.
    edges : str, optional
        "open": the light leaves at all sides. "mirrors": it comes back from them. "around": what leaves at the top comes
        back at the bottom, and it leaves on the left and on the right.
    show : str, optional
        "field": the electric field now. "brightness": how bright it is, on average over a few waves.
    mouse : str, optional
        What the mouse does in the page: draw "glass" or a "mirror", "erase" them, or move the "light".
    index : number, optional
        The index of refraction of the glass that you draw.
    pace : number, str or Quantity, optional
        How much time passes in the simulation for each second that you watch, in fs.

    Raises
    ------
    ValueError
        If a word isn't known, or the cells are too large for the wavelength.

    See Also
    --------
    simulate_light : A pulse along a line, through any materials.
    refract : The way of a ray behind a surface, with every digit.
    slit_pattern : The light far behind slits.
    Simulation : What all simulations can do, such as run, show, chart and record.

    Notes
    -----
    It solves Maxwell's equations by the method of Yee. The electric field points out of the plane, and everything goes on the
    same way in front of the plane and behind it. A flat wave has the strength 1, and also the brightness 1.

    Light needs only femtoseconds for this, so ``run`` needs a unit, as in run("40 fs"). ``put`` changes a part of the things, and ``chart``
    knows "energy".

    LightSimulation.lens, double_slit, curved_mirror, refraction and fiber make some to start with.

    Examples
    --------
    A flash that hits a wall of glass. 4% of its energy comes back:

    >>> s = LightSimulation(lambda x, y: 1.5 if x > 6 else 1, size=(12, 0.075), cells=480, pulse="5 fs", edges="around")
    >>> before = s.run("27 fs").energy()
    >>> s.run("15 fs")
    <LightSimulation: 480 x 3 cells, light of 0.6 um at t = 42 fs>
    >>> print(round(s.energy(lambda x, y: x < 6)/before, 2))
    0.04
    """

    _measures = {"energy": "energy"}
    _kept = ("_state", "_index", "_loss", "_phase", "_rest", "_lights")

    def __init__(self, things=None, size=(12, 8), cells=360, wavelength=0.6, light="wave", at=None, angle=0, width=1, pulse=None,
                 edges="open", show="field", mouse="glass", index=1.5, pace=8):
        if edges not in _SIDES:
            raise ValueError(f"edges must be {', '.join(_SIDES)}, not {edges!r}")
        if show not in ("field", "brightness"):
            raise ValueError(f"show must be field or brightness, not {show!r}")
        if mouse not in _MICE:
            raise ValueError(f"mouse must be {', '.join(_MICE)}, not {mouse!r}")
        if not isinstance(cells, int) or not 20 <= cells <= 3000:
            raise ValueError("cells must be a whole number from 20 to 3000")
        sides = [_number(v, "um", "the size", above=0) for v in size]
        if len(sides) != 2:
            raise ValueError("the size must be a width and a height")
        self._cell = max(sides) / cells
        self._counts = [max(3, round(v / self._cell)) for v in sides]
        self._size = [n * self._cell for n in self._counts]
        self._sides, self.show_what, self.mouse = _SIDES[edges], show, mouse
        n = self._counts[0] * self._counts[1]
        self._state, self._loss = array("d", [0.0]) * (8 * n), array("d", [0.0]) * n
        self._index = array("d", [1.0]) * n if things is None else array("d", [_index(things(*p)) for p in self._middles()])
        self.index = _index(index)
        waves = _number(wavelength, "um", "the wavelength", above=0)
        if waves < 6 * self._cell:
            raise ValueError(f"the wavelength needs more cells, at least {floats.ceil(12 * max(sides) / waves)} for this size")
        self._pulse = None if pulse is None else _number(pulse, "fs", "the pulse", above=0)
        self._phase, self._rest, self._lights, self._bright = 0.0, 0.0, [], 1.5
        self._slider("wavelength", waves, max(6 * self._cell, waves / 2), 2 * waves)
        self._begin(_number(pace, "fs", "the pace", above=0) * 1e-15)
        if light is not None:
            self.add_light(light, at, angle, width)

    def _middles(self):
        """The place in the middle of each cell."""
        (nx, ny), a = self._counts, self._cell
        return [((i + 0.5) * a, (j + 0.5) * a) for j in range(ny) for i in range(nx)]

    @remembered
    def add_light(self, kind="beam", at=None, angle=0, width=1, strength=1, delay=0):
        """One more light, before it runs.

        Parameters
        ----------
        kind : str, optional
            "wave", "beam" or "point".
        at : list, optional
            Where it starts, in um. Otherwise at the left, in the middle.
        angle, width : number, optional
            As for LightSimulation.
        strength : number, optional
            How strong its field is.
        delay : number, optional
            How far its waves are behind, in wavelengths.

        Returns
        -------
        LightSimulation
            This one, back at t = 0.

        Examples
        --------
        Two points of light that make a pattern together:

        >>> s = LightSimulation(light="point", at=(3, 3), cells=240)
        >>> s.add_light("point", at=(3, 5))
        <LightSimulation: 240 x 160 cells, light of 0.6 um at t = 0 fs>
        """
        if kind not in _KINDS:
            raise ValueError(f"a light must be {', '.join(_KINDS)}, not {kind!r}")
        quarter = self.wavelength / 4
        if at is None:
            at = (kernels.EDGE + 1) * self._cell * (self._sides & 1) + quarter + self._cell, self._size[1] / 2
        place = [_number(v, "um", "the place") for v in at]
        if len(place) != 2 or any(not 0 <= v <= size for v, size in zip(place, self._size)):
            raise ValueError("the light must be at a place inside")
        turn = floats.radians(_number(angle, "deg", "the angle"))
        if abs(turn) > floats.radians(60) + 1e-9:
            raise ValueError("the angle must be from -60 to 60 degrees")
        if self.time > 0:
            self.start_again()
        self._lights = self._lights + [(kind, place, turn, _number(width, "um", "the width", above=0),
                                        _number(strength, "", "the strength"), 2 * floats.pi * _number(delay, "", "the delay"))]
        self._saved = self._copy()
        self._touched()
        return self

    @remembered
    def put(self, where, index=1, mirror=False, absorption=0):
        """Change what is somewhere, before it runs.

        Parameters
        ----------
        where : function
            For which places: lambda x, y: x > 6.
        index : number, optional
            The index of refraction there: 1 for air, 1.33 for water, 1.5 for glass.
        mirror : bool, optional
            True for a perfect mirror.
        absorption : number, optional
            How fast light gets weaker there: the brightness by exp(-absorption*distance), with the distance in um.

        Returns
        -------
        LightSimulation
            This one, back at t = 0.

        Raises
        ------
        ValueError
            If no cell is in that part.
        """
        if self.time > 0:
            self.start_again()
        inside = [k for k, p in enumerate(self._middles()) if where(*p)]
        if not inside:
            raise ValueError("no cell is in that part")
        index = 0.0 if mirror else _index(index)
        loss = _number(absorption, "1/um", "absorption", low=0) * index * self._cell
        for k in inside:
            self._index[k], self._loss[k] = index, loss
        self._saved = self._copy()
        self._touched()
        return self

    # ---- the motion ----

    def run(self, duration):
        """Let time pass.

        Parameters
        ----------
        duration : str, Quantity or number
            How long, like "40 fs". A plain number is in seconds.

        Returns
        -------
        LightSimulation
            This one.

        Raises
        ------
        ValueError
            If that takes more than 10 million steps. Light needs only a few fs for each um.
        """
        if _number(duration, "s", "the duration", low=0) * 1e15 * _C / self._cell / _STEP > 1e7:
            raise ValueError('light goes too far in that time. Give it in femtoseconds, like "40 fs"')
        return super().run(duration)

    def _sources(self):
        """(cells, how strong the waves are there, how late)."""
        a, (nx, ny) = self._cell, self._counts
        cells, strengths, delays = array("d"), array("d"), array("d")
        for kind, (x, y), turn, width, strength, late in self._lights:
            i, middle = min(nx - 1, int(x / a)), min(ny - 1, int(y / a))
            if kind == "point":
                cells.append(middle * nx + i)
                strengths.append(4 * strength)
                delays.append(late)
                continue
            n = self._index[middle * nx + i] or 1.0
            k = 2 * floats.pi * n * a / self.wavelength
            # Two lines about a quarter of a wave apart. To the left their waves cancel each other.
            back = max(1, min(i, round(floats.pi / 2 / k / floats.cos(turn))))
            half = k * back * floats.cos(turn)
            for j in range(ny):
                if not self._index[j * nx + i] or i < back or not self._index[j * nx + i - back]:
                    continue
                up = (j + 0.5) * a - y
                part = strength * n * floats.cos(turn) / (2 * floats.sin(half))
                if kind == "beam":
                    part *= floats.exp(-(up * floats.cos(turn) / width) ** 2)
                    if abs(part) < 1e-5:
                        continue
                cells.extend((j * nx + i, j * nx + i - back))
                strengths.extend((part, part))
                delay = late + k / a * up * floats.sin(turn)
                delays.extend((delay, delay + half - floats.pi))
        return cells, strengths, delays

    def _advance(self, duration, budget=0):
        if self._held is not None:
            self._touch(self._held[1])
        else:
            self._before = None
        length = _STEP * self._cell / _C * 1e-15          # of a step, in s
        steps = floats.floor((duration + self._rest) / length + 1e-6)
        if not steps:
            self._rest += duration
            return duration
        frequency = 2 * floats.pi * self._cell / self.wavelength
        middle, width = (0.0, 0.0) if self._pulse is None else (2.5 * self._pulse * _C / self._cell, self._pulse * _C / self._cell)
        numbers = (_STEP, frequency, self._phase, (self.time - self._rest) / length * _STEP, middle, width,
                   floats.exp(-_STEP * frequency / (6 * floats.pi)))
        done, state = kernels.run_light(self._state.tobytes(), self._counts[0], self._index.tobytes(), self._loss.tobytes(), self._sides, numbers,
                                        *[v.tobytes() for v in self._sources()], steps, budget)
        self._state = kernels._numbers(state)
        self._phase = (self._phase + done * _STEP * frequency) % (2 * floats.pi)
        if done < steps:
            went, self._rest = max(0.0, done * length - self._rest), 0.0
            return went
        self._rest = max(0.0, duration + self._rest - steps * length)
        return duration

    def _touch(self, place):
        """What the mouse does."""
        a, (nx, ny), (x, y) = self._cell, self._counts, place
        if self.mouse == "light":
            if self._lights:
                kind, _, *more = self._lights[0]
                room = 0 if kind == "point" else self.wavelength / 4 + 2 * a
                self._lights = [(kind, [max(room, min(self._size[0], x)), y], *more)] + self._lights[1:]
            return
        before, self._before = getattr(self, "_before", None) or (x, y), (x, y)
        far = max(0.02 * min(self._size), 0.75 * a) if self.mouse == "mirror" else 0.05 * min(self._size)
        value = {"glass": self.index, "mirror": 0.0, "erase": 1.0}[self.mouse]
        for j in range(max(0, int((min(y, before[1]) - far) / a)), min(ny, int((max(y, before[1]) + far) / a) + 1)):
            for i in range(max(0, int((min(x, before[0]) - far) / a)), min(nx, int((max(x, before[0]) + far) / a) + 1)):
                if _apart(((i + 0.5) * a, (j + 0.5) * a), before, (x, y)) <= far:
                    self._index[j * nx + i], self._loss[j * nx + i] = value, 0.0

    # ---- how it is now ----

    def _field(self, what):
        n = len(self._index)
        if what == "brightness":
            return array("d", [2 * v for v in self._state[7 * n:]])
        if what != "field":
            raise ValueError(f"there is no {what!r}, only field and brightness")
        return self._state[:n]

    def field(self, what="field"):
        """Numbers for all cells now.

        Parameters
        ----------
        what : str, optional
            "field" or "brightness".

        Returns
        -------
        list
            Rows of floats, the lowest one first.
        """
        nx, row = self._counts[0], self._field(what)
        return [list(row[k:k + nx]) for k in range(0, len(row), nx)]

    def _cell_at(self, x, y):
        place = [_number(v, "um", "the place") for v in (x, y)]
        if any(not 0 <= v <= size for v, size in zip(place, self._size)):
            raise ValueError("that place is outside")
        i, j = (min(n - 1, int(v / self._cell)) for v, n in zip(place, self._counts))
        return j * self._counts[0] + i

    def at(self, x, y):
        """The electric field at a place now. A flat wave goes from -1 to 1.

        Parameters
        ----------
        x, y : number
            The place, in um from the lower left corner.
        """
        return self._state[self._cell_at(x, y)]

    def brightness(self, x, y):
        """How bright it is at a place, on average over the last few waves. A flat wave has 1.

        Parameters
        ----------
        x, y : number
            The place, in um from the lower left corner.
        """
        return 2 * self._state[7 * len(self._index) + self._cell_at(x, y)]

    def energy(self, where=None):
        """The energy of the light now, in units where a flat wave has 1/2 for each um^2.

        Parameters
        ----------
        where : function, optional
            Only for these places: lambda x, y: x > 6.
        """
        n, total = len(self._index), 0.0
        places = None if where is None else self._middles()
        for k, m in enumerate(self._index):
            if places is None or where(*places[k]):
                total += (m * self._state[k]) ** 2 + self._state[n + k] ** 2 + self._state[2 * n + k] ** 2
        return total * self._cell ** 2 / 2

    # ---- showing ----

    def _unit(self):
        return 1e-15, "fs"

    def _text(self):
        return f"{self._counts[0]} x {self._counts[1]} cells, light of {self.wavelength:.4g} um"

    def _new_plot(self):
        w, h = self._size
        return Plot(2, (-w * 0.02, w * 1.02), (-h * 0.02, h * 1.02), equal=True, x_label="x (um)", y_label="y (um)", grid=False)

    def _layers(self, plot):
        box, what, bright = [(0, v) for v in self._size], self.show_what, self._bright
        style = {"colors": "coolwarm", "limits": (-bright, bright)} if what == "field" else {"colors": "plasma", "limits": (0, bright ** 2)}
        plot._add(_ColorsLayer(lambda: {"values": self._field(what), "counts": self._counts, "box": box}, 2, plot._changed, style,
                               lambda: f"{what} at {self._time_text()}", self._hold))
        for name, shade, opacity in (("glass", 0.0, 0.18), ("mirror", 1.0, 1)):
            plot._add(_ColorsLayer(lambda name=name, shade=shade: {
                "values": array("d", [shade if (v > 1 if name == "glass" else v == 0) else _NAN for v in self._index]),
                "counts": self._counts, "box": box}, 2, plot._changed,
                {"colors": "gray", "limits": (0, 3), "smooth": False, "opacity": opacity}, name, bar=False))

    # ---- some to start with ----

    @classmethod
    def lens(cls, focus=4, wavelength=0.6, index=1.5, show="field"):
        """A glass lens that brings a flat wave together in a point.

        Parameters
        ----------
        focus : number, optional
            How far behind the lens the light meets, in um.
        wavelength, index, show : optional
            As for LightSimulation.
        """
        focus, index = _number(focus, "um", "the focus", low=2), _index(index)
        if not index > 1:
            raise ValueError("the glass must have an index above 1")
        r = 2 * focus * (index - 1)           # the lensmaker's equation, for two equal sides
        high = min(3.2, 0.8 * r)
        deep = floats.sqrt(r * r - high * high)
        made = cls(lambda x, y: index if max(floats.hypot(x - 3.2 + deep, y - 4), floats.hypot(x - 3.2 - deep, y - 4)) < r else 1,
                   wavelength=wavelength, light="beam", width=0.8 * high, show=show)
        made._bright = 2.0
        return made

    @classmethod
    def double_slit(cls, distance=2, width=0.4, wavelength=0.6, show="field"):
        """Light behind two slits. It gets bright and dark in turns, since the waves add up or cancel.

        Parameters
        ----------
        distance, width : number, optional
            Between the middles of the slits, and of each slit, in um.
        wavelength, show : optional
            As for LightSimulation.
        """
        distance, width = _number(distance, "um", "the distance", above=0), _number(width, "um", "the width", above=0)
        return cls(lambda x, y: 0 if 2 < x < 2.15 and abs(abs(y - 4) - distance / 2) > width / 2 else 1, wavelength=wavelength, show=show)

    @classmethod
    def curved_mirror(cls, focus=4, wavelength=0.6, show="field"):
        """A mirror like that of a telescope, which collects light in a point.

        Parameters
        ----------
        focus : number, optional
            How far in front of the mirror the light meets, in um.
        wavelength, show : optional
            As for LightSimulation.
        """
        focus = _number(focus, "um", "the focus", above=0)
        return cls(lambda x, y: 0 if 0 < x - (11 - (y - 4) ** 2 / (4 * focus)) < 0.25 else 1, wavelength=wavelength, show=show)

    @classmethod
    def refraction(cls, angle=40, before=1, after=1.5, show="field"):
        """A beam that meets glass. A part goes back, and the rest changes its direction.

        Parameters
        ----------
        angle : number, optional
            Between the beam and the straight way in, in degrees up to 60.
        before, after : number, optional
            The index of refraction on both sides. From glass to air, above 41.8 degrees, everything goes back.
        show : str, optional
            As for LightSimulation.
        """
        before, after = _index(before), _index(after)
        turn = floats.radians(_number(angle, "deg", "the angle"))
        y = max(0.5, min(7.5, 4 - 5 * floats.tan(turn)))
        x = min(6 - (4 - y) / floats.tan(turn), 5.0) if turn else 1.0
        return cls(lambda x, y: before if x < 6 else after, light="beam", at=(max(1.0, x), y), angle=angle, width=1.1, show=show)

    @classmethod
    def fiber(cls, index=1.8, show="field"):
        """Glass that leads light around a bend, like a cable of glass.

        Parameters
        ----------
        index : number, optional
            The index of refraction of the glass.
        show : str, optional
            As for LightSimulation.
        """
        index = _index(index)

        def glass(x, y):
            middle = 2.5 + 3 / (1 + floats.exp(-1.1 * (x - 6)))
            slope = 3.3 * floats.exp(-1.1 * (x - 6)) / (1 + floats.exp(-1.1 * (x - 6))) ** 2
            return index if abs(y - middle) < 0.3 * floats.hypot(1, slope) else 1
        return cls(glass, light="beam", at=(1, 2.5), width=0.3, show=show)


def _index(value):
    value = _number(value, "", "the index of refraction", low=0)
    if 0 < value < 1:
        raise ValueError("the index of refraction must be 1 or more, or 0 for a mirror")
    return value
