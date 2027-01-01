"""Things that move nearly as fast as light: clocks, rods and flashes, seen from any other thing that moves."""

from array import array
from bisect import bisect_right

from ..core import float_functions as floats
from ..plotting.plot import Plot
from .engine import _number, _place, Simulation
from .inputs import remembered
from .showing import _BodiesLayer, _joined, _LinesLayer

__all__ = ["RelativitySimulation"]

_COLORS = "#0072b2", "#d55e00", "#009e73", "#cc79a7", "#56b4e9", "#6b4fa0"
_LIGHT = "#e69f00"
_VIEWS = "now", "seen"


class _Way:
    """A path through spacetime made of straight parts, and its clock. events are (t, x, y, ...), and before the first and after the
    last one it has these velocities."""

    def __init__(self, events, before, after, clock=0.0):
        self.events, self.before, self.after = events, before, after
        self.clocks = [clock]
        for a, b in zip(events, events[1:]):
            passed = (b[0] - a[0]) ** 2 - sum((q - p) ** 2 for p, q in zip(a[1:], b[1:]))
            self.clocks.append(self.clocks[-1] + floats.sqrt(max(0.0, passed)))
        self.times = [e[0] for e in events]

    def moving(self, v):
        """The same for someone who moves along x with the speed v."""
        g = 1 / floats.sqrt(1 - v * v)

        def turned(u):
            part = 1 - u[0] * v
            return [(u[0] - v) / part, *[w / (g * part) for w in u[1:]]]
        made = _Way.__new__(_Way)
        made.events = [(g * (t - v * x), g * (x - v * t), *more) for t, x, *more in self.events]
        made.before, made.after, made.clocks = turned(self.before), turned(self.after), self.clocks
        made.times = [e[0] for e in made.events]
        return made

    def at(self, t):
        """(place, what the clock shows) at a time."""
        k = bisect_right(self.times, t)
        if 0 < k < len(self.events):
            a, b = self.events[k - 1], self.events[k]
            part = (t - a[0]) / (b[0] - a[0])
            return [p + part * (q - p) for p, q in zip(a[1:], b[1:])], self.clocks[k - 1] + part * (self.clocks[k] - self.clocks[k - 1])
        end, u = (-1, self.after) if k else (0, self.before)
        e, passed = self.events[end], t - self.times[end]
        return [p + passed * w for p, w in zip(e[1:], u)], self.clocks[end] + passed * floats.sqrt(max(0.0, 1 - sum(w * w for w in u)))

    def seen(self, t, eye):
        """The time when the light started that gets to the eye at t."""
        far = floats.dist(self.at(t)[0], eye)
        high, low = t, t - 2 * far - 1e-9
        while t - low < floats.dist(self.at(low)[0], eye):
            low = t - 2 * (t - low)
        for _ in range(60):
            middle = (low + high) / 2
            if t - middle > floats.dist(self.at(middle)[0], eye):
                low = middle
            else:
                high = middle
        return high


class RelativitySimulation(Simulation):
    """Clocks, rods and flashes of light that move nearly as fast as light, by special relativity.

    Parameters
    ----------
    frame : number, optional
        How fast you move yourself, along x, as a part of the speed of light. It has a slider. All you see changes with it: how long things
        are, how fast their clocks run, and what happens at the same time.
    view : str, optional
        "now": where everything is at this moment. "seen": what an eye sees. Light from things that are farther away started earlier.
    eye : list, optional
        Where the eye is.
    begin : number, optional
        The time at the start.
    size : number, optional
        How wide the picture is. Otherwise as wide as it needs to be.
    diagram : bool, optional
        Show a spacetime diagram beside it, with x to the right and the time up?
    pace : number, optional
        How much time passes in the simulation for each second that you watch.

    Raises
    ------
    ValueError
        If something is as fast as light.

    See Also
    --------
    lorentz_boost, FourVector : The numbers behind it.
    BlackHoleSimulation : With gravity.
    WorldLine : The clock on any path.

    Notes
    -----
    The speed of light is 1, so if times are in seconds, lengths are in light seconds, which are 299792 km. ``add_clock``, ``add_shape``, ``add_flash`` and
    ``add_light`` put things into it, and all of them say how these are for someone at rest, for whom ``frame`` is 0. When you
    move the slider, everything is worked out again for you, with Lorentz's formulas. Nothing here is rounded in steps.

    RelativitySimulation.twins, light_clock, train, barn and passing make some to start with.

    Examples
    --------
    A clock with 0.6 times the speed of light runs slower, and a rod with that speed is shorter:

    >>> s = RelativitySimulation().add_clock(velocity=0.6, name="fast").add_rod(10, velocity=0.6, name="rod")
    >>> s.run(10)
    <RelativitySimulation: fast shows 8 at t = 10>
    >>> print(round(s.length("rod"), 6))
    8.0

    For someone who moves with them, it's the other way around:

    >>> s.frame = 0.6
    >>> print(round(s.clock("fast"), 6), round(s.length("rod"), 6))
    10.0 10.0
    """

    _kept = ()

    def __init__(self, frame=0, view="now", eye=(0, 0), begin=0, size=None, diagram=False, pace=1):
        if view not in _VIEWS:
            raise ValueError(f"view must be {' or '.join(_VIEWS)}, not {view!r}")
        self._slider("frame", _number(frame, "", "the frame"), -0.99, 0.99)
        if abs(self.frame) > 0.99:
            raise ValueError("the frame must be from -0.99 to 0.99")
        self.view, self._eye = view, _place(eye, "", "the eye")
        self._dimensions = len(self._eye)
        self._starts, self._wide = _number(begin, "", "the time at the start"), size if size is None else _number(size, "", "the size", above=0)
        self._things, self._turned, self._diagram = [], {}, bool(diagram)
        self._begin(pace)

    # ---- what is in it ----

    def _add(self, **thing):
        if self._plot is not None:
            raise ValueError("put things in before the plot is there")
        if thing["name"] is not None and any(t["name"] == thing["name"] for t in self._things):
            raise ValueError(f"there is a {thing['name']} already")
        self._things.append(thing)
        self._shots.clear()
        return self

    def _full(self, place, name):
        """A place with as many numbers as the space has. One number is x."""
        place = [_number(place, "", name)] if not isinstance(place, (list, tuple)) and not hasattr(place, "__len__") else [_number(v, "", name) for v in place]
        if len(place) > self._dimensions:
            raise ValueError(f"{name} has more than {self._dimensions} numbers")
        return place + [0.0] * (self._dimensions - len(place))

    def _velocity(self, velocity):
        velocity = self._full(velocity, "the velocity")
        if not sum(v * v for v in velocity) < 1:
            raise ValueError("this must be slower than light, which has the speed 1")
        return velocity

    @remembered
    def add_clock(self, at=0, velocity=0, path=None, name=None):
        """A clock.

        Parameters
        ----------
        at : number or list, optional
            Where it is at the time 0. Then it shows 0.
        velocity : number or list, optional
            As a part of the speed of light.
        path : list, optional
            Instead, events (t, x) or (t, x, y) where it turns. It rests before the first and after the last one, and shows 0 at the first.
        name : str, optional
            To ask for it, and for the page.

        Returns
        -------
        RelativitySimulation
            This one.
        """
        if path is None:
            v = self._velocity(velocity)
            way = _Way([(0.0, *self._full(at, "the place"))], v, v)
        else:
            events = [(_number(e[0], "", "a time"), *self._full(list(e[1:]), "a place")) for e in path]
            for a, b in zip(events, events[1:]):
                if not b[0] - a[0] > floats.dist(a[1:], b[1:]):
                    raise ValueError(f"from {a} to {b} it would be as fast as light")
            rest = [0.0] * self._dimensions
            way = _Way(events, rest, rest)
        return self._add(kind="clock", ways=[way], name=name)

    @remembered
    def add_shape(self, points, at=0, velocity=0, closed=True, name=None):
        """Something solid, that moves with a constant velocity.

        Parameters
        ----------
        points : list
            Its corners, as someone sees them who moves with it.
        at : number or list, optional
            Where its middle is at the time 0.
        velocity : number or list, optional
            As a part of the speed of light. The shape is not turned.
        closed : bool, optional
            Join the last corner with the first one?
        name : str, optional
            To ask for it, and for the page.

        Returns
        -------
        RelativitySimulation
            This one.
        """
        corners = [self._full(p, "a corner") for p in points]
        if len(corners) < 2:
            raise ValueError("a shape needs two corners or more")
        v, middle = self._velocity(velocity), self._full(at, "the place")
        path = corners + corners[:1] if closed and len(corners) > 2 else corners
        parts = max(1, 60 // len(path)) if self._dimensions > 1 else 1
        points = [[a + (b - a) * k / parts for a, b in zip(p, q)] for p, q in zip(path, path[1:]) for k in range(parts)] + [path[-1]]
        g, fast = 1 / floats.sqrt(1 - sum(w * w for w in v)), sum(w * w for w in v)
        ways = []
        for p in points:                                      # from its own rest, by a boost without a turn
            along = sum(a * w for a, w in zip(p, v))
            ways.append(_Way([(g * along, *[m + a + ((g - 1) * along / fast if fast else 0) * w
                                            for m, a, w in zip(middle, p, v)])], v, v))
        return self._add(kind="shape", ways=ways, name=name)

    @remembered
    def add_rod(self, length, at=0, velocity=0, name=None):
        """A rod along x.

        Parameters
        ----------
        length : number
            As someone measures it who moves with it.
        at, velocity, name : optional
            As for ``add_shape``.

        Returns
        -------
        RelativitySimulation
            This one.
        """
        length = _number(length, "", "the length", above=0)
        return self.add_shape([[-length / 2], [length / 2]], at, velocity, name=name)

    @remembered
    def add_flash(self, time=0, at=0, name=None):
        """A flash of light that spreads in all directions.

        Parameters
        ----------
        time : number, optional
            When it starts.
        at : number or list, optional
            Where.
        name : str, optional
            For the page.

        Returns
        -------
        RelativitySimulation
            This one.
        """
        rest = [0.0] * self._dimensions
        return self._add(kind="flash", ways=[_Way([(_number(time, "", "the time"), *self._full(at, "the place"))], rest, rest)], name=name)

    @remembered
    def add_light(self, path, name=None):
        """Light that goes from place to place, such as between mirrors.

        Parameters
        ----------
        path : list
            Its places. It starts at the first one.
        name : str, optional
            For the page.

        Returns
        -------
        RelativitySimulation
            This one.
        """
        places = [self._full(p, "a place") for p in path]
        if len(places) < 2:
            raise ValueError("light needs two places or more")
        events = [(0.0, *places[0])]
        for p in places[1:]:
            events.append((events[-1][0] + floats.dist(events[-1][1:], p), *p))
        rest = [0.0] * self._dimensions
        return self._add(kind="light", ways=[_Way(events, rest, rest)], name=name)

    # ---- how it is now ----

    def _advance(self, duration, budget=0):
        return duration

    def _ways(self, thing):
        """Its paths for the frame as it is."""
        if self._turned.get("frame") != self.frame:
            self._turned = {"frame": self.frame}
        if id(thing) not in self._turned:
            self._turned[id(thing)] = [way.moving(self.frame) for way in thing["ways"]]
        return self._turned[id(thing)]

    @property
    def _now(self):
        return self._starts + self.time

    def _where(self, thing, seen=None):
        """(place, clock) for each of its points."""
        t = self._now
        if self.view == "seen" if seen is None else seen:
            return [way.at(way.seen(t, self._eye)) for way in self._ways(thing)]
        return [way.at(t) for way in self._ways(thing)]

    def _named(self, name, kind=None):
        for thing in self._things:
            if thing["name"] == name and kind in (None, thing["kind"]):
                return thing
        raise ValueError(f"there is no {kind or 'thing'} with the name {name!r}")

    def clock(self, name):
        """What a clock shows now, or what one sees it show.

        Parameters
        ----------
        name : str
            Of the clock.
        """
        return self._where(self._named(name, "clock"))[0][1]

    def position(self, name):
        """Where the first point of something is now. That can be a clock, a corner of a shape, light, or the start of a flash.

        Parameters
        ----------
        name : str
            Its name.

        Returns
        -------
        tuple
            Of floats.
        """
        return tuple(self._where(self._named(name))[0][0])

    def length(self, name):
        """How long a shape is along x now.

        Parameters
        ----------
        name : str
            Its name.
        """
        xs = [place[0] for place, _ in self._where(self._named(name, "shape"))]
        return max(xs) - min(xs)

    def when(self, name):
        """When a flash starts, for someone with the velocity ``frame``.

        Parameters
        ----------
        name : str
            Of the flash.
        """
        return self._ways(self._named(name, "flash"))[0].events[0][0]

    def _measure(self, what):
        if not callable(what) and any(t["name"] == what and t["kind"] == "clock" for t in self._things):
            return what, lambda: self.clock(what)
        if callable(what):
            return super()._measure(what)
        raise ValueError(f"there is no clock {what!r}, only {', '.join(str(t['name']) for t in self._things if t['kind'] == 'clock')}")

    def _text(self):
        shown = [f"{t['name'] or 'a clock'} shows {self._where(t)[0][1]:.4g}" for t in self._things if t["kind"] == "clock"]
        return ", ".join(shown[:4]) or f"{len(self._things)} things"

    def _time_text(self):
        return f"t = {round(self._now, 9) + 0.0:.4g}"

    # ---- showing ----

    def _new_plot(self):
        if self._wide is not None:
            wide = self._wide / 2
        else:
            wide = max([1.0] + [abs(v) for t in self._things if t["kind"] != "flash" for w in t["ways"] for s in (0, 2, 4)
                                for v in w.at(self._starts + s * self._pace)[0]]) * 1.1
        if self._diagram:
            self._charts.append(_Diagram(self, wide))
        d = self._dimensions
        return Plot(d, *([(-wide, wide)] + [(-0.6 * wide, 0.6 * wide)] * (d - 1)), equal=True, **{f"{a}_label": a for a in "xyz"[:d]})

    def _layers(self, plot):
        d = self._dimensions
        k = 0
        for thing in self._things:
            kind, name = thing["kind"], thing["name"]
            if kind == "flash":
                plot._add(_LinesLayer(lambda thing=thing: {"places": self._circle(thing)}, d, plot._changed, {"color": _LIGHT, "width": 2}, name or "flash"))
            elif kind == "shape":
                def outline(thing=thing):
                    return {"places": _joined([[place for place, _ in self._where(thing)]], d)}
                layer = _LinesLayer(outline, d, plot._changed, {"color": _COLORS[k % len(_COLORS)], "width": 3}, name or "shape")
                layer.follows = False
                plot._add(layer)
                k += 1
            elif kind == "light":
                def light(thing=thing):
                    way = self._ways(thing)[0]
                    on = way.times[0] <= self._now <= way.times[-1]
                    return {"places": array("d", way.at(self._now)[0] if on else [floats.nan] * d)}

                def path(thing=thing):
                    way = self._ways(thing)[0]
                    some = [e[1:] for e in way.events if e[0] <= self._now][-12:]
                    return {"places": _joined([some + ([way.at(self._now)[0]] if some and self._now <= way.times[-1] else [])], d)}
                plot._add(_LinesLayer(path, d, plot._changed, {"color": _LIGHT, "width": 1.2, "opacity": 0.7}, f"path of the {name or 'light'}"))
                plot._add(_BodiesLayer(light, d, plot._changed, {"color": _LIGHT, "size": 9}, name or "light"))
            else:
                def clock(thing=thing):
                    place, shows = self._where(thing)[0]
                    return {"places": array("d", place), "names": [f"{shows:.2f}"]}
                plot._add(_BodiesLayer(clock, d, plot._changed, {"color": _COLORS[k % len(_COLORS)], "size": 14}, name or "clock"))
                k += 1
        if self.view == "seen":
            plot._add(_BodiesLayer(lambda: {"places": array("d", self._eye)}, d, plot._changed, {"color": "black", "size": 10}, "eye"))
        plot._add(_LinesLayer(lambda: {"places": array("d", [floats.nan] * d)}, d, plot._changed, {"color": "gray"},
                              lambda: f"{self._time_text()}, for a speed of {self.frame:.3g}"))

    def _circle(self, thing):
        d, e = self._dimensions, self._ways(thing)[0].events[0]
        r = self._now - e[0]
        if r <= 0:
            return array("d", [floats.nan] * d)
        round_ = [(r * floats.cos(k * floats.pi / 60), r * floats.sin(k * floats.pi / 60)) for k in range(121)]
        if d == 2:
            return array("d", [v for a, b in round_ for v in (e[1] + a, e[2] + b)])
        return _joined([[(e[1] + a, e[2] + b, e[3]) for a, b in round_], [(e[1] + a, e[2], e[3] + b) for a, b in round_],
                        [(e[1], e[2] + a, e[3] + b) for a, b in round_]], 3)

    # ---- some to start with ----

    @classmethod
    def twins(cls, speed=0.8, years=10):
        """One twin stays, and the other one travels away and comes back younger.

        Parameters
        ----------
        speed : number, optional
            Of the one who travels.
        years : number, optional
            How long the journey takes for the one who stays.

        Examples
        --------
        >>> RelativitySimulation.twins().run(10)
        <RelativitySimulation: at home shows 10, traveler shows 6 at t = 10>
        """
        speed, years = _number(speed, "", "the speed", above=0), _number(years, "", "the years", above=0)
        far = speed * years / 2
        made = cls(size=2.6 * far, diagram=True, pace=years / 8).add_clock(path=[(0, 0, -0.03 * far), (years, 0, -0.03 * far)], name="at home")
        return made.add_clock(path=[(0, 0, 0.03 * far), (years / 2, far, 0.03 * far), (years, 0, 0.03 * far)], name="traveler")

    @classmethod
    def light_clock(cls, speed=0.6):
        """Two clocks in which light goes up and down between mirrors. In the one that moves the light has a longer way, so it ticks slower.

        Parameters
        ----------
        speed : number, optional
            Of the one that moves.
        """
        made = cls(size=12, pace=1)
        v = made._velocity(speed)[0]
        g = 1 / floats.sqrt(1 - v * v)
        for x, u, y, name in ((-3.0, 0.0, 0.4, "at rest"), (-5.0, v, -1.9, "moving")):
            for high, where in ((y, "lower"), (y + 1, "upper")):
                made.add_shape([(-0.3, high), (0.3, high)], at=(x, 0), velocity=(u, 0), name=f"{where} mirror, {name}")
            stretched = g if u else 1.0
            made.add_light([(x + u * k * stretched, y + k % 2) for k in range(200)], name=f"light, {name}")
        return made

    @classmethod
    def train(cls, speed=0.5):
        """Lightning hits both ends of a train at the same time, for someone beside the rails. For someone in the train, it hits the front first.

        Parameters
        ----------
        speed : number, optional
            Of the train. Set ``frame`` to the same, to go with it.

        Examples
        --------
        >>> s = RelativitySimulation.train(0.6)
        >>> s.when("front") == s.when("back")
        True
        >>> s.frame = 0.6
        >>> s.when("front") < s.when("back")
        True
        """
        made = cls(begin=-2, size=12, diagram=True)
        v = made._velocity(speed)[0]
        long = 4 / floats.sqrt(1 - v * v)
        made.add_shape([(-long / 2, -0.25), (long / 2, -0.25), (long / 2, 0.25), (-long / 2, 0.25)], velocity=v, name="train")
        made.add_flash(0, 2, "front").add_flash(0, -2, "back")
        return made.add_clock((0, -0.8), name="beside the rails").add_clock(0, v, name="in the train")

    @classmethod
    def barn(cls, speed=0.8):
        """A ladder of 5 that flies through a barn of 4. When it is fast it fits in, for the barn. For the ladder, the barn is even shorter.

        Parameters
        ----------
        speed : number, optional
            Of the ladder. Set ``frame`` to the same, to go with it.
        """
        made = cls(begin=-6, size=14, diagram=True)
        made.add_shape([(-2, -0.7), (2, -0.7), (2, 0.7), (-2, 0.7)], name="barn")
        return made.add_shape([(-2.5, -0.05), (2.5, -0.05), (2.5, 0.05), (-2.5, 0.05)], velocity=speed, name="ladder")

    @classmethod
    def passing(cls, speed=0.9, view="seen"):
        """Boxes that fly by. One sees them turned, and long while they come, since light from the far side started earlier.

        Parameters
        ----------
        speed : number, optional
            Of the boxes.
        view : str, optional
            "seen" or "now", where they are only shorter.
        """
        made = cls(view=view, eye=(0, -4), begin=-3, size=16, pace=2)
        for k in range(3):
            made.add_shape([(-1, -1), (1, -1), (1, 1), (-1, 1)], at=(-4 * k, 0), velocity=speed, name=f"box {k + 1}")
        return made


class _Diagram:
    """Places along x, and the time upwards, in a plot beside that of the simulation."""

    def __init__(self, simulation, wide):
        self.simulation, self.wide, self.numbers = simulation, wide, []

    def write_down(self):
        pass

    def put_beside(self, plot):
        s, wide = self.simulation, self.wide
        low = s._starts
        made = plot.beside(x=(-wide, wide), y=(low - 0.3 * wide, low + 1.7 * wide), x_label="x", y_label="t", equal=True, theme=plot._settings["theme"])
        k = 0
        for thing in s._things:
            if thing["kind"] == "light":
                continue
            flash = thing["kind"] == "flash"
            color = _LIGHT if flash else _COLORS[k % len(_COLORS)]
            k += not flash
            made._add(_LinesLayer(lambda thing=thing, flash=flash: {"places": self.lines(thing, flash, low, wide)}, 2, made._changed,
                                  {"color": color, "width": 1.5 if flash else 2}, thing["name"] or thing["kind"]))
        made._add(_LinesLayer(lambda: {"places": array("d", [-9 * wide, s._now, 9 * wide, s._now])}, 2, made._changed, {"color": "gray", "width": 1}, "now"))
        for layer in made.layers:
            layer.follows = False

    def lines(self, thing, flash, low, wide):
        ways = self.simulation._ways(thing)
        if flash:
            t, x = ways[0].events[0][:2]
            return array("d", [x - 9 * wide, t + 9 * wide, x, t, x + 9 * wide, t + 9 * wide])
        if len(ways) > 1:                                     # only its ends
            some = sorted(ways, key=lambda way: way.at(low)[0][0])
            ways = [some[0], some[-1]]
        ends = low - 9 * wide, low + 9 * wide
        return _joined([[(way.at(t)[0][0], t) for t in sorted({*ends, *[t for t in way.times if ends[0] < t < ends[1]]})] for way in ways], 2)
