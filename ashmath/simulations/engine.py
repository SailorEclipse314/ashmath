"""Simulation: runs step by step, live in the browser, with sliders and the mouse."""

import copy
import inspect
import time
from array import array
from collections import deque

from ..core import float_functions as floats
from ..core.num import Num
from ..core.state import _Live
from ..core.vector import Vector
from ..physics.given import to_si
from ..plotting.plot import Plot
from ..plotting.sliders import Slider
from .inputs import _now, add_layers, change_inputs, follow_page, made_by, prepare_inputs, ready_one, usual_name
from .showing import _BodiesLayer, _ChartLayer, _joined, _LinesLayer

__all__ = ["Simulation"]

_FRAMES = 60                  # in a second, about
_MOST_TRAILS = 200            # bodies
_KEPT = 6000                  # numbers in a chart


def _number(value, unit, name, low=None, above=None):
    """value as a float in this unit. Plain numbers are in it already."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = float(value)
        if value != value or abs(value) == floats.inf:
            raise ValueError(f"{name} must be a finite number")
        if low is not None and value < low:
            raise ValueError(f"{name} must be {low} or more")
        if above is not None and not value > above:
            raise ValueError(f"{name} must be more than {above}")
        return value
    value = to_si(value, unit, name, low, above)
    if not value.is_real():
        raise ValueError(f"{name} must be a real number")
    return float(value)


def _place(value, unit, name, dimensions=None):
    """A place, velocity and so on as a list of floats."""
    if hasattr(value, "_units"):                  # a Quantity that is a vector
        value = [value[k] for k in range(len(value))]
    if not isinstance(value, (list, tuple, Vector, array)):
        raise TypeError(f"{name} must be a list of numbers, like (1, 2)")
    if dimensions is None and len(value) not in (2, 3) or dimensions is not None and len(value) != dimensions:
        raise ValueError(f"{name} must have {dimensions or '2 or 3'} parts, not {len(value)}")
    return [_number(v, unit, name) for v in value]


def _places(values, unit, name, count=None, dimensions=None):
    """(places one after the other as floats, how many dimensions)."""
    rows = []
    for value in values:
        rows.append(_place(value, unit, name, dimensions))
        dimensions = len(rows[0])
    if not rows:
        raise ValueError(f"{name} needs at least one")
    if count is not None and len(rows) != count:
        raise ValueError(f"there must be {count} for {name}, not {len(rows)}")
    return array("d", [v for row in rows for v in row]), dimensions


def _each(value, count, unit, name, low=None, above=None):
    """One float for each body, from a list or from one number for all."""
    if isinstance(value, (list, tuple, Vector, array)):
        if len(value) != count:
            raise ValueError(f"there must be {count} for {name}, not {len(value)}")
        return array("d", [_number(v, unit, name, low, above) for v in value])
    return array("d", [_number(value, unit, name, low, above)]) * count


def _inputs_of(f):
    """What help() shows as the inputs of a class, for its __init__. Without this it would show those of __new__."""
    inputs = inspect.signature(f)
    return inputs.replace(parameters=list(inputs.parameters.values())[1:])


class Simulation:
    """A simulation of your own, from the rules for how it changes.

    Parameters
    ----------
    rates : function
        How fast each number changes, as a function of the time and of all numbers: like the f of
        solve_ode, rates(t, x, v) gives [x', v'].
    start : list
        The numbers at t = 0.
    draw : function, optional
        What to show. draw(t, x, v) gives a list of places, like [(0, 0), (x, 1)]. They are joined by
        lines. Without it, a chart shows all numbers.
    names : list, optional
        The names of the numbers. Otherwise those of the inputs of rates.
    pace : number, optional
        How much time passes in the simulation for each second that you watch.
    **sliders : optional
        More inputs of rates and draw, which get sliders: k=2, or k=(2, 0, 10) for a slider from 0 to 10.

    Raises
    ------
    ValueError
        If rates gives the wrong count of numbers.

    See Also
    --------
    GravitySimulation, PendulumSimulation, SpringSimulation, CollisionSimulation : Ready ones, with the same methods.
    ForceSimulation, SpinSimulation : More of them.
    solve_ode : Every digit is checked, for when a picture isn't enough.

    Notes
    -----
    Simulations use ordinary floats, with about 16 digits, so that they are fast enough to watch. They give
    floats too. What they show is close to the truth, not proven to be: motion can be chaotic, and then small
    errors grow.

    ``run`` moves it on, and ``show`` opens it in your browser, where it keeps running. The page has buttons to pause it
    and to start again, and a slider for each number in ``sliders``. You can change those from Python too, as in
    ``s.k = 5``. ``chart`` adds a chart that is shown beside it, and ``record`` makes a plot of a part of it,
    to save as a web page. ``plot`` is the plot that ``show`` opens, so you can add functions or change settings.

    Examples
    --------
    A weight on a spring, where k is how stiff it is:

    >>> s = Simulation(lambda t, x, v, k: [v, -k*x], [1, 0], draw=lambda t, x, v, k: [(0, 0), (x, 0)], k=(4, 0, 10))
    >>> s.run(pi()/2)
    <Simulation: x = -1, v = 0 at t = 1.571>
    >>> s.k = 1
    >>> s.start_again().run(pi())
    <Simulation: x = -1, v = 0 at t = 3.142>
    """

    _speeds = 4.0                       # how far the speed slider goes

    def __new__(cls, *args, **more):
        made = _now.target                    # one that gets other numbers is made again in the same place
        if type(made) is cls:
            _now.target = None
            return made
        return object.__new__(cls)

    def __init_subclass__(cls, **more):
        super().__init_subclass__(**more)
        for name, f in list(vars(cls).items()):       # so that the numbers they are given can get sliders
            if name == "__init__":
                cls.__init__ = made_by(f)
                cls.__signature__ = _inputs_of(f)
            elif isinstance(f, classmethod) and not name.startswith("_"):
                setattr(cls, name, ready_one(f))

    @made_by
    def __init__(self, rates, start, draw=None, names=None, pace=1, **sliders):
        from .forces import _Rates
        for name, given in sliders.items():
            self._slider(name, *(given if isinstance(given, (tuple, list)) else (given,)))
        self.state = [_number(v, "", "a number at the start") for v in start]
        n = len(self.state)
        self._rates = _Rates(rates, n, self._all_sliders())
        self.names = list(names) if names is not None else self._rates.names[1:n + 1]
        if len(self.names) != n:
            raise ValueError(f"there must be {n} names")
        self._draw, self._history, self.time = draw, [], 0.0
        self._rates._slopes(0.0, self.state)  # to see mistakes now
        if draw is not None:
            self._drawn()
        self._begin(pace)

    # ---- for the simulations that build on this one ----

    def _slider(self, name, value, low=None, high=None, step=None):
        """A number that can change while it runs. It can be read and set as an attribute too."""
        sliders = self.__dict__.setdefault("_sliders", {})
        if name == "speed" or hasattr(type(self), name):
            raise ValueError(f"a slider can't be called {name}")
        made, there = Slider(name, value, low, high, step, self._touched), self.__dict__.get("_reused", {}).get(name)
        if there is not None:                 # the page and you have this one already
            there._value, there.low, there.high, there.step, made = made._value, made.low, made.high, made.step, there
        sliders[name] = made

    def _begin(self, pace):
        """The last part of __init__."""
        self.time, self._pace = 0.0, _number(pace, "s", "the pace", above=0)
        self._shots = deque(maxlen=600)       # where the bodies were, for their trails
        self._held = None                     # what is dragged: (which, place)
        self._charts, self._plot, self._speed, self._seen, self._inputs = [], None, None, 0.0, None
        self._write_down()
        self._saved = self._copy()

    def __getattr__(self, name):
        sliders = self.__dict__.get("_sliders", {})
        if name in sliders:
            return sliders[name]._value
        raise AttributeError(f"{type(self).__name__!r} object has no attribute {name!r}")

    def __setattr__(self, name, value):
        slider = self.__dict__.get("_sliders", {}).get(name)
        if slider is None:
            object.__setattr__(self, name, value)
            return
        value = _number(value, "", name)
        if not slider.low <= value <= slider.high:
            slider.low, slider.high = min(slider.low, value), max(slider.high, value)
            if self._plot is not None:
                self._plot._changed()
        slider.value = value

    _kept = ("state", "_history")             # what changes with time

    def _copy(self):
        return {name: copy.copy(getattr(self, name)) for name in self._kept}

    def _advance(self, duration, budget=0):
        """Move on, and return how far it got. With a budget it may stop after so many seconds of work."""
        self.state = self._rates.after(self.time, self.state, duration)
        return duration

    def _write_down(self):
        """Keep where things are now, for the trails and charts."""
        bodies = self._bodies()
        if bodies is not None and 0 < len(bodies) <= 3 * _MOST_TRAILS:
            self._shots.append(array("d", bodies))
        for chart in self._charts:
            chart.write_down()
        if self._own_chart():
            self._history.append([self.time] + self.state)
            del self._history[:-_KEPT]

    def _own_chart(self):
        return "_history" in self.__dict__ and self._draw is None

    def _bodies(self):
        """The places for the trails, one after the other, or None."""
        return None

    def _drawn(self):
        try:
            values = [Num(v) for v in [self.time] + self.state]
            found = self._draw(*values, **self._all_sliders())
            return [_place(p, "", "a place") for p in found]
        except TypeError as problem:
            raise TypeError(f"draw must give a list of places, like [(0, 0), (x, 1)]: {problem}") from None

    def _all_sliders(self):
        return self.__dict__.get("_sliders", {})

    def _unit(self):
        """(how many seconds the shown unit of time has, its name)."""
        return 1.0, ""

    def _time_text(self):
        size, unit = self._unit()
        return f"t = {self.time / size:.4g}{unit and ' ' + unit}"

    def __repr__(self):
        return f"<{type(self).__name__}: {self._text()} at {self._time_text()}>"

    def _text(self):
        return ", ".join(f"{name} = {0.0 if abs(v) < 1e-10 else v:.4g}" for name, v in zip(self.names, self.state))

    # ---- running ----

    def run(self, duration):
        """Let time pass.

        Parameters
        ----------
        duration : number, str or Quantity
            How long, in seconds, or with a unit, like "3 days".

        Returns
        -------
        Simulation
            This one.
        """
        duration = _number(duration, "s", "the duration", low=0)
        pieces = max(1, floats.ceil(duration * _FRAMES / self._pace - 1e-9))
        kept = max(1, pieces // 6000)         # the rest is forgotten anyway
        pieces = max(1, pieces // kept)
        start = self.time
        for k in range(1, pieces + 1):
            until = start + duration * k / pieces
            self._go(until - self.time)
            self.time = until
        self._touched()
        return self

    def _go(self, duration, budget=0):
        if duration > 0:
            self.time += self._advance(duration, budget)
            self._write_down()

    def start_again(self):
        """Go back to t = 0. The sliders stay as they are.

        Returns
        -------
        Simulation
            This one.
        """
        for name, value in self._saved.items():
            object.__setattr__(self, name, copy.copy(value))
        self.time, self._held = 0.0, None
        self._shots.clear()
        for chart in self._charts:
            chart.numbers.clear()
        if self._own_chart():
            self._history.clear()
        self._write_down()
        self._touched()
        return self

    # ---- showing ----

    def _touched(self):
        plot = self.__dict__.get("_plot")
        if plot is not None:
            plot._moved()

    _dimensions = 2

    def _layers(self, plot):
        """Put everything into the plot."""
        def add(kind, *given, **more):
            return plot._add(kind(*given, plot._changed, more.pop("style", {}), **more))
        if self._draw is None:
            for k, name in enumerate(self.names):
                add(_ChartLayer, lambda k=k: {"places": array("d", [v for row in self._history for v in (row[0], row[k + 1])])},
                    2, words=lambda name=name, k=k: f"{name} = {self.state[k]:.4g}")
            plot._window = lambda: _window(self._history, range(1, len(self.names) + 1))
            return
        dims = len(self._drawn()[0])
        add(_LinesLayer, lambda: {"places": _joined([self._drawn()], dims)}, dims, words=self._time_text)
        layer = add(_BodiesLayer, lambda: {"places": array("d", [v for p in self._drawn() for v in p])}, dims,
                    words=self._text)
        layer.follows = False

    def _new_plot(self):
        if self._draw is not None:
            self._dimensions = len(self._drawn()[0])
        if self._draw is None:
            return Plot(x_label="t")
        return Plot(self._dimensions, equal=True)

    @property
    def plot(self):
        """The plot that show() opens. You can add things to it and change its settings and view."""
        if self._plot is None:
            plot = self._new_plot()
            self._plot = plot                 # what follows may already use it
            plot._simulation = self
            self._speed = Slider("speed", 1.0, 0.0, self._speeds, None, plot._moved)
            if self._inputs is None:
                prepare_inputs(self)
            add_layers(self, plot)
            plot._events["frame"], plot._events["restart"] = self._frame, lambda: self.start_again()
            for chart in self._charts:
                chart.put_beside(plot)
        return self._plot

    def _follow_page(self):
        """The page may have moved some sliders. The answer is what is wrong with that."""
        return follow_page(self)

    def _frame(self, seconds):
        """The page wants the next picture. seconds is how long it has been running."""
        passed, self._seen = seconds - self._seen, seconds
        passed = min(max(passed, 0.0), 0.1) * self._pace * self._speed.value
        # Rather a slower simulation than a page that hangs, but a video has time.
        self._go(passed, 0 if self._plot._filming else 0.04)
        if len(self._plot._group.plots) > 1:
            self._touched()

    def settings(self, **changes):
        """Change how the plot of the simulation looks.

        Parameters
        ----------
        **changes : optional
            The same as for ``Plot.settings``: ``title``, ``theme``, ``background``, ``grid``, ``axes``, ``x_label``, ``numbers``,
            ``text_size``, ``legend`` and so on.

        Returns
        -------
        Simulation
            This one, so that you can go on with ``.show()``.

        Raises
        ------
        RuntimeError
            Without the C++ core, which plots need.

        Notes
        -----
        ``plot`` has the rest: ``s.plot.view(...)`` changes the part that you see, and ``s.plot.layers`` are the things in it, each with
        a ``style``.

        Examples
        --------
        >>> s = Simulation(lambda t, x, v: [v, -x], [1, 0])
        >>> s.settings(title="A weight on a spring", theme="dark", grid=False)
        <Simulation: x = 1, v = 0 at t = 0>
        """
        self.plot.settings(**changes)
        return self

    # ---- the numbers it was made with ----

    def _input_name(self, call, path, given):
        """What the slider for one of the numbers is called, or None for one that shouldn't have a slider. path says where in given
        it is, and call is (which, name) if it was given to a method that adds something."""
        word = usual_name(path, given)
        if call is None or word is None:
            return word
        what = given.get("name") or f"{call[1].removeprefix('add_')}{call[0] + 1}"
        return f"{what}_{word}"

    @property
    def inputs(self):
        """All numbers that ``change`` and the page can change, by their names: what the simulation was made with, and its sliders.

        Examples
        --------
        >>> s = Simulation(lambda t, x, v, k: [v, -k*x], [1, 0], k=(4, 0, 10))
        >>> s.inputs
        {'k': 4.0, 'start_0': 1.0, 'start_1': 0.0, 'pace': 1.0}
        """
        found = {name: s._value for name, s in self._all_sliders().items() if not s.choices}
        for one in self._inputs if self._inputs is not None else prepare_inputs(self):
            found[one.name] = int(one.value) if one.whole else float(one.value)
        return found

    def change(self, **values):
        """Give the simulation other numbers than it was made with.

        Parameters
        ----------
        **values : numbers
            New values for some of ``inputs``. The names are those of the parameters, such as ``masses`` or ``cells``. A list has
            one for each number in it: ``masses_0`` and ``positions_0_x``.

        Returns
        -------
        Simulation
            This one, with the new numbers.

        Raises
        ------
        ValueError
            If there is no such input, or if the simulation can't have that value. Then nothing changes.

        Notes
        -----
        The page has a slider for each of them under "All inputs", which does the same. A simulation goes on from where it is if the new
        number has nothing to do with the start, like a mass. It starts again at t = 0 if it has, like a first place or how many cells there are.

        Only numbers get an input, and lists of more than 24 don't. The number of dimensions stays as it is.

        Examples
        --------
        >>> s = PendulumSimulation([90, 120], lengths=[1, 0.5])
        >>> s.change(lengths_1=2, angles_0=45).inputs["lengths_1"]
        2.0
        """
        sliders, inputs = self._all_sliders(), self.inputs
        if "speed" in values and "given_speed" in inputs:
            values["given_speed"] = values.pop("speed")
        wrong = [name for name in values if name not in inputs and name not in sliders]
        if wrong:
            raise ValueError(f"there is no input {wrong[0]}, only {', '.join(inputs)}")
        rest = {name: _number(v, "", name) for name, v in values.items() if name not in sliders}
        if rest:
            change_inputs(self, rest)
        for name, value in values.items():
            if name in sliders:
                setattr(self, name, value)
        return self

    def input_box(self, name, box=True):
        """Show a box to type a number in, instead of its slider.

        Every simulation has this for each of its sliders, for its other ``inputs``, and for ``"speed"``. The page can switch between the two as well.

        Parameters
        ----------
        name : str
            The name of the slider.
        box : bool, optional
            False brings the slider back.

        Returns
        -------
        Simulation
            This one, so that you can go on with ``.show()``.

        Notes
        -----
        ``plot.sliders[name]`` has more to change: ``speed`` is how fast its Play button moves it, and ``end`` what happens at the
        end: "back", "loop", "stop" or "grow".

        Examples
        --------
        >>> s = Simulation(lambda t, x, v, k: [v, -k*x], [1, 0], k=(4, 0, 10))
        >>> s.input_box("k")
        <Simulation: x = 1, v = 0 at t = 0>
        """
        inputs = self._inputs if self._inputs is not None else prepare_inputs(self)
        sliders = self.plot.sliders if name == "speed" else {**self._all_sliders(), **{one.name: one.slider for one in inputs}}
        if name not in sliders or sliders[name].choices:
            raise ValueError(f"there is no slider {name}, only {', '.join([k for k, s in sliders.items() if not s.choices] + ['speed'])}")
        sliders[name].box = box
        return self

    def _hold(self, which, place):
        """Something is dragged to a place, or let go if that is None."""
        now = time.monotonic()
        if place is not None:
            if self._held is None:
                self._hand = []
            self._held = (which, [float(v) for v in place])
            self._hand = [p for p in self._hand if now - p[0] < 0.15] + [(now, self._held[1])]
        elif self._held is not None:
            path = [p for p in self._hand if now - p[0] < 0.15]
            speed = [0.0] * len(self._held[1])
            if len(path) > 1:
                passed = max(now - path[0][0], 0.02) * self._pace * max(self._speed.value, 1e-3)
                speed = [(b - a) / passed for a, b in zip(path[0][1], path[-1][1])]
            self._throw(self._held[0], speed)
            self._held = None

    def _throw(self, which, speed):
        """It leaves the hand with this speed, in what the plot shows for each second."""

    def show(self, wait=True, browser=True, play=True):
        """Open the simulation in your browser. It runs there until you close the page.

        Parameters
        ----------
        wait, browser : bool, optional
            As for Plot.show: does your program wait until the page is closed, and does the browser open by itself?
        play : bool, optional
            False opens it paused.

        Raises
        ------
        RuntimeError
            Without the C++ core, which plots need.
        """
        self.plot._paused = not play
        self.plot.show(wait, browser)

    def close(self):
        """Close what show(wait=False) opened."""
        if self._plot is not None:
            self._plot.close()

    # ---- charts and recordings ----

    _measures = {}                            # name: method

    def _measure(self, what):
        """(name, function) for something that can be in a chart."""
        if callable(what):
            return getattr(what, "__name__", "number").replace("<lambda>", "number"), lambda: float(Num(what(self)))
        names = self.__dict__.get("names")
        if type(self) is Simulation and what in names:
            return what, lambda: self.state[names.index(what)]
        if what in self._measures:
            return what, lambda: float(getattr(self, self._measures[what])())
        known = list(self._measures) or (names if type(self) is Simulation else [])
        raise ValueError(f"there is no {what!r} to measure, only {', '.join(known)} or a function of the simulation")

    def chart(self, *what):
        """Show beside the simulation how something changes with time.

        Parameters
        ----------
        *what : str or function
            Names like "energy", or functions of the simulation that give a number. They share one chart, and
            each call makes another.

        Returns
        -------
        Simulation
            This one.
        """
        if not what:
            raise ValueError("chart needs to know what to show, like 'energy'")
        made = _Chart(self, [self._measure(w) for w in what])
        self._charts.append(made)
        made.write_down()
        if self._plot is not None:
            made.put_beside(self._plot)
        return self

    def record(self, duration, steps=100):
        """A plot of a part of the simulation, with a slider for the time.

        Its ``save("name.html")`` makes a web page that plays without Python, and its page can save a video.

        Parameters
        ----------
        duration : number, str or Quantity
            How long, in seconds, or with a unit. The simulation goes on by that much.
        steps : int, optional
            How many moments to keep.

        Returns
        -------
        Plot
            Give the same steps to its save().
        """
        duration = _number(duration, "s", "the duration", above=0)
        if not isinstance(steps, int) or not 2 <= steps <= 200:
            raise ValueError("steps must be a whole number from 2 to 200")
        live, (size, unit) = self.plot, self._unit()
        layers, start = [l for l in live.layers if hasattr(l, "now")], self.time
        shots = []
        for k in range(steps):
            if k:
                self.run(start + duration * k / (steps - 1) - self.time)
            shots.append([(l.now(), l.text()) for l in layers])
        made = Plot(live.dimensions)
        made._settings = dict(live._settings, code_box=False)
        made._ranges, made._angle = list(live._ranges), live._angle
        first = start / size
        t = made.slider("t", first, low=first, high=first + duration / size, loop=True)

        def shot():
            return shots[min(steps - 1, max(0, round((t._value - t.low) / (t.high - t.low) * (steps - 1))))]
        for k, layer in enumerate(layers):
            new = copy.copy(layer)
            new._changed, new._style, new.grab = made._changed, dict(layer._style), None
            new.now, new.words = lambda k=k: shot()[k][0], lambda k=k: shot()[k][1]
            made._add(new)
        for layer in live.layers:
            if layer not in layers and not any(isinstance(v, _Live) for v in vars(layer).values()):
                made._add(layer)
        if None in made._ranges:              # one that has room for all of it
            ends = [[], [], []]
            for shot_ in shots[::max(1, steps // 20)]:
                for new, (now, _) in zip(made.layers, shot_):
                    old, new.now = new.now, lambda now=now: now
                    if not new.follows:
                        for d, values in enumerate(new.some_points([None] * made.dimensions, made._axes_now())):
                            ends[d] += values
                    new.now = old
            if all(ends[:made.dimensions]):
                made._ranges = [r or _wide(e) for r, e in zip(made._ranges, ends)]
        return made


def _wide(values):
    low, high = min(values), max(values)
    if high - low < 1e-7 * max(abs(low), abs(high)):          # only rounding
        high = low
    room = (high - low) * 0.06 or abs(low) * 0.1 or 1.0
    return low - room, high + room


def _window(rows, columns):
    """The view of a chart, which follows the time."""
    if len(rows) < 2:
        return None
    return [_wide([rows[0][0], rows[-1][0]]), _wide([row[k] for row in rows for k in columns if floats.isfinite(row[k])] or [0.0])]


class _Chart:
    """Numbers against the time, in a plot beside that of a simulation."""

    def __init__(self, simulation, measures):
        self.simulation, self.measures, self.numbers = simulation, measures, deque(maxlen=_KEPT // 4)

    def write_down(self):
        self.numbers.append([self.simulation.time / self.simulation._unit()[0]] + [f() for _, f in self.measures])

    def put_beside(self, plot):
        unit = self.simulation._unit()[1]
        made = plot.beside(x_label=f"t ({unit})" if unit else "t", theme=plot._settings["theme"])
        for k, (name, _) in enumerate(self.measures):
            made._add(_ChartLayer(lambda k=k: {"places": array("d", [v for row in self.numbers for v in (row[0], row[k + 1])])},
                                  2, made._changed, {}, lambda name=name, k=k: f"{name} = {self.numbers[-1][k + 1]:.5g}"))
        made._window = lambda: _window(self.numbers, range(1, len(self.measures) + 1))


Simulation.__signature__ = _inputs_of(Simulation.__init__)
