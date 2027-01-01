"""Heat that spreads through rods and plates."""

from array import array

from ..core import float_functions as floats
from ..core.randomness import Random
from ..plotting.plot import Plot
from . import kernels
from .engine import _number, Simulation
from .inputs import remembered
from .showing import _ColorsLayer, _joined, _LinesLayer, _TouchedLine

__all__ = ["HeatSimulation"]

# Near room temperature, about: how well they conduct in W/(m K), and the heat for one degree in J/(m^3 K).
_MATERIALS = {"copper": (400, 3.4e6), "aluminum": (237, 2.4e6), "iron": (80, 3.5e6), "steel": (50, 3.7e6), "granite": (2.8, 2.2e6),
              "ice": (2.2, 1.9e6), "concrete": (1.5, 2.0e6), "glass": (1.0, 2.1e6), "brick": (0.7, 1.5e6), "water": (0.6, 4.2e6),
              "wood": (0.15, 1.0e6), "foam": (0.035, 4.0e4), "air": (0.026, 1.2e3)}
_UNITS = ((3e7, "yr", 86400 * 365.25), (86400, "d", 86400.0), (3600, "h", 3600.0), (60, "min", 60.0), (0, "s", 1.0))
_SIDES = "left", "right", "bottom", "top"


class HeatSimulation(Simulation):
    """Heat that spreads through a plate or a rod.

    Parameters
    ----------
    start : number or function, optional
        The temperature at the start, or a function of the place: lambda x, y: 100 if x < 0.5 else 0. Use
        kelvins or degrees Celsius for all temperatures.
    size : list or number, optional
        How wide and high the plate is, in m, or one number for how long a rod is.
    cells : int, optional
        How many cells its longer side has. More are more exact and slower.
    material : str or list, optional
        "copper", "aluminum", "iron", "steel", "granite", "ice", "concrete", "glass", "brick", "water", "wood", "foam" or "air"
        (the last two are still). Or your own: its conductivity in W/(m K), and the heat that 1 m^3 takes for each degree in J/(m^3 K).
    edges : number or dict, optional
        The temperature that all edges keep, or that of some: {"left": 100, "right": 0}, also "top" and "bottom". No heat
        goes through the others.
    loss : number, optional
        The part of the difference to the surroundings that each place loses in a second. It has a slider.
    surroundings : number, optional
        The temperature around it.
    mouse : number, optional
        The temperature of the places that you touch with the mouse. It has a slider. On a rod, the height of the mouse is the
        temperature.
    pace : number, str or Quantity, optional
        How much time passes in the simulation for each second that you watch.

    Raises
    ------
    ValueError
        If a material or an edge isn't known, or a number isn't possible.

    See Also
    --------
    solve_pde : Finds formulas for the heat equation.
    Plot.pde : Shows other partial differential equations.
    Simulation : What all simulations can do, such as run, show, chart and record.

    Notes
    -----
    ``put`` changes a part: its material, its temperature, whether it keeps that, and whether something heats it. In the
    page, hold the mouse on the plate to heat it, or cool it with a low ``mouse``. Shift and the mouse moves the view.

    Each cell exchanges heat with its neighbors, so none of it gets lost. The materials don't melt, and air and water don't
    flow. ``chart`` knows "average", "highest" and "lowest" temperature and "heat": the energy in J above that of 0 degrees,
    for a plate that is 1 m thick or a rod of 1 m^2.

    HeatSimulation.heat_sink and spots make some to start with.

    Examples
    --------
    A copper rod with one hot half. The middle stays between them:

    >>> s = HeatSimulation(lambda x: 100 if x < 0.5 else 0, size=1)
    >>> s.run("10 min")
    <HeatSimulation: rod of 100 cells, 18.3 to 81.7 degrees at t = 10 min>
    >>> round(s.at(0.5), 6)
    50.0
    """

    _measures = {"average": "_average", "highest": "_highest", "lowest": "_lowest", "heat": "heat"}
    _kept = ("_state",)

    def __init__(self, start=20, size=(1, 1), cells=100, material="copper", edges=None, loss=0, surroundings=20, mouse=100, pace=None):
        self._rod = not isinstance(size, (list, tuple))
        sides = [_number(v, "m", "the size", above=0) for v in ([size] if self._rod else size)]
        if len(sides) > 2:
            raise ValueError("the size must be one length, or a width and a height")
        if not isinstance(cells, int) or not 2 <= cells <= 1000:
            raise ValueError("cells must be a whole number from 2 to 1000")
        self._size = sides
        self._counts = [max(2, round(cells * v / max(sides))) for v in sides]
        self._steps = [v / n for v, n in zip(sides, self._counts)]
        if self._rod:
            self._counts, self._steps = self._counts + [1], self._steps + [1.0]
        n = self._counts[0] * self._counts[1]
        k, c = _material(material)
        self._conducts, self._takes = array("d", [k]) * n, array("d", [c]) * n
        self._keeps, self._heated = array("d", [0.0]) * n, array("d", [0.0]) * n
        self._edges = {}
        if edges is not None:
            known = _SIDES[:2] if self._rod else _SIDES
            for name, value in (edges.items() if isinstance(edges, dict) else [(name, edges) for name in known]):
                if name not in known:
                    raise ValueError(f"there is no edge {name!r}, only {', '.join(known)}")
                self._edges[name] = _temperature(value, f"the {name} edge")
        self.surroundings = _temperature(surroundings, "the surroundings")
        self._state = array("d", [_temperature(start, "the start")]) * n if not callable(start) else \
            array("d", [_temperature(start(*p), "the start") for p in self._middles()])
        self._ready = None
        loss, mouse = _number(loss, "1/s", "loss", low=0), _temperature(mouse, "mouse")
        ends = [self.surroundings, mouse, *self._edges.values(), *self._state]
        self._limits = min(ends), max(ends)
        self._slider("loss", loss, 0, max(2 * loss, 10 * k / c / min(sides) ** 2))
        self._slider("mouse", mouse, min(self._limits[0], 0), self._limits[1] + (self._limits[1] - self._limits[0]) / 2)
        self._given_pace = pace
        self._begin(self._usual_pace() if pace is None else pace)

    def _usual_pace(self):
        """So that it takes some seconds to even out."""
        fastest = max(k / c for k, c in zip(self._conducts, self._takes))
        return min(self._size) ** 2 / fastest / 200

    def _middles(self):
        """The place in the middle of each cell."""
        (nx, ny), (a, b) = self._counts, self._steps
        if self._rod:
            return [((i + 0.5) * a,) for i in range(nx)]
        return [((i + 0.5) * a, (j + 0.5) * b) for j in range(ny) for i in range(nx)]

    @remembered
    def put(self, where, temperature=None, material=None, keep=False, heating=None):
        """Change a part of it, before it runs.

        Parameters
        ----------
        where : function
            For which places: lambda x, y: x**2 + y**2 < 0.1, or lambda x: x < 0.1 for a rod.
        temperature : number, optional
            Its temperature at the start.
        material : str or list, optional
            What it is made of, as for HeatSimulation.
        keep : bool, optional
            True for a part that keeps its temperature.
        heating : number, str or Quantity, optional
            The power that heats it, in W/m^3. Below 0 it cools.

        Returns
        -------
        HeatSimulation
            This one, back at t = 0.

        Raises
        ------
        ValueError
            If no cell is in that part.

        Examples
        --------
        >>> s = HeatSimulation(0, size=(1, 1), cells=20, material="iron")
        >>> s.put(lambda x, y: x < 0.2, temperature=100, keep=True)
        <HeatSimulation: plate of 20 x 20 cells, 0 to 100 degrees at t = 0 h>
        """
        if self.time > 0:
            self.start_again()
        inside = [k for k, p in enumerate(self._middles()) if where(*p)]
        if not inside:
            raise ValueError("no cell is in that part")
        made = None if material is None else _material(material)
        value = None if temperature is None else _temperature(temperature, "the temperature")
        power = None if heating is None else _number(heating, "W/m^3", "heating")
        for k in inside:
            if made is not None:
                self._conducts[k], self._takes[k] = made
            if value is not None:
                self._state[k] = value
            if power is not None:
                self._heated[k] = power
            self._keeps[k] = 1.0 if keep else 0.0
        if value is not None:
            self._limits = min(self._limits[0], value), max(self._limits[1], value)
        self._ready = None
        if self._given_pace is None:
            self._pace = self._usual_pace()
        self._saved = self._copy()
        self._shots.clear()
        self._write_down()
        if self._plot is not None:
            self._plot._changed()
        return self

    # ---- the motion ----

    def _cells(self):
        """What the steps need: conductances to the right and up, capacities, power, and what goes through the edges."""
        (nx, ny), (a, b), k = self._counts, self._steps, self._conducts
        across, up, source, leak = (array("d", [0.0]) * len(k) for _ in range(4))
        for i in range(len(k)):
            if (i + 1) % nx:
                across[i] = 2 * k[i] * k[i + 1] / (k[i] + k[i + 1]) * b / a
            if i + nx < len(k):
                up[i] = 2 * k[i] * k[i + nx] / (k[i] + k[i + nx]) * a / b
            source[i] = self._heated[i] * a * b
        along = {"left": range(0, len(k), nx), "right": range(nx - 1, len(k), nx), "bottom": range(nx),
                 "top": range(len(k) - nx, len(k))}
        for name, value in self._edges.items():
            for i in along[name]:                # half a cell away
                g = 2 * k[i] * (b / a if name in ("left", "right") else a / b)
                leak[i] += g
                source[i] += g * (value - self.surroundings)
        takes = array("d", [0.0 if keep else c * a * b for c, keep in zip(self._takes, self._keeps)])
        return across, up, takes, source, leak

    def _advance(self, duration, budget=0):
        if self._ready is None:
            self._ready = *self._cells(), self._usual_pace()
        across, up, takes, source, leak, longest = self._ready
        if self._held is not None:
            self._touch(self._held[1])
        if self.loss:
            longest = min(longest, 0.05 / self.loss)
            leak = array("d", [v + self.loss * c for v, c in zip(leak, takes)])
        done, state = kernels.run_heat(self._state.tobytes(), self._counts[0], across.tobytes(), up.tobytes(), takes.tobytes(),
                                       source.tobytes(), leak.tobytes(), self.surroundings, duration, longest, budget)
        self._state = kernels._numbers(state)
        if self._held is not None:
            self._touch(self._held[1])
        return done

    def _touch(self, place):
        """The mouse heats what is near."""
        (nx, ny), (a, b) = self._counts, self._steps
        far = max(0.04 * min(self._size), 0.75 * a)
        value = place[1] if self._rod else self.mouse
        x, y = place[0], 0.5 if self._rod else place[1]
        for i in range(max(0, int((x - far) / a)), min(nx, int((x + far) / a) + 1)):
            for j in range(max(0, int((y - far) / b)), min(ny, int((y + far) / b) + 1)):
                if self._rod or floats.hypot((i + 0.5) * a - x, (j + 0.5) * b - y) <= far:
                    self._state[j * nx + i] = value

    # ---- how it is now ----

    @property
    def temperatures(self):
        """The temperatures now: a list for a rod, and a list of rows for a plate, the lowest one first."""
        nx = self._counts[0]
        return list(self._state) if self._rod else [list(self._state[k:k + nx]) for k in range(0, len(self._state), nx)]

    def at(self, x, y=None):
        """The temperature at a place now.

        Parameters
        ----------
        x, y : number
            The place, in m from the lower left corner. A rod has only x.
        """
        given = [x] if y is None else [x, y]
        if len(given) != len(self._size):
            raise ValueError(f"this needs {'x' if self._rod else 'x and y'}")
        place = [_number(v, "m", "the place") for v in given]
        if any(not 0 <= v <= size for v, size in zip(place, self._size)):
            raise ValueError("that place is outside")
        # Between the middles of the cells around it.
        ends = []
        for v, step, n in zip(place + [0.5] * self._rod, self._steps, self._counts):
            v = max(0.0, min(n - 1.0, v / step - 0.5))
            k = min(int(v), max(n - 2, 0))
            ends.append(((k, 1 - v + k), (min(k + 1, n - 1), v - k)))
        return sum(self._state[j * self._counts[0] + i] * p * q for i, p in ends[0] for j, q in ends[1])

    def _average(self):
        return sum(self._state) / len(self._state)

    def _highest(self):
        return max(self._state)

    def _lowest(self):
        return min(self._state)

    def heat(self):
        """The energy in J that it takes to warm it from 0 degrees to how it is now, for a plate that is 1 m thick or a rod
        with an area of 1 m^2."""
        return sum(t * c for t, c in zip(self._state, self._takes)) * self._steps[0] * self._steps[1]

    # ---- showing ----

    def _unit(self):
        name, size = next((name, size) for least, name, size in _UNITS if self._pace * 40 >= least)
        return size, name

    def _text(self):
        low, high = (round(v, 1) for v in (min(self._state), max(self._state)))
        kind = f"rod of {self._counts[0]} cells" if self._rod else f"plate of {self._counts[0]} x {self._counts[1]} cells"
        return f"{kind}, {low:g} to {high:g} degrees"

    def _new_plot(self):
        w = self._size[0]
        if self._rod:
            low, high = self._limits
            room = (high - low) * 0.08 or 1.0
            return Plot(2, (-w * 0.02, w * 1.02), (low - room, high + room), x_label="x (m)", y_label="degrees")
        h = self._size[1]
        return Plot(2, (-w * 0.03, w * 1.03), (-h * 0.03, h * 1.03), equal=True, x_label="x (m)", y_label="y (m)")

    def _outlines(self):
        """Lines between different materials."""
        (nx, ny), (a, b), kinds = self._counts, self._steps, list(zip(self._conducts, self._takes))
        paths = []
        for i in range(nx - 1):
            start = None
            for j in range(ny + 1):
                here = j < ny and kinds[j * nx + i] != kinds[j * nx + i + 1]
                if here and start is None:
                    start = j
                elif not here and start is not None:
                    paths.append([((i + 1) * a, start * b), ((i + 1) * a, j * b)])
                    start = None
        for j in range(ny - 1):
            start = None
            for i in range(nx + 1):
                here = i < nx and kinds[j * nx + i] != kinds[(j + 1) * nx + i]
                if here and start is None:
                    start = i
                elif not here and start is not None:
                    paths.append([(start * a, (j + 1) * b), (i * a, (j + 1) * b)])
                    start = None
        return _joined(paths, 2) if paths else None

    def _layers(self, plot):
        def words():
            return f"temperature at {self._time_text()}"
        if self._rod:
            places = [p[0] for p in self._middles()]
            plot._add(_TouchedLine(lambda: {"places": array("d", [v for p in zip(places, self._state) for v in p])}, 2, plot._changed,
                                   {"color": "#d55e00", "width": 3}, words, self._hold,
                                   brush=lambda: [[0, self._size[0]], [-1e9, 1e9]]))
            return
        plot._add(_ColorsLayer(lambda: {"values": self._state, "counts": self._counts, "box": [(0, v) for v in self._size]}, 2,
                               plot._changed, {"colors": "plasma", "limits": self._limits if self._limits[0] < self._limits[1] else None},
                               words, self._hold))
        outlines = self._outlines()
        if outlines:
            plot._add(_LinesLayer(lambda: {"places": outlines}, 2, plot._changed, {"color": "#8fb8de", "width": 1.5}, "materials"))

    # ---- some to start with ----

    @classmethod
    def heat_sink(cls, material="aluminum", power=6e6):
        """A hot chip under a block with fins, which give the heat to the air.

        Parameters
        ----------
        material : str or list, optional
            What the block is made of.
        power : number, optional
            Of the chip, in W/m^3.
        """
        made = cls(20, (0.06, 0.045), 120, "air", edges={"left": 20, "right": 20, "top": 20}, mouse=70, pace=4)
        made.put(lambda x, y: 0.005 < x < 0.055 and (0.004 < y < 0.01 or 0.004 < y < 0.035 and (x - 0.005) % 0.0075 < 0.005 / 2),
                 material=material)
        made.put(lambda x, y: 0.02 < x < 0.04 and y < 0.004, material="granite", heating=power)
        made._limits = 20, 70
        return made

    @classmethod
    def spots(cls, n=12, material="copper", seed=1, pace="10 s"):
        """A cold plate with hot spots.

        Parameters
        ----------
        n : int, optional
            How many.
        material : str or list, optional
            What the plate is made of.
        seed : int, optional
            Another one gives other places.
        pace : number, str or Quantity, optional
            As for HeatSimulation.
        """
        rng = Random(seed)
        spots = [(rng.random(), rng.random(), rng.uniform(0.04, 0.12)) for _ in range(n)]
        return cls(lambda x, y: 100 if any(floats.hypot(x - a, y - b) < r for a, b, r in spots) else 0, material=material, pace=pace)


def _temperature(value, name):
    if isinstance(value, str) or hasattr(value, "_units"):
        raise TypeError(f"{name} must be a plain number of degrees")
    return _number(value, "", name)


def _material(given):
    """(conductivity, heat for one degree of 1 m^3)."""
    if isinstance(given, str):
        if given not in _MATERIALS:
            raise ValueError(f"{given!r} isn't known, only {', '.join(_MATERIALS)}. Or give two numbers")
        return tuple(map(float, _MATERIALS[given]))
    k, c = given
    return _number(k, "W/(m K)", "the conductivity", above=0), _number(c, "J/(m^3 K)", "the heat for each degree", above=0)
