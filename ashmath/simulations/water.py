"""Water with waves, over an uneven ground."""

import time
from array import array

from ..core import float_functions as floats
from ..plotting.plot import Plot
from . import kernels
from .engine import _number, Simulation
from .showing import _GroundLayer, _LinesLayer, _TouchedLine

__all__ = ["WaterSimulation"]

_WET = 1e-6                   # m
_NAN = float("nan")


class WaterSimulation(Simulation):
    """Water with waves in a basin or in a channel, and how it runs over dry ground.

    Parameters
    ----------
    level : number or function, optional
        How high the surface is at the start, in m: lambda x, y: exp(-(x - 5)**2 - (y - 5)**2). Where that is below the ground it
        is dry.
    ground : number or function, optional
        How high the ground is, in m. Above the water it is land.
    size : list or number, optional
        How wide and long the basin is, in m, or one number for how long a channel is.
    cells : int, optional
        How many cells its longer side has.
    waves : list, optional
        (height, period): something on the left side makes waves, so high in m and so long in s. The height has a slider.
    friction : number, optional
        The part of the speed that is lost in a second. It has a slider.
    open : bool, optional
        True if waves leave at the edges, and False if they come back from walls.
    gravity : number, optional
        In m/s^2. It has a slider.
    mouse : number, optional
        How deep the mouse pushes the water down in a basin, in m. It has a slider. Below 0 it pulls the water up. In a channel, the
        water comes to the mouse.
    pace : number, optional
        How much time passes in the simulation for each second that you watch.

    Raises
    ------
    ValueError
        If there is no water, or a number isn't possible.

    See Also
    --------
    FlowSimulation, SplashSimulation : Air and liquids that flow, and drops.
    solve_pde : Finds formulas for the wave equation.
    Simulation : What all simulations can do, such as run, show, chart and record.

    Notes
    -----
    It solves the equations of shallow water. They say that the water has the same speed at all depths, so they are right for
    waves that are much longer than the depth, like the tide, a tsunami, or a breaking dam. All low waves are then sqrt(gravity*depth)
    fast. High ones get steeper, until they break. Then they stay a steep front, and lose energy.

    In the page, press on the water to push it down. In 3D, start on the water to touch it, and beside it to turn the view.

    No water gets lost, unless the edges are open or ``waves`` make some. ``chart`` knows "energy", "volume" and "highest".

    WaterSimulation.drop, dam_break, beach and island make some to start with.

    Examples
    --------
    A low wave in a channel that is 1 m deep. It is sqrt(9.80665) m/s fast, and comes back to where it started after 20 m:

    >>> s = WaterSimulation(lambda x: 0.01*exp(-(x - 5)**2), size=10, cells=200)
    >>> round(s.at(5), 3)
    0.01
    >>> round(s.run(20/sqrt(9.80665)).at(5), 3)
    0.009
    """

    _measures = {"energy": "energy", "volume": "volume", "highest": "_highest"}
    _kept = ("_state",)

    def __init__(self, level=0, ground=-1, size=(10, 10), cells=100, waves=None, friction=0, open=False, gravity=9.80665, mouse=0.3,
                 pace=1):
        self._channel = not isinstance(size, (list, tuple))
        sides = [_number(v, "m", "the size", above=0) for v in ([size] if self._channel else size)]
        if len(sides) > 2:
            raise ValueError("the size must be one length, or a width and a length")
        if not isinstance(cells, int) or not 4 <= cells <= 1000:
            raise ValueError("cells must be a whole number from 4 to 1000")
        self._size, self.open = sides, bool(open)
        self._counts = [max(4, round(cells * v / max(sides))) for v in sides]
        self._cells = [v / n for v, n in zip(sides, self._counts)]
        if self._channel:
            self._counts, self._cells = self._counts + [1], self._cells + [1.0]
        middles = self._middles()
        self.ground = array("d", [_number(ground(*p) if callable(ground) else ground, "m", "the ground") for p in middles])
        start = [_number(level(*p) if callable(level) else level, "m", "the level") for p in middles]
        depths = [max(0.0, a - b) for a, b in zip(start, self.ground)]
        if not any(d > _WET for d in depths):
            raise ValueError("there is no water, since the level is nowhere above the ground")
        self._state = array("d", depths + [0.0] * (2 * len(depths)))
        wet = sorted(a for a, d in zip(start, depths) if d > _WET)
        self._usual = wet[len(wet) // 2]      # the level around which waves go up and down
        self._deepest = max(depths)
        g, friction = _number(gravity, "m/s^2", "gravity", low=0), _number(friction, "1/s", "friction", low=0)
        mouse = _number(mouse, "m", "mouse")
        self._wave = None
        if waves is not None:
            high, self._wave = (_number(v, unit, name, above=0) for v, unit, name in zip(waves, ("m", "s"), ("the height", "the period")))
            self._slider("waves", high, 0, 2 * high)
        self._slider("gravity", g, 0, max(1, 2 * g))
        self._slider("friction", friction, 0, max(1, 2 * friction))
        if not self._channel:
            self._slider("mouse", mouse, -max(1e-3, 2 * abs(mouse)), max(1e-3, 2 * abs(mouse)))
        # How high waves may get, for the view.
        self._swing = max(wet[-1] - self._usual, self._usual - wet[0], abs(mouse) / 2, 0.02 * self._deepest)
        if waves is not None:
            self._swing = max(self._swing, 1.5 * self.waves)
        self._begin(pace)

    def _middles(self):
        """The place in the middle of each cell."""
        (nx, ny), (a, b) = self._counts, self._cells
        if self._channel:
            return [((i + 0.5) * a,) for i in range(nx)]
        return [((i + 0.5) * a, (j + 0.5) * b) for j in range(ny) for i in range(nx)]

    # ---- the motion ----

    def _advance(self, duration, budget=0):
        if self._held is not None:
            self._touch(self._held[1])
        done, start = 0.0, time.perf_counter()
        while done < duration * (1 - 1e-12):          # with waves, a small part of their period at a time
            part = duration - done if self._wave is None else min(duration - done, self._wave / 40)
            self._make_waves(self.time + done)
            went, state = kernels.run_water(self._state.tobytes(), self._counts[0], self.ground.tobytes(), *self._cells, self.gravity,
                                            self.friction, int(self.open), part, 0.45, budget)
            self._state = kernels._numbers(state)
            done += went
            if went < part or 0 < budget < time.perf_counter() - start:
                break
        return done

    def _make_waves(self, now):
        """The left side moves up and down, with the speed that belongs to a wave to the right."""
        if self._wave is None:
            return
        (nx, ny), n = self._counts, len(self.ground)
        up = self.waves / 2 * floats.sin(2 * floats.pi * now / self._wave) * min(1.0, now / self._wave)
        for k in range(0, n, nx):
            for i in (k, k + 1):
                depth = max(0.0, self._usual - self.ground[i])
                if depth:
                    self._state[i] = max(0.0, depth + up)
                    self._state[n + i] = self._state[i] * up * floats.sqrt(self.gravity / depth)
                    self._state[2 * n + i] = 0.0

    def _touch(self, place):
        """The mouse moves water from the middle to a ring around it, or the other way."""
        (nx, ny), (a, b), x = self._counts, self._cells, place[0]
        y, far = 0.5 if self._channel else place[1], max(0.05 * min(self._size), 1.5 * max(self._cells[:len(self._size)]))
        inner, ring, moved = [], [], 0.0
        for j in range(max(0, int((y - 2 * far) / b)), min(ny, int((y + 2 * far) / b) + 1)):
            for i in range(max(0, int((x - 2 * far) / a)), min(nx, int((x + 2 * far) / a) + 1)):
                r, k = floats.hypot((i + 0.5) * a - x, 0.0 if self._channel else (j + 0.5) * b - y) / far, j * nx + i
                if self._state[k] > _WET and r < 2:
                    (inner if r < 1 else ring).append((k, 1 - r * r))
        if not ring:
            return
        down = self._usual - place[1] if self._channel else self.mouse
        for k, part in inner:
            level = self._state[k] + self.ground[k]
            change = self._usual - down * part - level
            change = max(min(change, 0.0) if down > 0 else max(change, 0.0), -0.9 * self._state[k])
            self._state[k] += change
            moved -= change
        room = sum(self._state[k] for k, _ in ring)
        moved = max(moved, -0.5 * room)
        for k, _ in ring:
            self._state[k] += moved / len(ring) if moved > 0 else moved * self._state[k] / room

    # ---- how it is now ----

    def _rows(self, row):
        nx = self._counts[0]
        return list(row) if self._channel else [list(row[k:k + nx]) for k in range(0, len(row), nx)]

    @property
    def depths(self):
        """How deep the water is now, in m: a list for a channel, and a list of rows for a basin, the one at y = 0 first."""
        return self._rows(self._state[:len(self.ground)])

    @property
    def levels(self):
        """How high the surface is now, in m, like ``depths``. Where it's dry, that is the ground."""
        return self._rows([a + b for a, b in zip(self._state, self.ground)])

    def at(self, x, y=None):
        """How high the surface is at a place now, in m.

        Parameters
        ----------
        x, y : number
            The place, in m from the corner. A channel has only x.
        """
        k = self._cell_at(x, y)
        return self._state[k] + self.ground[k]

    def velocity(self, x, y=None):
        """How fast the water is at a place now, in m/s: a number for a channel, and both parts for a basin.

        Parameters
        ----------
        x, y : number
            The place, in m from the corner. A channel has only x.
        """
        k, n = self._cell_at(x, y), len(self.ground)
        u, v = (self._state[d * n + k] / self._state[k] if self._state[k] > _WET else 0.0 for d in (1, 2))
        return u if self._channel else (u, v)

    def _cell_at(self, x, y):
        given = [x] if y is None else [x, y]
        if len(given) != len(self._size):
            raise ValueError(f"this needs {'x' if self._channel else 'x and y'}")
        place = [_number(v, "m", "the place") for v in given]
        if any(not 0 <= v <= size for v, size in zip(place, self._size)):
            raise ValueError("that place is outside")
        i, j = (min(n - 1, int(v / a)) for v, a, n in zip(place + [0.5] * self._channel, self._cells, self._counts))
        return j * self._counts[0] + i

    def volume(self):
        """How much water there is now, in m^3. A channel is 1 m wide."""
        return sum(self._state[:len(self.ground)]) * self._cells[0] * self._cells[1]

    def energy(self):
        """The energy of the motion and of the height above 0 now, in J. Friction and breaking waves turn it into heat."""
        n, g, total = len(self.ground), self.gravity, 0.0
        for h, u, v, b in zip(self._state[:n], self._state[n:2 * n], self._state[2 * n:], self.ground):
            if h > 0:
                total += (u * u + v * v) / h / 2 + g * h * (b + h / 2)
        return 1000 * total * self._cells[0] * self._cells[1]

    def _ends(self):
        """The lowest and the highest level where it's wet."""
        levels = [h + b for h, b in zip(self._state, self.ground) if h > _WET]
        return min(levels), max(levels)

    def _highest(self):
        return self._ends()[1]

    # ---- showing ----

    def _unit(self):
        return 1.0, "s"

    def _text(self):
        low, high = self._ends()
        cells = f"{self._counts[0]} cells" if self._channel else f"{self._counts[0]} x {self._counts[1]} cells"
        return f"{cells}, level {low:.3g} to {high:.3g} m"

    def _new_plot(self):
        w, up, level = self._size[0], self._swing, self._usual
        lowest, highest = min(self.ground), max(self.ground)
        if self._channel:
            low, high = max(lowest, level - 8 * up), max(level + 2 * up, min(highest, level + 5 * up))
            room = (high - low) * 0.05
            return Plot(2, (-w * 0.02, w * 1.02), (low - room, high + room), x_label="x (m)", y_label="height (m)")
        h = self._size[1]
        # All the way down where water will run over dry ground.
        dry = any(a < level - 2 * up and h <= _WET for a, h in zip(self.ground, self._saved["_state"]))
        plot = Plot(3, (0, w), (0, h), (lowest if dry else max(lowest, level - 4 * up), max(level + 3 * up, min(highest, level + 4 * up))),
                    x_label="x (m)", y_label="y (m)", z_label="z (m)")
        plot._angle = -55.0, 32.0
        return plot

    def _layers(self, plot):
        def words():
            return f"water at {self._time_text()}"
        blue, brown, wide = {"color": "#2f86c6", "width": 3}, {"color": "#8a6a45", "width": 2.5}, self._size[0]
        if self._channel:
            xs, n = [p[0] for p in self._middles()], len(self.ground)
            land = array("d", [v for p in zip(xs, self.ground) for v in p])
            plot._add(_LinesLayer(lambda: {"places": land}, 2, plot._changed, brown, "ground"))
            plot._add(_TouchedLine(lambda: {"places": array("d", [v for x, h, b in zip(xs, self._state[:n], self.ground)
                                                                  for v in (x, h + b if h > _WET else _NAN)])},
                                   2, plot._changed, blue, words, self._hold, brush=lambda: [[0, wide], [-1e9, 1e9]]))
            return
        ends = [(a / 2, v - a / 2) for a, v in zip(self._cells, self._size)]
        given = {"columns": self._counts[0], "box": ends}
        plot._add(_GroundLayer(lambda: dict(given, heights=self.ground), 3, plot._changed, {"color": "#b5946b", "colors": None, "mesh": 0},
                               "ground"))
        plot._add(_GroundLayer(lambda: dict(given, heights=self._surface()), 3, plot._changed,
                               {"color": "#2f86c6", "colors": None, "opacity": 0.85, "mesh": 0}, words, self._hold))

    def _surface(self):
        """The level in each cell. On dry land beside water it goes on at the same height under the ground, so that the shore is
        smooth, and further away it is far below."""
        (nx, ny), n, wet = self._counts, len(self.ground), self._state
        out = array("d", map(float.__add__, self._state[:n], self.ground))
        if min(self._state[:n]) > _WET:
            return out
        below, bottom = 0.02 * self._swing, min(self.ground) - 5 * self._swing
        for k in range(n):
            if wet[k] > _WET:
                continue
            around = [i for i, there in ((k - 1, k % nx), (k + 1, (k + 1) % nx), (k - nx, k >= nx), (k + nx, k + nx < n))
                      if there and wet[i] > _WET]
            out[k] = min(self.ground[k] - below, sum(wet[i] + self.ground[i] for i in around) / len(around)) if around else bottom
        return out

    # ---- some to start with ----

    @classmethod
    def drop(cls, height=0.5, cells=100):
        """Something fell into a basin, and rings run away from there.

        Parameters
        ----------
        height : number, optional
            How high the water is there at the start, in m.
        cells : int, optional
            How many cells each side has.
        """
        height = _number(height, "m", "the height")
        return cls(lambda x, y: height * floats.exp(-2 * ((x - 3.5) ** 2 + (y - 4) ** 2)), cells=cells)

    @classmethod
    def dam_break(cls, cells=120):
        """A dam breaks in the middle, and the water runs through the gap over dry ground.

        Parameters
        ----------
        cells : int, optional
            How many cells it is long.
        """
        def ground(x, y):
            return 2.5 if 4 < x < 4.4 and abs(y - 4) > 1 else 0
        return cls(lambda x, y: 2 if x < 4.2 else -1, ground, (12, 8), cells, friction=0.1, mouse=0.5)

    @classmethod
    def beach(cls, height=0.25, period=3, cells=300):
        """Waves that run up a beach, in a channel. They get slower, higher and steeper where it is less deep.

        Parameters
        ----------
        height, period : number, optional
            Of the waves, in m and s.
        cells : int, optional
            How many cells it is long.
        """
        return cls(0, lambda x: -1.5 if x < 12 else -1.5 + (x - 12) * 0.15, 28, cells, (height, period), friction=0.03)

    @classmethod
    def island(cls, height=0.3, period=2.5, cells=120):
        """Waves that bend around an island, since they are slower where it is less deep.

        Parameters
        ----------
        height, period : number, optional
            Of the waves, in m and s.
        cells : int, optional
            How many cells it is long.
        """
        return cls(0, lambda x, y: -1.5 + 2.1 * floats.exp(-((x - 9) ** 2 + (y - 6) ** 2) / 4), (18, 12), cells, (height, period), 0.02, True)
