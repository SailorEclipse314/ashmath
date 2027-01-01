"""Air that flows around things, and smoke in it."""

from array import array

from ..core import float_functions as floats
from ..plotting.plot import Plot
from . import kernels
from .engine import _number, _place, Simulation
from .inputs import remembered
from .showing import _ColorsLayer

__all__ = ["FlowSimulation"]

_NAN = float("nan")
_EDGES = {"tunnel": (kernels.OPEN, kernels.OPEN), "box": (kernels.WALLS, kernels.WALLS), "pipe": (kernels.AROUND, kernels.WALLS),
          "around": (kernels.AROUND, kernels.AROUND)}
_SHOWN = "curl", "speed", "pressure", "smoke"
_MICE = "wall", "erase", "push"
_USUAL = 0.07                 # how many cells the fastest flow goes in a step


class FlowSimulation(Simulation):
    """Air or water that flows around things in a plane, and smoke that it takes along.

    Parameters
    ----------
    things : function, optional
        Where something solid is: lambda x, y: (x - 1)**2 + (y - 0.5)**2 < 0.01.
    size : list, optional
        How wide and high it all is, in m.
    cells : int, optional
        How many cells its longer side has. More show smaller whirls, and are slower: twice as many take 8 times as long.
    wind : number, optional
        How fast the wind comes in at the left side of a "tunnel", in m/s. It has a slider.
    viscosity : number, optional
        The kinematic viscosity, in m^2/s. It has a slider. Real air has 1.5e-5 and water 1e-6, which needs more cells than
        there can be for things that are larger than some mm.
    edges : str, optional
        "tunnel": wind from the left to the right, that slides along the bottom and the top. "box": walls on all sides. "pipe":
        walls at the bottom and the top, and what leaves on the right comes back on the left. "around": that both ways.
    start : function, optional
        The velocity at the start: lambda x, y: (y, 0). Otherwise the wind blows everywhere, or nothing moves.
    push : list, optional
        An acceleration in m/s^2 that drives the flow, both ways.
    smoke : function, optional
        How much smoke there is at the start: lambda x, y: 1 if y > 0.5 else 0.
    buoyancy : number, optional
        How much smoke accelerates up, in m/s^2 for smoke 1. It has a slider then. Below 0 the smoke is heavy.
    spread : number, optional
        How fast the smoke spreads by itself, in m^2/s. Otherwise as fast as the viscosity evens out the flow.
    fade : number, optional
        The part of the smoke that is lost in a second.
    density : number, optional
        Of the air, in kg/m^3.
    fastest : number, optional
        About how fast the flow will be, in m/s. The steps depend on it, and it can't be more than 5 times as fast.
    show : str, optional
        "curl": how it turns, red to the left and blue to the right. Or "speed", "pressure" or "smoke".
    mouse : str, optional
        What the mouse does in the page: "wall" draws solid things, "erase" removes them, and "push" pushes the air, and makes
        smoke if there is some.
    pace : number, optional
        How much time passes in the simulation for each second that you watch.

    Raises
    ------
    ValueError
        If a word isn't known, or a number isn't possible.

    See Also
    --------
    WaterSimulation, SplashSimulation : Water with waves, and drops.
    PotentialFlow : Formulas for flows without viscosity.
    BoundaryLayer : The flow near a plate.
    HeatSimulation : Heat that spreads in what doesn't flow.

    Notes
    -----
    It uses the lattice Boltzmann method: particles go from cell to cell, meet there, and together flow like the
    Navier-Stokes equations say, as long as nothing comes near the speed of sound. The sound in it is much slower than real
    sound, about 8 times ``fastest``. If whirls get smaller than the cells, those count as more viscosity.

    ``put`` adds solid things, and places where smoke comes from. ``smoke`` can be anything that the flow takes along, such
    as heat. ``chart`` knows "drag" and "lift", "energy", "smoke" and "fastest".

    What a flow does depends on the Reynolds number, which ``reynolds`` gives. Around a cylinder it is steady up to about 47,
    and then whirls leave on both sides in turns.

    FlowSimulation.wind_tunnel, rising_smoke, convection and shear make some to start with.

    Examples
    --------
    A pipe where the push and the viscosity balance. In the middle it gets push*height^2/(8*viscosity) fast:

    >>> s = FlowSimulation(size=(0.4, 1), cells=10, edges="pipe", push=(0.08, 0), viscosity=0.1)
    >>> s.run(10)
    <FlowSimulation: 4 x 10 cells, up to 0.0998 m/s at t = 10 s>
    >>> print(round(s.at(0.1, 0.5)[0], 3))
    0.1
    """

    _measures = {"drag": "drag", "lift": "lift", "energy": "energy", "smoke": "_all_smoke", "fastest": "_fastest_now"}
    _kept = ("_state", "_solid", "_keeps", "_rest", "_force")

    def __init__(self, things=None, size=(3, 1), cells=240, wind=None, viscosity=0.002, edges="tunnel", start=None, push=(0, 0),
                 smoke=None, buoyancy=0, spread=None, fade=0, density=1.2, fastest=None, show=None, mouse=None, pace=None):
        if edges not in _EDGES:
            raise ValueError(f"edges must be {', '.join(_EDGES)}, not {edges!r}")
        if not isinstance(cells, int) or not 8 <= cells <= 2000:
            raise ValueError("cells must be a whole number from 8 to 2000")
        if wind is not None and edges != "tunnel":
            raise ValueError("only a tunnel has wind. Use start or push")
        sides = [_number(v, "m", "the size", above=0) for v in size]
        if len(sides) != 2:
            raise ValueError("the size must be a width and a height")
        self._edges, self._across = edges, _EDGES[edges]
        self._cell = max(sides) / cells
        self._counts = [max(4, round(v / self._cell)) for v in sides]
        self._size = [n * self._cell for n in self._counts]
        n, middles = self._counts[0] * self._counts[1], self._middles()
        wind = _number(1 if wind is None else wind, "m/s", "wind", low=0) if edges == "tunnel" else 0.0
        viscosity = _number(viscosity, "m^2/s", "viscosity", above=0)
        self.push = _place(push, "m/s^2", "push", 2)
        buoyancy = _number(buoyancy, "m/s^2", "buoyancy")
        self.spread = viscosity if spread is None else _number(spread, "m^2/s", "spread", low=0)
        self.fade, self.density = _number(fade, "1/s", "fade", low=0), _number(density, "kg/m^3", "the density", above=0)
        self._usual_smoke, self._named = 0.0, "smoke"
        self._smoky = smoke is not None or show == "smoke" or buoyancy != 0
        there = array("d", [0.0]) * n if smoke is None else array("d", [_number(smoke(*p), "", "smoke") for p in middles])
        speeds = [(wind, 0.0)] * n if start is None else [_place(start(*p), "m/s", "the velocity", 2) for p in middles]
        self.fastest = self._expected(wind, viscosity, buoyancy, there, speeds) if fastest is None else \
            _number(fastest, "m/s", "fastest", above=0)
        # So that it goes _USUAL cells in a step, but nothing spreads too far for these steps.
        self._step = min(_USUAL * self._cell / self.fastest, 0.15 * self._cell ** 2 / max(viscosity, self.spread))
        scale = self._step / self._cell
        self._state = kernels._numbers(kernels.flow_start(array("d", [v[0] * scale for v in speeds]).tobytes(),
                                                          array("d", [v[1] * scale for v in speeds]).tobytes()))
        self._state.extend(there)
        self._solid, self._keeps = array("d", [0.0]) * n, array("d", [_NAN]) * n
        self._rest, self._force = 0.0, (0.0, 0.0)
        if things is not None:
            self._fill([k for k, p in enumerate(middles) if things(*p)], True)
        if edges == "tunnel":
            self._slider("wind", wind, 0, max(1.5 * wind, self.fastest))
        self._slider("viscosity", viscosity, 0, min(10 * viscosity, max(viscosity, 0.3 * self._cell ** 2 / self._step)))
        if buoyancy:
            self._slider("buoyancy", buoyancy, min(0, 2 * buoyancy), max(0, 2 * buoyancy))
        self.show_what = ("smoke" if self._smoky else "curl") if show is None else show
        self.mouse = ("wall" if edges == "tunnel" else "push") if mouse is None else mouse
        if self.show_what not in _SHOWN:
            raise ValueError(f"show must be {', '.join(_SHOWN)}, not {show!r}")
        if self.mouse not in _MICE:
            raise ValueError(f"mouse must be {', '.join(_MICE)}, not {mouse!r}")
        self._before = None                   # where the mouse was
        self._begin(max(self._size) / self.fastest / 6 if pace is None else pace)

    def _expected(self, wind, viscosity, buoyancy, smoke, speeds):
        """About how fast it will be."""
        height, push = self._size[1], floats.hypot(*self.push)
        found = [wind, max(floats.hypot(*v) for v in speeds)]
        if buoyancy:
            found.append(floats.sqrt(abs(buoyancy) * max(1.0, *map(abs, smoke)) * height) * 0.7)
        if push:
            found.append(min(push * height ** 2 / 8 / viscosity, floats.sqrt(push * max(self._size))))
        return max(found) or max(self._size) / 10

    def _middles(self):
        """The place in the middle of each cell."""
        (nx, ny), a = self._counts, self._cell
        return [((i + 0.5) * a, (j + 0.5) * a) for j in range(ny) for i in range(nx)]

    def _fill(self, which, solid):
        """Make cells solid, or free with air at rest."""
        n, still = len(self._solid), array("d", kernels._W)
        for k in which:
            if bool(self._solid[k]) != solid:
                self._solid[k] = 1.0 if solid else 0.0
                self._state[9 * k:9 * k + 9], self._state[9 * n + k] = still, 0.0

    @remembered
    def put(self, where, solid=False, smoke=None, keep=False):
        """Change a part of it, before it runs.

        Parameters
        ----------
        where : function
            For which places: lambda x, y: x < 0.1.
        solid : bool, optional
            True for a part where nothing flows.
        smoke : number, optional
            How much smoke is there.
        keep : bool, optional
            True for a part that keeps its smoke, so that more comes from there.

        Returns
        -------
        FlowSimulation
            This one, back at t = 0.

        Raises
        ------
        ValueError
            If no cell is in that part.

        Examples
        --------
        >>> s = FlowSimulation(cells=60, show="smoke")
        >>> s.put(lambda x, y: x < 0.1 and 0.4 < y < 0.6, smoke=1, keep=True)
        <FlowSimulation: 60 x 20 cells, up to 1 m/s at t = 0 s>
        """
        if self.time > 0:
            self.start_again()
        inside = [k for k, p in enumerate(self._middles()) if where(*p)]
        if not inside:
            raise ValueError("no cell is in that part")
        amount = None if smoke is None else _number(smoke, "", "smoke")
        self._fill(inside, bool(solid))
        for k in inside:
            if amount is not None:
                self._state[9 * len(self._solid) + k] = amount
            self._keeps[k] = self._state[9 * len(self._solid) + k] if keep else _NAN
        self._smoky = self._smoky or amount is not None
        self._saved = self._copy()
        self._write_down()
        self._touched()
        return self

    # ---- the motion ----

    def _advance(self, duration, budget=0):
        h, a = self._step, self._cell
        steps = floats.floor((duration + self._rest) / h + 1e-6)
        if self._held is not None:
            self._touch(self._held[1], duration)
        else:
            self._before = None
        if not steps:
            self._rest += duration
            return duration
        # Everything in cells and steps.
        viscosity = max(self.viscosity, 1e-12) * h / a ** 2
        numbers = (viscosity, 0.0 if viscosity > 0.01 else 0.1, self.wind * h / a if self._edges == "tunnel" else 0.0,
                   self.push[0] * h * h / a, self.push[1] * h * h / a,
                   self.buoyancy * h * h / a if "buoyancy" in self._sliders else 0.0, self._usual_smoke, self.spread * h / a ** 2,
                   1 - floats.exp(-self.fade * h))
        done, state, x, y = kernels.run_flow(self._state.tobytes(), self._counts[0], self._solid.tobytes(), self._keeps.tobytes(),
                                             *self._across, numbers, steps, budget)
        self._state, self._force = kernels._numbers(state), (x, y)
        if done < steps:                      # no time for more
            went, self._rest = max(0.0, done * h - self._rest), 0.0
            return went
        self._rest = max(0.0, duration + self._rest - steps * h)
        return duration

    def _touch(self, place, duration):
        """What the mouse does."""
        a, n, (nx, ny) = self._cell, len(self._solid), self._counts
        x, y = place
        before, self._before = self._before or (x, y), (x, y)
        far = max(0.03 * min(self._size), 0.75 * a) * (2 if self.mouse == "push" else 1)
        near = []
        for j in range(max(0, int((min(y, before[1]) - far) / a)), min(ny, int((max(y, before[1]) + far) / a) + 1)):
            for i in range(max(0, int((min(x, before[0]) - far) / a)), min(nx, int((max(x, before[0]) + far) / a) + 1)):
                if _apart(((i + 0.5) * a, (j + 0.5) * a), before, (x, y)) <= far:
                    near.append(j * nx + i)
        if self.mouse != "push":
            if self._edges == "tunnel":       # the wind has to come in and go out
                near = [k for k in near if 1 < k % nx < nx - 2]
            self._fill(near, self.mouse == "wall")
            return
        u, v = ((q - p) / duration * self._step / a for p, q in zip(before, (x, y)))
        size = floats.hypot(u, v)
        f = min(1.0, 0.15 / size) if size else 0.0
        for k in near:
            if self._solid[k]:
                continue
            if size:
                self._state[9 * k:9 * k + 9] = array("d", kernels._rest(sum(self._state[9 * k:9 * k + 9]), u * f, v * f))
            if self._smoky:
                self._state[9 * n + k] = max(self._state[9 * n + k], 1.0)

    # ---- how it is now ----

    def field(self, what):
        """Numbers for all cells now.

        Parameters
        ----------
        what : str
            "x" or "y" for a part of the velocity in m/s, "speed", "curl" in 1/s, "pressure" in Pa above the usual one, or
            "smoke".

        Returns
        -------
        list
            Rows of floats, the lowest one first. They are nan in solid things.
        """
        nx, row = self._counts[0], self._field(what)
        return [list(row[k:k + nx]) for k in range(0, len(row), nx)]

    def _field(self, what):
        given, n = (self._state.tobytes(), self._counts[0], self._solid.tobytes()), len(self._solid)
        speed = self._cell / self._step
        if what == "smoke":
            return array("d", [_NAN if s else v for v, s in zip(self._state[9 * n:], self._solid)])
        if what == "pressure":
            f = self.density * speed ** 2 / 3
            return array("d", [(v - 1) * f for v in kernels._numbers(kernels.flow_field(*given, 0))])
        if what == "curl":
            return array("d", [v / self._step for v in kernels._numbers(kernels.flow_field(*given, 3))])
        if what not in ("x", "y", "speed"):
            raise ValueError(f"there is no {what!r}, only x, y, speed, curl, pressure and smoke")
        u, v = (kernels._numbers(kernels.flow_field(*given, k)) if what != "xy"[2 - k] else None for k in (1, 2))
        if what == "speed":
            return array("d", [floats.hypot(a, b) * speed for a, b in zip(u, v)])
        return array("d", [a * speed for a in (u if what == "x" else v)])

    def at(self, x, y):
        """The velocity at a place now, both parts in m/s. It is 0 in solid things.

        Parameters
        ----------
        x, y : number
            The place, in m from the lower left corner.
        """
        place = [_number(v, "m", "the place") for v in (x, y)]
        if any(not 0 <= v <= size for v, size in zip(place, self._size)):
            raise ValueError("that place is outside")
        ends = []
        for v, n in zip(place, self._counts):       # between the middles of the cells around it
            v = max(0.0, min(n - 1.0, v / self._cell - 0.5))
            k = min(int(v), n - 2)
            ends.append(((k, 1 - v + k), (k + 1, v - k)))
        found = [0.0, 0.0]
        for i, p in ends[0]:
            for j, q in ends[1]:
                k = j * self._counts[0] + i
                if not self._solid[k]:
                    _, u, v = kernels._moments(self._state[9 * k:9 * k + 9])
                    found[0] += p * q * u * self._cell / self._step
                    found[1] += p * q * v * self._cell / self._step
        return tuple(found)

    def drag(self):
        """The force of the flow on all solid things to the right now, in N for each m that they are long."""
        return self._force[0] * self.density * self._cell ** 3 / self._step ** 2

    def lift(self):
        """The force of the flow on all solid things upwards now, in N for each m that they are long."""
        return self._force[1] * self.density * self._cell ** 3 / self._step ** 2

    def _height(self):
        """Of all solid things together."""
        nx = self._counts[0]
        rows = [k // nx for k, s in enumerate(self._solid) if s]
        return (max(rows) - min(rows) + 1) * self._cell if rows else 0.0

    def drag_coefficient(self):
        """The drag now, compared with density*wind^2/2 times how high the solid things are.

        Raises
        ------
        ValueError
            Without wind or without something solid.
        """
        if not self._height() or not (self._edges == "tunnel" and self.wind):
            raise ValueError("this needs wind and something solid")
        return self.drag() / (self.density * self.wind ** 2 / 2 * self._height())

    def reynolds(self):
        """The Reynolds number: the fastest expected speed or the wind, times how high the solid things are, or the whole
        picture without any, divided by the viscosity."""
        speed = self.wind if self._edges == "tunnel" else self.fastest
        return speed * (self._height() or self._size[1]) / self.viscosity if self.viscosity else floats.inf

    def _fastest_now(self):
        return max((v for v in self._field("speed") if v == v), default=0.0)

    def energy(self):
        """The energy of the motion now, in J for each m of thickness."""
        return self.density / 2 * self._cell ** 2 * sum(v * v for v in self._field("speed") if v == v)

    def _all_smoke(self):
        return sum(self._state[9 * len(self._solid):]) * self._cell ** 2

    # ---- showing ----

    def _unit(self):
        return 1.0, "s"

    def _text(self):
        return f"{self._counts[0]} x {self._counts[1]} cells, up to {self._fastest_now():.3g} m/s"

    def _new_plot(self):
        w, h = self._size
        return Plot(2, (-w * 0.02, w * 1.02), (-h * 0.02, h * 1.02), equal=True, x_label="x (m)", y_label="y (m)", grid=False)

    def _layers(self, plot):
        box, what = [(0, v) for v in self._size], self.show_what
        fast = self.fastest
        high = {"curl": 25 * fast / min(self._size), "speed": 1.5 * fast, "pressure": self.density * fast ** 2,
                "smoke": max(1.0, *(self._state[9 * len(self._solid):]))}[what]
        limits = (-high, high) if what in ("curl", "pressure") else (0, high)
        colors = {"curl": "coolwarm", "speed": "viridis", "pressure": "coolwarm", "smoke": "plasma"}[what]
        units = {"curl": " in 1/s", "speed": " in m/s", "pressure": " in Pa", "smoke": ""}[what]
        name = self._named if what == "smoke" else what
        plot._add(_ColorsLayer(lambda: {"values": self._field(what), "counts": self._counts, "box": box}, 2, plot._changed,
                               {"colors": colors, "limits": limits}, lambda: f"{name}{units} at {self._time_text()}", self._hold))
        plot._add(_ColorsLayer(lambda: {"values": array("d", [1.0 if v else _NAN for v in self._solid]), "counts": self._counts,
                                        "box": box}, 2, plot._changed, {"colors": "gray", "limits": (0, 3), "smooth": False}, "solid", bar=False))

    # ---- some to start with ----

    @classmethod
    def wind_tunnel(cls, shape="cylinder", wind=1, viscosity=0.0015, angle=10, show="curl", cells=300):
        """Something in the wind. Draw more with the mouse.

        Parameters
        ----------
        shape : str, optional
            "cylinder", "square", "wing", "plate" or "car".
        wind, viscosity : number, optional
            As for FlowSimulation.
        angle : number, optional
            How far a wing or a plate is turned up against the wind, in degrees.
        show : str, optional
            As for FlowSimulation. For "smoke" there are lines of smoke in the wind.
        cells : int, optional
            How many cells it is long.
        """
        turn = floats.radians(_number(angle, "deg", "the angle"))
        c, s = floats.cos(turn), floats.sin(turn)

        def turned(x, y):                     # from the front end of a wing
            x, y = x - 0.7, y - 0.55
            return c * x - s * y, s * x + c * y

        def wing(x, y):                       # NACA 0015, 0.6 m long
            x, y = (v / 0.6 for v in turned(x, y))
            if not 0 <= x <= 1:
                return False
            return abs(y) <= 0.75 * (0.2969 * floats.sqrt(x) + x * (-0.126 + x * (-0.3516 + x * (0.2843 - x * 0.1036)))) + 0.006

        def plate(x, y):
            x, y = turned(x, y)
            return 0 <= x <= 0.4 and abs(y) <= 0.012

        def car(x, y):
            x -= 0.6
            top = 0.27 if x < 0.3 else 0.27 + 0.16 * min(1, (x - 0.3) / 0.14) if x < 0.75 else 0.43 - 0.13 * min(1, (x - 0.75) / 0.12)
            wheels = any((x - a) ** 2 + (y - 0.09) ** 2 < 0.0064 for a in (0.22, 0.8))
            return y < 0.01 or wheels or 0 <= x <= 1 and 0.1 < y < top - 0.5 * max(0, 0.08 - x)
        shapes = {"cylinder": lambda x, y: (x - 0.7) ** 2 + (y - 0.505) ** 2 < 0.01, "wing": wing, "plate": plate, "car": car,
                  "square": lambda x, y: abs(x - 0.7) < 0.09 and abs(y - 0.505) < 0.09}
        if shape not in shapes:
            raise ValueError(f"shape must be {', '.join(shapes)}, not {shape!r}")
        made = cls(shapes[shape], (3, 1), cells, wind, viscosity, show=show, spread=1e-5 if show == "smoke" else None)
        if show == "smoke":
            made.put(lambda x, y: x < 0.03 and y % 0.1 < 0.04 and not shapes[shape](x, y), smoke=1, keep=True)
        return made

    @classmethod
    def rising_smoke(cls, buoyancy=1, viscosity=0.0002, cells=200):
        """Smoke that rises from a hot spot in a closed room. Push it with the mouse, which makes smoke too.

        Parameters
        ----------
        buoyancy, viscosity : number, optional
            As for FlowSimulation.
        cells : int, optional
            How many cells it is high.
        """
        made = cls(size=(0.9, 1.2), cells=cells, edges="box", viscosity=viscosity, buoyancy=buoyancy, spread=5e-5, fade=0.08, pace=0.5)
        return made.put(lambda x, y: (x - 0.44) ** 2 + (y - 0.1) ** 2 < 0.0016, smoke=1, keep=True)

    @classmethod
    def convection(cls, buoyancy=1, viscosity=0.0006, cells=240):
        """A liquid between a hot floor and a cold ceiling. It starts to roll, like soup in a pot. The colors are temperatures
        from 0 to 1.

        Parameters
        ----------
        buoyancy, viscosity : number, optional
            As for FlowSimulation. Below about viscosity*spread*1708 the liquid stays at rest, since it is 1 m high.
        cells : int, optional
            How many cells it is wide.
        """
        made = cls(size=(3, 1), cells=cells, edges="pipe", viscosity=viscosity, buoyancy=buoyancy,
                   fastest=0.6 * floats.sqrt(abs(buoyancy) or 1),
                   smoke=lambda x, y: 1 - y + 0.02 * floats.sin(7 * x + 1) * floats.sin(3 * y) * floats.cos(17 * x), pace=1)
        made._usual_smoke, made._named, edge = 0.5, "temperature", made._cell
        made.put(lambda x, y: y < edge, smoke=1, keep=True)
        return made.put(lambda x, y: y > made._size[1] - edge, smoke=0, keep=True)

    @classmethod
    def shear(cls, viscosity=0.0001, cells=200):
        """Two layers that slide over each other. Their edges roll up, like some clouds do.

        Parameters
        ----------
        viscosity : number, optional
            As for FlowSimulation.
        cells : int, optional
            How many cells it is wide.
        """
        def speed(x, y):
            return floats.tanh((0.25 - abs(y - 0.5)) / 0.02), 0.04 * floats.sin(4 * floats.pi * x)
        return cls(size=(1, 1), cells=cells, edges="around", viscosity=viscosity, start=speed, spread=2e-5,
                   smoke=lambda x, y: 1 if abs(y - 0.5) < 0.25 else 0, pace=0.25)


def _apart(p, a, b):
    """How far p is from the line between a and b."""
    way = [b[0] - a[0], b[1] - a[1]]
    long = way[0] ** 2 + way[1] ** 2
    t = max(0.0, min(1.0, ((p[0] - a[0]) * way[0] + (p[1] - a[1]) * way[1]) / long)) if long else 0.0
    return floats.hypot(a[0] + t * way[0] - p[0], a[1] + t * way[1] - p[1])
