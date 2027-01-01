"""Gases: many small balls that bounce, and what comes out of that: pressure, temperature and entropy."""

from array import array
from collections import deque

from ..core import float_functions as floats
from ..core.randomness import Random
from .collisions import CollisionSimulation
from .engine import _each, _number
from .showing import _LinesLayer

__all__ = ["GasSimulation"]

_COLORS = "#d55e00", "#0072b2", "#009e73", "#cc79a7", "#b07d00"


class GasSimulation(CollisionSimulation):
    """A gas: balls that bounce off each other and off the walls, without losing energy.

    Parameters
    ----------
    n : int or list, optional
        How many balls, or how many of each kind for a mixture.
    temperature, mass, radius : number or list, optional
        One for all, or one for each kind.
    box : list, optional
        From where to where the walls are, each way, for two or three dimensions.
    within : list, optional
        For each kind, the smaller box in which it starts.
    gravity : number, optional
        Downward. It has a slider.
    piston : number, optional
        How fast the right wall moves at most when you change the width, compared to how fast the balls are.
    colors : list, optional
        For each kind. Otherwise one kind alone has colors for how fast each ball is.
    seed : int, optional
        Another one gives other places and speeds.
    pace : number, optional
        How much time passes in the simulation for each second that you watch.

    Raises
    ------
    ValueError
        If the balls don't fit into the box.

    See Also
    --------
    CollisionSimulation : Any balls, also with energy that gets lost.
    HeatSimulation : How heat spreads through something solid.

    Notes
    -----
    The numbers have no units, and the Boltzmann constant is 1. So the temperature is the average of m*v**2/2 for each
    direction, times 2, and an ideal gas has pressure*volume = n*temperature. In a plane the "volume" is an area. Balls
    that take up space have a higher pressure than that.

    The page has a slider for the width of the box. Its right wall then moves like a piston, and heats or cools the gas. A fast
    one heats it more than it has to. With
    ``heating`` above or below 0, all balls get faster or slower.

    ``chart`` knows "temperature", "pressure", "volume", "entropy", "energy", "kinetic energy" and "hits". ``show_speeds``
    adds a chart of how many balls have which speed.

    GasSimulation.mixing, expansion, brownian and atmosphere make some to start with.

    Examples
    --------
    >>> s = GasSimulation(200, temperature=2, radius=0.05)
    >>> s.run(20)
    <GasSimulation: 200 balls with temperature 2 at t = 20>
    >>> 0.9 < s.pressure()*s.volume()/(200*s.temperature()) < 1.2
    True
    """

    _measures = {"temperature": "temperature", "pressure": "pressure", "volume": "volume", "entropy": "entropy",
                 "energy": "energy", "kinetic energy": "kinetic_energy", "hits": "_hits_now"}
    _kept = ("_state", "hits", "_push", "_box", "_pushes")
    _tracked = None

    def __init__(self, n=400, temperature=1, mass=1, radius=0.08, box=((0, 10), (0, 10)), within=None, gravity=0, piston=0.1, colors=None,
                 seed=1, pace=1):
        counts = [n] if isinstance(n, int) else list(n)
        if not counts or any(isinstance(c, bool) or not isinstance(c, int) or c < 1 for c in counts) or sum(counts) > 100000:
            raise ValueError("n must be a whole number from 1 to 100000, or a list of them")
        kinds, d = len(counts), len(box)
        if d not in (2, 3):
            raise ValueError("the box needs 2 or 3 sides, like [(0, 10), (0, 10)]")
        hot = _each(temperature, kinds, "", "temperature", low=0)
        heavy, wide = _each(mass, kinds, "", "mass", above=0), _each(radius, kinds, "", "radius", above=0)
        sides = [tuple(_number(v, "", "a side of the box") for v in side) for side in box]
        homes = [sides] * kinds if within is None else [
            [tuple(_number(v, "", "a side of within") for v in side) for side in part] for part in within]
        if len(homes) != kinds or any(len(h) != d for h in homes):
            raise ValueError(f"within needs a box with {d} sides for each of the {kinds} kinds")
        rng = Random(seed)
        self._kinds = [k for k, count in enumerate(counts) for _ in range(count)]
        # With gravity there are fewer further up from the start.
        g = _number(gravity, "", "gravity")
        thinner = [m * g / T if T > 0 else 0.0 for m, T in zip(heavy, hot)]
        places = _scattered(rng, self._kinds, wide, homes, thinner)
        speeds = []
        for count, T, m in zip(counts, hot, heavy):
            speeds += _thermal(rng, count, d, T, m)
        self._several = colors is not None or kinds > 1
        paints = None
        if self._several:
            given = [_COLORS[k % len(_COLORS)] for k in range(kinds)] if colors is None else list(colors)
            if len(given) != kinds:
                raise ValueError(f"there must be {kinds} colors")
            paints = [given[k] for k in self._kinds]
        self._pushes = deque([(0.0, 0.0, 1.0)], maxlen=400)       # (time, push so far, area of the walls)
        super().__init__(places, speeds, [wide[k] for k in self._kinds], [heavy[k] for k in self._kinds], sides, 1, gravity,
                         colors=paints, pace=pace)
        del self._sliders["bounce"]
        object.__setattr__(self, "bounce", 1.0)
        start, width = self._box[0], self._box[1] - self._box[0]
        # Not so narrow that they don't fit.
        room = sum((floats.pi if d == 2 else 4 * floats.pi / 3) * r ** d for r in self._radii)
        least = max(room / 0.6 / floats.prod(b - a for a, b in sides[1:]), 4 * max(wide), width / 5)
        self._slider("width", width, min(least, width), 2 * width)
        self._slider("heating", 0, -1, 1)
        self._slider("gravity", g, min(0, 2 * g), max(1, 2 * g))
        self._piston = _number(piston, "", "piston", above=0)
        self._cells = _cells(counts, sides)
        self._start = start

    # ---- the motion ----

    def _moving(self, duration):
        speeds = array("d", [0.0]) * len(self._box)
        if "width" in self._sliders:
            most = self._piston * floats.sqrt(max(self.temperature(), 1e-9) / min(self._masses))
            goal = self._start + self.width
            speeds[1] = max(-most, min(most, (goal - self._box[1]) / duration))
        return speeds

    def _advance(self, duration, budget=0):
        if self.heating:
            n, f = len(self._masses) * self._dimensions, floats.exp(self.heating * duration / 2)
            self._state[n:] = array("d", [v * f for v in self._state[n:]])
        done = super()._advance(duration, budget)
        self._pushes.append((self.time + done, self._push, self._area()))
        return done

    # ---- how it is now ----

    def temperature(self, kind=None):
        """The temperature now, from how fast the balls are.

        Parameters
        ----------
        kind : int, optional
            Of only one kind in a mixture, counted from 0.
        """
        d, v = self._dimensions, self._state[len(self._state) // 2:]
        which = [k for k, own in enumerate(self._kinds) if kind is None or own == kind]
        if not which:
            raise ValueError(f"there is no kind {kind!r}")
        return sum(self._masses[k] * sum(s * s for s in v[k * d:k * d + d]) for k in which) / (d * len(which))

    def _area(self):
        """Of all walls together."""
        sides = [b - a for a, b in zip(self._box[::2], self._box[1::2])]
        return 2 * sum(floats.prod(sides[:k] + sides[k + 1:]) for k in range(len(sides)))

    def volume(self):
        """The volume of the box now, or its area in a plane."""
        return floats.prod(b - a for a, b in zip(self._box[::2], self._box[1::2]))

    def pressure(self):
        """The force on each unit of the walls, averaged over the last while."""
        (first, before, _), (last, after, _) = self._pushes[0], self._pushes[-1]
        if not last > first:
            return 0.0
        return (after - before) / (last - first) / (sum(area for _, _, area in self._pushes) / len(self._pushes))

    def entropy(self):
        """The entropy for each ball, without the part that never changes. It counts in how many cells of the box each kind is
        spread out, and how hot the gas is. The Boltzmann constant is 1."""
        d, cells, total = self._dimensions, self._cells, 0.0
        found = {}
        sides = [(a, (b - a) / n) for a, b, n in zip(self._box[::2], self._box[1::2], cells)]
        for k, kind in enumerate(self._kinds):
            home = tuple(min(n - 1, max(0, int((self._state[k * d + i] - a) / step))) for i, ((a, step), n) in enumerate(zip(sides, cells)))
            found[kind, home] = found.get((kind, home), 0) + 1
        counts = [0] * (max(self._kinds) + 1)
        for kind in self._kinds:
            counts[kind] += 1
        for (kind, _), many in found.items():
            total -= many * floats.log(many / counts[kind])
        T = self.temperature()
        return total / len(self._kinds) + floats.log(self.volume() / floats.prod(cells)) + (d / 2 * floats.log(T) if T > 0 else -floats.inf)

    # ---- showing ----

    def _text(self):
        n = len(self._masses)
        return f"{n} ball{'' if n == 1 else 's'} with temperature {self.temperature():.3g}"

    def _bodies(self):
        k, d = self._tracked, self._dimensions
        return None if k is None else self._state[k * d:k * d + d]

    def _layers(self, plot):
        super()._layers(plot)
        if self._tracked is not None:
            plot._add(_LinesLayer(lambda: {"places": array("d", [v for s in self._shots for v in s])}, self._dimensions, plot._changed,
                                  {"color": "#222222", "width": 2}, "where the big one was"))

    def show_speeds(self, bins=30):
        """Show beside the simulation how many balls have which speed, and what Maxwell and Boltzmann expect at this temperature.

        Parameters
        ----------
        bins : int, optional
            In how many steps to count them.

        Returns
        -------
        GasSimulation
            This one.
        """
        if not isinstance(bins, int) or not 3 <= bins <= 200:
            raise ValueError("bins must be a whole number from 3 to 200")
        self._charts.append(_Speeds(self, bins))
        if self._plot is not None:
            self._charts[-1].put_beside(self._plot)
        return self

    # ---- some to start with ----

    @classmethod
    def mixing(cls, n=200, seed=1):
        """Two gases, each in one half of the box, that mix once it starts. The entropy grows by about ln(2) = 0.69 for each
        ball, and doesn't go back.

        Parameters
        ----------
        n : int, optional
            How many balls of each.
        seed : int, optional
            Another one gives other places.
        """
        return cls([n, n], radius=0.1, within=[[(0, 5), (0, 10)], [(5, 10), (0, 10)]], seed=seed)

    @classmethod
    def expansion(cls, n=300, seed=1):
        """A gas that starts in a corner and spreads out into the empty box.

        Parameters
        ----------
        n : int, optional
            How many balls.
        seed : int, optional
            Another one gives other places.
        """
        return cls(n, radius=0.07, within=[[(0, 5), (0, 5)]], seed=seed)

    @classmethod
    def brownian(cls, n=600, seed=1):
        """A big heavy ball that small ones push around, like dust in water under a microscope.

        Parameters
        ----------
        n : int, optional
            How many small balls.
        seed : int, optional
            Another one gives other places.
        """
        made = cls([1, n], temperature=[0, 1], mass=[20, 1], radius=[0.8, 0.07], within=[[(4, 6), (4, 6)], [(0, 10), (0, 10)]],
                   colors=["#d55e00", "#8fa3b8"], seed=seed)
        made._tracked = 0
        return made

    @classmethod
    def atmosphere(cls, n=500, seed=1):
        """A gas in a high box with gravity. It gets thinner further up, but not colder.

        Parameters
        ----------
        n : int, optional
            How many balls.
        seed : int, optional
            Another one gives other places.
        """
        return cls(n, radius=0.05, box=((0, 10), (0, 15)), gravity=0.4, seed=seed)


class _Speeds:
    """How many balls have which speed, averaged over the last moments, beside a simulation."""

    def __init__(self, gas, bins):
        self.gas, self.bins, self.numbers = gas, bins, deque(maxlen=60)
        d = gas._dimensions
        self.most = 1.1 * max(floats.hypot(*v) for v in gas.velocities) or 1.0
        self.most = max(self.most, 4 * floats.sqrt(gas.temperature() / min(gas._masses)))
        self.shape = (lambda v, a: a * v * floats.exp(-a * v * v / 2)) if d == 2 else \
            (lambda v, a: floats.sqrt(2 / floats.pi) * a ** 1.5 * v * v * floats.exp(-a * v * v / 2))
        self.write_down()

    def write_down(self):
        found, step = [0] * self.bins, self.most / self.bins
        for v in self.gas.velocities:
            k = int(floats.hypot(*v) / step)
            if k < self.bins:
                found[k] += 1
        self.numbers.append(found)

    def counted(self):
        step, scale = self.most / self.bins, len(self.numbers) * len(self.gas._masses) * self.most / self.bins
        row = array("d", [0.0, 0.0])
        for k, all_ in enumerate(zip(*self.numbers)):
            y = sum(all_) / scale
            row.extend([k * step, y, (k + 1) * step, y])
        row.extend([self.most, 0.0])
        return row

    def expected(self):
        gas, T, row = self.gas, self.gas.temperature(), array("d")
        if not T > 0:
            return array("d", [0.0, 0.0])
        parts = {}
        for m in gas._masses:
            parts[m] = parts.get(m, 0) + 1 / len(gas._masses)
        for k in range(201):
            v = self.most * k / 200
            row.extend([v, sum(p * self.shape(v, m / T) for m, p in parts.items())])
        return row

    def put_beside(self, plot):
        highest = max(self.expected()[1::2]) * 1.6 or 1.0
        made = plot.beside(x=(0, self.most), y=(0, highest), x_label="speed", y_label="part", theme=plot._settings["theme"])
        made._add(_LinesLayer(lambda: {"places": self.counted()}, 2, made._changed, {"color": "#0072b2", "width": 2}, "how many"))
        made._add(_LinesLayer(lambda: {"places": self.expected()}, 2, made._changed, {"color": "#d55e00", "width": 3},
                              "Maxwell and Boltzmann"))


def _scattered(rng, kinds, radii, homes, thinner):
    """A place for each ball in the box of its kind, so that none overlap. The widest ones come first."""
    d, cell = len(homes[0]), 2 * max(radii)
    order = sorted(range(len(kinds)), key=lambda k: -radii[kinds[k]])
    places, cells, tries = [None] * len(kinds), {}, 0
    around = [(a, b, c)[:d] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in ((0,) if d == 2 else (-1, 0, 1))]
    for k in order:
        r, home = radii[kinds[k]], homes[kinds[k]]
        if any(not b - a > 2 * r for a, b in home):
            raise ValueError("the balls don't fit into the box")
        while places[k] is None:
            tries += 1
            if tries > 300 * len(kinds) + 1000:
                raise ValueError("the balls don't fit into the box")
            p = [rng.uniform(a + r, b - r) for a, b in home]
            rate, (a, b) = thinner[kinds[k]], home[-1]
            if rate:                             # the density goes down like exp(-rate*height)
                p[-1] = a + r - floats.log(1 - rng.random() * (1 - floats.exp(-rate * (b - a - 2 * r)))) / rate
            at = tuple(int(v // cell) for v in p)
            if all(floats.dist(p, q) >= (r + s) * (1 + 1e-9) for step in around
                   for q, s in cells.get(tuple(a + b for a, b in zip(at, step)), ())):
                places[k] = p
                cells.setdefault(at, []).append((p, r))
    return places


def _thermal(rng, n, d, temperature, mass):
    """Speeds with exactly this temperature, and with no wind if there are several balls."""
    speeds = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(n)]
    if n > 1:
        wind = [sum(v[i] for v in speeds) / n for i in range(d)]
        speeds = [[a - b for a, b in zip(v, wind)] for v in speeds]
    now = sum(a * a for v in speeds for a in v) / (d * n) or 1.0
    f = floats.sqrt(temperature / mass / now)
    return [[a * f for a in v] for v in speeds]


def _cells(counts, sides):
    """Into how many cells each way to divide the box, so that a cell has several balls of each kind."""
    each = max(2, min(8, int((min([c for c in counts if c > 20] or [20]) / 6) ** (1 / len(sides)))))
    return [each // 2 * 2] * len(sides)
