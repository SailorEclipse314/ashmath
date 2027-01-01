"""Balls that bounce off each other and off walls."""

from array import array

from ..core import float_functions as floats
from ..core.randomness import Random
from ..plotting.plot import Plot
from . import kernels
from .engine import _each, _number, _places, Simulation
from .showing import _BodiesLayer, _joined, _LinesLayer

__all__ = ["CollisionSimulation"]

_COLORS = "#d55e00", "#0072b2", "#009e73", "#cc79a7", "#e0b000", "#56b4e9"


class CollisionSimulation(Simulation):
    """Balls that bounce off each other and off the walls of a box.

    Parameters
    ----------
    positions, velocities : list
        A place and a velocity for each ball, in m and m/s, with two or three parts. The last part is the height.
    radii : number or list, optional
        In m.
    masses : number or list, optional
        In kg. Otherwise all balls are made of the same material, and one with a radius of 1 m has 1 kg.
    box : list, optional
        From where to where the balls can be, each way: [(0, 10), (0, 5)]. None is for a side without walls, also as (0, None).
    bounce : number, optional
        The part of the speed that is left after a hit: 1 for perfect balls, 0 for balls that stop. It has a slider.
    gravity : number, str or Quantity, optional
        In m/s^2, downward. It has a slider.
    fixed : list, optional
        The balls that can't move, like [0].
    colors : list, optional
        For each ball. Otherwise they show how fast it is.
    pace : number, optional
        How much time passes in the simulation for each second that you watch.

    Raises
    ------
    ValueError
        If the lists don't fit together, or balls overlap or are outside of the box.

    See Also
    --------
    Simulation : What all simulations can do, such as run, show, chart and record.
    GravitySimulation : Bodies that attract each other.

    Notes
    -----
    Balls slide without friction and don't spin. ``hits`` counts how often two of them hit each other. In the page, drag a ball
    to push others, and let go to throw it. ``chart`` knows "energy", "kinetic energy" and "hits".

    CollisionSimulation.billiards, scattered and pile make some to start with.

    Examples
    --------
    A ball hits one that is twice as heavy:

    >>> s = CollisionSimulation([(0, 0), (3, 0)], [(3, 0), (0, 0)], radii=0.5, masses=[1, 2])
    >>> s.run(2)
    <CollisionSimulation: 2 balls at t = 2>
    >>> [round(v[0], 6) for v in s.velocities]
    [-1.0, 2.0]
    """

    _measures = {"energy": "energy", "kinetic energy": "kinetic_energy", "hits": "_hits_now"}
    _kept = ("_state", "hits", "_push")

    def __init__(self, positions, velocities, radii=0.5, masses=None, box=None, bounce=1, gravity=0, fixed=(), colors=None, pace=1):
        positions = list(positions)
        places, d = _places(positions, "m", "positions")
        self._dimensions, n = d, len(positions)
        speeds, _ = _places(velocities, "m/s", "velocities", n, d)
        self._state, self._radii = places + speeds, _each(radii, n, "m", "radii", above=0)
        self._masses = array("d", [r ** d for r in self._radii]) if masses is None else _each(masses, n, "kg", "masses", above=0)
        self._box = array("d", [-floats.inf, floats.inf] * d)
        if box is not None:
            sides = list(box)
            if len(sides) != d:
                raise ValueError(f"the box needs {d} sides, like {[(0, 10)] * d}")
            for k, side in enumerate(sides):
                if side is not None:
                    low, high = (end if v is None else _number(v, "m", "a side of the box")
                                 for v, end in zip(side, (-floats.inf, floats.inf)))
                    self._box[2 * k], self._box[2 * k + 1] = low, high
        self._fixed = array("d", [0.0]) * n
        for k in fixed:
            if not isinstance(k, int) or not 0 <= k < n:
                raise ValueError(f"there is no ball {k!r}, only 0 to {n - 1}")
            self._fixed[k] = 1.0
        if any(not self._box[2 * i] + r <= places[k * d + i] <= self._box[2 * i + 1] - r
               for k, r in enumerate(self._radii) for i in range(d) if not self._fixed[k]):
            raise ValueError("a ball is outside of the box")
        room = -1e-9 * min(self._radii)
        for i, j in kernels._near_pairs(places, d, self._radii, room):
            if not (self._fixed[i] and self._fixed[j]):
                raise ValueError(f"balls {i} and {j} overlap")
        self.colors = None if colors is None else [str(c) for c in colors]
        if self.colors is not None and len(self.colors) != n:
            raise ValueError(f"there must be {n} colors")
        bounce, g = _number(bounce, "", "bounce", low=0), _number(gravity, "m/s^2", "gravity")
        if bounce > 1:
            raise ValueError("bounce must be from 0 to 1")
        self._slider("bounce", bounce, 0, 1)
        self._slider("gravity", g, min(0, 2 * g), max(20, 2 * g))
        self.hits, self._push = 0, 0.0
        self._begin(pace)

    def _advance(self, duration, budget=0):
        n, d, fixed = len(self._masses), self._dimensions, self._fixed
        for k in range(n):
            if fixed[k]:
                self._state[(n + k) * d:(n + k + 1) * d] = array("d", [0.0]) * d
        if self._held is not None:
            k, place = self._held
            fixed = array("d", fixed)
            fixed[k] = 1.0
            most = 40 * self._radii[k] / self._pace          # not faster than others can get out of the way
            for i in range(d):
                goal = max(self._box[2 * i] + self._radii[k], min(self._box[2 * i + 1] - self._radii[k], place[i]))
                self._state[(n + k) * d + i] = max(-most, min(most, (goal - self._state[k * d + i]) / duration))
        done, state, hits, push = kernels.run_balls(
            self._state.tobytes(), d, self._masses.tobytes(), self._radii.tobytes(), fixed.tobytes(),
            array("d", [0.0] * (d - 1) + [-self.gravity]).tobytes(), self._box.tobytes(), self._moving(duration).tobytes(),
            self.bounce, duration, 0.03 if self.bounce < 1 and self.gravity else 0.1, budget)
        self._box = array("d", [b + v * done for b, v in zip(self._box, self._moving(duration))])
        self._state = kernels._numbers(state)
        self.hits, self._push = self.hits + int(hits), self._push + push
        return done

    def _moving(self, duration):
        """How fast each side of the box moves."""
        return array("d", [0.0]) * len(self._box)

    def _throw(self, which, speed):
        n, d = len(self._masses), self._dimensions
        if not self._fixed[which]:
            self._state[(n + which) * d:(n + which + 1) * d] = array("d", speed)

    # ---- how it is now ----

    def _rows(self, numbers):
        d = self._dimensions
        return [tuple(numbers[k:k + d]) for k in range(0, len(numbers), d)]

    @property
    def positions(self):
        """The places now, as a list of tuples of floats in m."""
        return self._rows(self._state[:len(self._state) // 2])

    @property
    def velocities(self):
        """The velocities now, in m/s."""
        return self._rows(self._state[len(self._state) // 2:])

    def _hits_now(self):
        return self.hits

    def kinetic_energy(self):
        """The energy of the motion now, in J."""
        return sum(m * sum(s * s for s in v) for m, v, f in zip(self._masses, self.velocities, self._fixed) if not f) / 2

    def energy(self):
        """That and the energy of the height, in J. It stays the same if bounce is 1."""
        return self.kinetic_energy() + sum(
            m * self.gravity * x[-1] for m, x, f in zip(self._masses, self.positions, self._fixed) if not f)

    def momentum(self):
        """The total momentum now, a tuple. It stays the same if there are no walls and no gravity."""
        return tuple(sum(m * v[k] for m, v in zip(self._masses, self.velocities)) for k in range(self._dimensions))

    # ---- showing ----

    def _text(self):
        n = len(self._masses)
        return f"{n} ball{'' if n == 1 else 's'}"

    def _new_plot(self):
        d, places = self._dimensions, self.positions
        ends = []
        for k in range(d):
            low, high = self._box[2 * k], self._box[2 * k + 1]
            some = [p[k] + s * r for p, r in zip(places, self._radii) for s in (-1, 1)]
            reach = max(max(some) - min(some), 4 * max(self._radii))
            low, high = min(some) - reach / 2 if low == -floats.inf else low, max(some) + reach / 2 if high == floats.inf else high
            ends.append((low - (high - low) * 0.04, high + (high - low) * 0.04))
        return Plot(d, *ends, equal=True, **({"grid": False} if d == 2 and all(abs(v) < floats.inf for v in self._box) else {}))

    def _walls(self):
        """The edges of the box, where it has walls."""
        return _box_lines(self._box)

    def _layers(self, plot):
        d, n, walls = self._dimensions, len(self._masses), self._walls()
        if walls:
            plot._add(_LinesLayer(lambda: {"places": self._walls()}, d, plot._changed, {"color": "gray", "width": 2}, "walls"))

        # The colors go up to about the fastest that there will be.
        high = max((p[-1] - self._box[-2] for p in self.positions), default=0) if self._box[-2] > -floats.inf else 1
        fastest = max([floats.hypot(*v) for v in self.velocities] + [floats.sqrt(2 * abs(self.gravity) * max(0, high))])

        def now():
            found = {"places": self._state[:n * d], "radii": self._radii, "paints": self.colors}
            if self.colors is None:
                v = self._state[n * d:]
                found["values"] = [floats.sqrt(sum(s * s for s in v[k:k + d])) for k in range(0, n * d, d)]
            return found
        plot._add(_BodiesLayer(now, d, plot._changed, {"size": 2} if self.colors else {"size": 2, "colors": "plasma", "limits": (0, fastest or 1)},
                               lambda: f"{self._text()} at {self._time_text()}", self._hold))

    # ---- some to start with ----

    @classmethod
    def billiards(cls, speed=5):
        """The first shot of a game of pool, on a table without holes or friction.

        Parameters
        ----------
        speed : number, optional
            How fast the white ball starts, in m/s.
        """
        r, places = 0.028575, [(0.6, 0.6352)]
        for row in range(5):
            places += [(1.8 + row * r * 1.7321, 0.635 + (2 * k - row) * r * 1.0002) for k in range(row + 1)]
        colors = ["#f4f4f4", "#e0b000", "#1f5fbf", "#c8352d", "#6b4fa0", "#e07a1f", "#1f8a4c", "#8a2f3a", "#222222"]
        return cls(places, [(_number(speed, "m/s", "the speed"), 0)] + [(0, 0)] * 15, r, 0.17, [(0, 2.54), (0, 1.27)], 0.95,
                   colors=(colors + colors[1:])[:16], pace=0.3)

    @classmethod
    def scattered(cls, n=100, radius=0.2, speed=2, box=((0, 10), (0, 10)), gravity=0, bounce=1, seed=1):
        """Balls at random places, that fly in random directions.

        Parameters
        ----------
        n : int, optional
            How many.
        radius, speed : number, optional
            Of each one, in m and m/s.
        box : list, optional
            Its two or three sides.
        gravity, bounce : number, optional
            As for CollisionSimulation.
        seed : int, optional
            Another one gives other places.

        Raises
        ------
        ValueError
            If they don't fit into the box.
        """
        if not isinstance(n, int) or not 1 <= n <= 100000:
            raise ValueError("n must be a whole number from 1 to 100000")
        rng, sides = Random(seed), [tuple(_number(v, "m", "a side of the box") for v in side) for side in box]
        r, d = _number(radius, "m", "the radius", above=0), len(sides)
        speed = _number(speed, "m/s", "the speed", low=0)
        cell, cells, places, tries = 2 * r, {}, [], 0
        if any(b - a <= 2 * r for a, b in sides):
            raise ValueError("the balls don't fit into the box")
        around = [(a, b, c)[:d] for a in (-1, 0, 1) for b in (-1, 0, 1) for c in ((0,) if d == 2 else (-1, 0, 1))]
        while len(places) < n:
            tries += 1
            if tries > 200 * n + 1000:
                raise ValueError("the balls don't fit into the box")
            p = [rng.uniform(a + r, b - r) for a, b in sides]
            home = tuple(int(v // cell) for v in p)
            near = (q for step in around for q in cells.get(tuple(a + b for a, b in zip(home, step)), ()))
            if any(floats.dist(p, q) < 2 * r for q in near):
                continue
            places.append(p)
            cells.setdefault(home, []).append(p)
        speeds = []
        for _ in range(n):
            way = [rng.gauss(0, 1) for _ in range(d)]
            size = floats.hypot(*way) or 1
            speeds.append([speed * v / size for v in way])
        return cls(places, speeds, r, 1, sides, bounce, gravity)

    @classmethod
    def pile(cls, n=150, seed=1):
        """Balls of different sizes that fall into a box and come to rest.

        Parameters
        ----------
        n : int, optional
            How many.
        seed : int, optional
            Another one gives other sizes.
        """
        if not isinstance(n, int) or not 1 <= n <= 20000:
            raise ValueError("n must be a whole number from 1 to 20000")
        rng, wide = Random(seed), max(6, round(floats.sqrt(n)))
        radii = [rng.uniform(0.2, 0.45) for _ in range(n)]
        places = [(k % wide + 0.5 + rng.uniform(-0.04, 0.04), k // wide + 0.5) for k in range(n)]
        return cls(places, [(rng.uniform(-1, 1), 0) for _ in range(n)], radii, box=[(0, wide), (0, None)], bounce=0.3,
                   gravity=9.80665, colors=[rng.choice(_COLORS) for _ in range(n)])


def _box_lines(box):
    """The edges of a box, for a _LinesLayer. Sides that are infinitely far away have none."""
    far, d = 1e9, len(box) // 2
    ends = [(max(-far, box[2 * k]), min(far, box[2 * k + 1])) for k in range(d)]
    paths = []
    for k in range(d):                           # the edges along direction k
        others = [i for i in range(d) if i != k]
        for corner in range(2 ** len(others)):
            place = [0.0] * d
            for bit, i in enumerate(others):
                place[i] = ends[i][corner >> bit & 1]
            if any(abs(place[i]) == far for i in others):
                continue
            paths.append([place[:k] + [ends[k][s]] + place[k + 1:] for s in (0, 1)])
    return _joined(paths, d)
