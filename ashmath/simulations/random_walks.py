"""Random walks, and how they spread out."""

from array import array

from ..core import float_functions as floats
from ..core.randomness import Random
from ..plotting.plot import Plot
from .engine import _number, _place, Simulation
from .showing import _BodiesLayer, _joined, _LinesLayer, _trails

__all__ = ["RandomWalkSimulation"]


class RandomWalkSimulation(Simulation):
    """Walkers that take steps in random directions, like a drop of ink that spreads in water.

    Parameters
    ----------
    n : int, optional
        How many walkers.
    diffusion : number, optional
        How fast they spread out: after the time t the average of the square of the distance is 2*d*diffusion*t in
        d dimensions. It has a slider.
    drift : list, optional
        A wind that moves all of them, as a velocity.
    start : list or function, optional
        Where they start: a place for all, or a function that gives the place of walker k. Usually the origin.
    step : number, optional
        The length of each step, which then goes along one of the axes. Without it, the steps are as small as can be.
    box : list, optional
        Walls that they can't get through: [(-1, 1), (-1, 1)].
    dimensions : int, optional
        2 or 3.
    seed : int, optional
        Another one gives other walks.
    pace : number, optional
        How much time passes in the simulation for each second that you watch.

    Raises
    ------
    ValueError
        If the numbers don't fit together, or one starts outside of the box.

    See Also
    --------
    GasSimulation.brownian : A ball that small ones push around, which walks like this.
    HeatSimulation : Heat spreads in the same way.

    Notes
    -----
    Up to 20 walkers leave a trail. ``chart`` knows "square distance", the average of the square of the distance from the start,
    "expected", which is what that should be without walls, and "distance".

    Examples
    --------
    >>> s = RandomWalkSimulation(2000, diffusion=0.5)
    >>> s.run(3)
    <RandomWalkSimulation: 2000 walkers at t = 3>
    >>> s.expected()
    6.0
    >>> abs(s.square_distance() - 6) < 0.5
    True
    """

    _measures = {"square distance": "square_distance", "expected": "expected", "distance": "distance"}
    _kept = ("_state", "_random", "_waited", "_should")

    def __init__(self, n=1000, diffusion=1, drift=None, start=None, step=None, box=None, dimensions=2, seed=1, pace=1):
        if isinstance(n, bool) or not isinstance(n, int) or not 1 <= n <= 100000:
            raise ValueError("n must be a whole number from 1 to 100000")
        if dimensions not in (2, 3):
            raise ValueError("dimensions must be 2 or 3")
        d = self._dimensions = dimensions
        self._count, self._random = n, Random(seed)
        self._drift = [0.0] * d if drift is None else _place(drift, "", "the drift", d)
        if callable(start):
            places = [_place(start(k), "", "a start", d) for k in range(n)]
        else:
            places = [[0.0] * d if start is None else _place(start, "", "the start", d)] * n
        self._state = array("d", [v for p in places for v in p])
        self._home = array("d", self._state)
        self._box = None
        if box is not None:
            self._box = [tuple(_number(v, "", "a side of the box") for v in side) for side in box]
            if len(self._box) != d or any(not a < b for a, b in self._box):
                raise ValueError(f"the box needs {d} sides, like {[(-1, 1)] * d}")
            if any(not a <= p[k] <= b for p in places for k, (a, b) in enumerate(self._box)):
                raise ValueError("a walker starts outside of the box")
        self._step = None if step is None else _number(step, "", "the step", above=0)
        self._waited, self._should = 0.0, 0.0
        diffusion = _number(diffusion, "", "diffusion", low=0)
        self._slider("diffusion", diffusion, 0, 4 * diffusion or 1)
        self._begin(pace)

    def _advance(self, duration, budget=0):
        d, gauss = self._dimensions, self._random.gauss
        self._should += 2 * d * self.diffusion * duration
        size = floats.sqrt(2 * self.diffusion * duration)
        if self._step is None:
            moves = [gauss(0, size) for _ in self._state] if size else [0.0] * len(self._state)
            self._state = array("d", [v + m for v, m in zip(self._state, moves)])
        else:
            # All take a step at once, and so often that they spread out as fast as they should.
            self._waited += 2 * d * self.diffusion * duration / self._step ** 2
            for _ in range(int(self._waited)):
                for k in range(self._count):
                    self._state[k * d + self._random.randrange(d)] += self._step if self._random.random() < 0.5 else -self._step
                self._bounce()
            self._waited %= 1
        if any(self._drift):
            for k, v in enumerate(self._drift):
                self._state[k::d] = array("d", [x + v * duration for x in self._state[k::d]])
        self._bounce()
        if self._held is not None:
            k, place = self._held
            self._state[k * d:k * d + d] = array("d", place)
        return duration

    def _bounce(self):
        """Those that went through a wall come back as far."""
        for k, (a, b) in enumerate(self._box or ()):
            wide = b - a
            row = [(x - a) % (2 * wide) for x in self._state[k::self._dimensions]]
            self._state[k::self._dimensions] = array("d", [a + (x if x <= wide else 2 * wide - x) for x in row])

    # ---- how it is now ----

    @property
    def positions(self):
        """The places now, as a list of tuples of floats."""
        d = self._dimensions
        return [tuple(self._state[k:k + d]) for k in range(0, len(self._state), d)]

    def square_distance(self):
        """The average of the square of the distance from the start."""
        return sum((a - b) ** 2 for a, b in zip(self._state, self._home)) / self._count

    def distance(self):
        """The average distance from the start."""
        d = self._dimensions
        return sum(floats.dist(self._state[k:k + d], self._home[k:k + d]) for k in range(0, len(self._state), d)) / self._count

    def expected(self):
        """What the average of the square of the distance should be now, if there were no walls."""
        return self._should + sum((v * self.time) ** 2 for v in self._drift)

    # ---- showing ----

    def _bodies(self):
        return self._state if self._count <= 20 else None

    def _text(self):
        return f"{self._count} walker{'' if self._count == 1 else 's'}"

    def _new_plot(self):
        d = self._dimensions
        if self._box:
            return Plot(d, *[(a - (b - a) * 0.04, b + (b - a) * 0.04) for a, b in self._box], equal=True)
        far = 3 * floats.sqrt(2 * self.diffusion * 10 * self._pace) or 1.0      # room for about 10 seconds
        return Plot(d, *[(min(self._home[k::d]) - far, max(self._home[k::d]) + far) for k in range(d)], equal=True)

    def _layers(self, plot):
        d, n = self._dimensions, self._count
        if self._box:
            (a, b), (c, e) = self._box[:2]
            walls = _joined([[(a, c), (b, c), (b, e), (a, e), (a, c)]], 2) if d == 2 else _joined(
                [[(x, c, z), (x, e, z)] for x in (a, b) for z in self._box[2]] + [[(a, y, z), (b, y, z)] for y in (c, e) for z in self._box[2]]
                + [[(x, y, self._box[2][0]), (x, y, self._box[2][1])] for x in (a, b) for y in (c, e)], 3)
            plot._add(_LinesLayer(lambda: {"places": walls}, d, plot._changed, {"color": "gray", "width": 2}, "walls"))
        if n <= 20:
            plot._add(_LinesLayer(lambda: {"places": _trails(self._shots, n, d)}, d, plot._changed, {"width": 1.2, "opacity": 0.7},
                                  "where they went"))
        plot._add(_BodiesLayer(lambda: {"places": self._state}, d, plot._changed,
                               {"size": 10 if n <= 20 else 4, "color": "#d55e00", "opacity": 1 if n <= 20 else 0.6},
                               lambda: f"{self._text()} at {self._time_text()}", self._hold))
