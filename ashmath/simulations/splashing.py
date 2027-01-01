"""Water as many drops that splash."""

from array import array

from ..core import float_functions as floats
from ..plotting.plot import Plot
from . import kernels
from .collisions import _box_lines
from .engine import _number, _place, Simulation
from .showing import _BodiesLayer, _LinesLayer

__all__ = ["SplashSimulation"]


class SplashSimulation(Simulation):
    """Water that splashes in a box, made of drops that keep their distance.

    Parameters
    ----------
    blocks : list, optional
        Where water is at the start: a list of boxes, each with its two or three sides: [[(0, 1), (0, 2)]] is one that is 1 m wide
        and 2 m high.
    box : list, optional
        The two or three sides of the box around it, in m.
    spacing : number, optional
        How far apart the drops are, in m. Half as much takes about 10 times as long in a plane, and 20 times in space.
    speeds : list, optional
        How fast each block starts, like [(0, -3)], in m/s.
    stickiness : number, optional
        How much drops move like those beside them. It has a slider. Water has little, and honey much.
    gravity : number, optional
        In m/s^2, down. It has a slider.
    pace : number, optional
        How much time passes in the simulation for each second that you watch.

    Raises
    ------
    ValueError
        If a block is outside of the box, or there are too many drops.

    See Also
    --------
    WaterSimulation, FlowSimulation : Waves on wide water, and flows around things.
    CollisionSimulation : Hard balls.
    Simulation : What all simulations can do, such as run, show, chart and record.

    Notes
    -----
    Each drop moves freely, and then those that are too close to each other push themselves apart. That is the method
    "Position based fluids". It looks right and never breaks, but isn't exact: waves lose energy faster than in real water, and
    drops are as large as ``spacing``.

    In the page you can stir the water with the mouse. In 3D, start on a drop. The slider ``tilt`` turns the box, in degrees.

    ``chart`` knows "energy", "kinetic energy" and "highest".

    SplashSimulation.dam_break and falling make some to start with.

    Examples
    --------
    A column of water falls over. In the end it is as high everywhere:

    >>> s = SplashSimulation([[(0, 0.5), (0, 1)]], box=[(0, 1), (0, 1.5)], spacing=0.05)
    >>> s
    <SplashSimulation: 200 drops at t = 0 s>
    >>> print(round(s.run(10).level(), 1))
    0.5
    """

    _measures = {"energy": "energy", "kinetic energy": "kinetic_energy", "highest": "_highest"}
    _kept = ("_state",)

    def __init__(self, blocks=(((0, 1), (0, 2)),), box=((0, 4), (0, 2.5)), spacing=0.05, speeds=None, stickiness=1,
                 gravity=9.80665, pace=1):
        sides = [tuple(_number(v, "m", "a side of the box") for v in side) for side in box]
        if len(sides) not in (2, 3) or any(len(s) != 2 or not s[1] > s[0] for s in sides):
            raise ValueError("the box must have 2 or 3 sides, each from a lower to a higher number")
        d, self._spacing = len(sides), _number(spacing, "m", "the spacing", above=0)
        self._dimensions, self._box = d, array("d", [v for side in sides for v in side])
        if speeds is not None and len(speeds) != len(blocks):
            raise ValueError("there must be one speed for each block")
        places, moves, r = [], [], self._spacing
        for k, block in enumerate(blocks):
            ends = [tuple(_number(v, "m", "a side of a block") for v in side) for side in block]
            if len(ends) != d or any(len(e) != 2 or not a - 1e-9 <= e[0] < e[1] <= b + 1e-9 for e, (a, b) in zip(ends, sides)):
                raise ValueError(f"block {k + 1} must have {d} sides inside of the box")
            counts = [max(1, round((b - a) / r)) for a, b in ends]
            if len(places) + floats.prod(counts) > 200000:
                raise ValueError("there are too many drops. Take a larger spacing")
            speed = [0.0] * d if speeds is None else _place(speeds[k], "m/s", "the speed", d)
            for n in range(floats.prod(counts)):
                place = []
                for (a, _), many in zip(ends, counts):
                    # Not exactly in rows, so that they don't fall like a tower of coins.
                    place.append(a + (n % many + 0.5 + 0.05 * floats.sin(12.9898 * len(places) + 78.233 * len(place))) * r)
                    n //= many
                places.append(place)
                moves.append(speed)
        if not places:
            raise ValueError("there must be at least one block")
        self._state = array("d", [v for row in places + moves for v in row])
        g = _number(gravity, "m/s^2", "gravity", low=0)
        self._slider("gravity", g, 0, max(1, 2 * g))
        self._slider("stickiness", _number(stickiness, "1/s", "stickiness", low=0), 0, max(50, 2 * stickiness))
        self._slider("tilt", 0, -45, 45)
        self._before = None                   # where the mouse was
        self._begin(pace)

    # ---- the motion ----

    def _down(self):
        """The acceleration by gravity, seen from the box."""
        turn, down = floats.radians(self.tilt), array("d", [0.0]) * self._dimensions
        down[0], down[-1] = self.gravity * floats.sin(turn), -self.gravity * floats.cos(turn)
        return down

    def _advance(self, duration, budget=0):
        if self._held is not None:
            self._touch(self._held[1], duration)
        else:
            self._before = None
        # So that they fall a small part of their distance in a step.
        longest = 0.1 * floats.sqrt(self._spacing / max(self.gravity, 1))
        done, state = kernels.run_splash(self._state.tobytes(), self._dimensions, self._spacing, self.stickiness, self._down().tobytes(),
                                         self._box.tobytes(), duration, longest, budget)
        self._state = kernels._numbers(state)
        return done

    def _touch(self, place, duration):
        """Drops near the mouse move like it does."""
        d, x, n = self._dimensions, self._state, len(self._state) // 2
        before, self._before = self._before or place, place
        speed = [(b - a) / duration for a, b in zip(before, place)]
        size = floats.hypot(*speed)
        most = 40 * self._spacing * 6         # not too fast
        speed = [v * min(1.0, most / size) if size else 0.0 for v in speed]
        far = max(2.5 * self._spacing, 0.05 * (self._box[1] - self._box[0]))
        for k in range(0, n, d):
            if floats.dist(x[k:k + d], place) < far:
                for i in range(d):
                    x[n + k + i] = speed[i]

    # ---- how it is now ----

    @property
    def positions(self):
        """The places of the drops now, as a list of tuples of floats in m."""
        return self._split(self._state[:len(self._state) // 2])

    @property
    def velocities(self):
        """The velocities of the drops now, in m/s."""
        return self._split(self._state[len(self._state) // 2:])

    def _split(self, row):
        d = self._dimensions
        return [tuple(row[k:k + d]) for k in range(0, len(row), d)]

    def _mass(self):
        return 1000 * self._spacing ** self._dimensions

    def kinetic_energy(self):
        """The energy of the motion now, in J. In a plane the water is 1 m thick."""
        return self._mass() / 2 * sum(v * v for v in self._state[len(self._state) // 2:])

    def energy(self):
        """That and the energy of the height above the bottom, in J. It goes down, since the water comes to rest."""
        d, down, half = self._dimensions, self._down(), self._state[:len(self._state) // 2]
        return self.kinetic_energy() - self._mass() * sum(down[i] * sum(v - self._box[2 * i] for v in half[i::d]) for i in (0, d - 1))

    def _highest(self):
        d = self._dimensions
        return max(self._state[d - 1:len(self._state) // 2:d])

    def level(self):
        """About how high the water is above the bottom now, in m: twice the middle height of all drops. That is right once
        it is at rest."""
        d = self._dimensions
        up = self._state[d - 1:len(self._state) // 2:d]
        return 2 * (sum(up) / len(up) - self._box[-2])

    # ---- showing ----

    def _unit(self):
        return 1.0, "s"

    def _text(self):
        return f"{len(self._state) // 2 // self._dimensions} drops"

    def _new_plot(self):
        d, ends = self._dimensions, zip(self._box[::2], self._box[1::2])
        return Plot(d, *[(a - (b - a) * 0.03, b + (b - a) * 0.03) for a, b in ends], equal=True, **({"grid": False} if d == 2 else {}))

    def _layers(self, plot):
        d, n, walls = self._dimensions, len(self._state) // 2, _box_lines(self._box)
        plot._add(_LinesLayer(lambda: {"places": walls}, d, plot._changed, {"color": "gray", "width": 2}, "walls"))
        fastest = floats.sqrt(2 * max(self.gravity, 0.1) * (self._highest() - self._box[-2])) or 1
        radii = [self._spacing * 0.55] * (n // d)

        def now():
            v = self._state[n:]
            return {"places": self._state[:n], "radii": radii, "values": [floats.hypot(*v[k:k + d]) for k in range(0, n, d)]}
        plot._add(_BodiesLayer(now, d, plot._changed, {"size": 2, "colors": "water", "limits": (0, 0.8 * fastest)},
                               lambda: f"{self._text()}, speed in m/s at {self._time_text()}", self._hold,
                               brush=[list(p) for p in zip(self._box[::2], self._box[1::2])] if d == 2 else None))

    # ---- some to start with ----

    @classmethod
    def dam_break(cls, dimensions=2, spacing=None):
        """A column of water that isn't held anymore. It runs through the box and up the other wall.

        Parameters
        ----------
        dimensions : 2 or 3, optional
            In a plane or in space.
        spacing : number, optional
            As for SplashSimulation.
        """
        if dimensions == 2:
            return cls([[(0, 1), (0, 2)]], [(0, 4), (0, 2.5)], spacing or 0.04)
        return cls([[(0, 0.8), (0, 0.8), (0, 1.2)]], [(0, 2.4), (0, 0.8), (0, 1.6)], spacing or 0.07)

    @classmethod
    def falling(cls, height=1.6, spacing=0.04):
        """A block of water that falls into a pool.

        Parameters
        ----------
        height : number, optional
            How high it is above the ground, in m.
        spacing : number, optional
            As for SplashSimulation.
        """
        height = _number(height, "m", "the height", low=0.6)
        return cls([[(0, 3), (0, 0.5)], [(1.2, 1.8), (height, height + 0.6)]], [(0, 3), (0, height + 1)], spacing, [(0, 0), (0, -2)])
