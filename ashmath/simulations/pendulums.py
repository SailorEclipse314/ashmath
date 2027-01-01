"""Pendulums that hang from each other."""

from array import array

from ..core import float_functions as floats
from ..core.vector import Vector
from ..plotting.plot import Plot
from . import kernels
from .engine import _each, _number, Simulation
from .showing import _BodiesLayer, _LinesLayer

__all__ = ["PendulumSimulation"]


class PendulumSimulation(Simulation):
    """A pendulum, or several that hang from each other, such as a double pendulum.

    Parameters
    ----------
    angles : number or list
        How far each rod is turned from straight down at the start, in degrees.
    lengths, masses : number or list, optional
        Of the rods in m, and of the weights at their ends in kg. The rods weigh nothing.
    spins : number or list, optional
        How fast the angles change at the start, in degrees per second.
    gravity : number, str or Quantity, optional
        In m/s^2. It has a slider.
    friction : number, optional
        The part of the turning that each joint loses in a second. It has a slider.
    copies : int, optional
        How many pendulums start almost the same way.
    apart : number, optional
        How far the first angles of neighbors differ, in degrees.
    pace : number, optional
        How much time passes in the simulation for each second that you watch.

    Raises
    ------
    ValueError
        If the lists don't fit together, or a length or a mass isn't more than 0.

    See Also
    --------
    Lagrangian : Works out the equations of a pendulum, and solves them with every digit checked.
    Simulation : What all simulations can do, such as run, show, chart and record.

    Notes
    -----
    In the page, drag a weight to start from somewhere else. ``chart`` knows "energy", "kinetic energy", "potential energy"
    and "angle", which is that of the last rod in degrees.

    From two rods on, the motion is chaotic: pendulums that start almost the same way soon move differently.
    ``copies`` shows that.

    Examples
    --------
    >>> s = PendulumSimulation([120, 90])
    >>> before = s.energy()
    >>> s.run(10)
    <PendulumSimulation: 2 rods at t = 10>
    >>> abs(s.energy() - before) < 1e-5
    True
    """

    _measures = {"energy": "energy", "kinetic energy": "kinetic_energy", "potential energy": "potential_energy", "angle": "_last"}
    _kept = ("_state",)

    def __init__(self, angles, lengths=1, masses=1, spins=0, gravity="9.80665 m/s^2", friction=0, copies=1, apart=0.001, pace=1):
        angles = list(angles) if isinstance(angles, (list, tuple, Vector)) else [angles]
        n = self._links = len(angles)
        if not 1 <= n <= 50:
            raise ValueError("there must be 1 to 50 angles")
        if not isinstance(copies, int) or not 1 <= copies <= 5000:
            raise ValueError("copies must be a whole number from 1 to 5000")
        angles = [floats.radians(a) for a in _each(angles, n, "deg", "angles")]
        spins = [floats.radians(a) for a in _each(spins, n, "deg/s", "spins")]
        self._lengths, self._masses = _each(lengths, n, "m", "lengths", above=0), _each(masses, n, "kg", "masses", above=0)
        apart = floats.radians(_number(apart, "deg", "apart"))
        self._state = array("d", [v for k in range(copies) for v in [angles[0] + k * apart] + angles[1:] + spins])
        self._copies = copies
        g = _number(gravity, "m/s^2", "gravity")
        self._slider("gravity", g, min(0, 2 * g), max(20, 2 * g))
        self._slider("friction", _number(friction, "1/s", "friction", low=0), 0, max(1, 2 * float(friction)))
        self._begin(pace)

    def _advance(self, duration, budget=0):
        if self._held is not None:                # turn the rod of this weight to the mouse
            k, place = self._held
            copy_, link = divmod(k, self._links)
            start = copy_ * 2 * self._links
            x, y = self.positions_of(copy_)[link - 1] if link else (0.0, 0.0)
            if floats.hypot(place[0] - x, place[1] - y) > 1e-9:
                self._state[start + link] = floats.atan2(place[0] - x, y - place[1])
            for i in range(self._links):
                self._state[start + self._links + i] = 0.0
            return duration
        done, state = kernels.run_pendulums(self._state.tobytes(), self._lengths.tobytes(), self._masses.tobytes(),
                                            self.gravity, self.friction, duration, 0.03, budget)
        self._state = kernels._numbers(state)
        return done

    # ---- how it is now ----

    def positions_of(self, copy=0):
        """The places of the weights of one pendulum now, from the top to the end. The top is at (0, 0).

        Parameters
        ----------
        copy : int, optional
            Which pendulum, if there are several.
        """
        start, x, y, found = copy * 2 * self._links, 0.0, 0.0, []
        for a, size in zip(self._state[start:start + self._links], self._lengths):
            x, y = x + size * floats.sin(a), y - size * floats.cos(a)
            found.append((x, y))
        return found

    @property
    def positions(self):
        """The places of the weights of the first pendulum now, in m."""
        return self.positions_of()

    @property
    def angles(self):
        """The angles of the first pendulum now, in degrees. They can be more than 360."""
        return [floats.degrees(a) for a in self._state[:self._links]]

    def _last(self):
        return self.angles[-1]

    def kinetic_energy(self):
        """The energy of the motion of the first pendulum now, in J."""
        n, u, v, total = self._links, 0.0, 0.0, 0.0
        for a, w, size, m in zip(self._state[:n], self._state[n:2 * n], self._lengths, self._masses):
            u, v = u + size * w * floats.cos(a), v + size * w * floats.sin(a)
            total += m * (u * u + v * v) / 2
        return total

    def potential_energy(self):
        """The energy of the height of the first pendulum now, in J. It is 0 at the top."""
        return sum(m * self.gravity * y for m, (_, y) in zip(self._masses, self.positions))

    def energy(self):
        """The sum of both. It stays the same without friction."""
        return self.kinetic_energy() + self.potential_energy()

    # ---- showing ----

    def _bodies(self):
        return array("d", self.positions[-1])

    def _text(self):
        rods = f"{self._links} rod{'s' if self._links > 1 else ''}"
        return rods if self._copies == 1 else f"{self._copies} pendulums with {rods}"

    def _new_plot(self):
        far = sum(self._lengths) * 1.1
        return Plot(2, (-far, far), (-far, far), equal=True)

    def _rods(self):
        nan, row = float("nan"), array("d")
        for k in range(self._copies):
            row.extend([0.0, 0.0])
            for p in self.positions_of(k):
                row.extend(p)
            row.extend([nan, nan])
        return row

    def _layers(self, plot):
        many = self._copies > 1
        plot._add(_LinesLayer(lambda: {"places": array("d", [v for s in self._shots for v in s])}, 2, plot._changed,
                              {"color": "#d55e00", "width": 1.5, "opacity": 0 if many else 0.5}, "where the end was"))
        plot._add(_LinesLayer(lambda: {"places": self._rods()}, 2, plot._changed,
                              {"color": "#6b7685", "width": 1 if many else 3, "opacity": 0.35 if many else 1}, "rods"))
        if many:
            plot.layers[0]._style["visible"] = False
            last = self._copies - 1
            plot._add(_BodiesLayer(lambda: {"places": array("d", [v for k in range(self._copies) for v in self.positions_of(k)[-1]]),
                                            "values": [k / last for k in range(self._copies)], "bar": False}, 2, plot._changed,
                                   {"size": 7, "colors": "turbo", "limits": (0, 1)}, lambda: f"{self._text()} at {self._time_text()}",
                                   lambda k, place: self._hold(k * self._links + self._links - 1, place)))
        else:
            most = max(self._masses)
            plot._add(_BodiesLayer(lambda: {"places": array("d", [v for p in self.positions for v in p]),
                                            "sizes": [max(0.4, (m / most) ** 0.33) for m in self._masses]}, 2, plot._changed,
                                   {"size": 20, "color": "#0072b2"}, lambda: f"{self._text()} at {self._time_text()}", self._hold))
