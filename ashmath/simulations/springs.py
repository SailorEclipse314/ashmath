"""Bodies that are joined by springs."""

from array import array

from ..core import float_functions as floats
from ..plotting.plot import Plot
from . import kernels
from .engine import _each, _number, _places, _wide, Simulation
from .showing import _BodiesLayer, _LinesLayer

__all__ = ["SpringSimulation"]


class SpringSimulation(Simulation):
    """Bodies that are joined by springs: a hanging weight, a rope, or a jelly that wobbles.

    Parameters
    ----------
    positions : list
        A place for each body, in m, with two or three parts. The last part is the height.
    springs : list
        The two bodies that each spring joins, like (0, 1). A third number is its length at rest, which is
        otherwise the distance at the start, and a fourth one its stiffness.
    velocities : list, optional
        In m/s. Otherwise all start at rest.
    masses : number or list, optional
        In kg.
    fixed : list, optional
        The bodies that can't move, like [0].
    stiffness : number, optional
        The force of a spring for each meter that it is stretched, in N/m. It has a slider, also for springs with
        a stiffness of their own: those get stiffer by the same factor.
    damping : number, optional
        How much the springs resist when their length changes, as a time in s: the force of that is stiffness*damping
        for each m/s.
    drag : number, optional
        The part of the speed that the air takes in a second. It has a slider.
    gravity : number, str or Quantity, optional
        In m/s^2, downward. It has a slider.
    floor : number, optional
        The lowest height.
    bounce, friction : number, optional
        Of the floor: the part of the speed that is left after a hit, and how rough it is.
    pace : number, optional
        How much time passes in the simulation for each second that you watch.

    Raises
    ------
    ValueError
        If the lists don't fit together, or a spring joins a body that isn't there.

    See Also
    --------
    Simulation : What all simulations can do, such as run, show, chart and record.
    CollisionSimulation : Bodies that bounce off each other. Here they go through each other.

    Notes
    -----
    In the page, drag a body to pull at its springs. ``chart`` knows "energy", "kinetic energy" and "potential energy", which
    has that of the springs and of the height.

    SpringSimulation.weight, rope and jelly make some to start with.

    Examples
    --------
    A weight that is pulled 1 m down and let go. It takes 2*pi*sqrt(m/k) to come back:

    >>> s = SpringSimulation([(0, 0), (0, -2)], [(0, 1, 1)], fixed=[0], masses=1, stiffness=4)
    >>> s.run(pi()/2)
    <SpringSimulation: 2 bodies, 1 spring at t = 1.571>
    >>> round(s.positions[1][1], 3) + 0
    0.0
    """

    _measures = {"energy": "energy", "kinetic energy": "kinetic_energy", "potential energy": "potential_energy"}
    _kept = ("_state",)

    def __init__(self, positions, springs, velocities=None, masses=1, fixed=(), stiffness=100, damping=0, drag=0, gravity=0,
                 floor=None, bounce=0.3, friction=0.5, pace=1):
        positions = list(positions)
        places, d = _places(positions, "m", "positions")
        self._dimensions, n = d, len(positions)
        speeds = array("d", [0.0]) * len(places) if velocities is None else _places(velocities, "m/s", "velocities", n, d)[0]
        self._state, self._masses = places + speeds, _each(masses, n, "kg", "masses", above=0)
        self._fixed = array("d", [0.0]) * n
        for k in fixed:
            self._fixed[_which(k, n)] = 1.0
        usual = _number(stiffness, "N/m", "the stiffness", above=0)
        self._ends, self._lengths, self._parts = [], array("d"), array("d")     # _parts: of the slider's stiffness
        for spring in springs:
            i, j, *more = spring
            i, j = _which(i, n), _which(j, n)
            if i == j or len(more) > 2:
                raise ValueError("a spring joins two bodies, like (0, 1), and may have a length and a stiffness")
            self._ends.append((i, j))
            self._lengths.append(_number(more[0], "m", "the length", low=0) if more and more[0] is not None else
                                 floats.dist(places[i * d:i * d + d], places[j * d:j * d + d]))
            self._parts.append(_number(more[1], "N/m", "the stiffness", above=0) / usual if len(more) > 1 else 1.0)
        self._damping = _number(damping, "s", "damping", low=0)
        self.floor = None if floor is None else _number(floor, "m", "the floor")
        self._floor = _number(bounce, "", "bounce", low=0), _number(friction, "", "friction", low=0)
        drag, g = _number(drag, "1/s", "drag", low=0), _number(gravity, "m/s^2", "gravity")
        self._slider("stiffness", usual, usual / 100, 4 * usual)
        self._slider("gravity", g, min(0, 2 * g), max(20, 2 * g))
        self._slider("drag", drag, 0, max(2, 2 * drag))
        self._begin(pace)

    def _advance(self, duration, budget=0):
        n, d, fixed = len(self._masses), self._dimensions, self._fixed
        for k in range(n):                       # what is fixed stands still, unless it is dragged
            if fixed[k]:
                self._state[(n + k) * d:(n + k + 1) * d] = array("d", [0.0]) * d
        if self._held is not None:
            k, place = self._held
            fixed = array("d", fixed)
            fixed[k] = 1.0
            for i in range(d):
                self._state[(n + k) * d + i] = (place[i] - self._state[k * d + i]) / duration
        done, state = kernels.run_springs(
            self._state.tobytes(), d, self._masses.tobytes(), fixed.tobytes(),
            array("d", [v for pair in self._ends for v in pair]).tobytes(), self._lengths.tobytes(),
            array("d", [p * self.stiffness for p in self._parts]).tobytes(), self._damping, self.drag,
            array("d", [0.0] * (d - 1) + [-self.gravity]).tobytes(), -floats.inf if self.floor is None else self.floor,
            *self._floor, duration, 0.05, budget)
        self._state = kernels._numbers(state)
        return done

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

    @property
    def tensions(self):
        """The force of each spring now, in N. It is below 0 for those that are pressed together."""
        x = self.positions
        return [p * self.stiffness * (floats.dist(x[i], x[j]) - size)
                for (i, j), size, p in zip(self._ends, self._lengths, self._parts)]

    def kinetic_energy(self):
        """The energy of the motion now, in J."""
        return sum(m * sum(s * s for s in v) for m, v, f in zip(self._masses, self.velocities, self._fixed) if not f) / 2

    def potential_energy(self):
        """The energy of the springs and of the height now, in J."""
        springs = sum(f * f / (2 * p * self.stiffness) for f, p in zip(self.tensions, self._parts))
        return springs + sum(m * self.gravity * x[-1] for m, x in zip(self._masses, self.positions))

    def energy(self):
        """The sum of both. It stays the same without damping, drag and a floor."""
        return self.kinetic_energy() + self.potential_energy()

    # ---- showing ----

    def _text(self):
        n, m = len(self._masses), len(self._ends)
        return f"{n} bod{'y' if n == 1 else 'ies'}, {m} spring{'' if m == 1 else 's'}"

    def _new_plot(self):
        d, x = self._dimensions, self.positions
        ends = [_wide([p[k] for p in x]) for k in range(d)]
        reach = max(b - a for a, b in ends)
        if self.floor is not None:
            ends[-1] = min(ends[-1][0], self.floor - reach * 0.05), ends[-1][1]
        ends = [(a - reach * 0.25, b + reach * 0.25) for a, b in ends]
        if self.floor is not None:              # it may slide or roll
            ends[:-1] = [(a - reach * 0.75, b + reach * 0.75) for a, b in ends[:-1]]
        return Plot(d, *ends, equal=True)

    def _drawn_springs(self):
        x, row, nan = self._state, array("d"), array("d", [float("nan")] * self._dimensions)
        d = self._dimensions
        for i, j in self._ends:
            row.extend(x[i * d:i * d + d])
            row.extend(x[j * d:j * d + d])
            row.extend(nan)
        return row

    def _layers(self, plot):
        d, n = self._dimensions, len(self._masses)
        if self.floor is not None and d == 2:
            plot._add(_LinesLayer(lambda: {"places": array("d", [-1e9, self.floor, 1e9, self.floor])}, d, plot._changed,
                                  {"color": "gray", "width": 2}, "the floor"))
        plot._add(_LinesLayer(lambda: {"places": self._drawn_springs()}, d, plot._changed,
                              {"color": "#0072b2", "width": 1.2 if n > 60 else 2.5}, "springs"))
        plot._add(_BodiesLayer(lambda: {"places": self._state[:n * d]}, d, plot._changed,
                               {"size": 16 if n <= 4 else 8 if n <= 60 else 5, "color": "#d55e00"},
                               lambda: f"{self._text()} at {self._time_text()}", self._hold))

    # ---- some to start with ----

    @classmethod
    def weight(cls, mass=1, stiffness=20, length=1, pull=0.5, drag=0, gravity="9.80665 m/s^2"):
        """A weight on a spring that hangs from the ceiling.

        Parameters
        ----------
        mass, stiffness, length : number, optional
            Of the weight in kg, and of the spring in N/m and in m when nothing pulls at it.
        pull : number, optional
            How far below its resting place it starts, in m.
        drag : number, optional
            The part of the speed that the air takes in a second.
        gravity : number, str or Quantity, optional
            In m/s^2.
        """
        m, k = _number(mass, "kg", "the mass", above=0), _number(stiffness, "N/m", "the stiffness", above=0)
        size, g = _number(length, "m", "the length", above=0), _number(gravity, "m/s^2", "gravity")
        return cls([(0, 0), (0, -size - m * g / k - _number(pull, "m", "pull"))], [(0, 1, size)], masses=m, fixed=[0],
                   stiffness=k, drag=drag, gravity=g)

    @classmethod
    def rope(cls, pieces=30, length=3, mass=0.5, drag=0.1):
        """A rope that is held at one end and starts out straight to the side.

        Parameters
        ----------
        pieces : int, optional
            How many springs it is made of.
        length, mass : number, optional
            Of the whole rope, in m and kg.
        drag : number, optional
            The part of the speed that the air takes in a second.
        """
        if not isinstance(pieces, int) or not 1 <= pieces <= 1000:
            raise ValueError("pieces must be a whole number from 1 to 1000")
        length, mass = _number(length, "m", "the length", above=0), _number(mass, "kg", "the mass", above=0)
        return cls([(length * k / pieces, 0) for k in range(pieces + 1)], [(k, k + 1) for k in range(pieces)], masses=mass / pieces,
                   fixed=[0], stiffness=200 * mass * 10 * pieces / length, damping=0.002, drag=drag, gravity=9.80665)

    @classmethod
    def jelly(cls, columns=8, rows=8, height=1, stiffness=1500, bounce=0.5):
        """A soft block that falls on the floor.

        Parameters
        ----------
        columns, rows : int, optional
            How many bodies it has each way, 0.25 m apart.
        height : number, optional
            How high above the floor it starts, in m.
        stiffness : number, optional
            Of its springs, in N/m.
        bounce : number, optional
            Of the floor.
        """
        if not all(isinstance(v, int) and 2 <= v <= 60 for v in (columns, rows)):
            raise ValueError("columns and rows must be whole numbers from 2 to 60")
        high, turn = _number(height, "m", "the height", low=0), 0.3
        c, s = floats.cos(turn), floats.sin(turn)
        flat = [(i * 0.25, j * 0.25) for j in range(rows) for i in range(columns)]
        joined = [(j * columns + i, (j + b) * columns + i + a) for j in range(rows) for i in range(columns)
                  for a, b in ((1, 0), (0, 1), (1, 1), (-1, 1)) if 0 <= i + a < columns and j + b < rows]
        return cls([(c * x - s * y, s * x + c * y + high) for x, y in flat], joined, masses=0.1, stiffness=stiffness, damping=0.004,
                   gravity=9.80665, floor=0, bounce=bounce)


def _which(k, n):
    if isinstance(k, bool) or not isinstance(k, int) or not 0 <= k < n:
        raise ValueError(f"there is no body {k!r}, only 0 to {n - 1}")
    return k
