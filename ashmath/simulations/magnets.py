"""Magnets that pull, push and turn each other."""

from array import array

from ..core import float_functions as floats
from ..core.randomness import Random
from ..plotting.plot import Plot
from . import kernels
from .collisions import _box_lines
from .engine import _each, _number, _place, _places, Simulation
from .showing import _BodiesLayer, _LinesLayer

__all__ = ["MagnetSimulation"]

_NAN = float("nan")


class MagnetSimulation(Simulation):
    """Magnets on a table, that pull, push and turn each other, and the field around them.

    Parameters
    ----------
    positions : list
        The middle of each magnet, in a plane.
    angles : list or number, optional
        Where the north pole of each one points, in degrees from the x axis.
    moments : list or number, optional
        How strong each one is.
    radii : list or number, optional
        Half of the length of each one. Two of them can't come much closer than that.
    masses : list or number, optional
        The mass of each one.
    fixed : list, optional
        The numbers of magnets that stay in their place and only turn, counted from 0, or "all".
    field : list, optional
        A field from outside that is the same everywhere, like that of the earth: (0, 0.1). Its strength has a slider.
    strength : number, optional
        Of all forces between the magnets. It has a slider.
    drag : number, optional
        The part of the speed that is lost in a second, also of turning. It has a slider.
    box : list, optional
        The two sides of a box with walls.
    needles : int, optional
        How many small needles show the field along the longer side. 0 for none.
    pace : number, optional
        How much time passes in the simulation for each second that you watch.

    Raises
    ------
    ValueError
        If the lists don't fit together, or two magnets are at the same place.

    See Also
    --------
    field_of_dipole : The field of one small magnet, with every digit.
    ChargeSimulation : Charges in fields.
    IsingModel : What many tiny magnets do when they are warm.
    Simulation : What all simulations can do, such as run, show, chart and record.

    Notes
    -----
    Each magnet acts like a very small one in its middle, with the field strength*moment*(3*cos(angle)*direction - own direction)/distance^3. That
    is right far away from it. Magnets that touch push each other apart. In the pictures the north pole is red.

    A free pair turns until the magnets are in one line, with a north pole beside a south pole. Many of them make chains and rings.

    You can drag magnets in the page. ``chart`` knows "energy", "kinetic energy" and "order": 1 if all point the same way, and
    about 0 if they point anywhere.

    MagnetSimulation.compasses, chain and pair make some to start with.

    Examples
    --------
    A compass that is turned away from north swings around it:

    >>> s = MagnetSimulation([(0, 0)], angles=80, field=(0, 1), drag=0.5, fixed="all")
    >>> s.run(30)
    <MagnetSimulation: 1 magnet at t = 30>
    >>> [round(v) for v in s.angles]
    [90]
    """

    _measures = {"energy": "energy", "kinetic energy": "kinetic_energy", "order": "order"}
    _kept = ("_state",)

    def __init__(self, positions, angles=0, moments=1, radii=0.5, masses=1, fixed=(), field=(0, 0), strength=1, drag=0.3, box=None,
                 needles=30, pace=1):
        places, _ = _places(list(positions), "", "positions", dimensions=2)
        n = len(places) // 2
        turned = _each(angles, n, "deg", "angles")
        self._moments, self._radii = _each(moments, n, "", "moments"), _each(radii, n, "", "radii", above=0)
        self._masses = _each(masses, n, "", "masses", above=0)
        self._turning = array("d", [m * (2 * r) ** 2 / 12 for m, r in zip(self._masses, self._radii)])      # like a rod
        if len({tuple(places[2 * k:2 * k + 2]) for k in range(n)}) < n:
            raise ValueError("two magnets are at the same place")
        self._state = array("d", [v for k in range(n) for v in (places[2 * k], places[2 * k + 1], floats.radians(turned[k]))] + [0.0] * (3 * n))
        self._fixed = array("d", [1.0 if fixed == "all" else 0.0]) * n
        for k in () if fixed == "all" else fixed:
            if not isinstance(k, int) or not 0 <= k < n:
                raise ValueError(f"fixed must be \"all\" or numbers of magnets, from 0 to {n - 1}")
            self._fixed[k] = 1.0
        x, y = _place(field, "", "the field", 2)
        size = floats.hypot(x, y)
        self._field_way = (x / size, y / size) if size else (0.0, 1.0)
        self._box = array("d") if box is None else array("d", [v for side in box for v in _place(side, "", "a side of the box", 2)])
        if box is not None and (len(self._box) != 4 or not (self._box[0] < self._box[1] and self._box[2] < self._box[3])):
            raise ValueError("the box must have 2 sides, each from a lower to a higher number")
        if not isinstance(needles, int) or not 0 <= needles <= 150:
            raise ValueError("needles must be a whole number from 0 to 150")
        self._needles, self._view = needles, None
        strength, drag = _number(strength, "", "strength", low=0), _number(drag, "", "drag", low=0)
        self._slider("strength", strength, 0, max(1, 3 * strength))
        self._slider("outside", size, -max(1, 2 * size), max(1, 2 * size))
        self._slider("drag", drag, 0, max(2, 2 * drag))
        self._begin(pace)

    # ---- the motion ----

    def _given(self, fixed=None):
        numbers = float(self.strength), float(self.drag), self.outside * self._field_way[0], self.outside * self._field_way[1]
        rows = self._moments, self._masses, self._turning, self._radii, self._fixed if fixed is None else fixed
        return *[v.tobytes() for v in rows], numbers, self._box.tobytes()

    def _advance(self, duration, budget=0):
        n, fixed = len(self._moments), self._fixed
        for k in range(n):
            if fixed[k]:
                self._state[3 * (n + k)] = self._state[3 * (n + k) + 1] = 0.0
        if self._held is not None:                # it goes to the mouse, and may turn there
            k, place = self._held
            fixed = array("d", fixed)
            fixed[k] = max(fixed[k], 1.0)
            for i in (0, 1):
                # Not so fast that it jumps over others.
                most = 20 * self._radii[k] / self._pace
                self._state[3 * (n + k) + i] = max(-most, min(most, (place[i] - self._state[3 * k + i]) / duration))
        done, state = kernels.run_magnets(self._state.tobytes(), self._given(fixed), duration, 0.1, budget)
        self._state = kernels._numbers(state)
        return done

    def _throw(self, which, speed):
        n = len(self._moments)
        most = 20 * self._radii[which] / self._pace
        size = floats.hypot(*speed)
        f = 0.0 if self._fixed[which] else min(1.0, most / size) if size else 0.0
        for i in (0, 1):
            self._state[3 * (n + which) + i] = speed[i] * f

    # ---- how it is now ----

    @property
    def positions(self):
        """The middle of each magnet now, as a list of tuples of floats."""
        return [tuple(self._state[3 * k:3 * k + 2]) for k in range(len(self._moments))]

    @property
    def velocities(self):
        """The velocities now."""
        n = len(self._moments)
        return [tuple(self._state[3 * k:3 * k + 2]) for k in range(n, 2 * n)]

    @property
    def angles(self):
        """Where the north poles point now, in degrees from 0 to 360."""
        return [floats.degrees(self._state[3 * k + 2]) % 360 for k in range(len(self._moments))]

    def field(self, x, y):
        """Both parts of the magnetic field at a place now.

        Parameters
        ----------
        x, y : number
            The place.
        """
        place = array("d", [_number(v, "", "the place") for v in (x, y)])
        return tuple(kernels._numbers(kernels.magnets_field(self._state.tobytes(), self._given(), place.tobytes())))

    def kinetic_energy(self):
        """The energy of moving and turning now."""
        n, v = len(self._moments), self._state[3 * len(self._moments):]
        return sum(self._masses[k] * (v[3 * k] ** 2 + v[3 * k + 1] ** 2) + self._turning[k] * v[3 * k + 2] ** 2 for k in range(n)) / 2

    def energy(self):
        """That and the energy of the magnets in each other's fields. Without drag it stays the same."""
        return self.kinetic_energy() + kernels.magnets_energy(self._state.tobytes(), self._given())

    def order(self):
        """How much they point the same way: 1 if all do, and about 0 if they point anywhere."""
        angles = self._state[2:3 * len(self._moments):3]
        return floats.hypot(sum(map(floats.cos, angles)), sum(map(floats.sin, angles))) / len(angles)

    # ---- showing ----

    def _text(self):
        n = len(self._moments)
        return f"{n} magnet{'' if n == 1 else 's'}"

    def _new_plot(self):
        ranges = self._view
        if ranges is None and self._box:
            ranges = [(a - (b - a) * 0.03, b + (b - a) * 0.03) for a, b in zip(self._box[::2], self._box[1::2])]
        if ranges is None:
            places, room = self.positions, 6 * max(self._radii)
            ends = [(min(p[d] for p in places) - room, max(p[d] for p in places) + room) for d in (0, 1)]
            ranges = ends
        return Plot(2, *ranges, equal=True, grid=False)

    def _halves(self, sign):
        """The north (1) or the south (-1) half of each magnet, as lines."""
        row = array("d")
        for k, r in enumerate(self._radii):
            x, y, angle = self._state[3 * k:3 * k + 3]
            sign_ = sign if self._moments[k] >= 0 else -sign
            row.extend((x, y, x + sign_ * 0.8 * r * floats.cos(angle), y + sign_ * 0.8 * r * floats.sin(angle), _NAN, _NAN))
        return row

    def _layers(self, plot):
        if self._needles:
            ranges = plot._ranges
            wide = [b - a for a, b in ranges]
            step = max(wide) / self._needles
            points = array("d", [v for j in range(max(1, round(wide[1] / step))) for i in range(max(1, round(wide[0] / step)))
                                 for v in (ranges[0][0] + (i + 0.5) * step, ranges[1][0] + (j + 0.5) * step)])
            sent = points.tobytes()

            def needles(low, high):
                field, row = kernels._numbers(kernels.magnets_field(self._state.tobytes(), self._given(), sent)), array("d")
                for k in range(0, len(points), 2):
                    size = floats.hypot(field[k], field[k + 1])
                    if size:
                        a, b = field[k] / size * step, field[k + 1] / size * step
                        row.extend((points[k] + low * a, points[k + 1] + low * b, points[k] + high * a, points[k + 1] + high * b, _NAN, _NAN))
                return row or array("d", [_NAN, _NAN])
            for name, low, high, color in (("needles", -0.4, 0.0, "#9aa3ad"), ("their north", 0.0, 0.4, "#e08a80")):
                plot._add(_LinesLayer(lambda low=low, high=high: {"places": needles(low, high)}, 2, plot._changed, {"color": color, "width": 2}, name))
        if self._box:
            walls = _box_lines(self._box)
            plot._add(_LinesLayer(lambda: {"places": walls}, 2, plot._changed, {"color": "gray", "width": 2}, "walls"))
        plot._add(_BodiesLayer(lambda: {"places": array("d", [v for p in self.positions for v in p]), "radii": self._radii}, 2, plot._changed,
                               {"size": 2, "color": "#dfe3e8", "opacity": 0.9}, lambda: f"{self._text()} at {self._time_text()}", self._hold))
        wide = 7 if len(self._moments) <= 30 else 4
        for name, sign, color in (("south", -1, "#2f6fc4"), ("north", 1, "#d03a2b")):
            plot._add(_LinesLayer(lambda sign=sign: {"places": self._halves(sign)}, 2, plot._changed, {"color": color, "width": wide}, name))

    # ---- some to start with ----

    @classmethod
    def compasses(cls, rows=8, seed=1):
        """Many compasses side by side, and a strong magnet to drag past them. Each one also feels the others, so they make groups that
        point the same way.

        Parameters
        ----------
        rows : int, optional
            How many rows of them.
        seed : int, optional
            Another one lets them start in other directions.
        """
        if not isinstance(rows, int) or not 1 <= rows <= 30:
            raise ValueError("rows must be a whole number from 1 to 30")
        rng, n = Random(seed), rows * rows
        places = [(i, j) for j in range(rows) for i in range(rows)]
        made = cls(places + [(rows + 1.5, rows / 2)], [rng.uniform(0, 360) for _ in range(n)] + [180], [0.3] * n + [40], [0.42] * n + [0.8],
                   fixed="all", drag=1, needles=0)
        made._fixed[n] = 2.0                  # it keeps its direction in the hand
        made._view = [(-1, rows + 3), (-1, rows)]
        return made

    @classmethod
    def chain(cls, n=24, seed=1):
        """Loose magnets on a table, that find each other and make chains and rings.

        Parameters
        ----------
        n : int, optional
            How many.
        seed : int, optional
            Another one gives other places.
        """
        if not isinstance(n, int) or not 1 <= n <= 300:
            raise ValueError("n must be a whole number from 1 to 300")
        rng, places, side = Random(seed), [], 2.2 * floats.sqrt(n) + 1
        while len(places) < n:
            p = rng.uniform(0.6, side - 0.6), rng.uniform(0.6, side - 0.6)
            if all(floats.dist(p, q) > 1.15 for q in places):
                places.append(p)
        return cls(places, [rng.uniform(0, 360) for _ in range(n)], 1, 0.5, box=[(0, side), (0, side)], drag=0.6, pace=1.5)

    @classmethod
    def pair(cls):
        """Two magnets beside each other. They turn, and then pull each other together."""
        made = cls([(-1.5, 0), (1.5, 0)], [90, 80], 1, 0.5, drag=0.5, needles=36)
        made._view = [(-4, 4), (-3, 3)]
        return made
