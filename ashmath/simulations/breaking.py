"""Solids that bend, stay bent, and crack."""

from array import array

from ..core import float_functions as floats
from ..core.num import Num
from ..plotting.plot import Plot
from . import kernels
from .engine import _number, _place, Simulation
from .inputs import remembered
from .showing import _BodiesLayer, _LinesLayer

__all__ = ["SolidSimulation"]

# stiffness in Pa, density in kg/m^3, and how far it stretches until it stays longer and until it breaks
_MATERIALS = {
    "jelly": (1e5, 1000, None, None), "rubber": (2e6, 1100, None, 4), "clay": (2e6, 1800, 0.01, 0.6), "steel": (2.0e11, 7850, 0.0013, 0.25),
    "aluminum": (7.0e10, 2700, 0.004, 0.12), "copper": (1.2e11, 8960, 0.0006, 0.4), "glass": (7.0e10, 2500, None, 0.0007),
    "concrete": (3.0e10, 2400, None, 0.0001), "ice": (9.0e9, 917, None, 0.0002), "wood": (1.1e10, 600, None, 0.008),
}
_NEVER = 1e300


class SolidSimulation(Simulation):
    """A flat piece of a material that you can pull, bend, drop and break. Colors show the stress inside.

    Parameters
    ----------
    shape : list or function, optional
        A block from where to where, like [(0, 4), (0, 1)] in m, or a function that is True inside, like
        lambda x, y: x**2 + y**2 < 1. That one needs a size.
    size : list, optional
        From where to where to look for the shape: [(-1, 1), (-1, 1)].
    material : str, optional
        "jelly", "rubber", "clay", "steel", "aluminum", "copper", "glass", "concrete", "ice" or "wood". It gives the next four, as
        far as you leave them out.
    stiffness : number or str, optional
        Young's modulus, in Pa.
    density : number or str, optional
        In kg/m^3.
    yields : number, optional
        How far it stretches until it stays longer: 0.01 is one percent.
    breaks : number, optional
        How far it stretches until it breaks.
    points : int, optional
        How many points the longer side gets. More of them are more exact, and slower.
    fixed : function, optional
        Where it's held: lambda x, y: x < 0.1.
    pulled : list, optional
        Where it's pulled and how fast, in m/s: [(lambda x, y: x > 3.9, (0.1, 0))]. A slider changes how much.
    velocity : list, optional
        How fast all of it moves at the start.
    gravity : number, str or Quantity, optional
        In m/s^2. It has a slider.
    floor : number, optional
        The height of a floor.
    friction : number, optional
        Of the floor.
    damping : number, optional
        How soon it stops to tremble: 0 for never.
    drag : number, optional
        The part of the speed that the air takes in a second. It has a slider.
    exaggerate : number, optional
        Show it bent this many times more than it is. Steel, for example, bends too little to see it.
    pace : number or str, optional
        How much time passes in the simulation for each second that you watch. Otherwise it follows from the time that sound takes to
        run through.

    Raises
    ------
    ValueError
        If there is nothing inside the shape, or the material isn't known.

    See Also
    --------
    Beam, Stress : Beams and stresses with every digit.
    ClothSimulation, AtomSimulation : Cloth, and what solids are made of.
    SpringSimulation : Bodies joined by springs of your own.
    Simulation : What all simulations can do, such as run, show, chart and record.

    Notes
    -----
    The solid is a net of triangles with a bond on each side. With the right stiffness of the bonds, it acts like a thin sheet with this Young's
    modulus and with Poisson's ratio 1/3, which is about that of many metals. It is 1 m thick, so forces are in N for each meter.

    A bond that stretches more than ``yields`` keeps a part of that. One that stretches more than ``breaks`` is gone. This makes cracks, which grow
    from where the stress is highest, such as the end of a cut. How far apart the points are matters for when it breaks.

    Red parts are pulled, and blue ones pressed together. Drag the solid with the mouse. ``chart`` knows "energy", "kinetic energy",
    "highest stress", "force", which is that of what is fixed, and "broken", the number of broken bonds.

    SolidSimulation.beam, crack, shatter, crumple and necking make some to start with.

    Examples
    --------
    A strip of rubber that is held on the left. After the right end was pulled by 5%, its stress is 5% of its stiffness:

    >>> s = SolidSimulation([(0, 1), (0, 0.2)], material="rubber", points=20, drag=20, fixed=lambda x, y: x < 0.01,
    ...                     pulled=[(lambda x, y: x > 0.99, (0.05, 0))])
    >>> s.run(1)
    <SolidSimulation: 135 points, 0 broken bonds at t = 1000 ms>
    >>> round(s.force() / 0.2 / 2e6, 2)
    0.05
    """

    _measures = {"energy": "energy", "kinetic energy": "kinetic_energy", "highest stress": "_highest", "force": "force", "broken": "broken"}
    _kept = ("_state", "_bonds")

    def __init__(self, shape=((0, 4), (0, 1)), size=None, material="jelly", stiffness=None, density=None, yields=None, breaks=None, points=60,
                 fixed=None, pulled=(), velocity=(0, 0), gravity=0, floor=None, friction=0.4, damping=0.3, drag=0, exaggerate=1, pace=None):
        if material not in _MATERIALS:
            raise ValueError(f"the material must be one of {', '.join(_MATERIALS)}, not {material!r}")
        usual = _MATERIALS[material]
        self._density = _number(usual[1] if density is None else density, "kg/m^3", "the density", above=0)
        stiffness = _number(usual[0] if stiffness is None else stiffness, "Pa", "the stiffness", above=0)
        self._yields = _NEVER if (yields or usual[2]) is None else _number(yields or usual[2], "", "yields", above=0)
        self._breaks = _NEVER if (breaks or usual[3]) is None else _number(breaks or usual[3], "", "breaks", above=0)
        if not isinstance(points, int) or not 3 <= points <= 400:
            raise ValueError("points must be a whole number from 3 to 400")
        if callable(shape) and size is None:
            raise ValueError("a shape that is a function needs a size, like [(-1, 1), (-1, 1)]")
        self._size = [_place(side, "m", "a side", 2) for side in (size if callable(shape) else shape)]
        if len(self._size) != 2 or not all(a < b for a, b in self._size):
            raise ValueError("there must be two sides, each from a lower to a higher number")
        places, self._bonds, areas = _net(shape if callable(shape) else None, self._size, points)
        self._spacing, n = self._bonds[2], len(places)
        self._bonds[4::5] = array("d", [k * stiffness for k in self._bonds[4::5]])
        self._stiffness = stiffness
        self._masses = array("d", [a * self._density for a in areas])
        self._held_by = array("d", [1.0 if fixed is not None and _true(fixed, p) else 0.0 for p in places])
        if fixed is not None and not any(self._held_by):
            raise ValueError("there is nothing where it's fixed")
        self._pulls = [([k for k, p in enumerate(places) if _true(where, p)], _place(speed, "m/s", "a speed", 2)) for where, speed in pulled]
        for own, _ in self._pulls:
            if not own:
                raise ValueError("there is nothing where it's pulled")
            for k in own:
                self._held_by[k] = 1.0
        speed = _place(velocity, "m/s", "the velocity", 2)
        self._state = array("d", [v for p in places for v in p] + [0.0 if self._held_by[k // 2] else speed[k % 2] for k in range(2 * n)])
        self._first = self._state[:2 * n]
        self._floor, self._friction = None if floor is None else _number(floor, "m", "the floor"), _number(friction, "", "friction", low=0)
        self._more = _number(exaggerate, "", "exaggerate", above=0)
        sound = floats.sqrt(stiffness / self._density)
        self._damping = _number(damping, "", "damping", low=0) * self._spacing / sound
        self._loose = min(self._yields, self._breaks) < _NEVER or _pieces(n, self._bonds) > 1     # can parts touch each other?
        g, drag = _number(gravity, "m/s^2", "gravity"), _number(drag, "1/s", "drag", low=0)
        self._slider("gravity", g, min(0, 2 * g), max(20, 2 * g))
        if self._pulls:
            self._slider("pull", 1, -2, 4)
        if pace is None:
            pace = min(1.0, float(f"{3 * max(b - a for a, b in self._size) / sound:.1g}"))
        self._slider("drag", drag, 0, max(2 / _number(pace, "s", "the pace", above=0), 2 * drag))
        self._begin(pace)

    # ---- the motion ----

    def _given(self, fixed=None):
        numbers = (self._damping, self._yields, self._breaks, float(self.gravity), float(self.drag), -_NEVER if self._floor is None else self._floor,
                   self._friction, self._spacing, 0.866 * self._stiffness, int(self._loose))
        return self._masses.tobytes(), (fixed or self._held_by).tobytes(), self._bonds.tobytes(), numbers

    def _advance(self, duration, budget=0):
        n, fixed = len(self._masses), self._held_by
        speeds = self._state[2 * n:]
        for k in range(n):
            if fixed[k]:
                speeds[2 * k] = speeds[2 * k + 1] = 0.0
        for own, speed in self._pulls:
            for k in own:
                speeds[2 * k], speeds[2 * k + 1] = (v * self.pull for v in speed)
        if self._held is not None:
            which, place = self._held
            if self._hand_on is None:             # what is close to the mouse goes with it
                x, y = self._state[2 * which:2 * which + 2]
                self._hand_on = [k for k in range(n) if floats.hypot(self._state[2 * k] - x, self._state[2 * k + 1] - y) < 2.1 * self._spacing]
            fixed = array("d", fixed)
            now, most = self._shown_place(which), 0.2 * floats.sqrt(self._stiffness / self._density)
            speed = [(a - b) / self._more / max(duration, self._pace / 60) for a, b in zip(place, now)]
            slower = min(1.0, most / (floats.hypot(*speed) or 1.0))
            for k in self._hand_on:
                fixed[k] = 1.0
                speeds[2 * k], speeds[2 * k + 1] = (v * slower for v in speed)
        else:
            self._hand_on = None
        self._state[2 * n:] = speeds
        done, state, bonds = kernels.run_solid(self._state.tobytes(), self._given(fixed), duration, 0.5, budget)
        self._state, self._bonds = kernels._numbers(state), kernels._numbers(bonds)
        return done

    _hand_on = None

    @remembered
    def cut(self, start, end):
        """Cut through it along a line. Cracks begin at the ends of cuts.

        Parameters
        ----------
        start, end : tuple
            From where to where.

        Returns
        -------
        SolidSimulation
            This one. ``start_again`` keeps cuts that were made at t = 0.
        """
        a, b = _place(start, "m", "the start", 2), _place(end, "m", "the end", 2)
        x = self._state

        def side(p, q, r):
            return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
        for k in range(0, len(self._bonds), 5):
            p, q = (x[2 * int(i):2 * int(i) + 2] for i in self._bonds[k:k + 2])
            if (side(a, b, p) < 0) != (side(a, b, q) < 0) and side(p, q, a) * side(p, q, b) <= 0:
                self._bonds[k + 4] = 0.0
        self._loose = True
        if self.time == 0:
            self._saved = self._copy()
        self._touched()
        return self

    # ---- how it is now ----

    @property
    def positions(self):
        """The places of all points now, as a list of tuples of floats in m."""
        return [tuple(self._state[k:k + 2]) for k in range(0, 2 * len(self._masses), 2)]

    @property
    def velocities(self):
        """The velocities of all points now, in m/s."""
        return [tuple(self._state[k:k + 2]) for k in range(2 * len(self._masses), len(self._state), 2)]

    @property
    def stress(self):
        """The stress at each point now, in Pa: the strongest pull in any direction, or below 0, if pushes are stronger."""
        return list(self._stresses())

    def _stresses(self):
        return kernels._numbers(kernels.solid_stress(self._state.tobytes(), self._given(), self._density))

    def _highest(self):
        return max(self._stresses())

    def kinetic_energy(self):
        """The energy of the motion now, in J."""
        v = self._state[2 * len(self._masses):]
        return sum(m * (v[2 * k] ** 2 + v[2 * k + 1] ** 2) for k, m in enumerate(self._masses)) / 2

    def energy(self):
        """That and the energy of the bonds and of the height, in J. Without damping, drag, a floor and pulls it stays the same until something
        bends for good or breaks."""
        x, total = self._state, self.kinetic_energy()
        for i, j, rest, _, k in self._each_bond():
            if k:
                total += k * (floats.hypot(x[2 * i] - x[2 * j], x[2 * i + 1] - x[2 * j + 1]) - rest) ** 2 / 2
        return total + self.gravity * sum(m * x[2 * k + 1] for k, m in enumerate(self._masses))

    def _each_bond(self):
        b = self._bonds
        return ((int(b[k]), int(b[k + 1]), b[k + 2], b[k + 3], b[k + 4]) for k in range(0, len(b), 5))

    def force(self):
        """How strongly the solid pulls at what is fixed now, in N: at the points of ``fixed``, or without those, of the first of ``pulled``."""
        x, moved = self._state, {k for own, _ in self._pulls for k in own}
        mine = {k for k, f in enumerate(self._held_by) if f and k not in moved} or set(self._pulls[0][0] if self._pulls else ())
        total = [0.0, 0.0]
        for i, j, rest, _, k in self._each_bond():
            if k and (i in mine) != (j in mine):
                way = [x[2 * j + d] - x[2 * i + d] for d in (0, 1)]
                a = k * (1 - rest / floats.hypot(*way)) * (1 if i in mine else -1)
                total = [t + a * w for t, w in zip(total, way)]
        return floats.hypot(*total)

    def broken(self):
        """How many bonds are broken or cut now."""
        return sum(1 for k in self._bonds[4::5] if not k)

    def pieces(self):
        """In how many pieces it is now."""
        return _pieces(len(self._masses), self._bonds)

    # ---- showing ----

    def _unit(self):
        return next(((s, u) for s, u in ((1.0, "s"), (1e-3, "ms"), (1e-6, "us")) if self._pace > 0.0999 * s), (1e-6, "us"))

    def _text(self):
        b = self.broken()
        return f"{len(self._masses)} points, {b} broken bond{'' if b == 1 else 's'}"

    def _shown_place(self, k):
        return [a + self._more * (b - a) for a, b in zip(self._first[2 * k:2 * k + 2], self._state[2 * k:2 * k + 2])]

    def _shown(self):
        if self._more == 1:
            return self._state[:len(self._first)]
        return array("d", [a + self._more * (b - a) for a, b in zip(self._first, self._state)])

    _view = None

    def _new_plot(self):
        wide = max(b - a for a, b in self._size)
        ranges = self._view or [(a - 0.3 * wide, b + 0.3 * wide) for a, b in self._size]
        if self._floor is not None and self._view is None:
            ranges[1] = (self._floor - 0.05 * wide, ranges[1][1])
        return Plot(2, *ranges, equal=True, grid=False)

    def _layers(self, plot):
        if self._floor is not None:
            plot._add(_LinesLayer(lambda: {"places": array("d", [-1e9, self._floor, 1e9, self._floor])}, 2, plot._changed,
                                  {"color": "gray", "width": 2}, "the floor"))
        radii = [0.58 * self._spacing] * len(self._masses)
        limit = self._stiffness * (min(self._breaks * 0.7, 2 * self._yields) if min(self._breaks, self._yields) < _NEVER else 0.03)
        plot._add(_BodiesLayer(lambda: {"places": self._shown(), "radii": radii, "values": self._stresses()}, 2, plot._changed,
                               {"size": 2, "colors": "coolwarm", "limits": (-limit, limit)}, lambda: f"stress in Pa at {self._time_text()}", self._hold))

    # ---- some to start with ----

    @classmethod
    def beam(cls, length=4, height=0.5, stiffness=2e7, points=60):
        """A beam that is held at its left end. Its own weight bends it: the top is pulled, and the bottom pressed together.

        Parameters
        ----------
        length, height : number, optional
            In m.
        stiffness : number, optional
            Young's modulus, in Pa.
        points : int, optional
            As for SolidSimulation.
        """
        length = _number(length, "m", "the length", above=0)
        made = cls([(0, length), (0, height)], stiffness=stiffness, points=points, gravity=9.80665, drag=0.4, pace=1,
                   fixed=lambda x, y: x < 1.2 * length / points)
        made._view = [(-0.1 * length, 1.15 * length), (-0.5 * length, 0.3 * length)]
        return made

    @classmethod
    def crack(cls, points=90):
        """A brittle plate with a small cut, which is pulled up and down. The stress is highest at the end of the cut, so a crack starts there.

        Parameters
        ----------
        points : int, optional
            As for SolidSimulation.
        """
        room = 2.5 / points
        made = cls([(0, 3), (0, 2)], stiffness=1e5, breaks=0.06, points=points, drag=0.5, pace=0.3,
                   pulled=[(lambda x, y: y > 2 - room, (0, 0.05)), (lambda x, y: y < room, (0, -0.05))])
        made._view = [(-0.4, 3.4), (-0.4, 2.4)]
        return made.cut((-1, 1), (0.6, 1)).chart("highest stress")

    @classmethod
    def shatter(cls, speed=6, points=45):
        """A disk that falls on the floor and breaks into pieces.

        Parameters
        ----------
        speed : number, optional
            How fast it falls at the start, in m/s.
        points : int, optional
            As for SolidSimulation.
        """
        made = cls(lambda x, y: x * x + (y - 1.3) ** 2 < 1, [(-1, 1), (0.3, 2.3)], stiffness=5e6, breaks=0.04, points=points, gravity=9.80665,
                   floor=0, velocity=(0, -_number(speed, "m/s", "the speed")), damping=0.1, pace=0.3)
        made._view = [(-3.2, 3.2), (-0.2, 3)]
        return made

    @classmethod
    def crumple(cls, speed=9, points=60):
        """A ring of soft metal that hits the floor. It stays out of shape.

        Parameters
        ----------
        speed : number, optional
            How fast it falls at the start, in m/s.
        points : int, optional
            As for SolidSimulation.
        """
        made = cls(lambda x, y: 0.66 < x * x + (y - 1.2) ** 2 < 1, [(-1, 1), (0.2, 2.2)], stiffness=1.5e7, yields=0.01, breaks=1, points=points,
                   gravity=9.80665, floor=0, velocity=(0, -_number(speed, "m/s", "the speed")), pace=0.3)
        made._view = [(-2.4, 2.4), (-0.2, 2.6)]
        return made

    @classmethod
    def necking(cls, points=80):
        """A metal bar that is pulled until it breaks. First it only stretches, then it stays longer and gets thin in one place.

        Parameters
        ----------
        points : int, optional
            As for SolidSimulation.
        """
        def bar(x, y):
            return abs(y) < 0.3 + 0.25 * max(0.0, abs(x) - 1.4) ** 0.5
        made = cls(bar, [(-2, 2), (-0.6, 0.6)], stiffness=1e6, yields=0.02, breaks=0.35, points=points, drag=1, pace=0.5,
                   pulled=[(lambda x, y: x > 1.85, (0.12, 0)), (lambda x, y: x < -1.85, (-0.12, 0))])
        made._view = [(-3, 3), (-1.5, 1.5)]
        return made.chart("force")


def _true(where, place):
    found = where(*place)
    return bool(found) if not isinstance(found, Num) else found != 0


def _net(inside, size, points):
    """(places, bonds as rows of 5 for a stiffness of 1, the area of each point): equal triangles that fill a block or a shape."""
    (x0, x1), (y0, y1) = size
    up = floats.sqrt(0.75)
    rows = max(1, round((y1 - y0) / (max(x1 - x0, y1 - y0) / points * up)))
    step = (y1 - y0) / rows / up              # so that the height is right
    columns = max(1, floats.ceil((x1 - x0) / step - 1e-9))
    left = (x0 + x1 - columns * step) / 2
    number, places, areas, bonds = {}, [], [], {}
    area = step * step * up / 2
    for j in range(rows):
        for i in range(columns + 1):
            k = i + j % 2                     # each second row is moved by a half
            for face in (((i, j), (i + 1, j), (k, j + 1)), ((i, j), (k, j + 1), (k - 1, j + 1))):
                corners = [(left + step * (a + b % 2 / 2), y0 + step * up * b) for a, b in face]
                if any(not 0 <= a <= columns - b % 2 for a, b in face):
                    continue
                if inside is not None and not _true(inside, [sum(c) / 3 for c in zip(*corners)]):
                    continue
                own = []
                for key, corner in zip(face, corners):
                    if key not in number:
                        number[key] = len(places)
                        places.append(corner)
                        areas.append(0.0)
                    own.append(number[key])
                    areas[number[key]] += area / 3
                for a, b in zip(own, own[1:] + own[:1]):
                    pair = min(a, b), max(a, b)
                    bonds[pair] = bonds.get(pair, 0) + up / 2        # from each triangle beside it
    if not places:
        raise ValueError("there is nothing inside this shape")
    return places, array("d", [v for (a, b), k in sorted(bonds.items()) for v in (a, b, step, step, k)]), areas


def _pieces(n, bonds):
    up = list(range(n))

    def of(k):
        while up[k] != k:
            up[k] = up[up[k]]
            k = up[k]
        return k
    for k in range(0, len(bonds), 5):
        if bonds[k + 4]:
            up[of(int(bonds[k]))] = of(int(bonds[k + 1]))
    return sum(up[k] == k for k in range(n))
