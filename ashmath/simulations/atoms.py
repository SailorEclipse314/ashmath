"""Atoms that attract each other: crystals, liquids and gases, and how one becomes the other."""

from array import array

from ..core import float_functions as floats
from ..core.randomness import Random
from ..plotting.plot import Plot
from . import kernels
from .collisions import _box_lines
from .engine import _number, _places, Simulation
from .gases import _scattered, _thermal
from .showing import _BodiesLayer, _LinesLayer

__all__ = ["AtomSimulation"]

_NEAR = {2: 1.115, 3: 1.095}         # how far apart neighbors are in a cold crystal
_SHOWN = {                           # label, colors, from where to where
    "energy": ("energy of each atom", "viridis", {2: (-6, 0), 3: (-12, 0)}),
    "order": ("order around each atom", "viridis", {2: (0, 1), 3: (0, 1)}),
    "direction": ("direction of the crystal in degrees", "soft", {2: (-30, 30)}),
    "speed": ("speed of each atom", "plasma", {2: (0, 2), 3: (0, 2)}),
}


class AtomSimulation(Simulation):
    """Atoms like those of argon. They attract each other when they are near, and push each other away when they are too close. When it's
    cold they are a crystal, then a liquid, and when it's hot a gas.

    Parameters
    ----------
    n : int or list, optional
        How many atoms, or a list of places, one for each.
    temperature : number, optional
        At the start. In a plane, crystals melt at about 0.4.
    around : number, optional
        The temperature around them, which they slowly take on. Without this it's the same as at the start. It has a slider, "temperature".
    bath : number, optional
        How fast they take it on. With 0 they are alone, and keep their energy.
    start : str, optional
        "crystal", or "scattered" anywhere in the box.
    dimensions : int, optional
        2 or 3.
    box : list, optional
        From where to where the walls are, each way: [(0, 40), (0, 40)].
    velocities : list, optional
        One for each atom. Then the temperature isn't used for the start.
    gravity : number, optional
        Downward. It has a slider.
    show : str, optional
        What the colors mean: "energy", "order", "direction" of the crystal (only in a plane), or "speed".
    seed : int, optional
        Another one gives other speeds and places.
    pace : number, optional
        How much time passes in the simulation for each second that you watch.

    Raises
    ------
    ValueError
        If the atoms don't fit into the box, or a word isn't known.

    See Also
    --------
    GasSimulation : Balls that only bounce, for gases.
    SolidSimulation : Solids that bend and break.
    Simulation : What all simulations can do, such as run, show, chart and record.

    Notes
    -----
    Two atoms at a distance r have the Lennard-Jones energy 4*(1/r**12 - 1/r**6), changed a little so that it ends smoothly at r = 2.5. All
    numbers have no units: the mass, the size and the energy that holds two atoms together are 1. For argon a length of 1 is 0.34 nm, a
    temperature of 1 is 120 K, and a time of 1 is 2.2 ps.

    The bath multiplies all speeds by a number close to 1 in each step (Berendsen's method). With ``bath=0`` the energy stays the same.

    ``chart`` knows "temperature", "energy", "kinetic energy", "potential energy" and "order". Drag an atom with the mouse to shoot it into
    the others.

    AtomSimulation.melting, freezing, droplets and collision make some to start with.

    Examples
    --------
    A crystal stays one when it's cold, and melts when it's hot:

    >>> cold, hot = AtomSimulation(150, 0.1), AtomSimulation(150, 0.1, around=0.6)
    >>> cold.run(20).order() > 0.7, hot.run(20).order() < 0.5
    (True, True)
    """

    _measures = {"temperature": "measured_temperature", "energy": "energy", "kinetic energy": "kinetic_energy",
                 "potential energy": "potential_energy", "order": "order"}
    _kept = ("_state",)

    def __init__(self, n=400, temperature=0.2, around=None, bath=0.5, start="crystal", dimensions=2, box=None, velocities=None, gravity=0,
                 show="energy", seed=1, pace=3):
        given = None
        if not isinstance(n, int):
            n = list(n)
            given, dimensions = _places(n, "", "the places")
            n = len(n)
        if isinstance(n, bool) or not 1 <= n <= 50000:
            raise ValueError("n must be a whole number from 1 to 50000, or a list of places")
        if dimensions not in (2, 3):
            raise ValueError("there must be 2 or 3 dimensions")
        if start not in ("crystal", "scattered"):
            raise ValueError(f'start must be "crystal" or "scattered", not {start!r}')
        if show not in _SHOWN or dimensions not in _SHOWN[show][2]:
            raise ValueError(f"show must be one of {', '.join(k for k in _SHOWN if dimensions in _SHOWN[k][2])}, not {show!r}")
        self._dimensions, self._what, rng = dimensions, show, Random(seed)
        warm, g = _number(temperature, "", "the temperature", low=0), _number(gravity, "", "gravity")
        if box is None:
            side = max(8, floats.ceil(1.6 * (1.1 * n) ** (1 / dimensions)))
            low = 0 if given is None else floats.floor(min(given)) - 2
            box = [(low, max([low + side] + [floats.ceil(v) + 2 for v in given or ()]))] * dimensions
        sides = [tuple(_number(v, "", "a side of the box") for v in side) for side in box]
        if len(sides) != dimensions or any(len(s) != 2 or not s[1] - s[0] > 1 for s in sides):
            raise ValueError(f"the box needs {dimensions} sides, each from a lower to a higher number and longer than 1")
        self._box = array("d", [v for side in sides for v in side])
        if given is None and start == "scattered":
            inner = [[(a + 0.1, b - 0.1) for a, b in sides]]
            try:
                places = _scattered(rng, [0] * n, [0.48], inner, [0.0])
            except ValueError:                    # closer together than they like to be
                places = _scattered(rng, [0] * n, [0.42], inner, [0.0])
            given = array("d", [v for p in places for v in p])
        elif given is None:
            given = array("d", [v for p in _crystal(n, sides, g > 0) for v in p])
        if any(not a + 0.499 <= v <= b - 0.499 for k, v in enumerate(given) for a, b in [sides[k % dimensions]]):
            raise ValueError("the atoms don't fit into the box: each needs 0.5 to the walls")
        speeds = array("d", [v for p in _thermal(rng, n, dimensions, warm, 1) for v in p]) if velocities is None else \
            _places(velocities, "", "velocities", n, dimensions)[0]
        self._state, self._bath = given + speeds, _number(bath, "", "the bath", low=0)
        if self._bath:
            goal = warm if around is None else _number(around, "", "the temperature around", low=0)
            self._slider("temperature", goal, 0, max(1.5, 2 * goal))
        self._slider("gravity", g, min(0, 2 * g), max(0.2, 2 * g))
        self._begin(pace)

    # ---- the motion ----

    def _advance(self, duration, budget=0):
        held, d, half = -1, self._dimensions, len(self._state) // 2
        if self._held is not None:
            held, place = self._held
            way = [min(max(v, a + 0.5), b - 0.5) - x for v, x, a, b in
                   zip(place, self._state[held * d:held * d + d], self._box[::2], self._box[1::2])]
            f = min(1 / duration, 6 / (floats.hypot(*way) or 1e-9))         # not so fast that it breaks into another atom
            self._state[half + held * d:half + held * d + d] = array("d", [f * v for v in way])
        done, state = kernels.run_atoms(self._state.tobytes(), d, self._box.tobytes(), float(self.gravity),
                                        float(self.temperature) if self._bath else 0.0,
                                        self._bath, held, duration, 0.005, budget)
        self._state = kernels._numbers(state)
        return done

    def _throw(self, which, speed):
        d, slower = self._dimensions, min(1.0, 6 / (floats.hypot(*speed) or 1.0))
        start = len(self._state) // 2 + which * d
        self._state[start:start + d] = array("d", [slower * v for v in speed])

    # ---- how it is now ----

    def _rows(self, numbers):
        d = self._dimensions
        return [tuple(numbers[k:k + d]) for k in range(0, len(numbers), d)]

    @property
    def positions(self):
        """The places now, as a list of tuples of floats."""
        return self._rows(self._state[:len(self._state) // 2])

    @property
    def velocities(self):
        """The velocities now."""
        return self._rows(self._state[len(self._state) // 2:])

    def _around(self):
        return kernels._numbers(kernels.atoms_around(self._state.tobytes(), self._dimensions))

    def measured_temperature(self):
        """The temperature now, from how fast the atoms are. ``temperature`` is that around them, which the slider changes."""
        v = self._state[len(self._state) // 2:]
        return sum(a * a for a in v) / len(v)

    def kinetic_energy(self):
        """The energy of the motion now."""
        return sum(a * a for a in self._state[len(self._state) // 2:]) / 2

    def potential_energy(self):
        """The energy between the atoms now, and that of the height. It is below 0 when they hold together."""
        d, half = self._dimensions, len(self._state) // 2
        return sum(self._around()[::4]) + self.gravity * sum(self._state[d - 1:half:d])

    def energy(self):
        """The sum of both. It stays the same with ``bath=0``."""
        return self.kinetic_energy() + self.potential_energy()

    def neighbors(self):
        """How many others are next to each atom now, closer than 1.5: 6 inside of a flat crystal, and 12 in space."""
        return [int(v) for v in self._around()[1::4]]

    def _orders(self):
        around = self._around()
        if self._dimensions == 3:
            return [min(1.0, v / 12) for v in around[1::4]]
        return [floats.hypot(a, b) / max(6.0, count) for count, a, b in zip(around[1::4], around[2::4], around[3::4])]

    def order(self):
        """How much it is like a crystal now, from 0 to 1, as the average of all atoms.

        For each atom in a plane this is how well the directions to its neighbors fit a hexagon. In space it is the number of neighbors over 12,
        which doesn't tell a crystal from a liquid as clearly. Atoms at the edge have less.
        """
        orders = self._orders()
        return sum(orders) / len(orders)

    # ---- showing ----

    def _text(self):
        n = len(self._state) // 2 // self._dimensions
        return f"{n} atom{'' if n == 1 else 's'} with temperature {self.measured_temperature():.2g}"

    def _values(self):
        d = self._dimensions
        if self._what == "speed":
            return [floats.hypot(*v) for v in self.velocities]
        if self._what == "order":
            return self._orders()
        around = self._around()
        if self._what == "energy":
            return [2 * v for v in around[::4]]         # each pair counts for both
        return [floats.degrees(floats.atan2(b, a)) / 6 for a, b in zip(around[2::4], around[3::4])]

    def _new_plot(self):
        ends = [tuple(self._box[2 * k:2 * k + 2]) for k in range(self._dimensions)]
        room = 0.04 * max(b - a for a, b in ends)
        return Plot(self._dimensions, *[(a - room, b + room) for a, b in ends], equal=True, grid=False)

    def _layers(self, plot):
        d, (label, colors, limits) = self._dimensions, _SHOWN[self._what]
        plot._add(_LinesLayer(lambda: {"places": _box_lines(self._box)}, d, plot._changed, {"color": "gray", "width": 2}, "walls"))
        radii = [0.55 if d == 2 else 0.5] * (len(self._state) // 2 // d)
        plot._add(_BodiesLayer(lambda: {"places": self._state[:len(self._state) // 2], "radii": radii, "values": self._values()}, d, plot._changed,
                               {"colors": colors, "limits": limits[d]}, lambda: f"{label} at {self._time_text()}", self._hold))

    # ---- some to start with ----

    @classmethod
    def melting(cls, n=500, dimensions=2, seed=1):
        """A crystal that slowly gets hot. While it melts, its temperature hardly rises, because the heat goes into pulling the atoms apart.

        Parameters
        ----------
        n : int, optional
            How many atoms.
        dimensions : int, optional
            2 or 3.
        seed : int, optional
            Another one gives other speeds.
        """
        return cls(n, 0.1, around=0.7, bath=0.02, dimensions=dimensions, show="order", seed=seed, pace=6).chart("temperature", "order")

    @classmethod
    def freezing(cls, n=900, seed=1):
        """A hot liquid that cools down fast. It becomes many small crystals, and the colors show which way each is turned.

        Parameters
        ----------
        n : int, optional
            How many atoms.
        seed : int, optional
            Another one gives other places and speeds.
        """
        side = floats.ceil(1.13 * floats.sqrt(n))
        return cls(n, 0.8, around=0.1, bath=0.1, start="scattered", box=[(0, side), (0, side)], show="direction", seed=seed, pace=6)

    @classmethod
    def droplets(cls, n=400, dimensions=2, seed=1):
        """A cold gas that condenses: atoms that meet stay together, and the drops grow.

        Parameters
        ----------
        n : int, optional
            How many atoms.
        dimensions : int, optional
            2 or 3.
        seed : int, optional
            Another one gives other places and speeds.
        """
        side = floats.ceil((5 * n) ** (1 / dimensions)) if dimensions in (2, 3) else 1
        return cls(n, 0.4, start="scattered", dimensions=dimensions, box=[(0, side)] * dimensions, seed=seed, pace=8)

    @classmethod
    def collision(cls, speed=0.7):
        """Two crystals, turned in different ways, that fly into each other and become one, with a border where they met.

        Parameters
        ----------
        speed : number, optional
            Of each one.
        """
        speed = _number(speed, "", "the speed")
        flat = _crystal(169, [(-12, 12), (-12, 12)], False)
        places, speeds = [], []
        for x0, turn, way in ((12, 0.0, 1), (32, 0.45, -1)):
            c, s = floats.cos(turn), floats.sin(turn)
            places += [(x0 + c * x - s * y, 16 + 2 * way + s * x + c * y) for x, y in flat]
            speeds += [(way * speed, 0)] * len(flat)
        return cls(places, velocities=speeds, bath=0, box=[(0, 44), (0, 32)], show="direction", pace=3)


def _crystal(n, sides, below):
    """Places for n atoms in a cold crystal in the middle of a box, or at its bottom: triangles in a plane, and layers of them in space."""
    d = len(sides)
    a = _NEAR[d]
    up = a * floats.sqrt(0.75)
    most, found = floats.ceil(1.2 * n ** (1 / d)) + 2, []
    middle = [(p + q) / 2 for p, q in sides]
    for j in range(-most, most + 1):
        for i in range(-most, most + 1):
            x, y = a * (i + j % 2 / 2), up * j
            if d == 2:
                found.append((x, y))
            else:                             # each layer lies in the gaps of the one before
                found += [(x + a / 2 * (k % 3), y + up / 3 * (k % 3), k * a * floats.sqrt(2 / 3)) for k in range(-most, most + 1)]
    if below:                                 # a heap: the lowest ones first
        floor = sides[-1][0] + 0.55
        lowest = min(p[-1] for p in found)
        found = [(*[v + m for v, m in zip(p, middle[:-1])], p[-1] - lowest + floor) for p in found]
        found = [p for p in found if all(s + 0.5 <= v <= t - 0.5 for v, (s, t) in zip(p, sides))]
        found.sort(key=lambda p: (round(p[-1], 6), *p))
    else:                                     # a ball or a disk: the inner ones first
        found.sort(key=lambda p: (round(sum(v * v for v in p), 6), p))
        found = [tuple(v + m for v, m in zip(p, middle)) for p in found[:n]]
    if len(found) < n:
        raise ValueError("the atoms don't fit into the box")
    return found[:n]
