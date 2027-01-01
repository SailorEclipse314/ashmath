"""Charges in electric and magnetic fields."""

import time
from array import array

from ..core import float_functions as floats
from ..core.functions import cos, sqrt
from ..core.num import Num
from ..core.randomness import Random
from ..plotting.drawing import _Function, Drawer
from ..plotting.plot import Plot
from . import kernels
from .collisions import _box_lines
from .engine import _each, _number, _place, _places, Simulation
from .showing import _BodiesLayer, _ColorsLayer, _LinesLayer, _trails

__all__ = ["ChargeSimulation"]

_RED, _BLUE, _GRAY = "#d03a2b", "#2f6fc4", "#888888"


class ChargeSimulation(Simulation):
    """Charges that attract and repel each other, in electric and magnetic fields of your choice.

    Parameters
    ----------
    charges : list or number
        The charge of each body, or one for all.
    positions, velocities : list
        A place and a velocity for each body, in a plane or in space.
    masses : list or number, optional
        The mass of each body, or one for all.
    electric : list or function, optional
        The electric field: (1, 0) if it is the same everywhere, or E(t, x, y), which gives its parts. In space it is E(t, x, y, z).
    magnetic : number, list or function, optional
        The magnetic field. In a plane it is one number, for a field that points out of it, or B(t, x, y). In space it has three parts,
        or is B(t, x, y, z).
    strength : number, optional
        Of the forces between the charges: it is strength*charge1*charge2/distance^2. It has a slider. With SI units it is
        8.98755e9. 0 is for charges that don't feel each other, which is faster.
    softening : number, optional
        Makes the force weaker below about this distance, so that opposite charges can meet.
    drag : number, optional
        The part of the speed that is lost in a second. It has a slider.
    fixed : list, optional
        The numbers of bodies that stay where they are, counted from 0.
    box : list, optional
        The two or three sides of a box. Charges bounce off its walls.
    potential : bool, optional
        Show in a plane, with colors, what potential the charges make together?
    names, colors : list, optional
        One for each body. Otherwise positive charges are red and negative ones blue.
    trail : bool, optional
        Show where they have been?
    pace : number, optional
        How much time passes in the simulation for each second that you watch.

    Raises
    ------
    ValueError
        If the lists don't fit together, or two charges are at the same place.

    See Also
    --------
    field_of_charges : The field of charges that rest, with every digit.
    GravitySimulation : Bodies that only attract each other.
    MagnetSimulation, LightSimulation : Magnets, and waves of light.
    Simulation : What all simulations can do, such as run, show, chart and record.

    Notes
    -----
    The force on a charge is charge*(electric + velocity x magnetic), and the forces between them. The charges are slow here
    compared with light: they make no magnetic fields or waves, and don't get heavier.

    In a magnetic field a charge goes around in a circle, and takes 2*pi*mass/(charge*magnetic) for it, however fast it is. Each step turns
    the velocity exactly, so its speed stays the same.

    You can drag charges in the page. ``chart`` knows "energy", "kinetic energy", "fastest" and "distance": the greatest one from the
    origin. "energy" has the forces between the charges and an electric field that is the same everywhere.

    ChargeSimulation.cyclotron, spectrometer, trap, crystal, bottle and aurora make some to start with.

    Examples
    --------
    A charge in a magnetic field, after half a circle:

    >>> s = ChargeSimulation(1, [(0, 0)], [(1, 0)], magnetic=2)
    >>> s.run(pi()/2)
    <ChargeSimulation: 1 charge at t = 1.571>
    >>> [round(v, 3) + 0 for v in s.positions[0]]
    [0.0, -1.0]

    With an electric field too, it moves to the side, as fast as electric/magnetic:

    >>> s = ChargeSimulation(1, [(0, 0)], [(0, 0)], electric=(0, 1), magnetic=2)
    >>> [round(v, 3) + 0 for v in s.run(10*pi()).positions[0]]
    [15.708, 0.0]
    """

    _measures = {"energy": "energy", "kinetic energy": "kinetic_energy", "fastest": "_fastest", "distance": "_distance"}
    _kept = ("_state",)

    def __init__(self, charges, positions, velocities, masses=1, electric=None, magnetic=None, strength=1, softening=0, drag=0, fixed=(),
                 box=None, potential=False, names=None, colors=None, trail=True, pace=1):
        positions, velocities = list(positions), list(velocities)
        n = len(positions)
        places, d = _places(positions, "", "positions")
        speeds, _ = _places(velocities, "", "velocities", n, d)
        self._dimensions, self._state = d, places + speeds
        self._charges, self._masses = _each(charges, n, "", "charges"), _each(masses, n, "", "masses", above=0)
        self._softening = _number(softening, "", "softening", low=0)
        self._fixed = array("d", [0.0]) * n
        for k in fixed:
            if not isinstance(k, int) or not 0 <= k < n:
                raise ValueError(f"fixed must have numbers of bodies, from 0 to {n - 1}")
            self._fixed[k] = 1.0
        strength = _number(strength, "", "strength")
        acting = [k for k, q in enumerate(self._charges) if q] if strength and not self._softening else []
        if len({tuple(places[k * d:k * d + d]) for k in acting}) < len(acting):
            raise ValueError("two charges are at the same place")
        self._electric, self._magnetic = _Given(electric, d, d, "electric"), _Given(magnetic, d, 1 if d == 2 else 3, "magnetic")
        self._box = array("d") if box is None else array("d", [v for side in box for v in _place(side, "", "a side of the box", 2)])
        if box is not None and (len(self._box) != 2 * d or any(not a < b for a, b in zip(self._box[::2], self._box[1::2]))):
            raise ValueError(f"the box must have {d} sides, each from a lower to a higher number")
        for what, given in (("names", names), ("colors", colors)):
            if given is not None and len(given) != n:
                raise ValueError(f"there must be {n} {what}")
        self.names = None if names is None else [str(v) for v in names]
        self.colors = [str(c) for c in colors] if colors is not None else [_RED if q > 0 else _BLUE if q < 0 else _GRAY for q in self._charges]
        self.trail, self.potential = bool(trail) and n <= 200, bool(potential) and d == 2
        self._view = self._sizes = None       # the ranges and sizes, if they should be others than usual
        if strength and n > 1:
            self._slider("strength", strength, min(0, 3 * strength), max(0, 3 * strength))
        else:
            object.__setattr__(self, "strength", strength)
        if not self._magnetic.changes and magnetic is not None:
            size = max(abs(v) for v in self._magnetic.value)
            self._slider("magnetism", 1, -2, 2)
            if not size:
                self._magnetic.value = [0.0] * (len(self._magnetic.value) - 1) + [1.0]
                self._sliders["magnetism"].value = 0
        drag = _number(drag, "", "drag", low=0)
        self._slider("drag", drag, 0, max(1, 2 * drag))
        self._begin(pace)

    # ---- the motion ----

    def _fields(self, now):
        """Both fields for the steps, for each body if they aren't the same everywhere."""
        n, d = len(self._charges), self._dimensions
        rows = [self._state[k * d:k * d + d] for k in range(n)] if self._electric.changes or self._magnetic.changes else None
        electric, magnetic = self._electric.at(now, rows), self._magnetic.at(now, rows)
        if d == 2:
            magnetic = array("d", [v for b in magnetic for v in (0.0, 0.0, b)])
        if "magnetism" in self._sliders:
            magnetic = array("d", [v * self.magnetism for v in magnetic])
        return electric, magnetic

    def _advance(self, duration, budget=0):
        n, d, fixed = len(self._charges), self._dimensions, self._fixed
        if self._held is not None:                # it goes to the mouse in a straight line
            k, place = self._held
            fixed = array("d", fixed)
            fixed[k] = 1.0
            for i in range(d):
                self._state[(n + k) * d + i] = (place[i] - self._state[k * d + i]) / duration
        elif any(fixed):
            for k in range(n):
                if fixed[k]:
                    self._state[(n + k) * d:(n + k + 1) * d] = array("d", [0.0]) * d
        given = d, self._charges.tobytes(), self._masses.tobytes(), fixed.tobytes(), self.strength, self._softening, self.drag
        if not (self._electric.changes or self._magnetic.changes):
            electric, magnetic = self._fields(self.time)
            done, state = kernels.run_charges(self._state.tobytes(), *given, electric.tobytes(), magnetic.tobytes(), self._box.tobytes(),
                                              duration, 0.02, budget)
            self._state = kernels._numbers(state)
            return done
        # The fields where each one will be in the middle of a step hold for that step.
        start, done = time.perf_counter(), 0.0
        while done < duration * (1 - 1e-12):
            electric, magnetic = self._fields(self.time + done)
            step = min(duration - done, self._longest(electric, magnetic))
            before = self._state
            half = array("d", [x + step / 2 * v for x, v in zip(before[:n * d], before[n * d:])]) + before[n * d:]
            self._state = half
            electric, magnetic = self._fields(self.time + done + step / 2)
            _, state = kernels.run_charges(before.tobytes(), *given, electric.tobytes(), magnetic.tobytes(), self._box.tobytes(), step, 0.05, 0)
            self._state = kernels._numbers(state)
            done += step
            if 0 < budget < time.perf_counter() - start:
                break
        return min(done, duration)

    def _longest(self, electric, magnetic):
        """How long the fields can count as the same: a small part of a circle, and of the pace."""
        most = max((floats.sqrt(sum(b * b for b in magnetic[3 * k:3 * k + 3])) for k in range(len(magnetic) // 3)), default=0)
        turns = most * max(abs(q / m) for q, m in zip(self._charges, self._masses))
        return min(self._pace / 250, 0.1 / turns if turns else floats.inf)

    def _bodies(self):
        return self._state[:len(self._state) // 2]

    def _throw(self, which, speed):
        n, d = len(self._charges), self._dimensions
        self._state[(n + which) * d:(n + which + 1) * d] = array("d", [0.0] * d if self._fixed[which] else speed)

    # ---- how it is now ----

    def _rows(self, numbers):
        d = self._dimensions
        return [tuple(numbers[k:k + d]) for k in range(0, len(numbers), d)]

    @property
    def positions(self):
        """The places now, as a list of tuples of floats."""
        return self._rows(self._bodies())

    @property
    def velocities(self):
        """The velocities now."""
        return self._rows(self._state[len(self._state) // 2:])

    def kinetic_energy(self):
        """The energy of the motion now."""
        return sum(m * sum(s * s for s in v) for m, v in zip(self._masses, self.velocities)) / 2

    def energy(self):
        """That and the energy of the forces between the charges, and of an electric field that is the same everywhere. Without drag it
        stays the same, unless the fields change."""
        total = self.kinetic_energy() + kernels.charges_energy(self._state.tobytes(), self._dimensions, self._charges.tobytes(),
                                                               float(self.strength), self._softening)
        if not self._electric.changes:
            total -= sum(q * sum(a * b for a, b in zip(self._electric.value, x)) for q, x in zip(self._charges, self.positions))
        return total

    def _fastest(self):
        return max(floats.hypot(*v) for v in self.velocities)

    def _distance(self):
        return max(floats.hypot(*x) for x in self.positions)

    # ---- showing ----

    def _text(self):
        n = len(self._charges)
        return f"{n} charge{'' if n == 1 else 's'}"

    def _new_plot(self):
        d, places = self._dimensions, self.positions
        ranges = self._view
        if ranges is None and self._box:
            ranges = [(a - (b - a) * 0.03, b + (b - a) * 0.03) for a, b in zip(self._box[::2], self._box[1::2])]
        if ranges is None:
            middle = [(min(p[k] for p in places) + max(p[k] for p in places)) / 2 for k in range(d)]
            _, magnetic = self._fields(0.0)
            size = max(floats.sqrt(sum(b * b for b in magnetic[3 * k:3 * k + 3])) for k in range(len(magnetic) // 3))
            turns = size * min((abs(q / m) for q, m in zip(self._charges, self._masses) if q), default=0)
            far = max(1.4 * max(floats.dist(p, middle) for p in places), 2.5 * self._fastest() / turns if turns else 0) or 2.0
            ranges = [(m - far, m + far) for m in middle]
        return Plot(d, *ranges, equal=True)

    def _layers(self, plot):
        n, d = len(self._charges), self._dimensions
        if self.potential:
            ranges = plot._ranges
            wide = [b - a for a, b in ranges]
            counts = [max(8, round(110 * w / max(wide))) for w in wide]
            points = array("d", [v for j in range(counts[1]) for i in range(counts[0]) for v in
                                 (ranges[0][0] + (i + 0.5) * wide[0] / counts[0], ranges[1][0] + (j + 0.5) * wide[1] / counts[1])]).tobytes()
            high = 3 * max(map(abs, self._charges)) * abs(self.strength) / (0.25 * max(wide)) or 1

            def colors():
                return {"values": kernels._numbers(kernels.charges_potential(self._state.tobytes(), d, self._charges.tobytes(), float(self.strength),
                                                                             self._softening, points)), "counts": counts, "box": ranges}
            plot._add(_ColorsLayer(colors, 2, plot._changed, {"colors": "coolwarm", "limits": (-high, high)}, "potential"))
        if self._box:
            walls = _box_lines(self._box)
            plot._add(_LinesLayer(lambda: {"places": walls}, d, plot._changed, {"color": "gray", "width": 2}, "walls"))
        if self.trail:
            for color in dict.fromkeys(self.colors):
                own = [k for k, c in enumerate(self.colors) if c == color]

                def paths(own=own):
                    shots = self._shots
                    if len(own) < n:
                        shots = [array("d", [v for k in own for v in s[k * d:k * d + d]]) for s in shots]
                    return {"places": _trails(shots, len(own), d)}
                plot._add(_LinesLayer(paths, d, plot._changed, {"color": color, "width": 1.5 if n <= 20 else 1, "opacity": 0.5}, "where they were"))
        size = 12 if n <= 40 else 7 if n <= 300 else 4
        plot._add(_BodiesLayer(lambda: {"places": self._bodies(), "names": self.names, "paints": self.colors, "sizes": self._sizes}, d, plot._changed, {"size": size},
                               lambda: f"{self._text()} at {self._time_text()}", self._hold))

    # ---- some to start with ----

    @classmethod
    def cyclotron(cls, voltage=4):
        """A charge that gets faster each time it crosses a gap, and goes around in larger and larger circles. The field in the gap turns
        around twice in each round.

        Parameters
        ----------
        voltage : number, optional
            How strong the field in the gap is.
        """
        voltage = _number(voltage, "", "the voltage")
        made = cls(1, [(0, 0)], [(0, 0.2)], electric=lambda t, x, y: (voltage * cos(4 * t) if abs(x) < 0.15 else 0, 0), magnetic=4, pace=2)
        made._view = [(-3, 3), (-3, 3)]
        return made

    @classmethod
    def spectrometer(cls, masses=(1, 1.15, 1.3)):
        """A mixture of heavy and light charges that flies through a magnetic field. The heavy ones turn less, so they land at other places.

        Parameters
        ----------
        masses : list, optional
            The mass of each kind.
        """
        many, places, speeds, heavy, colors = 12, [], [], [], []
        shades = _BLUE, "#009e73", _RED, "#e0b000", "#7a52b3"
        for k in range(many):
            for i, m in enumerate(masses):
                places.append((-1.0 - 0.35 * k - 0.1 * i, 2.0))
                speeds.append((1.0, 0.0))
                heavy.append(m)
                colors.append(shades[i % len(shades)])
        made = cls(1, places, speeds, heavy, magnetic=lambda t, x, y: 1 if x > 0 else 0, strength=0, colors=colors, pace=1)
        made._view = [(-3, 3), (-1.5, 3)]
        return made

    @classmethod
    def trap(cls, n=8, seed=1):
        """Charges in a trap of Paul: an electric field that pulls them in from the sides and pushes them out up and down, and then the other
        way round, many times a second. No field that stays the same could hold them.

        Parameters
        ----------
        n : int, optional
            How many.
        seed : int, optional
            Another one gives other places.
        """
        rng = Random(seed)
        places = [(rng.uniform(-0.8, 0.8), rng.uniform(-0.8, 0.8)) for _ in range(_whole(n))]
        made = cls(1, places, [(0, 0)] * n, electric=lambda t, x, y: (-30 * cos(20 * t) * x, 30 * cos(20 * t) * y), strength=0.05, drag=0.3,
                   softening=0.02)
        made._view = [(-1.5, 1.5), (-1.5, 1.5)]
        return made

    @classmethod
    def crystal(cls, n=60, seed=1):
        """Equal charges in a bowl. They push each other away, and with some drag they come to rest in rings.

        Parameters
        ----------
        n : int, optional
            How many.
        seed : int, optional
            Another one gives other places.
        """
        rng = Random(seed)
        places = [(rng.uniform(-3, 3), rng.uniform(-3, 3)) for _ in range(_whole(n))]
        far = 1.6 * n ** (1 / 3)
        made = cls(1, places, [(0, 0)] * n, electric=lambda t, x, y: (-x, -y), drag=0.6, softening=0.02, trail=False, pace=1.5)
        made._view = [(-far, far), (-far, far)]
        return made

    @classmethod
    def bottle(cls, n=6, seed=1):
        """Charges in a magnetic field that is stronger at both ends. They go around its lines, and turn back before the ends.

        Parameters
        ----------
        n : int, optional
            How many.
        seed : int, optional
            Another one gives other velocities.
        """
        rng, speeds = Random(seed), []
        for _ in range(_whole(n)):
            turn, along = rng.uniform(0, 2 * floats.pi), rng.uniform(-0.6, 0.6)
            across = floats.sqrt(1 - along ** 2)
            speeds.append((across * floats.cos(turn), across * floats.sin(turn), along))
        places = [(0.5 * floats.cos(k), 0.5 * floats.sin(k), 0.0) for k in range(n)]
        # Without sources: what comes in from the sides makes it stronger along z.
        made = cls(1, places, speeds, magnetic=lambda t, x, y, z: (-x * z / 2, -y * z / 2, 4 + z ** 2 / 2), strength=0, pace=2,
                   colors=[("#d55e00", "#0072b2", "#009e73", "#cc79a7", "#e0b000", "#56b4e9")[k % 6] for k in range(n)])
        made._view = [(-1.5, 1.5), (-1.5, 1.5), (-3, 3)]
        return made

    @classmethod
    def aurora(cls, n=5):
        """Charges in the magnetic field of a planet. They go to and fro between its poles, and around it. Where they come close to the poles of
        the earth, the air glows.

        Parameters
        ----------
        n : int, optional
            How many.
        """
        def field(t, x, y, z):
            r2 = x * x + y * y + z * z
            f = -200 / (r2 * r2 * sqrt(r2))
            return 3 * z * x * f, 3 * z * y * f, (3 * z * z - r2) * f
        places, speeds = [], []
        for k in range(_whole(n)):
            turn = 2 * floats.pi * k / n
            places.append((3 * floats.cos(turn), 3 * floats.sin(turn), 0.0))
            speeds.append((-0.5 * floats.sin(turn), 0.5 * floats.cos(turn), 0.8))
        made = cls([1] * n + [0], places + [(0, 0, 0)], speeds + [(0, 0, 0)], magnetic=field, strength=0, fixed=[n], pace=4,
                   colors=[("#d55e00", "#009e73", "#cc79a7", "#e0b000", "#56b4e9")[k % 5] for k in range(n)] + ["#2f6fc4"])
        made._view, made._sizes = [(-4, 4), (-4, 4), (-4, 4)], [1] * n + [4]
        return made


class _Given:
    """A field: the same everywhere, or a function of the time and the place. at gives its parts as floats."""

    def __init__(self, given, dimensions, parts, name):
        self.changes, self.parts, self.name, self.function = callable(given), parts, name, None
        if not self.changes:
            if given is None:
                self.value = [0.0] * parts
            elif parts == 1:
                self.value = [_number(given, "", f"the {name} field")]
            else:
                self.value = _place(given, "", f"the {name} field", parts)
            return
        self.given = given
        self.one(0.0, [0.1] * dimensions)     # to see mistakes now
        if Drawer is not None:
            found = _Function(self.listed, dimensions + 1, parts, {})
            self.function = found if found.fast else None

    def listed(self, *inputs):
        found = self.given(*inputs)
        return found if self.parts > 1 or isinstance(found, (list, tuple)) else [found]

    def one(self, now, place):
        found = self.listed(now, *place)
        many = len(found) if isinstance(found, (list, tuple)) else 1
        if many != self.parts:
            raise ValueError(f"the {self.name} field must have {self.parts} part{'' if self.parts == 1 else 's'} here, not {many}")
        return [v if isinstance(v, float) else float(Num(v)) for v in found]

    def at(self, now, rows):
        if not self.changes:
            return array("d", self.value)
        if self.function is not None:
            points = array("d", [v for row in rows for v in (now, *row)])
            return kernels._numbers(self.function.drawer.values(points.tobytes(), len(rows[0]) + 1, self.function.slider_values()))
        return array("d", [v for row in rows for v in self.one(now, row)])


def _whole(n):
    if not isinstance(n, int) or not 1 <= n <= 5000:
        raise ValueError("n must be a whole number from 1 to 5000")
    return n
