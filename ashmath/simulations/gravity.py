"""Bodies that attract each other: planets, stars and galaxies."""

from array import array

from ..constants.physical import gravitational_constant
from ..core import float_functions as floats
from ..core.randomness import Random
from ..physics.many_bodies import _has_unit
from ..physics.solar_system import celestial_body
from ..plotting.plot import Plot
from . import kernels
from .engine import _each, _number, _places, Simulation
from .showing import _BodiesLayer, _LinesLayer, _trails

__all__ = ["GravitySimulation"]

_AU, _DAY, _YEAR = 149597870700.0, 86400.0, 86400.0 * 365.25
_PLANETS = ("mercury", "venus", "earth", "mars", "jupiter", "saturn", "uranus", "neptune")
_COLORS = {"sun": "#f2a900", "mercury": "#8c8680", "venus": "#d9a441", "earth": "#2f7fd6", "moon": "#9aa0a6", "mars": "#c8502d",
           "jupiter": "#c28e5c", "saturn": "#bfa05a", "uranus": "#4fb3bf", "neptune": "#3757c9", "pluto": "#a58b72"}
_USUAL = ("#d55e00", "#0072b2", "#009e73", "#cc79a7", "#b07d00", "#3a9bd1", "#6b4fa0")
_MANY = 256                   # bodies, from where far away groups pull as one


class GravitySimulation(Simulation):
    """Bodies that attract each other, from two stars to a galaxy of many thousands.

    Parameters
    ----------
    masses : list or number
        A mass for each body, or one for all. They can be names such as "sun" and "earth".
    positions, velocities : list
        A place and a velocity for each body, with two or three parts.
    G : number, optional
        The gravitational constant. Without it that is 1, or the real one if something has a unit.
    softening : number, optional
        Makes the pull weaker for bodies that are closer than this, as if they were clouds. More than 256
        bodies need it to be fast.
    names, colors : list, optional
        For each body.
    pace : number, str or Quantity, optional
        How much time passes in the simulation for each second that you watch, like "1 week".
    trail : bool, optional
        Show where they have been? Only for up to 200 bodies.

    Raises
    ------
    ValueError
        If the lists don't fit together, two bodies are at the same place, or a unit doesn't fit.

    See Also
    --------
    NBodySystem : The same with every digit checked, for a few bodies.
    Orbit : Exact, for two bodies.
    Simulation : What all simulations can do, such as run, show, chart and record.

    Notes
    -----
    With units, plain numbers are in SI units, and so are the answers. In the page, drag a body to throw it somewhere else.
    The slider ``strength`` makes gravity weaker or stronger, where 1 is the usual one.

    The steps follow a method of Yoshida, which keeps the energy, and get shorter when bodies come close. From 257
    bodies on, if there is a softening, far away groups pull as if they were one body (the method of Barnes and Hut), which
    is off by about 1%. ``chart`` knows "energy", "kinetic energy" and "potential energy".

    GravitySimulation.solar_system, figure_eight, cluster, galaxy and colliding_galaxies make some to start with.

    Examples
    --------
    A light body around a heavy one:

    >>> s = GravitySimulation([1, 0], [(0, 0), (1, 0)], [(0, 0), (0, 1)])
    >>> s.run(pi())
    <GravitySimulation: 2 bodies at t = 3.142>
    >>> [round(v, 4) + 0 for v in s.positions[1]]
    [-1.0, 0.0]

    The planets, a year later:

    >>> planets = GravitySimulation.solar_system("2025-01-01").run("365.25 days")
    >>> planets
    <GravitySimulation: 9 bodies at t = 1 yr>
    """

    _measures = {"energy": "energy", "kinetic energy": "kinetic_energy", "potential energy": "potential_energy"}
    _kept = ("_state",)

    def __init__(self, masses, positions, velocities, G=None, softening=0, names=None, colors=None, pace=None, trail=True):
        positions, velocities = list(positions), list(velocities)
        n = len(positions)
        masses = list(masses) if isinstance(masses, (list, tuple, array)) else [masses] * n
        units = any(map(_has_unit, masses)) or any(map(_has_unit, positions)) or any(map(_has_unit, velocities))
        if units and G is not None:
            raise ValueError("with units, the gravitational constant is known, so leave out G")
        self.G = float(gravitational_constant.value) if units else 1.0 if G is None else _number(G, "", "G", above=0)
        self._units = units
        if units:
            masses = [float(celestial_body(m).mass.value) if isinstance(m, str) and m.isalpha() else
                      float(m.mass.value) if hasattr(m, "gm") else m for m in masses]
        self._masses = _each(masses, n, "kg" if units else "", "masses", low=0)
        places, self._dimensions = _places(positions, "m" if units else "", "positions")
        speeds, _ = _places(velocities, "m/s" if units else "", "velocities", n, self._dimensions)
        self._softening = _number(softening, "m" if units else "", "softening", low=0)
        if not self._softening and len(set(map(tuple, (places[k:k + self._dimensions] for k in range(
                0, len(places), self._dimensions))))) < n:
            raise ValueError("two bodies are at the same place")
        self._state, self._fixed = places + speeds, array("d", [0.0]) * n
        self.names = None if names is None else [str(name) for name in names]
        self.colors = None if colors is None else [str(c) for c in colors]
        for what, given in (("names", self.names), ("colors", self.colors)):
            if given is not None and len(given) != n:
                raise ValueError(f"there must be {n} {what}")
        self.trail = bool(trail) and n <= 200
        self._slider("strength", 1.0, 0.0, 3.0)
        self._begin(self._usual_pace() if pace is None else _number(pace, "s" if units else "", "the pace", above=0))
        places = list(map(abs, places))
        far = max(places) if units else 0
        self._length = (_AU, "au") if far > _AU / 10 else (1000.0, "km") if far > 1e5 else (1.0, "m" if units else "")

    def _input_name(self, call, path, given):
        return None if path[0] == "G" and self._units else super()._input_name(call, path, given)

    def _usual_pace(self):
        """About a quarter of the fastest orbit."""
        n, d = len(self._masses), self._dimensions
        x = [self._state[k * d:k * d + d] for k in range(n)]
        if n <= 60:
            times = [(sum((a - b) ** 2 for a, b in zip(x[i], x[j])) + self._softening ** 2) ** 1.5
                     / (self.G * (self._masses[i] + self._masses[j]))
                     for i in range(n) for j in range(i) if self._masses[i] + self._masses[j] > 0]
            return 2 * floats.pi * floats.sqrt(min(times)) / 4 if times else 1.0
        middle = [sum(p[k] for p in x) / n for k in range(d)]
        far = sorted(floats.dist(p, middle) for p in x)[n // 2]
        return floats.sqrt(far ** 3 / (self.G * sum(self._masses))) if sum(self._masses) > 0 and far else 1.0

    def _unit(self):
        if not self._units:
            return 1.0, ""
        return (_YEAR, "yr") if self._pace > 20 * _DAY else (_DAY, "d") if self._pace > 3000 else \
            (3600.0, "h") if self._pace > 60 else (1.0, "s")

    def _advance(self, duration, budget=0):
        n, d = len(self._masses), self._dimensions
        fixed = self._fixed
        if self._held is not None:                # it goes to the mouse in a straight line
            k, place = self._held
            fixed = array("d", fixed)
            fixed[k] = 1.0
            for i in range(d):
                goal = place[i] * self._length[0]
                self._state[(n + k) * d + i] = (goal - self._state[k * d + i]) / duration
        many = n > _MANY and self._softening > 0
        done, state = kernels.run_gravity(
            self._state.tobytes(), d, self._masses.tobytes(), fixed.tobytes(), self.G * self.strength, self._softening,
            0.5 if many else 0.0, duration, 0.1 if many else 0.015, budget)
        self._state = kernels._numbers(state)
        return done

    def _bodies(self):
        return self._state[:len(self._state) // 2]

    def _throw(self, which, speed):
        n, d = len(self._masses), self._dimensions
        if not self._fixed[which]:
            self._state[(n + which) * d:(n + which + 1) * d] = array("d", [v * self._length[0] for v in speed])

    # ---- how it is now ----

    def _rows(self, numbers):
        d = self._dimensions
        return [tuple(numbers[k:k + d]) for k in range(0, len(numbers), d)]

    @property
    def masses(self):
        """The masses, in kg if there are units."""
        return list(self._masses)

    @property
    def positions(self):
        """The places now, as a list of tuples of floats, in m if there are units."""
        return self._rows(self._bodies())

    @property
    def velocities(self):
        """The velocities now, in m/s if there are units."""
        return self._rows(self._state[len(self._state) // 2:])

    def kinetic_energy(self):
        """The energy of the motion now."""
        d, v = self._dimensions, self._state[len(self._state) // 2:]
        return sum(self._masses[k // d] * s * s for k, s in enumerate(v)) / 2

    def potential_energy(self):
        """The energy of the attraction now. It is below 0."""
        many = len(self._masses) > _MANY and self._softening > 0
        return kernels.gravity_energy(self._state.tobytes(), self._dimensions, self._masses.tobytes(), self.G * self.strength,
                                      self._softening, 0.5 if many else 0.0)

    def energy(self):
        """The sum of both. It stays the same, unless you drag a body."""
        return self.kinetic_energy() + self.potential_energy()

    def momentum(self):
        """The total momentum, a tuple. It stays the same."""
        return tuple(sum(m * v[k] for m, v in zip(self._masses, self.velocities)) for k in range(self._dimensions))

    def angular_momentum(self):
        """The total angular momentum around the origin: a number in the plane, or a tuple of three in space. It
        stays the same."""
        rows = list(zip(self._masses, self.positions, self.velocities))
        if self._dimensions == 2:
            return sum(m * (r[0] * v[1] - r[1] * v[0]) for m, r, v in rows)
        return tuple(sum(m * (r[a] * v[b] - r[b] * v[a]) for m, r, v in rows) for a, b in ((1, 2), (2, 0), (0, 1)))

    # ---- showing ----

    def _text(self):
        n = len(self._masses)
        return f"{n} bod{'y' if n == 1 else 'ies'}"

    def _new_plot(self):
        size, unit = self._length
        d, places = self._dimensions, self._bodies()
        middle = [sum(m * v for m, v in zip(self._masses, places[k::d])) / (sum(self._masses) or 1) for k in range(d)]
        # Nearly all of them, but a few that are far away don't make the rest small.
        far = sorted(floats.dist(row, middle) for row in self._rows(places))
        far = far[-1 - len(far) // 50] * 1.2 or 1.0
        ranges = [((m - far) / size, (m + far) / size) for m in middle]
        labels = {f"{name}_label": f"{name} ({unit})" if unit else name for name in "xyz"[:d]}
        many = len(self._masses) > 300
        return Plot(d, *ranges, equal=True, **labels, **({"theme": "dark", "grid": False} if many else {}))

    def _layers(self, plot):
        n, d, size = len(self._masses), self._dimensions, self._length[0]
        colors = self.colors or ([_USUAL[k % len(_USUAL)] for k in range(n)] if n <= 60 else None)

        def scaled(places):
            return places if size == 1 else array("d", [v / size for v in places])
        if self.trail:
            for k in range(n if n <= 20 else 0):     # in the color of the body
                plot._add(_LinesLayer(lambda k=k: {"places": scaled(array("d", [v for s in self._shots for v in s[k * d:k * d + d]]))},
                                      d, plot._changed, {"color": colors[k], "width": 1.5, "opacity": 0.55},
                                      f"where {self.names[k] if self.names else f'body {k}'} was"))
            if n > 20:
                plot._add(_LinesLayer(lambda: {"places": scaled(_trails(self._shots, n, d))}, d, plot._changed,
                                      {"width": 1, "opacity": 0.4}, "where they were"))
            if n > 4:
                plot._settings["legend"] = False
                plot._settings["title"] = None
        most = max(self._masses) or 1.0
        sizes = [max(0.6, 1.6 * (m / most) ** 0.12) for m in self._masses] if n <= 60 else None
        style = {"size": 10} if n <= 60 else {"size": 4} if n <= 300 else {"size": 2, "opacity": 0.8}
        plot._add(_BodiesLayer(lambda: {"places": scaled(self._bodies()), "names": self.names, "paints": colors, "sizes": sizes},
                               d, plot._changed, style, lambda: f"{self._text()} at {self._time_text()}", self._hold))

    # ---- some to start with ----

    @classmethod
    def solar_system(cls, date="2000-01-01 12:00", bodies=None, pace=None):
        """The sun and its planets, from where they are on a date.

        Parameters
        ----------
        date : str, optional
            From 1800 to 2050, like "2026-12-25".
        bodies : list of str, optional
            Some of them, like ["sun", "earth", "mars"]. Without it, the sun and all eight planets.
        pace : str or Quantity, optional
            How much time passes for each second that you watch.

        Returns
        -------
        GravitySimulation
            In three dimensions, in SI units.
        """
        names = list(bodies) if bodies is not None else ["sun", *_PLANETS]
        places, speeds = [], []
        for name in names:
            body = celestial_body(name)
            if name == "sun":
                places.append([0.0] * 3)
                speeds.append([0.0] * 3)
                continue
            orbit = body.orbit_on(date)
            places.append([float(v) for v in orbit.position(0).to("m").value])
            speeds.append([float(v) for v in orbit.velocity(0).to("m/s").value])
        masses = [float(celestial_body(name).mass.value) for name in names]
        # The sun moves a little too, so that the center of mass stays where it is.
        drift = [sum(m * v[k] for m, v in zip(masses, speeds)) / sum(masses) for k in range(3)]
        speeds = [[a - b for a, b in zip(v, drift)] for v in speeds]
        return cls([f"{m!r} kg" for m in masses], places, speeds, names=names, colors=[_COLORS.get(n, "#888888") for n in names],
                   pace=pace)

    @classmethod
    def figure_eight(cls):
        """Three equal stars that chase each other along a figure eight, found by Moore in 1993."""
        x, y, u, v = 0.97000436, -0.24308753, 0.466203685, 0.43236573
        return cls(1, [(x, y), (-x, -y), (0, 0)], [(u, v), (u, v), (-2 * u, -2 * v)])

    @classmethod
    def cluster(cls, n=1000, seed=1):
        """Stars that start at rest in a ball, and fall together.

        Parameters
        ----------
        n : int, optional
            How many.
        seed : int, optional
            Another one gives other places.
        """
        rng = Random(seed)
        places = []
        while len(places) < _whole(n):
            p = [rng.uniform(-1, 1) for _ in range(3)]
            if sum(v * v for v in p) <= 1:
                places.append(p)
        return cls(1 / n, places, [(0, 0, 0)] * n, softening=0.05, pace=0.4)

    @classmethod
    def galaxy(cls, n=3000, seed=1):
        """A flat galaxy that turns, with a heavy center.

        Parameters
        ----------
        n : int, optional
            How many stars.
        seed : int, optional
            Another one gives other places.
        """
        places, speeds, masses = _disk(_whole(n), Random(seed))
        return cls(masses, places, speeds, softening=0.05, pace=1)

    @classmethod
    def colliding_galaxies(cls, n=4000, seed=1):
        """Two galaxies that run into each other.

        Parameters
        ----------
        n : int, optional
            How many stars in both together.
        seed : int, optional
            Another one gives other places.
        """
        rng, all_ = Random(seed), ([], [], [])
        half = _whole(n) // 2
        for place, speed, tilt in (((-3, -0.8, 0), (0.35, 0.12, 0), 0.3), ((3, 0.8, 0), (-0.35, -0.12, 0), -0.9)):
            places, speeds, masses = _disk(half, rng)
            c, s = floats.cos(tilt), floats.sin(tilt)
            for rows, out, move in ((places, all_[0], place), (speeds, all_[1], speed)):
                out.extend([x + move[0], c * y - s * z + move[1], s * y + c * z + move[2]] for x, y, z in rows)
            all_[2].extend(masses)
        return cls(all_[2], all_[0], all_[1], softening=0.05, colors=["#ffb45e"] * half + ["#6db7ff"] * half, pace=1.5)


def _whole(n):
    if not isinstance(n, int) or not 2 <= n <= 200000:
        raise ValueError("n must be a whole number from 2 to 200000")
    return n


def _disk(n, rng, center=0.5, disk=0.5, size=0.6):
    """Places, velocities and masses of a turning disk of stars around a heavy one, with a total mass of 1."""
    places, speeds = [[0.0, 0.0, 0.0]], [[0.0, 0.0, 0.0]]
    while len(places) < n:
        r = rng.gammavariate(2, size / 2)               # so that there are fewer further out
        if not 0.15 < r < 5 * size:
            continue
        angle, x = rng.uniform(0, 2 * floats.pi), 2 * r / size
        inside = center * r ** 3 / (r * r + 0.0025) ** 1.5 + disk * (1 - (1 + x) * floats.exp(-x))
        v = floats.sqrt(inside / r)
        c, s = floats.cos(angle), floats.sin(angle)
        places.append([r * c, r * s, rng.gauss(0, 0.02)])
        speeds.append([-v * s + rng.gauss(0, 0.04 * v), v * c + rng.gauss(0, 0.04 * v), rng.gauss(0, 0.03 * v)])
    return places, speeds, [center] + [disk / (n - 1)] * (n - 1)
