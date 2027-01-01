"""Black holes that spin: orbits, light and clocks around them, and what one with a glowing disk looks like."""

import time
from array import array

from ..core import float_functions as floats
from ..core.randomness import Random
from ..plotting.plot import Plot
from . import kernels
from .engine import _number, _places, Simulation
from .showing import _BodiesLayer, _ColorsLayer, _LinesLayer, _trails

__all__ = ["BlackHoleSimulation", "AccretionDiskSimulation"]

_SECONDS = 4.925490947641267e-06          # G*Msun/c**3
_LIGHT, _BODIES = "#e69f00", ("#0072b2", "#009e73", "#cc79a7", "#56b4e9", "#d55e00", "#6b4fa0")
_UNITS = (31557600.0, "years"), (86400.0, "days"), (3600.0, "h"), (60.0, "min"), (1.0, "s"), (1e-3, "ms"), (1e-6, "us")


class _Hole(Simulation):
    """What both of them share: the time and the lengths around a hole of this mass."""

    def _read_mass(self, mass, pace):
        """The mass sets how long all takes. Returns the pace in seconds, or in GM/c^3 for a plain mass."""
        self._plain = isinstance(mass, (int, float)) and mass == 1
        self._once = 1.0 if self._plain else _number(mass, "Msun", "the mass", above=0) * _SECONDS
        return _number(pace, "", "the pace", above=0) * self._once

    def _unit(self):
        if self._plain:
            return 1.0, ""
        return next((unit for unit in _UNITS if 100 * self._once >= unit[0]), _UNITS[-1])


def _isco(a):
    """The innermost stable orbit of a hole with this spin, in GM/c^2."""
    way, a = (1 if a >= 0 else -1), abs(a)
    p = 1 + (1 - a * a) ** (1 / 3) * ((1 + a) ** (1 / 3) + (1 - a) ** (1 / 3))
    q = floats.sqrt(3 * a * a + p * p)
    return 3 + q - way * floats.sqrt((3 - p) * (3 + p + 2 * q))


class BlackHoleSimulation(_Hole):
    """Bodies and light around a black hole, by general relativity.

    Parameters
    ----------
    positions : list
        Where the bodies are, 2 or 3 numbers for each. Plain numbers are in GM/c^2, which is 1.48 km for each mass of the Sun. The hole is at 0,
        and spins around the z axis.
    velocities : list or str, optional
        How fast they move, as parts of the speed of light, seen by someone who hovers there. "circular" gives each one the speed for a circle.
        For light only the direction matters.
    light : bool or list, optional
        True if these are flashes of light, or one True or False for each.
    spin : number, optional
        From -0.998 to 0.998. At 1 it couldn't spin faster. It has a slider.
    charge : number, optional
        The electric charge of the hole, as a part of the most that it can have. The bodies have none.
    mass : number, str or Quantity, optional
        Of the hole, such as "10 Msun". Then times are in seconds. Without it they are in GM/c^3.
    trail : bool, optional
        Show where they were?
    pace : number, optional
        How much time passes for each second that you watch, in GM/c^3.

    Raises
    ------
    ValueError
        If something starts inside the hole, or is as fast as light.

    See Also
    --------
    AccretionDiskSimulation : What a black hole looks like.
    BlackHole : Its horizon, orbits, temperature and more, with every digit.
    Spacetime.free_fall : Orbits in any spacetime.
    GravitySimulation : Newton's gravity, where bodies pull at each other.

    Notes
    -----
    The bodies are light, so they don't pull at each other or at the hole. Each one has a clock, and ``clocks`` tells what they show. They run
    slower near the hole and when they move fast. ``chart`` knows "distance" and "clock rate" of the first body.

    The coordinates are those of Kerr and Schild, in which a body falls through the horizon in a finite time. Someone far away would never see
    that: the light from there takes longer and longer. Without spin the distance from the middle is the usual r. A body that is in the
    hole can't come out again, whatever its speed.

    You can throw the bodies with the mouse.

    BlackHoleSimulation.precession, light_rays, clocks_at_heights, dragging and photon_ring make some to start with.

    Examples
    --------
    On the innermost stable circle the speed is half of that of light, and a clock runs at sqrt(1/2) of the rate far away:

    >>> s = BlackHoleSimulation([(6, 0)])
    >>> s.run(100)
    <BlackHoleSimulation: 1 body at t = 100>
    >>> print(round(s.distances[0], 6), round(s.clocks[0]/100, 6))
    6.0 0.707107

    Light that just misses the hole is turned around:

    >>> s = BlackHoleSimulation([(30, 5.3), (30, 5)], [(-1, 0), (-1, 0)], light=True).run(80)
    >>> print(round(s.positions[0][0]), s.fallen)
    19 [False, True]
    """

    _measures = {"distance": "_first_distance", "clock rate": "_first_rate"}
    _kept = ("_state",)

    def __init__(self, positions, velocities="circular", light=False, spin=0, charge=0, mass=1, trail=True, pace=20):
        places, self._dimensions = _places(positions, "", "positions")
        count = len(places) // self._dimensions
        self.count, self._trail, self._charge = count, bool(trail), _number(charge, "", "the charge")
        self._slider("spin", _number(spin, "", "the spin"), -0.998, 0.998)
        if self.spin ** 2 + self._charge ** 2 >= 1 or abs(self.spin) > 0.998:
            raise ValueError("the spin must be from -0.998 to 0.998, and with a charge spin^2 + charge^2 must be below 1")
        kinds = list(light) if isinstance(light, (list, tuple)) else [bool(light)] * count
        if len(kinds) != count:
            raise ValueError(f"light must say True or False for each of the {count} bodies")
        self._light = [bool(v) for v in kinds]
        if isinstance(velocities, str):
            if velocities != "circular":
                raise ValueError('velocities must be a list, or "circular"')
            speeds = [self._circle(self._place_of(places, k), k) for k in range(count)]
        else:
            speeds = [self._place_of(_places(velocities, "", "velocities", count, self._dimensions)[0], k) for k in range(count)]
        self._state, self._known = array("d"), self.spin
        for k in range(count):
            place = self._place_of(places, k)
            if self._radius(place) <= 1.0001 * self.horizon:
                raise ValueError(f"the body at {tuple(place[:self._dimensions])} starts inside the hole")
            self._state.extend(self._body(place, speeds[k], self._light[k], 0.0))
        self._begin(self._read_mass(mass, pace))

    def _place_of(self, places, k):
        d = self._dimensions
        return list(places[d * k:d * k + d]) + [0.0] * (3 - d)

    def _hole(self):
        return 1.0, self.spin, self._charge

    def _radius(self, place):
        return kernels._hole_radius(self.spin, *place)

    def _body(self, place, velocity, light, clock):
        speed = floats.sqrt(sum(v * v for v in velocity))
        if light:
            if not speed:
                raise ValueError("light needs a direction")
            velocity = [v / speed for v in velocity]
        elif not speed < 1:
            raise ValueError("a body must be slower than light, which has the speed 1")
        mass = 0.0 if light else 1.0
        *p, energy = kernels._numbers(kernels.hole_momentum(self._hole(), array("d", place).tobytes(), array("d", velocity).tobytes(), mass))
        return [*place, *p, clock, mass, energy, 0.0]

    def _circle(self, place, k):
        """The velocity for a circular orbit in the plane of z = 0, or for a small spin in any."""
        if self._light[k]:
            raise ValueError("light needs velocities, which say where it goes")
        a, q, r = self.spin, self._charge, self._radius(place)
        across = floats.hypot(place[0], place[1])
        if abs(place[2]) > 1e-9 * r and a:
            raise ValueError("circles around a hole that spins must be in the plane of z = 0. Give velocities")
        pull = r - q * q                                     # by which the orbit is one around the mass 1 - q^2/r
        if pull <= 0:
            raise ValueError("there is no circle so close to the hole")
        omega = floats.sqrt(pull) / (r * r + a * floats.sqrt(pull))
        extra, d = 2 * r - q * q, r * r + a * a
        delta, big = d - extra, d * d - a * a * (d - extra)
        if delta <= 0:
            raise ValueError("the body starts inside the hole")
        speed = big / (r * r * floats.sqrt(delta)) * (omega - a * extra / big)
        if not abs(speed) < 1:
            raise ValueError(f"there is no circle at the distance {r:.4g}. Even light would be too slow")
        if not across:
            return [speed, 0.0, 0.0]
        return [-speed * place[1] / across, speed * place[0] / across, 0.0]

    # ---- the motion ----

    def _advance(self, duration, budget=0):
        if self.spin != self._known:
            self._known = self.spin
            for k in range(self.count):
                self._state[10 * k + 8] = self._energy(self._state[10 * k:10 * k + 10])
        if self._held is not None:
            (which, place), n = self._held, 10
            place = list(place) + [0.0] * (3 - self._dimensions)
            r = self._radius(place)
            if r > 1.01 * self.horizon:
                self._set(which, place, [0.0] * 3)
            else:
                self._held = None
            kept = self._state[n * which:n * which + n]
        self._state = kernels._numbers(kernels.run_hole(self._hole(), self._state.tobytes(), duration / self._once, 1e-9))
        if self._held is not None:
            self._state[10 * which:10 * which + 10] = kept
        return duration

    def _energy(self, body):
        """From its momentum, so that its mass is right."""
        (x, y, z, *p), a, m = body[:6], self.spin, body[7]
        r = self._radius((x, y, z))
        d = r * r + a * a
        f = (2 * r - self._charge ** 2) * r * r / (r ** 4 + a * a * z * z)
        b = ((r * x + a * y) * p[0] + (r * y - a * x) * p[1]) / d + z * p[2] / r
        return (floats.sqrt(max(0.0, (f * b) ** 2 + (1 + f) * (sum(v * v for v in p) + m * m - f * b * b))) - f * b) / (1 + f)

    def _set(self, which, place, velocity):
        light = self._light[which]
        if light and not any(velocity):
            velocity = [1.0, 0.0, 0.0]
        self._state[10 * which:10 * which + 10] = array("d", self._body(place, velocity, light, self._state[10 * which + 6]))

    def _throw(self, which, speed):
        velocity = [v * self._once for v in speed] + [0.0] * (3 - self._dimensions)
        size = floats.sqrt(sum(v * v for v in velocity))
        if size > 0.95:
            velocity = [0.95 * v / size for v in velocity]
        self._set(which, self._state[10 * which:10 * which + 3], velocity)

    # ---- how it is now ----

    @property
    def horizon(self):
        """How far the horizon is from the middle, in GM/c^2."""
        return kernels._horizon(1.0, self.spin, self._charge)

    @property
    def positions(self):
        """Where they are, in GM/c^2."""
        return [tuple(self._state[10 * k:10 * k + self._dimensions]) for k in range(self.count)]

    @property
    def distances(self):
        """How far each one is from the hole: r in the coordinates of Boyer and Lindquist, in GM/c^2."""
        return [self._radius(self._state[10 * k:10 * k + 3]) for k in range(self.count)]

    @property
    def clocks(self):
        """What the clock of each body shows. For light it stands still."""
        return [self._state[10 * k + 6] * self._once for k in range(self.count)]

    @property
    def fallen(self):
        """Is each one in the hole?"""
        return [r <= self.horizon for r in self.distances]

    @property
    def energies(self):
        """The energy of each one for each mc^2, seen from far away. It stays the same."""
        return [self._state[10 * k + 8] for k in range(self.count)]

    def _first_distance(self):
        return self.distances[0]

    def _first_rate(self):
        return kernels._hole_slopes(self._hole(), self._state[:7], self._state[7], self._state[8])[6]

    def _text(self):
        return f"{self.count} bod{'y' if self.count == 1 else 'ies'}"

    # ---- showing ----

    def _bodies(self):
        if not self._trail:
            return None
        d = self._dimensions
        return [floats.nan if self._state[10 * k + 9] else v for k in range(self.count) for v in self._state[10 * k:10 * k + d]]

    def _new_plot(self):
        d, first = self._dimensions, self._saved["_state"]
        far = max(8.0, 1.15 * max(floats.sqrt(sum(v * v for v in first[10 * k:10 * k + d])) for k in range(self.count)))
        unit = "GM/c^2"
        return Plot(self._dimensions, *[(-far, far)] * self._dimensions, equal=True, **{f"{a}_label": f"{a} ({unit})" for a in "xyz"[:self._dimensions]})

    def _ring(self, r):
        r = floats.sqrt(r * r + self.spin ** 2)
        more = [0.0] * (self._dimensions - 2)
        return array("d", [v for k in range(181) for v in (r * floats.cos(k * floats.pi / 90), r * floats.sin(k * floats.pi / 90), *more)])

    def _layers(self, plot):
        d, count = self._dimensions, self.count
        if not self._charge:
            plot._add(_LinesLayer(lambda: {"places": self._ring(_isco(self.spin))}, d, plot._changed, {"color": "#009e73", "width": 1, "opacity": 0.6},
                                  "innermost stable orbit"))
            plot._add(_LinesLayer(lambda: {"places": self._ring(2 * (1 + floats.cos(2 / 3 * floats.acos(-self.spin))))}, d, plot._changed,
                                  {"color": _LIGHT, "width": 1, "opacity": 0.7}, "where light goes in a circle"))
        for light, color, words in ((False, "gray", "trail"), (True, _LIGHT, "light")):
            some = [k for k in range(count) if self._light[k] == light]
            if some and self._trail:
                plot._add(_LinesLayer(lambda some=some: {"places": self._some_trails(some)}, d, plot._changed, {"color": color, "width": 1.3}, words))
        for light in (False, True):
            some = [k for k in range(count) if self._light[k] == light]
            if not some:
                continue

            def now(some=some, light=light):
                found = {"places": array("d", [v for k in some for v in self._state[10 * k:10 * k + d]])}
                if not light:
                    found["paints"] = [_BODIES[i % len(_BODIES)] for i in range(len(some))]
                    if len(some) <= 12:
                        (size, unit), fallen = self._unit(), self.fallen
                        found["names"] = ["" if fallen[k] else f"{self._state[10 * k + 6] * self._once / size:.1f} {unit}".strip() for k in some]
                return found
            plot._add(_BodiesLayer(now, d, plot._changed, {"size": 5, "color": _LIGHT} if light else {"size": 12},
                                   "flashes" if light else lambda: f"clocks at {self._time_text()}",
                                   lambda which, place, some=some: self._hold(some[which], place)))
        plot._add(_BodiesLayer(lambda: {"places": array("d", [0.0] * d), "radii": [floats.sqrt(self.horizon ** 2 + self.spin ** 2)]}, d, plot._changed,
                               {"color": "black"}, "black hole"))

    def _some_trails(self, some):
        d = self._dimensions
        return _trails([array("d", [v for k in some for v in shot[d * k:d * k + d]]) for shot in self._shots], len(some), d)

    # ---- some to start with ----

    @classmethod
    def precession(cls, spin=0):
        """A body on an ellipse that turns, as Mercury's does, but much more.

        Parameters
        ----------
        spin : number, optional
            Of the hole.
        """
        return cls([(20, 0)], [(0, 0.188)], spin=spin, pace=100)

    @classmethod
    def light_rays(cls, count=25, spin=0):
        """Flashes of light that come from the right side by side. Some fall in, and others are bent or go around.

        Parameters
        ----------
        count : int, optional
            How many.
        spin : number, optional
            Of the hole. The light that goes the way it spins gets closer without falling in.
        """
        if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= 200:
            raise ValueError("count must be a whole number from 1 to 200")
        high = [0.0] if count == 1 else [-12 + 24 * k / (count - 1) for k in range(count)]
        return cls([(20, y) for y in high], [(-1, 0)] * count, light=True, spin=spin, pace=8)

    @classmethod
    def clocks_at_heights(cls, distances=(4, 6, 10, 20), spin=0):
        """Clocks on circles around the hole. The closer, the slower they run.

        Parameters
        ----------
        distances : list, optional
            In GM/c^2. Below 6 circles aren't stable without a spin.
        spin : number, optional
            Of the hole.
        """
        return cls([(floats.sqrt(r * r + spin * spin), 0) for r in distances], spin=spin, trail=False, pace=30)

    @classmethod
    def dragging(cls, spin=0.95):
        """Bodies that fall from rest. A hole that spins drags space along, so they go around it.

        Parameters
        ----------
        spin : number, optional
            Of the hole.
        """
        turns = [k * floats.pi / 4 for k in range(8)]
        return cls([(8 * floats.cos(w), 8 * floats.sin(w)) for w in turns], [(0, 0)] * 8, spin=spin, pace=6)

    @classmethod
    def photon_ring(cls):
        """Light that goes around in a circle at the distance 3, and two flashes that start a little outside and inside."""
        return cls([(3, 0), (3.01, 0), (2.99, 0)], [(0, 1)] * 3, light=True, pace=8)


class AccretionDiskSimulation(_Hole):
    """What a black hole with a disk of glowing gas looks like. Its gravity bends the light, so you also see the back of the disk.

    Parameters
    ----------
    spin : number, optional
        Of the hole, from -0.998 to 0.998. Below 0 the disk goes around the other way. It has a slider.
    inclination : number, optional
        From where you look, in degrees: 0 is from above, and 90 from the side. It has a slider, and you can drag the picture up and down.
    outer : number, optional
        The outer edge of the disk, in GM/c^2. The inner edge is the innermost stable orbit.
    spots : int, optional
        How many bright places the gas has. They show how it goes around.
    size : number, optional
        How wide the picture is, in GM/c^2.
    cells : int, optional
        How many pixels it is wide.
    show : str, optional
        "brightness", or "shift": how many times longer the waves of the light get. Below 1 it gets bluer, since the gas comes towards you.
    sky : bool, optional
        Lines on the sky behind it, every 15 degrees, to see how it is bent?
    mass : number, str or Quantity, optional
        Of the hole, such as "4.3e6 Msun". Then times have a unit. Otherwise they are in GM/c^3.
    pace : number, optional
        How much time passes for each second that you watch, in GM/c^3.

    Raises
    ------
    ValueError
        If a number is outside of what it can be.

    See Also
    --------
    BlackHoleSimulation : Bodies and light that move around a hole.
    BlackHole.shadow : The outline of the dark part.

    Notes
    -----
    For each pixel it follows a ray of light back, until it meets the disk, the hole or the sky. The gas goes around in circles. The side
    that comes towards you is brighter, by the fourth power of the change in its frequency. The disk is flat, and you can't see through it. How bright it is by itself is
    that of a thin disk. The light of each place was sent at another time, and that counts too.

    The colors don't stand for real ones: such a disk mostly shines in X-rays. They show the square root of the brightness.

    Examples
    --------
    Seen from above, all light gets redder. From the side, one half gets bluer:

    >>> s = AccretionDiskSimulation(inclination=0, cells=60)
    >>> [round(v, 2) for v in s.frequencies()]
    [0.4, 0.93]
    >>> s.inclination = 80
    >>> [round(v, 2) for v in s.frequencies()]
    [0.2, 1.45]
    """

    _kept = ()

    def __init__(self, spin=0.9, inclination=80, outer=20, spots=40, size=46, cells=480, show="brightness", sky=False, mass=1, pace=30):
        if show not in ("brightness", "shift"):
            raise ValueError(f"show must be brightness or shift, not {show!r}")
        if isinstance(cells, bool) or not isinstance(cells, int) or not 20 <= cells <= 2000:
            raise ValueError("cells must be a whole number from 20 to 2000")
        if isinstance(spots, bool) or not isinstance(spots, int) or not 0 <= spots <= 500:
            raise ValueError("spots must be a whole number from 0 to 500")
        self._slider("spin", _number(spin, "", "the spin"), -0.998, 0.998)
        self._slider("inclination", _number(inclination, "deg", "the inclination"), 0, 90)
        if abs(self.spin) > 0.998 or not 0 <= self.inclination <= 90:
            raise ValueError("the spin must be from -0.998 to 0.998, and the inclination from 0 to 90 degrees")
        self.outer, self._wide = _number(outer, "", "the outer edge", above=9), _number(size, "", "the size", above=0)
        self.show_what, self._sky, self._cells = show, bool(sky), cells
        rng = Random(4)
        self._spots = array("d", [v for _ in range(spots) for v in (
            1 + (self.outer - 1) * floats.sqrt(rng.random()), rng.uniform(-floats.pi, floats.pi), rng.uniform(0.3, 1.2), rng.uniform(0.5, 1.5))])
        self._seen_for, self._seen_now = None, None
        self._begin(self._read_mass(mass, pace))

    def _advance(self, duration, budget=0):
        return duration

    def _rays(self, quick=False):
        """(what each pixel sees, how many there are each way), from now or from before."""
        want = (self.spin, self.inclination)
        if self._seen_for != (want, True) and not (quick and self._seen_for == (want, False)):
            cells = max(20, self._cells // 4) if quick else self._cells
            rows = max(2, round(cells * 0.62))
            view = (self.spin, floats.radians(min(89.9, max(0.1, self.inclination))), 200.0, self._wide / cells, cells, rows, self._inner(), self.outer, 1e-6)
            self._seen_now, self._seen_for = (kernels.see_disk(view, 0, rows), (cells, rows)), (want, not quick)
        return self._seen_now

    def _inner(self):
        return _isco(self.spin)

    def _picture(self, quick=False):
        seen, counts = self._rays(quick)
        if self.show_what == "shift":
            seen = kernels._numbers(seen)
            return array("d", [1 / shift if r > 0 else floats.nan for r, shift in zip(seen[::4], seen[2::4])]), counts
        light = kernels.disk_light(seen, self.spin, self._inner(), self.time / self._once, self._spots.tobytes(), 0.04 if self._sky else 0.0)
        return array("d", map(floats.sqrt, kernels._numbers(light))), counts

    def frequencies(self):
        """How many times higher the frequency of the light is when you see it than when it was sent.

        Returns
        -------
        tuple of float
            The lowest and the highest one in the picture. Below 1 the light gets redder, and above 1 bluer.
        """
        seen = kernels._numbers(self._rays()[0])
        some = [shift for r, shift in zip(seen[::4], seen[2::4]) if r > 0]
        return min(some), max(some)

    def _text(self):
        return f"spin {self.spin:.3g}, seen at {self.inclination:.3g} degrees"

    def _hold(self, which, place):
        """Dragging tilts it."""
        if place is not None:
            if self._held is not None:
                self.inclination = min(90.0, max(0.0, self.inclination - 120 * (place[1] - self._held[1][1]) / self._wide))
            self._held = (which, [float(v) for v in place])
        else:
            self._held = None

    def _new_plot(self):
        w, h = self._wide / 2, 0.31 * self._wide
        return Plot(2, (-w, w), (-h, h), equal=True, x_label="GM/c^2", grid=False)

    def _layers(self, plot):
        w, h = self._wide / 2, 0.31 * self._wide
        waited = [None, 0.0]                                  # a change shows quickly, and sharply once it stays

        def now():
            want = (self.spin, self.inclination)
            if waited[0] != want:
                waited[:] = want, time.monotonic()
            quick = not plot._filming and self._seen_for != (want, True) and self._seen_for is not None and time.monotonic() - waited[1] < 0.25
            values, counts = self._picture(quick)
            return {"values": values, "counts": counts, "box": [(-w, w), (-h, h)]}
        style = {"colors": "hot", "limits": (0, 1.6)} if self.show_what == "brightness" else {"colors": "coolwarm", "limits": (0.4, 1.6), "smooth": False}
        words = "brightness" if self.show_what == "brightness" else "longer waves"
        plot._add(_ColorsLayer(now, 2, plot._changed, style, lambda: f"{words} at {self._time_text()}", self._hold,
                               bar=self.show_what == "shift"))
