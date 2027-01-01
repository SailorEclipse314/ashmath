"""Quantum waves on a line and in a plane, by the Schrödinger equation."""

from array import array

from ..core import float_functions as floats
from ..core.num import Num
from ..core.randomness import Random
from ..plotting.plot import Plot
from . import kernels
from .engine import _number, Simulation
from .showing import _ColorsLayer, _LinesLayer, _TouchedLine

__all__ = ["QuantumSimulation"]

_HBAR = 0.6582119569509                       # eV fs
_COULOMB = 1.439964548                        # e**2/(4*pi*epsilon0), in eV nm
_KINETIC = 0.038099821161548                  # hbar**2/(2*m) of an electron, in eV nm**2
_SHOWN = "probability", "wave"


class QuantumSimulation(Simulation):
    """An electron, or another particle, as a wave. It can go through walls, around corners, and be in many places.

    Parameters
    ----------
    potential : function or number, optional
        Its potential energy at each place, in eV: lambda x: 1.5 if abs(x) < 0.1 else 0. Infinite for a hard wall.
    size : number or list, optional
        How long the line is, in nm, or how wide and high the plane. 0 is in the middle.
    at : number or list, optional
        Where the particle starts, in nm. It's a packet of waves around that place.
    width : number, optional
        How far it is spread out at the start, as a standard deviation in nm.
    energy : number, str or Quantity, optional
        Its kinetic energy from how it moves, in eV. A packet that is narrow has some more.
    angle : number, optional
        Where it goes, in degrees: 0 is to the right, and 180 to the left.
    start : function, optional
        A wave of your own instead: lambda x: exp(-x**2). It can give complex numbers, and is made to have the total probability 1.
    level : int, optional
        On a line: start in the state with this energy, 1 for the lowest one.
    mass : number, str or Quantity, optional
        In masses of an electron. Or "proton", "neutron" or "muon".
    edges : str, optional
        "walls": it comes back from the edges. "open": it leaves there.
    cells : int, optional
        How many cells the longer side has. The wave needs about 8 for each wavelength.
    show : str, optional
        "probability", or "wave": the real part of the wave.
    pace : number, str or Quantity, optional
        How much time passes in the simulation for each second that you watch, in fs.

    Raises
    ------
    ValueError
        If there are too few cells for the wave, or a word isn't known.

    See Also
    --------
    SchrodingerOperator : The energy levels, with every digit.
    CustomSimulation : Your own equations.
    LightSimulation : Waves of light.

    Notes
    -----
    It solves Schrödinger's equation by the method of Crank and Nicolson, which keeps the total probability. With the mouse you take the
    particle to another place and throw it. ``measure`` finds out where it is, and then it is only there. The slider ``strength`` multiplies the
    potential. ``chart`` knows "energy", "x", "spread" and "probability", which gets less if it leaves through open edges.

    ``run`` needs a unit, as in run("5 fs").

    QuantumSimulation.tunneling, two_wells, trap, double_slit, scattering and atom make some to start with.

    Examples
    --------
    A free electron spreads out by itself:

    >>> s = QuantumSimulation(size=40, width=1)
    >>> print(round(s.spread(), 4), round(s.run("20 fs").spread(), 4))
    1.0 1.5298

    The lowest energies in a box of 1 nm, which are 1, 4 and 9 times the same one:

    >>> s = QuantumSimulation(size=1, level=1)
    >>> [round(e, 4) for e in s.levels(3)]
    [0.376, 1.5041, 3.3843]
    """

    _deepest = floats.inf                       # eV, how deep the potential is where the wave is
    _measures = {"energy": "energy", "x": "mean", "spread": "spread", "probability": "probability"}
    _kept = ("_state",)

    def __init__(self, potential=0, size=20, at=None, width=1, energy=0, angle=0, start=None, level=None, mass=1, edges="walls", cells=None,
                 show="probability", pace=2):
        if edges not in ("walls", "open"):
            raise ValueError(f"edges must be walls or open, not {edges!r}")
        if show not in _SHOWN:
            raise ValueError(f"show must be {' or '.join(_SHOWN)}, not {show!r}")
        flat = isinstance(size, (list, tuple))
        sides = [_number(v, "nm", "the size", above=0) for v in (size if flat else [size])]
        if len(sides) not in (1, 2):
            raise ValueError("the size must be one number for a line, or two for a plane")
        cells = (180 if len(sides) == 2 else 1000) if cells is None else cells
        if isinstance(cells, bool) or not isinstance(cells, int) or not 20 <= cells <= (1000 if len(sides) == 2 else 20000):
            raise ValueError(f"cells must be a whole number from 20 to {1000 if len(sides) == 2 else 20000}")
        self._cell = max(sides) / cells
        self._counts = [max(5, round(v / self._cell)) for v in sides]
        # The wave is 0 at the walls, half a cell and more from the first place.
        self._cell = max(sides) / (max(self._counts) + 1)
        self._dims, self.show_what, self._open = len(sides), show, edges == "open"
        self._size = [self._cell * (n + 1) for n in self._counts]
        self.mass = _electrons(mass)
        self._turn = _KINETIC / self.mass                     # hbar**2/(2*m)
        given = potential if callable(potential) else lambda *place: potential
        self._potential = array("d", [_energy(given(*p)) for p in self.places])
        if all(map(floats.isinf, self._potential)):
            raise ValueError("there are walls everywhere")
        self._slider("strength", 1.0, 0.0, 2.0)
        self._made = None                                     # what the kernel gets, for the slider as it is
        self._width, self._energy = _number(width, "nm", "the width", above=0), _number(energy, "eV", "the energy", low=0)
        self._angle, self._fast = floats.radians(_number(angle, "deg", "the angle")), self._energy
        at = [0.0] * self._dims if at is None else [_number(v, "nm", "the place") for v in (at if isinstance(at, (list, tuple)) else [at])]
        if len(at) != self._dims or any(abs(v) > size / 2 for v, size in zip(at, self._size)):
            raise ValueError("the particle must start at a place inside")
        k = floats.sqrt(self._energy / self._turn)
        if k * self._cell > 0.9:
            raise ValueError(f"the wave needs more cells, at least {floats.ceil(k * max(sides) / 0.8)} for this energy")
        if level is not None:
            self._state = self._level(level)
        elif start is not None:
            waves = [_complex(start(*p)) for p in self.places]
            self._state = self._normal(waves)
        else:
            self._state = self._packet(at, [k * floats.cos(self._angle), k * floats.sin(self._angle)][:self._dims])
        self._begin(_number(pace, "fs", "the pace", above=0) * 1e-15)
        self._high = 1.2 * max(self._densities())

    @property
    def places(self):
        """The middle of each cell, row by row from below: a tuple of numbers in nm for each."""
        if "_places" not in self.__dict__:
            rows = [[(k + 1) * self._cell - size / 2 for k in range(n)] for n, size in zip(self._counts, self._size)]
            self._places = [(x,) for x in rows[0]] if self._dims == 1 else [(x, y) for y in rows[1] for x in rows[0]]
        return self._places

    # ---- waves ----

    def _normal(self, waves):
        waves = [0j if floats.isinf(v) else w for v, w in zip(self._potential, waves)]
        size = floats.sqrt(sum(abs(w) ** 2 for w in waves) * self._cell ** self._dims)
        if not size > 0:
            raise ValueError("this wave is 0 everywhere")
        return array("d", [w.real / size for w in waves] + [w.imag / size for w in waves])

    def _packet(self, at, k, width=None):
        width = width or self._width
        return self._normal([floats.complex_exp(-sum((x - a) ** 2 for x, a in zip(place, at)) / (4 * width ** 2) + 1j * sum(x * w for x, w in zip(place, k)))
                             for place in self.places])

    def _ratios(self, energy, backwards=False):
        """How each number is to the one before it, for Numerov's method, and what each cell is multiplied with."""
        part, strength, last, out, weights = self._cell ** 2 / self._turn / 12, self.strength, floats.inf, [], []
        for v in reversed(self._potential) if backwards else self._potential:
            if floats.isinf(v):
                last = floats.inf
                out.append(floats.inf)
                weights.append(1.0)
                continue
            w = max(0.02, 1 - part * (v * strength - energy))
            last = 12 / w - 10 - 1 / last or 1e-300
            out.append(last)
            weights.append(w)
        return out, weights

    def levels(self, count=1):
        """The lowest energies that it can have, in eV.

        Parameters
        ----------
        count : int, optional
            How many.

        Returns
        -------
        list of float
            The lowest one first.

        Raises
        ------
        ValueError
            In a plane, or if the line has fewer of them.
        """
        if self._dims != 1:
            raise ValueError("levels are only for a line")
        if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= self._counts[0] // 8:
            raise ValueError(f"count must be a whole number from 1 to {self._counts[0] // 8}, or there must be more cells")
        some = [v * self.strength for v in self._potential if not floats.isinf(v)]
        found, floor = [], min(some)
        for n in range(1, count + 1):
            low, high = floor, max(floor, 0.0) + self._turn * (n * floats.pi / self._size[0]) ** 2 + 1e-6

            def below(energy):
                return sum(ratio < 0 for ratio in self._ratios(energy)[0])
            while below(high) < n:
                high += high - floor
            while high - low > 1e-13 * max(abs(low), abs(high), 1e-6) and low < (low + high) / 2 < high:
                middle = (low + high) / 2
                low, high = (low, middle) if below(middle) >= n else (middle, high)
            found.append(high)
            floor = low
        return found

    def _level(self, n):
        energy = self.levels(n)[-1]
        ahead, weights = self._ratios(energy)
        back = self._ratios(energy, True)[0][::-1]
        size = len(ahead)
        # It's put together from both sides where they fit best.
        fits = [floats.inf if floats.isinf(a) else abs(a - (1 / back[k + 1] if k + 1 < size else 0)) for k, a in enumerate(ahead)]
        middle = fits.index(min(fits))
        wave = [0.0] * size
        wave[middle] = 1.0
        for k in range(middle - 1, -1, -1):
            wave[k] = 0.0 if floats.isinf(ahead[k]) else wave[k + 1] / ahead[k]
        for k in range(middle + 1, size):
            wave[k] = 0.0 if floats.isinf(back[k]) else wave[k - 1] / back[k]
        return self._normal([complex(v / w) for v, w in zip(wave, weights)])

    # ---- the motion ----

    def run(self, duration):
        """Let time pass.

        Parameters
        ----------
        duration : str, Quantity or number
            How long, like "5 fs". A plain number is in seconds.

        Returns
        -------
        QuantumSimulation
            This one.

        Raises
        ------
        ValueError
            If that takes more than a million steps.
        """
        if _number(duration, "s", "the duration", low=0) * 1e15 / self._longest() > 1e6:
            raise ValueError('that is too long for a wave that turns so fast. Give it in femtoseconds, like "5 fs"')
        return super().run(duration)

    def _longest(self):
        """The longest step, in fs."""
        some = [max(v * self.strength, -self._deepest) for v in self._potential if not floats.isinf(v)]
        moving = max(self._fast, self._turn / (4 * self._width ** 2)) + max(0.0, -min(some))
        return 0.12 * _HBAR / max(moving, min(max(map(abs, some)), 20 * moving) / 4, 1e-9)

    def _advance(self, duration, budget=0):
        if self._held is not None:
            self._take(self._held[1], [0.0] * self._dims)
            return duration
        time_ = duration * 1e15
        want = self.strength, self._fast
        if self._made is None or self._made[0] != want:
            loss = self._loss() if self._open else array("d", [0.0]) * len(self._potential)
            turns = array("d", [v if floats.isinf(v) else v * self.strength / _HBAR for v in self._potential])
            self._made = want, turns.tobytes(), loss.tobytes(), self._longest()
        _, turns, loss, longest = self._made
        steps = max(1, floats.ceil(time_ / longest))
        done, state = kernels.run_quantum(self._state.tobytes(), self._counts[0], turns, loss,
                                          self._turn / _HBAR / self._cell ** 2, time_ / steps, float(steps), budget)
        self._state = kernels._numbers(state)
        return duration if done >= steps else duration * done / steps

    def _loss(self):
        """Near open edges the wave fades out, so slowly that it doesn't come back."""
        out, fast = array("d"), 2 * floats.sqrt(self._turn * max(self._fast, self._turn / self._width ** 2)) / _HBAR
        for place in self.places:
            most = 0.0
            for v, size in zip(place, self._size):
                wide = 0.15 * size
                most = max(most, 25 * fast / wide * max(0.0, (abs(v) - size / 2 + wide) / wide) ** 3)
            out.append(most)
        return out

    def _take(self, place, k):
        place = list(place)[:self._dims]
        place = [max(-0.45 * size, min(0.45 * size, v)) for v, size in zip(place, self._size)]
        try:
            self._state = self._packet(place, k)
        except ValueError:                                    # in a wall
            pass

    def _throw(self, which, speed):
        k = [v * 1e-15 * _HBAR / (2 * self._turn) for v in speed[:self._dims]]
        size = floats.sqrt(sum(v * v for v in k))
        most = 0.6 / self._cell
        if size > most:
            k = [v * most / size for v in k]
        self._fast = self._turn * sum(v * v for v in k)
        self._take(self._held[1], k)

    def measure(self, width=None):
        """Find out where it is. The answer is random, by the probabilities, and after it the particle is there.

        Parameters
        ----------
        width : number, optional
            How exact this is, as a standard deviation in nm. The more exact, the faster it spreads out again. Otherwise 1/40 of the size.

        Returns
        -------
        float or tuple
            The place, in nm.
        """
        width = max(self._size) / 40 if width is None else _number(width, "nm", "the width", above=0)
        if width < self._cell:
            raise ValueError(f"the width must be at least one cell, {self._cell:.3g} nm")
        place = Random().choices(self.places, self._densities())[0]
        n, near = len(self._potential), [floats.exp(-sum((a - b) ** 2 for a, b in zip(p, place)) / (4 * width ** 2)) for p in self.places]
        self._state = self._normal([complex(self._state[k], self._state[n + k]) * v for k, v in enumerate(near)])
        self._fast = max(self._fast, self._turn / (4 * width ** 2))
        self._touched()
        return place[0] if self._dims == 1 else place

    # ---- how it is now ----

    def _densities(self):
        n = len(self._potential)
        return array("d", [a * a + b * b for a, b in zip(self._state[:n], self._state[n:])])

    def density(self):
        """How likely it is at each of the ``places`` now, for each nm or nm^2."""
        return list(self._densities())

    def probability(self, where=None):
        """How likely it is somewhere, from 0 to 1.

        Parameters
        ----------
        where : function, optional
            For which places: lambda x: x > 0. Without it, everywhere.

        Returns
        -------
        float
            With open edges, it is what hasn't left yet.
        """
        some = self._densities()
        if where is not None:
            some = [v for v, place in zip(some, self.places) if where(*place)]
        return sum(some) * self._cell ** self._dims

    def _average(self, f):
        some = self._densities()
        total = sum(some)
        return sum(v * f(place) for v, place in zip(some, self.places)) / total if total else 0.0

    def mean(self, axis=0):
        """Where it is on average, in nm.

        Parameters
        ----------
        axis : int, optional
            0 for x, 1 for y.
        """
        return self._average(lambda place: place[axis])

    def spread(self, axis=0):
        """How far it is spread out: the standard deviation of its place, in nm.

        Parameters
        ----------
        axis : int, optional
            0 for x, 1 for y.
        """
        middle = self.mean(axis)
        return floats.sqrt(max(0.0, self._average(lambda place: (place[axis] - middle) ** 2)))

    def energy(self):
        """Its average energy now, in eV. It stays the same, unless you change something."""
        n, (nx, *more) = len(self._potential), self._counts
        some, total = self._densities(), 0.0
        for part in (self._state[:n], self._state[n:]):
            for step, line in ((1, nx), (nx, more[0] if more else 0)):
                if not line:
                    continue
                for start in range(0, n, nx) if step == 1 else range(nx):
                    row = [0.0, *part[start:start + line * step:step], 0.0]
                    bent = [a - 2 * b + c for a, b, c in zip(row, row[1:], row[2:])]
                    total += sum(d * d / 12 - b * d for b, d in zip(row[1:], bent))
        moving = total * self._turn / self._cell ** 2 / (sum(some) or 1.0)
        return moving + self.strength * self._average_potential(some)

    def _average_potential(self, some):
        return sum(v * p for v, p in zip(self._potential, some) if p) / (sum(some) or 1.0)

    # ---- showing ----

    def _unit(self):
        return 1e-15, "fs"

    def _text(self):
        return f"x = {self.mean():.4g} nm, spread = {self.spread():.4g} nm" if self._dims == 1 else \
            f"({self.mean():.4g}, {self.mean(1):.4g}) nm"

    def _new_plot(self):
        ends = [(-size / 2, size / 2) for size in self._size]
        if self._dims == 2:
            return Plot(2, *ends, equal=True, x_label="x (nm)", y_label="y (nm)", grid=False)
        return Plot(2, ends[0], (-0.75 * self._high if self.show_what == "wave" else -0.1 * self._high, 1.1 * self._high), x_label="x (nm)", y_label="1/nm")

    def _layers(self, plot):
        some = [abs(v) for v in self._potential if not floats.isinf(v)]
        most = max(some)
        if self._dims == 1:
            xs, wide = [p[0] for p in self.places], self._size[0] / 2
            high = self._high / (2 * most) if most else 0.0

            def line(values):
                return {"places": array("d", [v for pair in zip(xs, values) for v in pair])}
            if most or any(map(floats.isinf, self._potential)):
                plot._add(_LinesLayer(lambda: line([10 * self._high if floats.isinf(v) else v * high * self.strength for v in self._potential]), 2,
                                      plot._changed, {"color": "gray", "width": 1.5}, lambda: f"potential, up to {most * self.strength:.3g} eV"))
            n = len(xs)
            if self.show_what == "wave":
                size = 0.7 * floats.sqrt(self._high)
                plot._add(_LinesLayer(lambda: line([size * v for v in self._state[:n]]), 2, plot._changed, {"color": "#0072b2", "width": 1.2},
                                      "real part of the wave"))
            plot._add(_TouchedLine(lambda: line(self._densities()), 2, plot._changed, {"color": "#d55e00", "width": 2.5},
                                   lambda: f"probability at {self._time_text()}", self._hold, brush=lambda: [[-wide, wide], [0, self._high]]))
            return
        box, n = [(-size / 2, size / 2) for size in self._size], len(self._potential)
        if self.show_what == "wave":
            top = 0.8 * floats.sqrt(self._high)
            values, style = (lambda: self._state[:n]), {"colors": "coolwarm", "limits": (-top, top)}
        else:
            values, style = (lambda: array("d", map(floats.sqrt, self._densities()))), {"colors": "plasma", "limits": (0, 0.8 * floats.sqrt(self._high))}
        plot._add(_ColorsLayer(lambda: {"values": values(), "counts": self._counts, "box": box}, 2, plot._changed, style,
                               lambda: f"{self.show_what} at {self._time_text()}", self._hold, bar=False))
        for name, shades in (("potential", [floats.nan if floats.isinf(v) or abs(v) < 0.1 * most or not most else 1.5 + 1.5 * v / most for v in self._potential]),
                             ("walls", [2.0 if floats.isinf(v) else floats.nan for v in self._potential])):
            if any(v == v for v in shades):
                plot._add(_ColorsLayer(lambda shades=array("d", shades): {"values": shades, "counts": self._counts, "box": box}, 2, plot._changed,
                                       {"colors": "gray", "limits": (0, 3), "smooth": False, "opacity": 1 if name == "walls" else 0.3}, name, bar=False))

    # ---- some to start with ----

    @classmethod
    def tunneling(cls, energy=1, height=1.5, thickness=0.3):
        """An electron flies at a wall that is higher than its energy. A part of the wave gets through.

        Parameters
        ----------
        energy, height : number, optional
            Of the electron and of the wall, in eV.
        thickness : number, optional
            Of the wall, in nm.
        """
        height, thickness = _number(height, "eV", "the height"), _number(thickness, "nm", "the thickness", above=0)
        made = cls(lambda x: height if abs(x - 3) < thickness / 2 else 0, size=40, at=-6, width=1.5, energy=energy, show="wave")
        made._high *= 2.5                                     # where the wave meets the one that comes back, it is higher
        return made

    @classmethod
    def two_wells(cls, distance=1.2):
        """An electron in one of two boxes with a wall between. It goes through the wall to the other one, and comes back, again and again.

        Parameters
        ----------
        distance : number, optional
            How thick the wall is, in nm. The thicker, the longer it takes.
        """
        half = _number(distance, "nm", "the distance", above=0) / 2
        made = cls(lambda x: 0 if half < abs(x) < half + 1.5 else 0.4, size=2 * half + 8, level=1, cells=400, pace=8)
        left, right = made._state, made._level(2)
        n, sign = len(made._potential), 1.0
        middle = n // 2
        if sum(a * b for a, b in zip(left[:middle], right[:middle])) < 0:
            sign = -1.0
        made._state = made._normal([complex(a + sign * b) for a, b in zip(left[:n], right[:n])])
        made._high = 1.2 * max(made._densities())
        made._saved = made._copy()
        return made

    @classmethod
    def trap(cls, period=4):
        """A particle in a trap like a bowl. The packet swings to and fro as a ball would, and keeps its shape.

        Parameters
        ----------
        period : number, optional
            How long it takes to come back, in fs.
        """
        w = 2 * floats.pi / _number(period, "fs", "the period", above=0)
        stiff = (_HBAR * w) ** 2 / (4 * _KINETIC)              # m*w**2/2
        width = floats.sqrt(_KINETIC / (_HBAR * w))
        return cls(lambda x: stiff * x * x, size=20 * width, at=-4 * width, width=width, show="wave", pace=1)

    @classmethod
    def double_slit(cls, distance=2, width=0.6, energy=1.5, show="probability"):
        """An electron that goes through two slits at once. Behind them its wave makes a pattern.

        Parameters
        ----------
        distance, width : number, optional
            Between the middles of the slits, and of each slit, in nm.
        energy : number, optional
            In eV.
        show : str, optional
            "probability" or "wave".
        """
        distance, width = _number(distance, "nm", "the distance", above=0), _number(width, "nm", "the width", above=0)
        made = cls(lambda x, y: floats.inf if abs(x + 3) < 0.1 and abs(abs(y) - distance / 2) > width / 2 else 0, size=(18, 12), cells=240,
                   at=(-6, 0), width=0.9, energy=energy, edges="open", show=show, pace=2)
        made._high *= 0.3                                     # to see the weak wave behind the slits
        return made

    @classmethod
    def scattering(cls, energy=1.5, height=5, radius=0.8, show="wave"):
        """An electron that hits something round. The wave goes away in all directions.

        Parameters
        ----------
        energy, height : number, optional
            Of the electron, and the potential of the thing, in eV. Below 0 it attracts.
        radius : number, optional
            Of the thing, in nm.
        show : str, optional
            "probability" or "wave".
        """
        height, radius = _number(height, "eV", "the height"), _number(radius, "nm", "the radius", above=0)
        return cls(lambda x, y: height if floats.hypot(x, y) < radius else 0, size=(16, 12), cells=220, at=(-4.5, 0), width=1, energy=energy,
                   edges="open", show=show, pace=2)

    @classmethod
    def atom(cls, levels=(2, 3)):
        """A hydrogen atom in a flat world, in several levels at once. Its electron then goes around the nucleus.

        Parameters
        ----------
        levels : tuple of int, optional
            From 2 to 6. In each one the electron goes around as fast as it can, so it isn't at the nucleus.

        Notes
        -----
        In a plane, level n has the energy -13.6 eV/(n - 1/2)**2. With one level, the probability stays as it is. With two, it goes
        around once in h/(E2 - E1), and an atom gives off light with this frequency when it goes from one level to the other.

        Examples
        --------
        >>> from ashmath import QuantumSimulation
        >>> s = QuantumSimulation.atom()
        >>> print(f"{s.energy():.1f} eV")                    # halfway between -13.6/1.5**2 and -13.6/2.5**2
        -4.1 eV
        """
        levels = [levels] if isinstance(levels, int) else list(levels)
        if not levels or any(not isinstance(n, int) or not 2 <= n <= 6 for n in levels):
            raise ValueError("levels must be integers from 2 to 6")
        near = 0.0529177210544                                # nm, the Bohr radius

        def start(x, y):
            r, around, wave = floats.hypot(x, y), floats.atan2(y, x), 0
            for n in levels:
                m, b = n - 1, (n - 0.5) * near
                wave += (r / b) ** m * floats.exp(-r / b) / (b * floats.sqrt(floats.factorial(2 * m + 1))) * 2 ** m * floats.complex_exp(1j * m * around)
            return wave
        wide = (4 * max(levels) + 7) * (max(levels) - 0.5) * near     # there almost nothing of the wave is left
        made = cls(lambda x, y: -_COULOMB / floats.hypot(x, y, near / 20), size=(wide, wide), cells=200, start=start, pace=0.3)
        made._deepest = 2 * _COULOMB / (min(levels) * near)
        return made


_PARTICLES = {"electron": 1.0, "muon": 206.7682827, "proton": 1836.152673426, "neutron": 1838.683662}


def _electrons(value):
    """A mass in masses of an electron."""
    if isinstance(value, str) and value in _PARTICLES:
        return _PARTICLES[value]
    if isinstance(value, (int, float, Num)):
        return _number(value, "", "the mass", above=0)
    return _number(value, "kg", "the mass", above=0) / 9.1093837139e-31


def _energy(value):
    if isinstance(value, (int, float)) and value == floats.inf:
        return floats.inf
    return _number(value, "eV", "the potential")


def _complex(value):
    """A number of the user as a complex one of Python."""
    if isinstance(value, (int, float, complex)):
        return complex(value)
    value = Num(value)
    return complex(float(value.real), float(value.imag))
