"""Conservation laws: what flows out of one place flows into the next one. Traffic, shallow water, gases, and your own."""

from ..core.expressions import _arity
from ..core.float_functions import sqrt
from ..core.vector import _is_function
from .numbers import _count, _flat, _Given, _out, _positive, _real
from .riemann import _gas_riemann, _scalar_riemann, _water_riemann
from .volumes import _on_line, _on_triangles

__all__ = ["ConservationLaw"]


# ---------------------------------------------------------------------------
# A kind of flow works with states w, lists of floats such as [density, speed, pressure]:
#   kept(w)            what is conserved, such as [density, momentum, energy]
#   state(q)           back
#   flux(w, nx, ny)    how much of it flows across a line of length 1 with this normal
#   speeds(w, nx, ny)  the lowest and the highest speed of the waves in that direction
#   turned(w, nx, ny)  the state on the other side of a wall, or None
# ---------------------------------------------------------------------------

class _Kind:
    turned = None

    def between(self, v, w, nx, ny):
        """The flux where the states v and w meet, after Harten, Lax and van Leer."""
        a, b = self.speeds(v, nx, ny)
        c, d = self.speeds(w, nx, ny)
        low, high = min(a, c), max(b, d)
        if low >= 0:
            return self.flux(v, nx, ny), high
        if high <= 0:
            return self.flux(w, nx, ny), -low
        f, g, p, q = self.flux(v, nx, ny), self.flux(w, nx, ny), self.kept(v), self.kept(w)
        return [(high * x - low * y + low * high * (t - s)) / (high - low) for x, y, s, t in zip(f, g, p, q)], max(high, -low)


class _Own(_Kind):
    """From functions that someone gave."""

    def __init__(self, flux, speed, n, dimensions):
        self.n, self.dimensions = n, dimensions
        names = tuple(f"u{k + 1}" for k in range(n)) if n > 1 else ("u",)
        self.f = _Given(flux, names, "the flux", (n * dimensions,))
        self.given = None
        if speed is not None:
            if _is_function(speed) and dimensions == 2 and _arity(speed) == n + 2:
                self.given, self.normal = _Given(speed, (*names, "nx", "ny"), "the speed", (1, 2)), True
            else:
                self.given, self.normal = _Given(speed, names, "the speed", (1, 2)), False
        elif n > 2:
            raise ValueError("for more than 2 unknown functions, also give speed: a function of them that gives the lowest and the highest speed of the waves")
        self.slopes = None if speed is not None else self.f.slopes()

    def kept(self, w):
        return w

    state = kept

    def flux(self, w, nx, ny):
        f = self.f(*w)
        if self.n * self.dimensions == 1:
            return [f * nx]
        return [f[k] * nx + f[k + self.n] * ny for k in range(self.n)] if self.dimensions == 2 else [v * nx for v in f]

    def speeds(self, w, nx, ny):
        if self.given is not None:
            s = self.given(*w, nx, ny) if self.normal else self.given(*w)
            if isinstance(s, float):
                return -abs(s), abs(s)
            low, high = min(s), max(s)
            if self.dimensions == 2 and not self.normal:
                low, high = -max(abs(low), abs(high)), max(abs(low), abs(high))
            return (low, high) if nx >= 0 or self.dimensions == 2 else (-high, -low)
        rows, n = self.slopes(*w), self.n
        if self.dimensions == 2:
            rows = [[a * nx + b * ny for a, b in zip(rows[k], rows[k + n])] for k in range(n)]
        else:
            rows = [[a * nx for a in row] for row in rows]
        if n == 1:
            return rows[0][0], rows[0][0]
        half, det = (rows[0][0] + rows[1][1]) / 2, rows[0][0] * rows[1][1] - rows[0][1] * rows[1][0]
        root = half * half - det
        if root < 0:
            if root < -1e-9 * (half * half + abs(det)):
                raise ValueError(f"these equations have no real wave speeds at {[float(f'{v:.4g}') for v in w]}, so they don't describe waves")
            root = 0.0
        return half - sqrt(root), half + sqrt(root)

    def between(self, v, w, nx, ny):
        if self.n > 1:
            return super().between(v, w, nx, ny)
        # one function: the lowest or highest flux between both values, as Godunov has it. The flux may have any form.
        a, b = v[0], w[0]
        if a == b:
            s = self.speeds(v, nx, ny)
            return self.flux(v, nx, ny), max(abs(s[0]), abs(s[1]))
        us = [a + (b - a) * k / 6 for k in range(7)]
        ends = [self.speeds([u], nx, ny) for u in (us[0], us[3], us[6])]
        if self.given is None and ends[0] == ends[1] == ends[2]:                        # everything moves at the same speed
            return self.flux(v if ends[0][0] >= 0 else w, nx, ny), max(abs(ends[0][0]), abs(ends[0][1]))
        fs = [self.flux([u], nx, ny)[0] for u in us]
        speeds = [self.speeds([u], nx, ny) for u in us]
        fastest = max(max(-s[0], s[1]) for s in speeds)
        best = min(range(7), key=fs.__getitem__) if a < b else max(range(7), key=fs.__getitem__)
        out = fs[best]
        if 0 < best < 6:                                         # it bends here, so look between the neighbors
            p, q, r = fs[best - 1], fs[best], fs[best + 1]
            bend = p - 2 * q + r
            if bend:
                u = us[best] + (us[1] - us[0]) * (p - r) / (2 * bend)
                out = (min if a < b else max)(out, self.flux([u], nx, ny)[0])
        return [out], fastest


class _Water(_Kind):
    def __init__(self, g, dimensions):
        self.g, self.dimensions, self.n = g, dimensions, 1 + dimensions

    def kept(self, w):
        return [w[0], *[w[0] * v for v in w[1:]]]

    def state(self, q):
        if q[0] <= 1e-9:                                         # dry
            return [max(q[0], 0.0)] + [0.0] * self.dimensions
        return [q[0], *[m / q[0] for m in q[1:]]]

    def flux(self, w, nx, ny):
        h, p = w[0], self.g * w[0] ** 2 / 2
        if self.dimensions == 1:
            return [h * w[1] * nx, (h * w[1] ** 2 + p) * nx]
        across = w[1] * nx + w[2] * ny
        return [h * across, h * w[1] * across + p * nx, h * w[2] * across + p * ny]

    def speeds(self, w, nx, ny):
        across = w[1] * nx + (w[2] * ny if self.dimensions == 2 else 0.0)
        c = sqrt(self.g * max(w[0], 0.0))
        return across - c, across + c

    def between(self, v, w, nx, ny):
        if v[0] <= 1e-9 or w[0] <= 1e-9:                         # the front on dry ground runs at twice the speed of waves
            wet, sign = (v, 1) if w[0] <= 1e-9 else (w, -1)
            low, high = self.speeds(wet, nx, ny)
            c = (high - low) / 2
            low, high = (low, high + c) if sign > 0 else (low - c, high)
            f, g, p, q = self.flux(v, nx, ny), self.flux(w, nx, ny), self.kept(v), self.kept(w)
            low, high = min(low, 0.0), max(high, 0.0)
            if high - low <= 0:
                return f, 0.0
            return [(high * x - low * y + low * high * (t - s)) / (high - low) for x, y, s, t in zip(f, g, p, q)], max(high, -low)
        return super().between(v, w, nx, ny)

    def turned(self, w, nx, ny):
        if self.dimensions == 1:
            return [w[0], -w[1]]
        across = 2 * (w[1] * nx + w[2] * ny)
        return [w[0], w[1] - across * nx, w[2] - across * ny]


class _Gas(_Kind):
    def __init__(self, gamma, dimensions):
        self.gamma, self.dimensions, self.n = gamma, dimensions, 2 + dimensions

    def kept(self, w):
        d, p, v = w[0], w[-1], w[1:-1]
        return [d, *[d * u for u in v], p / (self.gamma - 1) + d * sum([u * u for u in v]) / 2]

    def state(self, q):
        d = q[0]
        if not d > 0:
            raise ArithmeticError("the density got negative")
        v = [m / d for m in q[1:-1]]
        p = (self.gamma - 1) * (q[-1] - d * sum([u * u for u in v]) / 2)
        if not p > 0:
            raise ArithmeticError("the pressure got negative")
        return [d, *v, p]

    def flux(self, w, nx, ny):
        d, p = w[0], w[-1]
        across = w[1] * nx + (w[2] * ny if self.dimensions == 2 else 0.0)
        if self.dimensions == 1:
            return [d * across, d * w[1] * across + p * nx, across * (p * self.gamma / (self.gamma - 1) + d * w[1] ** 2 / 2)]
        return [d * across, d * w[1] * across + p * nx, d * w[2] * across + p * ny,
                across * (p * self.gamma / (self.gamma - 1) + d * (w[1] ** 2 + w[2] ** 2) / 2)]

    def speeds(self, w, nx, ny):
        across = w[1] * nx + (w[2] * ny if self.dimensions == 2 else 0.0)
        c = sqrt(self.gamma * w[-1] / w[0])
        return across - c, across + c

    def between(self, v, w, nx, ny):
        """As above, but it also sees the edge between two gases that move together (Toro)."""
        a, b = self.speeds(v, nx, ny)
        c, d = self.speeds(w, nx, ny)
        low, high = min(a, c), max(b, d)
        if low >= 0:
            return self.flux(v, nx, ny), high
        if high <= 0:
            return self.flux(w, nx, ny), -low
        u1, u2 = (a + b) / 2, (c + d) / 2
        m1, m2 = v[0] * (low - u1), w[0] * (high - u2)
        middle = (w[-1] - v[-1] + m1 * u1 - m2 * u2) / (m1 - m2)
        z, m, u, end = (v, m1, u1, low) if middle >= 0 else (w, m2, u2, high)
        density = m / (end - middle)
        q, f = self.kept(z), self.flux(z, nx, ny)
        more = middle - u
        star = [density, density * (z[1] + more * nx)]
        if self.dimensions == 2:
            star.append(density * (z[2] + more * ny))
        star.append(density * (q[-1] / z[0] + more * (middle + z[-1] / m)))
        return [x + end * (s - y) for x, y, s in zip(f, q, star)], max(high, -low)

    def turned(self, w, nx, ny):
        if self.dimensions == 1:
            return [w[0], -w[1], w[2]]
        across = 2 * (w[1] * nx + w[2] * ny)
        return [w[0], w[1] - across * nx, w[2] - across * ny, w[3]]


class ConservationLaw:
    """An equation du/dt + d flux(u)/dx = source, or the same in the plane, for things that only move and never get lost.

    Parameters
    ----------
    flux : function
        How much flows, from u. For several unknown functions it takes all of them and gives a list. In the plane it gives a pair: what flows along x, and along y.
    speed : function, optional
        The largest speed of the waves, or the lowest and the highest, from the same inputs. In the plane it can also take the direction (nx, ny) after them. You only need it for
        3 or more unknown functions.
    source : function, optional
        What comes in from outside: a function of x (in the plane x and y) and then the unknown functions, which gives a number or a list.
    dimensions : int, optional
        1 for a line, 2 for the plane.

    Raises
    ------
    ValueError
        If the parts don't fit together.

    See Also
    --------
    ConservationLaw.gas, ConservationLaw.shallow_water, ConservationLaw.traffic : Ready ones.
    FiniteElements : For things that spread smoothly.
    FlowSimulation : Wind around things, to watch.

    Notes
    -----
    Such equations make shocks: jumps that move, even from a smooth start. Methods that look for derivatives fail there. `solve` uses finite volumes. It
    only keeps track of how much is in each cell, and works out what flows between neighbors from two states that meet (Godunov). So nothing gets lost, and shocks have the right speed.

    `riemann` is the exact solution if there are two different states at the start, one on each side.

    Examples
    --------
    Burgers' equation, where high parts overtake the low ones:

    >>> law = ConservationLaw(lambda u: u**2/2)
    >>> u = law.solve(lambda x: sin(2*pi()*x), (0, 1), 0.5, cells=100, boundary="periodic")
    >>> u
    <solution of a conservation law on 100 cells up to t = 0.5>
    >>> round(u(0.5, 0.3), 2)
    0.45

    The shock between 1 and 0 moves with the speed 1/2:

    >>> law.riemann(1, 0)
    <shock at 0.5*t>
    """

    def __init__(self, flux, speed=None, source=None, dimensions=1):
        if dimensions not in (1, 2) or isinstance(dimensions, bool):
            raise ValueError("dimensions must be 1 or 2")
        if not _is_function(flux):
            raise TypeError("the flux must be a function, like lambda u: u**2/2")
        self._start(_Own(flux, speed, _arity(flux), dimensions), "a conservation law", source)

    def _start(self, kind, name, source=None):
        self._kind, self._name, self.dimensions, self.unknowns = kind, name, kind.dimensions, kind.n
        self._source = None
        if source is not None:
            places = ("x", "y")[:self.dimensions]
            self._source = _Given(source, (*places, *[f"u{k + 1}" for k in range(kind.n)]), "the source", (kind.n,))

    @classmethod
    def _of(cls, kind, name, source=None):
        self = object.__new__(cls)
        self._start(kind, name, source)
        return self

    @classmethod
    def traffic(cls, speed=1, jam=1):
        """Cars on a road, by Lighthill, Whitham and Richards: with u cars per length they drive speed*(1 - u/jam), so nobody moves at the density `jam`.

        >>> ConservationLaw.traffic(speed=100, jam=150).riemann(30, 150)      # the end of a jam moves back
        <shock at -20*t>
        """
        v, most = _positive(speed, "the speed"), _positive(jam, "jam")
        law = cls(lambda u: _out(v) * u * (1 - u / _out(most)))
        law._name = "traffic"
        return law

    @classmethod
    def shallow_water(cls, g="9.81", dimensions=1, source=None):
        """Water that is much wider than deep. A state is [depth, speed], or [depth, speed along x, speed along y] in the plane. A depth of 0 is dry ground.

        >>> dam = ConservationLaw.shallow_water().riemann([2, 0], [1, 0])
        >>> dam
        <fan from -4.4294*t to -2.4707*t, shock at 4.1831*t>
        """
        return cls._of(_Water(_positive(g, "g"), _dimensions(dimensions)), "shallow water", source)

    @classmethod
    def gas(cls, gamma="1.4", dimensions=1, source=None):
        """A gas without friction (Euler's equations). A state is [density, speed, pressure], or [density, speed along x, speed along y, pressure] in the plane. gamma is the ratio of the
        heat capacities.

        >>> tube = ConservationLaw.gas().riemann([1, 0, 1], ["0.125", 0, "0.1"])      # Sod's shock tube
        >>> tube
        <fan from -1.1832*t to -0.070273*t, contact at 0.92745*t, shock at 1.7522*t>
        >>> tube(1)
        Vector(0.265573711705307, 0.92745262004895, 0.303130178050647)
        """
        gamma = _real(gamma, "gamma")
        if gamma <= 1:
            raise ValueError("gamma must be above 1")
        return cls._of(_Gas(gamma, _dimensions(dimensions)), "a gas", source)

    def __repr__(self):
        return f"<conservation law for {self.unknowns} unknown function{'s' * (self.unknowns != 1)}>" if isinstance(self._kind, _Own) else f"<conservation law of {self._name}>"

    def _state(self, w, what):
        """A state that someone gave, as a list of floats."""
        w = [_real(v, what) for v in _flat([w])]
        if len(w) != self.unknowns:
            raise ValueError(f"{what} needs {self.unknowns} number{'s' * (self.unknowns != 1)}, not {len(w)}")
        self._check(w)
        return w

    def _check(self, w):
        if isinstance(self._kind, _Water) and w[0] < 0:
            raise ValueError("the depth must be 0 or more")
        if isinstance(self._kind, _Gas) and not (w[0] > 0 and w[-1] > 0):
            raise ValueError("the density and the pressure of a gas must be above 0")

    def riemann(self, left, right):
        """The exact solution if at the start the state is left for x < 0 and right for x > 0.

        Parameters
        ----------
        left, right : number or list
            The states.

        Returns
        -------
        RiemannSolution
            A function of x/t.

        Raises
        ------
        ValueError
            For your own equations with several unknown functions, and in the plane.

        Examples
        --------
        >>> fan = ConservationLaw(lambda u: u**2/2).riemann(0, 1)
        >>> fan, fan(0.25)
        (<fan from 0*t to 1*t>, 0.25)
        """
        if self.dimensions == 2:
            raise ValueError("this works on a line")
        left, right = self._state(left, "the left state"), self._state(right, "the right state")
        if isinstance(self._kind, _Gas):
            return _gas_riemann(self._kind.gamma, left, right)
        if isinstance(self._kind, _Water):
            return _water_riemann(self._kind.g, left, right)
        if self.unknowns > 1:
            raise ValueError("riemann knows gases, shallow water, and all equations for one unknown function")
        return _scalar_riemann(self._kind, left[0], right[0])

    def solve(self, start, domain, time, cells=200, boundary="open", adapt=0, frames=100, most=100000):
        """What happens from a start on.

        Parameters
        ----------
        start : number, list or function
            The state at the time 0, or a function of x (in the plane of x and y) that gives it.
        domain : tuple or TriangleMesh
            Where: an interval (a, b), or a mesh for the plane, or a shape such as a Polygon.
        time : number
            How long.
        cells : int, optional
            How many cells the interval has. In the plane, each triangle is a cell.
        boundary : str, number, list, function or dict, optional
            What is at the ends: "open" lets everything out, "wall" lets nothing through, "periodic" joins both ends of an interval, and a state, or a function of t that gives one, is what comes in.
            For different ends use a dict: "left" and "right", or the names of the mesh's edges.
        adapt : int, optional
            On a line: cells near shocks and other sudden changes are cut in half up to so many times, and joined again later.
        frames : int, optional
            How many times are kept, evenly.
        most : int, optional
            The most steps in time.

        Returns
        -------
        FiniteVolumeSolution
            u(t, x) or u(t, x, y).

        Raises
        ------
        ValueError
            If the parts don't fit together.
        ArithmeticError
            If it needs too many steps, or a gas gets a negative pressure.

        Examples
        --------
        >>> tube = ConservationLaw.gas()
        >>> u = tube.solve(lambda x: [1, 0, 1] if x < 0 else ["0.125", 0, "0.1"], (-1, 1), 0.4, cells=40, adapt=4)
        >>> u.cells(0.4) < 200                       # 640 even cells would be as fine
        True
        >>> abs(u(0.4, 0.5)[0] - tube.riemann([1, 0, 1], ["0.125", 0, "0.1"])(1.25)[0]) < 0.005
        True
        """
        time, frames, most = _positive(time, "the time"), _count(frames, "frames"), _count(most, "most")
        adapt = _count(adapt, "adapt", 0)
        if self.dimensions == 1:
            if not isinstance(domain, (tuple, list)) or len(domain) != 2:
                raise ValueError("the domain must be an interval (a, b)")
            return _on_line(self, self._starting(start, ("x",)), domain, time, _count(cells, "cells", 2), boundary, adapt, frames, most)
        if adapt:
            raise ValueError("adapt works on a line. In the plane, give a mesh with smaller triangles in some places")
        return _on_triangles(self, self._starting(start, ("x", "y")), domain, time, boundary, frames, most)

    def _starting(self, start, names):
        f = _Given(start, names, "the start", (self.unknowns,))

        def state(*x):
            w = f(*x)
            w = [w] if isinstance(w, float) else list(w)
            self._check(w)
            return w
        return state


def _dimensions(d):
    if d not in (1, 2) or isinstance(d, bool):
        raise ValueError("dimensions must be 1 or 2")
    return d
