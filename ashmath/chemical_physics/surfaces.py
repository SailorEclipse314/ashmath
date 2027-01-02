"""Energies as landscapes: valleys, the passes between them, the paths that reactions take, and atoms that roll over them."""

from array import array

from ..constants import atomic_mass, elementary_charge
from ..core import float_functions as floats
from ..core.functions import exp, sqrt
from ..core.num import Num
from ..core.vector import Vector
from ..measure_theory.integrating import _real, _rounded
from ..stochastic_processes.chances import _count_of, _positive_number, _randomness

__all__ = ["PotentialSurface", "ReactionPath", "muller_brown_surface", "leps_surface", "CollinearReaction"]


def _dot(x, y):
    return sum([a * b for a, b in zip(x, y)])


def _size(x):
    return floats.sqrt(_dot(x, x))


def _shown(x, digits=9, size=None):
    return _rounded(Num(x), digits, size)


class PotentialSurface:
    """An energy that depends on some coordinates, such as the distances of atoms.

    Parameters
    ----------
    function : function
        The energy, as a function of as many numbers as there are coordinates.
    masses : list, optional
        The mass that belongs to each coordinate, for paths and motion. Without it, 1 for all.

    Raises
    ------
    ValueError
        If the masses don't fit to the function.
    ArithmeticError
        From the methods, if there is no such place near the start.

    See Also
    --------
    muller_brown_surface, leps_surface : Well-known ones.
    MolecularHartreeFock.optimized : The best shape and transition states of real molecules.
    minimize : The lowest place of any function.

    Notes
    -----
    A molecule at rest sits in a valley. To react, it must go to another one, and the cheapest way leads over a saddle: the lowest pass, where the energy is largest along the path and lowest across it. That is the
    transition state. If the function is one formula, its slopes are exact. Places have about 9 digits.

    Examples
    --------
    >>> surface = PotentialSurface(lambda x, y: (x**2 - 1)**2 + 2*(y - x**2)**2)
    >>> surface.minimum([0.8, 0.5]), surface.saddle([0.2, 0.1])
    (Vector(1, 1), Vector(0, 0))
    >>> path = surface.reaction_path([0.2, 0.1])
    >>> path.barrier, path.start, path.end
    (1, Vector(-1, 1), Vector(1, 1))
    """

    def __init__(self, function, masses=None):
        from ..core.expressions import _arity
        from ..molecular_quantum_chemistry.density_functional import _backwards, _only
        from ..parallel_computing.arrays import _steps_of
        if not callable(function):
            raise TypeError("the energy must be a function")
        self.function, self.dimension = function, _arity(function)
        if not self.dimension:
            raise ValueError("the function must take one number for each coordinate")
        self.masses = [Num(1)] * self.dimension if masses is None else [_positive_number(m, "a mass") for m in masses]
        if len(self.masses) != self.dimension:
            raise ValueError(f"this needs {self.dimension} masses")
        self._m = [float(m) for m in self.masses]
        try:
            steps, (end,) = _steps_of(function, self.dimension)
            steps, ends = _backwards(steps, end, self.dimension)
            self._steps = [_only(steps, k) for k in [end, *ends]]
        except ValueError:                                                     # not one formula: slopes from differences
            self._steps = None

    def __repr__(self):
        return f"<potential surface of {self.dimension} coordinate{'s' if self.dimension > 1 else ''}>"

    def __call__(self, *place):
        """The energy at a place, given as numbers or as a Vector."""
        return self.function(*[Num(c) for c in self._place(place)])

    def _place(self, place):
        place = place[0] if len(place) == 1 and isinstance(place[0], (list, tuple, Vector)) else place
        if len(place) != self.dimension:
            raise ValueError(f"a place has {self.dimension} coordinates")
        return list(place)

    def _energies(self, places):
        return self._values(0, places)

    def _values(self, k, places):
        from ..quantum_mechanics.many import _apply
        return array("d", _apply(self._steps[k], [array("d", c).tobytes() for c in zip(*places)])).tolist()

    def _energy(self, x):
        if self._steps:
            value = self._energies([x])[0]
            if floats.isfinite(value):
                return value
        return float(self.function(*[Num(c) for c in x]))

    def _slopes(self, places):
        """The slopes at several places."""
        if self._steps:
            rows = list(zip(*[self._values(1 + k, places) for k in range(self.dimension)]))
            if all(floats.isfinite(sum(row)) for row in rows):
                return [list(row) for row in rows]
        out = []
        for x in places:
            row = []
            for k in range(self.dimension):
                h, total = 1e-3 * (1 + abs(x[k])), 0.0
                for j, c in ((1, 3 / 4), (2, -3 / 20), (3, 1 / 60)):
                    sides = []
                    for s in (j, -j):
                        y = list(x)
                        y[k] += s * h
                        sides.append(self._energy(y))
                    total += c * (sides[0] - sides[1])
                row.append(total / h)
            out.append(row)
        return out

    def slope(self, *place):
        """How the energy changes with each coordinate, as a Vector. The force is minus this."""
        return Vector(*[_shown(c, 12, 1e-3) for c in self._slopes([[float(c) for c in self._place(place)]])[0]])

    def _second(self, x):
        n, out = self.dimension, []
        places = []
        steps = [1e-4 * (1 + abs(c)) for c in x]
        for k, h in enumerate(steps):
            for s in (1, -1, 2, -2):
                y = list(x)
                y[k] += s * h
                places.append(y)
        g = self._slopes(places)
        for k, h in enumerate(steps):
            a, b, c, d = g[4 * k:4 * k + 4]
            out.append([(8 * (p - q) - (r - s)) / (12 * h) for p, q, r, s in zip(a, b, c, d)])
        return [[(out[i][j] + out[j][i]) / 2 for j in range(n)] for i in range(n)]

    def curvatures(self, *place):
        """The second derivatives along the main directions, the smallest first. All above 0 in a valley, and one below 0 at a saddle."""
        from ..molecular_quantum_chemistry.integrals import eigen
        return [_shown(v, 8, 1e-2) for v in eigen(self._second([float(c) for c in self._place(place)]))[0]]

    def frequencies(self, *place):
        """The frequencies w of small vibrations in a valley, or at a saddle, with the masses, from ``w^2`` as the curvature for each mass. One below 0 stands for an imaginary one."""
        from ..molecular_quantum_chemistry.integrals import eigen
        H = self._second([float(c) for c in self._place(place)])
        roots = [floats.sqrt(m) for m in self._m]
        values = eigen([[c / (a * b) for c, b in zip(row, roots)] for row, a in zip(H, roots)])[0]
        return [_shown(floats.copysign(floats.sqrt(abs(v)), v), 8, 1e-3) for v in values]

    def _find(self, start, saddle):
        from ..molecular_quantum_chemistry.integrals import eigen
        x, longest = [float(c) for c in start], 0.1 * (1 + max(abs(float(c)) for c in start))
        follow, E = None, self._energy(x)
        for _ in range(500):
            g = self._slopes([x])[0]
            values, vectors = eigen(self._second(x))
            up = None
            if saddle:
                up = 0 if follow is None else max(range(len(x)), key=lambda k: abs(_dot(vectors[k], follow)))
                follow = vectors[up]
            step = [0.0] * len(x)
            for k, (h, v) in enumerate(zip(values, vectors)):
                slope, h = _dot(g, v), abs(h)
                c = -2 * slope / (h + floats.sqrt(h * h + 4 * slope * slope)) if slope else 0.0
                step = [a + (-c if k == up else c) * b for a, b in zip(step, v)]
            size = _size(step)
            if size < 1e-11 * (1 + _size(x)):
                break
            if size > longest:
                step = [c * longest / size for c in step]
            new = [a + b for a, b in zip(x, step)]
            F = self._energy(new)
            if not saddle and F > E + 1e-14 * abs(E) and size > 1e-7 * (1 + _size(x)):
                longest = min(size, longest) / 4
                continue
            x, E = new, F
        else:
            raise ArithmeticError("there is no such place near the start")
        below = sum(1 for v in eigen(self._second(x))[0] if v < 0)
        if below != (1 if saddle else 0):
            raise ArithmeticError(f"the nearest place where the slope is 0 goes down in {below} directions. Start somewhere else")
        return x

    def minimum(self, start):
        """The bottom of the valley below a start, as a Vector."""
        return Vector(*[_shown(c, 9, 1) for c in self._find(self._place((start,)), False)])

    def saddle(self, start):
        """The pass near a start: a transition state, as a Vector."""
        return Vector(*[_shown(c, 9, 1) for c in self._find(self._place((start,)), True)])

    def reaction_path(self, start, step=0.02, most=100_000):
        """From the saddle near a start, down to the valleys on both sides, always along the steepest way with the masses.

        Parameters
        ----------
        start : list or Vector
            A place near the saddle.
        step : number, optional
            How far apart the places on the path are, in units of the coordinates times the roots of the masses.
        most : int, optional
            How many steps at most.

        Returns
        -------
        ReactionPath
            The places and energies.

        Raises
        ------
        ArithmeticError
            If there is no saddle, or a side doesn't end in a valley.
        """
        from ..molecular_quantum_chemistry.integrals import eigen
        h, roots = float(_positive_number(step, "step")), [floats.sqrt(m) for m in self._m]
        top = self._find(self._place((start,)), True)
        H = self._second(top)
        _, vectors = eigen([[c / (a * b) for c, b in zip(row, roots)] for row, a in zip(H, roots)])
        sides = []
        for sign in (-1, 1):
            q = [c * r for c, r in zip(top, roots)]                             # coordinates times the roots of the masses
            direction = vectors[0] if next(c for c in vectors[0] if abs(c) > 1e-9) > 0 else [-c for c in vectors[0]]
            first = min(h, 0.01)
            q = [a + sign * first * b for a, b in zip(q, direction)]
            out, length, E = [], first, self._energy([c / r for c, r in zip(q, roots)])
            out.append((length, [c / r for c, r in zip(q, roots)], E))

            def downhill(q):
                g = [c / r for c, r in zip(self._slopes([[c / r for c, r in zip(q, roots)]])[0], roots)]
                size = _size(g)
                return [-c / size for c in g] if size > 1e-300 else [0.0] * len(g)
            for _ in range(most):
                # Runge and Kutta's method, in short steps so that it can't swing around the valley
                small, moved = h / 4, list(q)
                for _ in range(4):
                    a = downhill(moved)
                    b = downhill([x + small / 2 * c for x, c in zip(moved, a)])
                    c_ = downhill([x + small / 2 * c for x, c in zip(moved, b)])
                    d = downhill([x + small * c for x, c in zip(moved, c_)])
                    moved = [x + small / 6 * (s + 2 * t + 2 * u + v) for x, s, t, u, v in zip(moved, a, b, c_, d)]
                F = self._energy([c / r for c, r in zip(moved, roots)])
                if not floats.isfinite(F) or max(map(abs, moved)) > 1e6:
                    raise ArithmeticError("the path goes on without an end")
                if F >= E - 1e-13 * (abs(E) + 1e-3):
                    break
                length += _size([x - y for x, y in zip(moved, q)])
                q, E = moved, F
                out.append((length, [c / r for c, r in zip(q, roots)], E))
            else:
                raise ArithmeticError("the path doesn't end. Give most= or a larger step")
            try:
                last = self._find(out[-1][1], False)                            # the bottom itself
                away = _size([(x - y) * r for x, y, r in zip(last, out[-1][1], roots)])
                if away < 3 * h + 0.1:
                    out.append((length + away, last, self._energy(last)))
            except ArithmeticError:                                            # a flat end, as for molecules that fly apart
                pass
            sides.append(out)
        points = [(-s, x, E) for s, x, E in reversed(sides[0])] + [(0.0, top, self._energy(top))] + sides[1]
        return ReactionPath(points, len(sides[0]))

    def elastic_band(self, first, last, images=11, steps=5000):
        """The path over the lowest pass between two valleys when nobody knows where the pass is: a chain of places with springs between them that slides down (Jonsson, Mills and Jacobsen, 1998).

        Parameters
        ----------
        first, last : list or Vector
            Places in the two valleys.
        images : int, optional
            How many places the chain has, with both ends.
        steps : int, optional
            How often it slides at most.

        Returns
        -------
        ReactionPath
            The chain. Its highest place climbs up to the saddle itself.

        Raises
        ------
        ArithmeticError
            If the chain doesn't come to rest.

        Examples
        --------
        >>> surface = muller_brown_surface()
        >>> band = surface.elastic_band([-0.558, 1.442], [0.623, 0.028])
        >>> [round(c, 3) for c in band.top], round(band.energies[band.place] - band.energies[0], 2)
        ([-0.822, 0.624], 106.03)
        """
        n = _count_of(images, "images", 3)
        a, b = (self._find(self._place((p,)), False) for p in (first, last))
        x = [[p + (q - p) * k / (n - 1) for p, q in zip(a, b)] for k in range(n)]
        speed, E = [[0.0] * self.dimension for _ in x], [self._energy(p) for p in x]
        stiff = max(1e-3, (max(E) - min(E)) / max(1e-12, _size([p - q for p, q in zip(a, b)]) ** 2))
        dt, calm, alpha = None, 0, 0.1
        for step in range(steps):
            g, E = self._slopes(x), [self._energy(p) for p in x]
            top, force = max(range(1, n - 1), key=lambda k: E[k]), [[0.0] * self.dimension]
            for k in range(1, n - 1):
                before, after = [p - q for p, q in zip(x[k], x[k - 1])], [p - q for p, q in zip(x[k + 1], x[k])]
                up, down = abs(E[k + 1] - E[k]), abs(E[k - 1] - E[k])
                if E[k + 1] > E[k] > E[k - 1]:
                    t = after
                elif E[k + 1] < E[k] < E[k - 1]:
                    t = before
                else:
                    most, least = max(up, down), min(up, down)
                    w, v = (most, least) if E[k + 1] > E[k - 1] else (least, most)
                    t = [w * p + v * q for p, q in zip(after, before)]
                size = _size(t) or 1.0
                t = [c / size for c in t]
                along = _dot(g[k], t)
                if k == top and step > 50:
                    force.append([-c + 2 * along * d for c, d in zip(g[k], t)])
                else:
                    pull = stiff * (_size(after) - _size(before))
                    force.append([-c + (along + pull) * d for c, d in zip(g[k], t)])
            force.append([0.0] * self.dimension)
            most = max(_size(f) for f in force)
            scale = max(1e-6, max(E) - min(E))
            if most < 1e-5 * scale and step > 60:
                break
            if dt is None:
                curve = max(max(abs(v) for row in self._second(p) for v in row) for p in x)
                longest_step = 0.7 / floats.sqrt(max(curve, 2 * stiff, 1e-12))
                dt = longest_step / 5
            # Fire (Bitzek and others, 2006): fall faster while it goes down, and stop when it goes up
            f, v = [c for row in force for c in row], [c for row in speed for c in row]
            power = _dot(f, v)
            if power > 0:
                calm += 1
                ratio = _size(v) / (_size(f) or 1.0)
                v = [(1 - alpha) * p + alpha * ratio * q for p, q in zip(v, f)]
                if calm > 5:
                    dt, alpha = min(dt * 1.1, longest_step), alpha * 0.99
            else:
                v, dt, alpha, calm = [0.0] * len(v), dt * 0.5, 0.1, 0
            v = [p + dt * q for p, q in zip(v, f)]
            d = self.dimension
            speed = [v[k * d:(k + 1) * d] for k in range(n)]
            x = [[p + dt * q for p, q in zip(row, w)] for row, w in zip(x, speed)]
        else:
            raise ArithmeticError("the chain didn't come to rest. Give steps= or other ends")
        points, length = [(0.0, x[0], E[0])], 0.0
        for p, q, e in zip(x, x[1:], E[1:]):
            length += _size([u - v for u, v in zip(q, p)])
            points.append((length, q, e))
        return ReactionPath(points, top)

    def trajectory(self, place, velocity, time, step):
        """How something with the given masses rolls over the surface (Verlet's method).

        Parameters
        ----------
        place, velocity : list or Vector
            At the start.
        time, step : number
            How long, and the length of each step.

        Returns
        -------
        list
            [(time, place, velocity)] after each step.

        Examples
        --------
        >>> spring = PotentialSurface(lambda x: x**2 / 2)
        >>> t, x, v = spring.trajectory([1], [0], 3.14159, 0.001)[-1]                  # half a turn
        >>> round(x[0], 4), round(v[0], 4)
        (-1, 0)
        """
        x, v = [float(c) for c in self._place((place,))], [float(c) for c in self._place((velocity,))]
        h, end = float(_positive_number(step, "step")), float(_positive_number(time, "time"))
        count = max(1, round(end / h))
        h, out = end / count, [(Num(0), Vector(*x), Vector(*v))]
        for k, (x, v) in enumerate(self._rolling(x, v, h, count), 1):
            out.append((Num(k * h), Vector(*x), Vector(*v)))
        return out

    def _rolling(self, x, v, h, count):
        f = [-c / m for c, m in zip(self._slopes([x])[0], self._m)]
        for _ in range(count):
            v = [a + h / 2 * b for a, b in zip(v, f)]
            x = [a + h * b for a, b in zip(x, v)]
            f = [-c / m for c, m in zip(self._slopes([x])[0], self._m)]
            v = [a + h / 2 * b for a, b in zip(v, f)]
            yield x, v


class ReactionPath:
    """A way from one valley over a pass to another one. `PotentialSurface.reaction_path` and `PotentialSurface.elastic_band` make it.

    Parameters
    ----------
    points : list
        (length of the path up to there, place, energy) for each place.
    place : int
        Which one is the pass.

    See Also
    --------
    PotentialSurface : Makes it.

    Examples
    --------
    >>> path = PotentialSurface(lambda x: x**4 - 2*x**2 + x/2).reaction_path([0.1])
    >>> round(path.barrier, 6), round(path.barrier_back, 6), len(path.points) == len(path.energies) == len(path.lengths)
    (1.546256, 0.548251, True)
    """

    def __init__(self, points, place):
        self.lengths = [_shown(s, 9, 1) for s, _, _ in points]
        self.points = [Vector(*[_shown(c, 9, 1) for c in x]) for _, x, _ in points]
        self.energies, self.place = [_shown(E, 10) for _, _, E in points], place

    def __repr__(self):
        return f"<reaction path with a barrier of {self.barrier}>"

    @property
    def start(self):
        """The place where it begins."""
        return self.points[0]

    @property
    def end(self):
        """The place where it ends."""
        return self.points[-1]

    @property
    def top(self):
        """The pass."""
        return self.points[self.place]

    @property
    def barrier(self):
        """How far the pass is above the start."""
        return _shown(self.energies[self.place] - self.energies[0], 9)

    @property
    def barrier_back(self):
        """How far the pass is above the end."""
        return _shown(self.energies[self.place] - self.energies[-1], 9)


def muller_brown_surface():
    """A surface of two coordinates with three valleys and two passes that everyone uses to try out methods (Muller and Brown, 1979).

    Returns
    -------
    PotentialSurface
        The surface.

    See Also
    --------
    leps_surface : One for real atoms.

    Examples
    --------
    >>> surface = muller_brown_surface()
    >>> [round(c, 4) for c in surface.minimum([-0.5, 1.5])], round(surface(surface.minimum([-0.5, 1.5])), 3)
    ([-0.5582, 1.4417], -146.7)
    >>> [round(c, 4) for c in surface.saddle([-0.8, 0.6])]
    [-0.822, 0.6243]
    """
    rows = [(-200, -1, 0, -10, 1, 0), (-100, -1, 0, -10, 0, "0.5"), (-170, "-6.5", 11, "-6.5", "-0.5", "1.5"), (15, "0.7", "0.6", "0.7", -1, 1)]
    rows = [[Num(c) for c in row] for row in rows]

    def V(x, y):
        return sum(A * exp(a * (x - p) ** 2 + b * (x - p) * (y - q) + c * (y - q) ** 2) for A, a, b, c, p, q in rows)
    return PotentialSurface(V)


def leps_surface(depths=("4.7466", "4.7466", "4.7466"), widths=("1.9440", "1.9440", "1.9440"), distances=("0.7414", "0.7414", "0.7414"), sato="0.1475", masses=None):
    """The energy of three atoms A, B and C on a line, by the method of London, Eyring, Polanyi and Sato, as a function of the distances AB and BC.

    Parameters
    ----------
    depths, widths, distances : (number, number, number), optional
        Morse's potential for the pairs AB, BC and AC alone: how deep in eV, its width in 1/angstrom, and the distance in angstrom. Without them, those of hydrogen.
    sato : number, optional
        One number that is chosen to give the right barrier.
    masses : (number, number), optional
        For paths, a mass for each of the two distances.

    Returns
    -------
    PotentialSurface
        In eV, where 0 is one molecule and an atom far away from it: BC and A.

    Raises
    ------
    ValueError
        If a depth, width or distance isn't above 0.

    See Also
    --------
    CollinearReaction : Atoms that roll over it.
    MorsePotential : Two atoms.

    Notes
    -----
    Each pair alone can hold together or push apart, and the formula of London for three electrons mixes the three pairs. For hydrogen the pass is at equal distances, as it should be.

    Examples
    --------
    >>> surface = leps_surface()
    >>> top = surface.saddle([0.9, 0.9])
    >>> [round(c, 3) for c in top], round(surface(top), 3)                           # measured: 0.930 and 0.417 eV
    ([0.926, 0.926], 0.366)
    """
    D, a, r0 = ([_positive_number(c, what) for c in given] for given, what in ((depths, "a depth"), (widths, "a width"), (distances, "a distance")))
    if not len(D) == len(a) == len(r0) == 3:
        raise ValueError("this needs three numbers each, for AB, BC and AC")
    s = _real(sato, "sato")

    def V(x, y):
        J, K = [], []
        for d, w, e, r in zip(D, a, r0, (x, y, x + y)):
            z = exp(-w * (r - e))
            J.append(d / 4 * ((3 + s) * z ** 2 - (2 + 6 * s) * z) / (1 + s))
            K.append(d / 4 * ((1 + 3 * s) * z ** 2 - (6 + 2 * s) * z) / (1 + s))
        return sum(J) - sqrt(((K[0] - K[1]) ** 2 + (K[1] - K[2]) ** 2 + (K[2] - K[0]) ** 2) / 2) + D[1]
    return PotentialSurface(V, masses)


class CollinearReaction:
    """Three atoms on a line: A hits the molecule BC, and maybe takes B away. The atoms move as in classical physics, many times from different starts.

    Parameters
    ----------
    surface : PotentialSurface
        The energy in eV as a function of the distances AB and BC in angstrom, as from `leps_surface`.
    masses : (number, number, number)
        Of A, B and C in atomic mass units.

    Raises
    ------
    ValueError
        If the surface doesn't have two coordinates or a mass isn't above 0.

    See Also
    --------
    leps_surface : A surface.
    TransitionStateRate : Without following the atoms.

    Notes
    -----
    Times are in femtoseconds. Each start has BC swinging with half a quantum in its vibration, at another moment of the swing, which is called a quasiclassical trajectory. Real atoms also go
    through the barrier.

    Examples
    --------
    >>> reaction = CollinearReaction(leps_surface(), (1.008, 1.008, 1.008))
    >>> [reaction.probability(E, 20) for E in (0.1, 0.5)]                          # too slow, and mostly fast enough
    [0, 0.8]
    """

    def __init__(self, surface, masses):
        if not isinstance(surface, PotentialSurface) or surface.dimension != 2:
            raise ValueError("this needs a surface of the two distances")
        a, b, c = (float(_positive_number(m, "a mass")) for m in masses)
        self.surface, self.masses = surface, (a, b, c)
        # The energy of motion with the velocities u, v of the two distances, when the center rests: (p*u^2 + 2*q*u*v + r*v^2)/2
        M = a + b + c
        self._p, self._q, self._r = a * (b + c) / M, a * c / M, c * (a + b) / M
        self._unit = float(elementary_charge.value) / float(atomic_mass.value) * 1e-10                # 1 eV/angstrom for an atomic mass unit, in angstrom/fs^2
        self._far = 8.0
        self._rest = self._bottom()

    def __repr__(self):
        return f"<atoms with the masses {', '.join(str(_shown(m)) for m in self.masses)} on a line>"

    def _bottom(self):
        """(length of BC alone, its energy, its frequency in 1/fs)"""
        E = self.surface._energy
        low = min((E([self._far, 0.3 + 0.01 * k]), 0.3 + 0.01 * k) for k in range(400))[1]
        h = 0.01
        for _ in range(60):
            e = [E([self._far, low + k * h]) for k in (-1, 0, 1)]
            curve = (e[0] - 2 * e[1] + e[2]) / h ** 2
            move = (e[2] - e[0]) / (2 * h) / curve
            low -= move
            if abs(move) < 1e-10:
                break
            h = max(1e-3, h / 2)
        _, b, c = self.masses
        return low, E([self._far, low]), floats.sqrt(curve * self._unit * (b + c) / (b * c))

    def zero_point_energy(self):
        """Half a quantum of the vibration of BC, in eV."""
        return _shown(0.5 * 0.6582119569 * self._rest[2], 7)

    def _push(self, x):
        """How the velocities of the two distances change."""
        f, g = (-c * self._unit for c in self.surface._slopes([x])[0])
        down = self._p * self._r - self._q ** 2
        return (self._r * f - self._q * g) / down, (self._p * g - self._q * f) / down

    def trajectory(self, energy, phase=0, step=0.1, most=100_000):
        """One hit, until something flies away.

        Parameters
        ----------
        energy : number
            Of A and BC towards each other, in eV.
        phase : number, optional
            At which moment of its swing BC starts, from 0 to 1.
        step : number, optional
            In femtoseconds.
        most : int, optional
            How many steps at most.

        Returns
        -------
        list
            [(time, distance AB, distance BC)]
        """
        return [(_shown(t), _shown(x), _shown(y)) for t, x, y in self._run(energy, phase, step, most)]

    def _run(self, energy, phase, step, most):
        E, h = float(_positive_number(energy, "energy")), float(_positive_number(step, "step"))
        _, b, c = self.masses
        length, bottom, w = self._rest
        mu = b * c / (b + c)
        # BC alone swings from its shortest place, for a part of its time
        want = bottom + 0.5 * 0.6582119569 * w
        V = self.surface._energy
        low, high = 0.3, length
        for _ in range(60):
            middle = (low + high) / 2
            low, high = (middle, high) if V([self._far, middle]) > want else (low, middle)
        y, v = high, 0.0

        def pull(y):
            return -self.surface._slopes([[self._far, y]])[0][1] * self._unit / mu
        states, f = [(y, v)], pull(y)
        while len(states) < 100_000:
            v += h / 2 * f
            y += h * v
            f = pull(y)
            v += h / 2 * f
            states.append((y, v))
            if len(states) > 4 and states[-2][1] < 0 <= v:
                break
        y, v = states[int(float(phase) % 1 * (len(states) - 1))]
        # A starts where the force is small: 4 angstrom from the center of BC
        u = -floats.sqrt(2 * E * self._unit * (self.masses[0] + b + c) / (self.masses[0] * (b + c)))       # of A to the center of BC
        place, speed = [4.0 + length - c / (b + c) * (y - length), y], [u - c / (b + c) * v, v]
        out, t = [(0.0, *place)], 0.0
        push = self._push(place)
        for _ in range(most):
            speed = [a + h / 2 * g for a, g in zip(speed, push)]
            place = [a + h * s for a, s in zip(place, speed)]
            push = self._push(place)
            speed = [a + h / 2 * g for a, g in zip(speed, push)]
            t += h
            out.append((t, *place))
            if max(place) > length + 4.5 and place[0 if place[0] > place[1] else 1] > out[-2][1 if place[0] > place[1] else 2]:
                return out
        raise ArithmeticError("the atoms stay together for too long")

    def reacts(self, energy, phase=0, step=0.1):
        """Does A take B away?

        >>> CollinearReaction(leps_surface(), (1.008, 1.008, 1.008)).reacts(0.5)
        True
        """
        _, x, y = self._run(energy, phase, step, 100_000)[-1]
        return y > x

    def probability(self, energy, count=50, seed=None):
        """Which part of the hits with an energy in eV react. The moments of the swing are spread evenly, or by chance with a seed."""
        n = _count_of(count, "count", 1)
        phases = [(k + 0.5) / n for k in range(n)]
        if seed is not None:
            random = _randomness(seed)
            phases = [random.random() for _ in range(n)]
        return Num(sum(self.reacts(energy, p) for p in phases)) / n
