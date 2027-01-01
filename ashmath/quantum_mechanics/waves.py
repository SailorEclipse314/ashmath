"""Wave functions in one, two, three and more dimensions: probabilities, means, momentum, currents and motion in time."""

from bisect import bisect_right
from functools import lru_cache

from ..calculus.derivatives import derivative
from ..calculus.quadrature import gauss_rule
from ..calculus.vector_calculus import partial
from ..core import float_functions as floats
from ..core.expressions import _arity
from ..core.functions import cosh, exp, pi, sin, sinh, sqrt
from ..core.num import I, Num
from ..core.vector import Vector
from ..measure_theory.integrating import _as_set, _ends, _infinite, _real, _rounded
from ..stochastic_processes.chances import _count_of, _positive_number, _randomness

__all__ = ["WaveFunction", "free_propagator"]

DIGITS = 14                                    # of means and probabilities
_SIZES = (24, 36, 54, 80, 120, 180, 270, 400)  # points for each piece of a line
_MOST = 300000                                 # points in all


# ----- rules for integrals -----

@lru_cache(maxsize=256)
def _unit_rule(kind, n, precision):
    """Points and weights for an interval of length 1, for (0, inf), or for the whole line."""
    if kind == "finite":
        return [((1 + t) / 2, w / 2) for t, w in zip(*gauss_rule("legendre", n))]
    out = []
    if kind == "line":                          # x = sinh(t): also for functions that die away like exp(-x)
        h = Num(10) / n
        for k in range(n + 1):
            t = h * k - 5
            out.append((sinh(t), h * cosh(t)))
        return out
    low, high = Num("-3.6"), Num("5.4")         # x = exp(t - exp(-t)), which goes to 0 and to inf very fast
    h = (high - low) / n
    for k in range(n + 1):
        t = low + h * k
        x = exp(t - exp(-t))
        out.append((x, h * x * (1 + exp(-t))))
    return out


class _Axis:
    """Where one coordinate goes, and the weight of its length, such as r**2."""

    line = False                                # does it stand for the whole line, although it has ends?

    def __init__(self, low, high, breaks=(), weight=None, center=None, scale=None):
        self.low, self.high, self.weight = low, high, weight
        self.breaks = sorted(b for b in map(Num, breaks) if (_infinite(low) or b > low) and (_infinite(high) or b < high))
        self.center, self.scale = center, scale

    def fitted(self, density):
        """The same with a center and a scale where the density is, if an end is infinite."""
        if self.scale is not None or not (_infinite(self.low) or _infinite(self.high)):
            return self
        center = Num(0) if _infinite(self.low) and _infinite(self.high) else self.high if _infinite(self.low) else self.low
        scale = Num(1)
        for step in range(3):
            rule = _Axis(self.low, self.high, self.breaks, self.weight, center, scale).rule(200 if step == 0 else 80)
            sums = [Num(0)] * 3
            for x, w in rule:
                d = w * density(x)
                for k in range(3):
                    sums[k] += d * x ** k
            if not sums[0] > 0:
                raise ValueError("this function is 0 everywhere that was tried. Give at= and width=, or the interval")
            mean = sums[1] / sums[0]
            spread = sqrt(abs(sums[2] / sums[0] - mean ** 2))
            if spread < Num("1e-30"):
                break
            scale = spread * (1 if _infinite(self.low) and _infinite(self.high) else 2)
            if _infinite(self.low) and _infinite(self.high):
                center = mean
        return _Axis(self.low, self.high, self.breaks, self.weight, center, scale)

    def rule(self, n):
        """[(point, weight)] with about n points for each piece."""
        center, scale = Num(0) if self.center is None else self.center, self.scale or Num(1)
        places, out = [self.low] + self.breaks + [self.high], []
        for a, b in zip(places, places[1:]):
            if _infinite(a) and _infinite(b):
                out += [(center + scale * x, scale * w) for x, w in _unit_rule("line", n, Num.precision)]
            elif _infinite(a) or _infinite(b):
                end, sign = (a, 1) if _infinite(b) else (b, -1)
                size = max(scale, abs(center - end) / 2)
                out += [(end + sign * size * x, size * w) for x, w in _unit_rule("half", n, Num.precision)]
            else:
                pieces = 1 if n <= 120 else n // 50
                size = (b - a) / pieces
                out += [(a + size * (k + x), size * w) for k in range(pieces)
                        for x, w in _unit_rule("finite", n if pieces == 1 else 50, Num.precision)]
        return out if self.weight is None else [(x, w * self.weight(x)) for x, w in out]

    def part(self, low, high):
        """Only the piece from low to high, or None."""
        low = self.low if _infinite(low) or not _infinite(self.low) and low < self.low else low
        high = self.high if _infinite(high) or not _infinite(self.high) and high > self.high else high
        if not _infinite(low) and not _infinite(high) and low >= high:
            return None
        center, scale = Num(0) if self.center is None else self.center, self.scale or Num(1)
        breaks = list(self.breaks)
        if _infinite(self.low) or _infinite(self.high):   # a long piece is cut where the function is
            breaks += [center + scale * k for k in (-8, -4, -2, 0, 2, 4, 8)]
        return _Axis(low, high, breaks, self.weight, center, scale)


def _settle(f, axes, digits=DIGITS):
    """The integral of f over a box, with more and more points until the digits stay the same."""
    if len(axes) > 1:
        return _joined(f, axes, min(digits, 12 if len(axes) == 2 else 9))
    old, gap = None, None
    for n in _SIZES:
        total, size = _sum(f, [axes[0].rule(n)])
        if old is not None:
            gap = abs(total - old)
            if gap <= max(size, Num("1e-30")) * Num(10) ** -(digits + 1):
                return _rounded(total, digits, size)
        old = total
    size = max(size, Num("1e-30"))
    sure = len(str(int(size / max(gap if gap is not None else size, size * Num(10) ** -digits)))) - 1
    if sure < 4:
        raise ArithmeticError("the integral doesn't settle down. If the function has corners or jumps, give their places as breaks. "
                              "If it's narrow and far from 0, give at= and width=")
    return _rounded(old, min(sure, digits), size)


def _joined(f, axes, digits):
    """The integral over several coordinates. Lines through the function say how many points each coordinate needs."""
    spots = []
    for axis in axes:
        if not _infinite(axis.low) and not _infinite(axis.high):
            spots.append([axis.low + (axis.high - axis.low) * Num(c) for c in ("0.31", "0.62", "0.83")])
        else:
            center, scale = axis.center or Num(0), axis.scale or Num(1)
            outward = [center + scale * Num(c) for c in ("-0.6", "0.4", "1.1")]
            spots.append([c if _infinite(axis.low) or c > axis.low else axis.low + scale * Num("0.3") for c in outward])
    sizes, count = [], 1
    for k, axis in enumerate(axes):
        old, needed = None, _SIZES[-1]
        for before, n in zip((0, 6, 10, 16) + _SIZES, (6, 10, 16) + _SIZES):
            new = [_sum(lambda x, j=j: f(*[x if i == k else spots[i][(i + j) % 3] for i in range(len(axes))]), [axis.rule(n)])
                   for j in range(3)]
            if old is not None and all(abs(a[0] - b[0]) <= b[1] * Num(10) ** -(digits + 2) for a, b in zip(old, new)):
                needed = before
                break
            old = new
        sizes.append(needed)
        count *= needed
    if count > _MOST * (10 if len(axes) < 3 else 2):
        raise ArithmeticError("this needs too many points. If the function has corners or jumps, give their places as breaks. "
                              "If it's a product, give a list with a function for each coordinate")
    total, size = _sum(f, [axis.rule(n) for axis, n in zip(axes, sizes)])
    return _rounded(total, digits, max(size, Num("1e-30")))


def _sum(f, rules):
    if len(rules) == 1:
        total = size = Num(0)
        for x, w in rules[0]:
            v = w * f(x)
            total += v
            size += abs(v)
        return total, size
    total = size = Num(0)
    for x, w in rules[0]:
        a, b = _sum(lambda *rest, x=x: f(x, *rest), rules[1:])
        total += w * a
        size += abs(w) * b
    return total, size


def _number(f):
    return lambda *x: Num(f(*x))


# ----- coordinates -----

_SYSTEMS = {"cartesian": None, "polar": 2, "spherical": 3}


def _axes_of(coordinates, on, dimension, breaks, at, width):
    if coordinates not in _SYSTEMS:
        raise ValueError('coordinates must be "cartesian", "polar" or "spherical"')
    if coordinates != "cartesian":
        if dimension != _SYSTEMS[coordinates]:
            raise ValueError(f"{coordinates} coordinates are {_SYSTEMS[coordinates]} numbers, but the function takes {dimension}")
        from ..calculus.series import inf
        turn = _Axis(Num(0), 2 * pi())
        radius = (Num(0), inf) if on is None else _interval(on)
        if coordinates == "polar":
            return [_Axis(*radius, breaks, lambda r: r), turn]
        return [_Axis(*radius, breaks, lambda r: r * r), _Axis(Num(0), pi(), (), sin), turn]
    each = [on] * dimension if on is None or isinstance(on, str) or not isinstance(on[0], (tuple, list, str)) else list(on)
    if len(each) != dimension:
        raise ValueError(f"here are {len(each)} intervals for {dimension} coordinates")
    spots = at if isinstance(at, (tuple, list, Vector)) else [at] * dimension
    return [_Axis(*_interval(s), breaks, None, None if c is None else _real(c), None if width is None else _positive_number(width, "width"))
            for s, c in zip(each, spots)]


def _interval(S):
    ends = list(_ends(_as_set(S)))
    if len(ends) != 1:
        raise ValueError("each coordinate needs one interval")
    return ends[0]


class _Factor:
    """A normalized function of one coordinate, its slope, and its axis."""

    def __init__(self, f, axis, slope=None, normalize=True):
        self.raw, self._slope, self.size = f, slope, Num(1)
        g = _number(f)
        self.axis = axis.fitted(lambda x: abs(g(x)) ** 2)
        if normalize:
            total = _settle(lambda x: abs(g(x)) ** 2, [self.axis], 20)
            if not total > 0:
                raise ValueError("the function is 0")
            self.size = 1 / sqrt(total) if abs(total - 1) > Num("1e-19") else Num(1)

    def __call__(self, x):
        x = Num(x)
        if not _infinite(self.axis.low) and x < self.axis.low or not _infinite(self.axis.high) and x > self.axis.high:
            return Num(0)
        return self.size * Num(self.raw(x))

    def slope(self, x):
        if self._slope is None:
            self._slope = derivative(self.raw)
        return self.size * Num(self._slope(x))


class WaveFunction:
    """The wave function of a particle in any number of dimensions, or of several particles.

    Parameters
    ----------
    f : function or list of functions
        The wave function, real or complex. It is made to have the total probability 1. A list of functions, one for each coordinate,
        stands for their product. That is much faster, and has all digits in any number of dimensions.
    on : str, pair or list, optional
        Where the coordinates go: an interval such as (0, 1) or "(0, inf)" for all of them, or a list with one for each. Outside it is 0.
        Without it, everywhere. In polar and spherical coordinates it is for the radius.
    coordinates : str, optional
        "cartesian", "polar" for f(r, phi), or "spherical" for f(r, theta, phi), where theta is the angle from the z axis.
    breaks : list, optional
        Places where f or its slope jumps.
    at, width : number, optional
        About where f is, and how wide. Only needed if it's narrow and so far from 0 that it isn't found.
    dimension : int, optional
        How many coordinates f has, if it is a function such as ``lambda *x: ...`` that doesn't say so itself.
    points : int, optional
        At how many places an integral may look at most, for a function of several coordinates that isn't a product. More of them
        are slower, and can give more digits.

    Raises
    ------
    ValueError
        If f is 0 or the intervals don't fit.
    ArithmeticError
        If the total probability is infinite, or f has corners that aren't in breaks.

    See Also
    --------
    QuantumBox, QuantumOscillator, HydrogenAtom : Systems whose wave functions are known.
    QuantumState : States with finitely many levels.
    QuantumSimulation : Watch a wave in the browser.

    Notes
    -----
    Means and probabilities have up to 14 digits. For a function that isn't a product there are 12 with two coordinates and 9 with three, and
    fewer if it isn't smooth. From four coordinates on it uses floats on a grid, with 10 to 4 digits. Where a grid would need too many
    points, from about 7 coordinates on, it uses points that fill the space evenly, which give 2 to 5 digits. Only digits that are sure are
    shown. hbar and the mass are 1 unless you give others.

    Examples
    --------
    >>> psi = WaveFunction(lambda x: exp(-x**2/2))
    >>> round(psi(0) - pi()**-0.25, 15)
    0
    >>> psi.probability((0, inf)), psi.mean(lambda x: x**2)
    (0.5, 0.5)
    >>> round(psi.position_spread() * psi.momentum_spread(), 12)                 # never below 1/2
    0.5

    In three dimensions, and with seven coordinates as a product:

    >>> WaveFunction(lambda r, theta, phi: exp(-r), coordinates="spherical").mean(lambda r: 1/r, 0)
    1
    >>> psi = WaveFunction([lambda x: x*(1 - x)]*7, on=(0, 1))
    >>> round(psi.probability(*[("1/4", "3/4")]*7) - (Num(203)/256)**7, 12)
    0

    Two particles in the plane that stay near each other, with four coordinates that don't separate:

    >>> pair = WaveFunction(lambda a, b, c, d: exp(-(a*a + b*b + c*c + d*d)/2 - (a - c)**2 - (b - d)**2))
    >>> pair.mean(lambda a, b, c, d: (a - c)**2 + (b - d)**2)
    0.4
    """

    def __init__(self, f, on=None, coordinates="cartesian", breaks=(), at=None, width=None, dimension=None, points=None):
        self.coordinates, self._cloud = coordinates, None
        self._points = None if points is None else _count_of(points, "points", 1000)
        parts = list(f) if isinstance(f, (list, tuple)) else [f]
        count = _count_of(dimension, "the dimension", 1) if dimension is not None else len(parts) if isinstance(f, (list, tuple)) else _arity(f)
        if isinstance(f, (list, tuple)) and count != len(parts):
            raise ValueError(f"here are {len(parts)} functions for {count} coordinates")
        if not count:
            raise ValueError("how many coordinates does the function have? Say it with dimension=")
        if isinstance(f, (list, tuple)) or count == 1:
            axes = _axes_of(coordinates, on, len(parts), breaks, at, width)
            self._factors = [_Factor(g, axis) for g, axis in zip(parts, axes)]
            self._axes = [g.axis for g in self._factors]
            self._joint = None
        else:
            axes = _axes_of(coordinates, on, count, breaks, at, width)
            self._factors, self._slopes, self._size = None, {}, Num(1)
            self._joint, g = f, _number(f)
            if count < 4 and points is None:
                try:
                    self._axes = self._fitted(axes, g)
                    total = _settle(lambda *x: abs(g(*x)) ** 2, self._axes)
                except ArithmeticError:                 # too hard for a fine grid
                    total = None
            if count > 3 or points is not None or total is None:
                from .many import Cloud
                self._cloud = Cloud(f, axes, self._points)
                self._axes = [_Axis(a.low, a.high, a.breaks, a.weight, Num(s.center), Num(s.scale)) for a, s in zip(axes, self._cloud.sides)]
                return
            if not total > 0:
                raise ValueError("the function is 0")
            self._size = 1 / sqrt(total) if abs(total - 1) > Num("1e-13") else Num(1)

    @staticmethod
    def _fitted(axes, g):
        """Axes with centers and scales, from sections through the function."""
        middle = [(a.low + a.high) / 2 if not _infinite(a.low) and not _infinite(a.high) else Num("0.31") if a.center is None else a.center
                  for a in axes]
        out = []
        for k, axis in enumerate(axes):
            if _infinite(axis.low) or _infinite(axis.high):
                def along(x, k=k):
                    return sum((abs(g(*[x if i == k else m * s + (0 if s == 1 else Num("0.1")) for i, m in enumerate(middle)])) ** 2
                                for s in (1, Num("0.5"), Num("1.7"))), Num(0))
                axis = axis.fitted(along)
            out.append(axis)
        return out

    @classmethod
    def _made(cls, factors, coordinates="cartesian"):
        """From factors [(function, axis, slope or None)] that are normalized."""
        psi = cls.__new__(cls)
        psi.coordinates, psi._joint, psi._cloud, psi._points = coordinates, None, None, None
        psi._factors = [_Factor(f, axis, slope, False) for f, axis, slope in factors]
        psi._axes = [g.axis for g in psi._factors]
        return psi

    @classmethod
    def _on_grid(cls, lattice):
        """From numbers on a grid."""
        psi = cls.__new__(cls)
        psi.coordinates, psi._joint, psi._factors, psi._points, psi._cloud = "cartesian", None, None, None, lattice
        psi._axes = [_Axis(Num(k.low), Num(k.high), (), None, None, None) for k in lattice.kernels]
        for axis in psi._axes:
            axis.line = True
        return psi

    def _as_cloud(self):
        """The same with floats, for integrals over many coordinates."""
        if self._cloud is None:
            from .many import Cloud
            if self._factors:
                self._cloud = Cloud(_times(self._factors), self._axes, self._points)
            else:
                self._cloud = Cloud(self._joint, self._axes, self._points)
        return self._cloud

    def _many(self, *others):
        """Are integrals done with floats?"""
        return any(psi._cloud is not None and not psi._factors for psi in (self,) + others)

    def _floats(self, operator=None, parts=None, k=None, other=None, j=None):
        """The integral of conj(self)*operator*other with floats, where k and j ask for slopes along a coordinate."""
        from .many import integral, many_operator
        if parts is not None:
            parts = [(None, None) if p is None else tuple(None if _infinite(c) else float(c) for c in (p.low, p.high)) for p in parts]
        return integral(self._as_cloud(), k, (other or self)._as_cloud(), j, many_operator(operator, self.dimension), parts)

    @classmethod
    def packet(cls, at=0, width=1, momentum=0, hbar=1):
        """A bell-shaped packet of waves that moves. ``width`` is the spread of the position. Lists give one in more dimensions.

        >>> psi = WaveFunction.packet(at=-5, width=2, momentum=3)
        >>> psi.mean_position(), psi.position_spread(), psi.mean_momentum(), psi.momentum_spread()
        (-5, 2, 3, 0.25)
        """
        given = [v if isinstance(v, (list, tuple, Vector)) else None for v in (at, width, momentum)]
        count = max((len(v) for v in given if v is not None), default=1)
        if any(v is not None and len(v) != count for v in given):
            raise ValueError("the lists must have the same length")
        hbar, factors = _positive_number(hbar, "hbar"), []
        at, width, momentum = ([_real(x) for x in (g if g is not None else [v] * count)] for g, v in zip(given, (at, width, momentum)))
        for a, s, p in zip(at, width, momentum):
            _positive_number(s, "width")
            factors.append((_bell(a, s, p / hbar), _Axis(*_interval(None), (), None, a, s), None))
        return cls._made(factors)

    def __repr__(self):
        n = self.dimension
        return f"<wave function of {n} {'coordinate' if n == 1 else 'coordinates'}>"

    @property
    def dimension(self):
        """How many coordinates it has."""
        return len(self._axes)

    def __call__(self, *x):
        if len(x) == 1 and isinstance(x[0], (tuple, list, Vector)):
            x = tuple(x[0])
        if len(x) != self.dimension:
            raise TypeError(f"this wave function takes {self.dimension} coordinates, not {len(x)}")
        if self._factors:
            out = Num(1)
            for f, c in zip(self._factors, x):
                out *= f(c)
            return out
        x = [Num(c) for c in x]
        if self._many():
            return self._cloud.at(x)
        if any(not _infinite(a.low) and c < a.low or not _infinite(a.high) and c > a.high for a, c in zip(self._axes, x)):
            return Num(0)
        return self._size * Num(self._joint(*x))

    def density(self, *x):
        """The density of the probability, ``|psi|^2``, for each unit of length, area or volume."""
        return abs(self(*x)) ** 2

    def _slope(self, k, x):
        """The partial derivative by coordinate k."""
        if self._factors:
            out = self._factors[k].slope(x[k])
            for i, f in enumerate(self._factors):
                if i != k:
                    out *= f(x[i])
            return out
        if self._many():
            return self._cloud.at(x, k)
        if k not in self._slopes:
            self._slopes[k] = partial(self._joint, k)
        return self._size * Num(self._slopes[k](*x))

    def probability(self, *intervals):
        """How likely the particle is in a box, with one interval for each coordinate. None is anywhere.

        >>> psi = WaveFunction(lambda x: sin(pi()*x), on=(0, 1))
        >>> psi.probability((0, "1/2")), psi.probability("[0.5, 3]")
        (0.5, 0.5)
        """
        if len(intervals) != self.dimension:
            raise TypeError(f"this needs {self.dimension} intervals, not {len(intervals)}")
        parts = []
        for S, axis in zip(intervals, self._axes):
            if S is None:
                parts.append(None)
                continue
            pair = [v if _infinite(v) else _real(v) for v in S] if isinstance(S, (tuple, list)) else _interval(S)
            if len(pair) != 2:
                raise ValueError("each interval has two ends")
            part = axis.part(*pair)
            if part is None:
                return Num(0)
            parts.append(part)
        if self._factors:
            total = Num(1)
            for f, part in zip(self._factors, parts):
                if part is not None:
                    total *= _settle(lambda x, f=f: abs(f(x)) ** 2, [part])
        elif self._many():
            return self._floats(parts=parts).real
        else:
            total = _settle(lambda *x: abs(self(*x)) ** 2, [p or a for p, a in zip(parts, self._axes)])
        return _rounded(total, DIGITS)

    def _axis_number(self, axis):
        if isinstance(axis, bool) or not isinstance(axis, int) or not 0 <= axis < self.dimension:
            raise ValueError(f"the axis must be from 0 to {self.dimension - 1}")
        return axis

    def mean(self, g, axis=None):
        """The mean of a function of the coordinates. With ``axis`` it's a function of this one coordinate.

        >>> WaveFunction([lambda x: exp(-x**2), lambda y: exp(-2*y**2)]).mean(lambda x, y: x**2 + y**2)
        0.375
        """
        if axis is not None:
            k = self._axis_number(axis)
            if self._factors:
                f = self._factors[k]
                return _settle(lambda x: abs(f(x)) ** 2 * Num(g(x)), [f.axis])
            if self._many():
                return self._floats(_only_one(g, k, self.dimension))
            return _settle(lambda *x: abs(self(*x)) ** 2 * Num(g(x[k])), self._axes)
        if self._many():
            return self._floats(g)
        if self._factors and self.dimension > 3:
            return self._as_grid(g)
        return _settle(lambda *x: abs(self(*x)) ** 2 * Num(g(*x)), self._axes)

    def _as_grid(self, g, other=None):
        """The mean of a function of more than 3 coordinates for a product of functions."""
        from .many import integral, many_operator
        return integral(self._as_cloud(), None, (other or self)._as_cloud(), None, many_operator(g, self.dimension), None)

    def overlap(self, other, operator=None):
        """The integral of conj(self)*other, or of conj(self)*operator*other for a function of the coordinates.

        If the operator is a product, give a list with a function for each coordinate, or None. That is much faster.

        >>> box = QuantumBox(1)
        >>> box.state(1).overlap(box.state(2)), box.state(1).overlap(box.state(1))
        (0, 1)
        """
        if other.dimension != self.dimension or other.coordinates != self.coordinates:
            raise ValueError("the two wave functions have different coordinates")
        axes = [_common(a, b) for a, b in zip(self._axes, other._axes)]
        if any(a is None for a in axes):
            return Num(0)
        if isinstance(operator, (list, tuple)):
            if len(operator) != self.dimension:
                raise ValueError(f"the operator needs {self.dimension} functions")
            pieces = [(lambda x: Num(1)) if g is None else g for g in operator]
            if not self._factors or not other._factors:
                operator = _times(pieces)
        else:
            pieces = [None] * self.dimension
        if self._factors and other._factors and not callable(operator):
            total = Num(1)
            for f, g, h, axis in zip(self._factors, other._factors, pieces, axes):
                total *= _settle(_between(f, g, h), [axis])
                if not total:
                    return total
            return _rounded(total, 13)
        if self._many(other) or self.dimension > 3:
            return self._floats(operator, None, None, other)
        if operator is None:
            return _settle(lambda *x: self(*x).conjugate() * other(*x), axes)
        return _settle(lambda *x: self(*x).conjugate() * other(*x) * Num(operator(*x)), axes)

    # ----- position and momentum -----

    def mean_position(self, axis=0):
        """The mean of a coordinate."""
        return self.mean(lambda x: x, axis)

    def position_spread(self, axis=0):
        """The standard deviation of a coordinate."""
        middle = self.mean_position(axis)
        return _rounded(sqrt(self.mean(lambda x: (x - middle) ** 2, axis)), DIGITS)

    def _flat(self):
        if self.coordinates != "cartesian":
            raise ValueError("this needs cartesian coordinates")

    def _slope_products(self, k):
        """The integrals of conj(psi)*psi' and ``|psi'|^2``."""
        self._flat()
        k = self._axis_number(k)
        if self._factors:
            f = self._factors[k]
            return (_settle(lambda x: f(x).conjugate() * f.slope(x), [f.axis]),
                    _settle(lambda x: abs(f.slope(x)) ** 2, [f.axis]))
        if self._many():
            return self._floats(j=k), self._floats(k=k, j=k)
        return (_settle(lambda *x: self(*x).conjugate() * self._slope(k, x), self._axes),
                _settle(lambda *x: abs(self._slope(k, x)) ** 2, self._axes))

    def mean_momentum(self, axis=0, hbar=1):
        """The mean of the momentum along a coordinate."""
        return (_positive_number(hbar, "hbar") * self._slope_products(axis)[0]).imag

    def momentum_spread(self, axis=0, hbar=1):
        """The standard deviation of the momentum. Its product with position_spread is never below hbar/2."""
        first, second = self._slope_products(axis)
        value = second - first.imag ** 2
        return _rounded(_positive_number(hbar, "hbar") * sqrt(value if value > 0 else Num(0)), DIGITS - 1)

    def kinetic_energy(self, mass=1, hbar=1):
        """The mean of ``p^2/(2*mass)``.

        >>> WaveFunction(lambda r, theta, phi: exp(-r), coordinates="spherical").kinetic_energy()
        0.5
        """
        factor = _positive_number(hbar, "hbar") ** 2 / (2 * _positive_number(mass, "mass"))
        if self.coordinates == "cartesian":
            if self._factors or self._many():
                return factor * sum((self._slope_products(k)[1] for k in range(self.dimension)), Num(0))
            return factor * _settle(lambda *x: sum((abs(self._slope(k, x)) ** 2 for k in range(self.dimension)), Num(0)), self._axes)

        def scales(x):                                     # one over the length of a step in each coordinate, squared
            out = [Num(1), 1 / x[0] ** 2]
            return out if len(x) == 2 else out + [1 / (x[0] * sin(x[1])) ** 2]
        if self._factors:
            total, turn = Num(0), self._factors[-1]
            for k in range(self.dimension):
                part = Num(1)
                if k == self.dimension - 1 and all(not turn.slope(Num(c)) for c in (1, 2, 3)):
                    break                                  # it's the same all around the axis
                for i, f in enumerate(self._factors):
                    def density(x, i=i, f=f, k=k):
                        v = abs(f.slope(x) if i == k else f(x)) ** 2
                        return v / x ** 2 if i == 0 and k else v / sin(x) ** 2 if i == 1 and k == 2 else v
                    part *= _settle(density, [f.axis])
                total += part
            return factor * total
        if self._many():
            total = self._floats(k=0, j=0) + self._floats(lambda r, *a: 1 / r ** 2, None, 1, self, 1)
            return factor * (total if self.dimension == 2 else total + self._floats(lambda r, t, a: 1 / (r * sin(t)) ** 2, None, 2, self, 2))
        return factor * _settle(lambda *x: sum((abs(self._slope(k, x)) ** 2 * s for k, s in enumerate(scales(x))), Num(0)), self._axes)

    def energy(self, potential=0, mass=1, hbar=1):
        """The mean energy in a potential, a function of the coordinates. It's never below the lowest energy level.

        >>> WaveFunction(lambda x: exp(-x**2/2)).energy(lambda x: x**2/2)
        0.5
        """
        kinetic = self.kinetic_energy(mass, hbar)
        if not callable(potential):
            return kinetic + Num(potential)
        first = self.coordinates != "cartesian" and _arity(potential) == 1          # a function of the radius alone
        return _rounded(kinetic + self.mean(potential, 0 if first else None), DIGITS)

    def current(self, *x, mass=1, hbar=1):
        """The current of probability at a place: how much goes past in each unit of time. A Vector in more dimensions.

        >>> round(WaveFunction.packet(momentum=2).current(0) / WaveFunction.packet().density(0), 20)
        2
        """
        self._flat()
        x = [Num(c) for c in x]
        value, factor = self(*x).conjugate(), _positive_number(hbar, "hbar") / _positive_number(mass, "mass")
        parts = [factor * (value * self._slope(k, x)).imag for k in range(self.dimension)]
        return parts[0] if len(parts) == 1 else Vector(parts)

    def momentum_wave(self, hbar=1):
        """The wave function of the momentum: how much there is of each plane wave, as another WaveFunction, with about 13 digits.

        >>> psi = WaveFunction.packet(momentum=3)
        >>> phi = psi.momentum_wave()
        >>> phi.mean_position(), phi.position_spread()
        (3, 0.5)
        """
        from .grids import plane_waves
        self._flat()
        hbar = _positive_number(hbar, "hbar")
        if not self._factors:
            from .many import Lattice, Turns, moved
            if self._cloud and isinstance(self._cloud, Lattice) and isinstance(self._cloud.kernels[0], Turns):
                raise ValueError("this is a wave function of the momentum already")
            here = moved(self, self._means(hbar), None, 0.0, 1.0, float(hbar), None)
            return WaveFunction._on_grid(Lattice(here.re, here.im, [Turns(k, float(hbar)) for k in here.kernels], here.digits))
        out = []
        for k, f in enumerate(self._factors):
            first = self._slope_products(k)
            middle, spread = first[0].imag * hbar, sqrt(abs(first[1] - first[0].imag ** 2)) * hbar
            wave, slope = plane_waves([(x, w * f(x)) for x, w in f.axis.rule(max(48, 1000 // (len(f.axis.breaks) + 1)))], hbar)
            out.append((wave, _Axis(*_interval(None), (), None, middle, spread), slope))
        return WaveFunction._made(out)

    def _means(self, hbar):
        """(place, spread, momentum, its spread) for each coordinate, as floats."""
        out = []
        for k in range(self.dimension):
            first, second = self._slope_products(k)
            p = float(first.imag)
            out.append((float(self.mean_position(k)), float(self.position_spread(k)), float(hbar) * p,
                        float(hbar) * floats.sqrt(max(float(second.real) - p * p, 0.0))))
        return out

    # ----- motion -----

    def evolve(self, time, potential=None, mass=1, hbar=1, between=None):
        """What it is some time later, by Schrodinger's equation, with about 10 digits.

        Parameters
        ----------
        time : number
            How long. It can be below 0.
        potential : function, optional
            The potential energy, a function of all coordinates without jumps. Without it the particle is free. If it's a sum of functions of one
            coordinate each, give a list of them, with None for 0. Then a product stays one, which is much faster.
        mass, hbar : number, optional
            The mass and the reduced Planck constant.
        between : (number, number), optional
            The places that the particle stays between, or a list with a pair for each coordinate. Without it they are found from its energy.

        Returns
        -------
        WaveFunction
            The new one.

        Notes
        -----
        In more dimensions the wave is on a grid, with 9 digits for two coordinates, 8 for three and 7 for more. Each more coordinate takes about
        20 to 100 times as long and as much memory: two take a second, three some seconds to minutes, and four can take an hour.

        Examples
        --------
        >>> psi = WaveFunction.packet(momentum=2).evolve(3)
        >>> round(psi.mean_position(), 9), round(psi.position_spread()**2, 9)           # 1 + (3/2)**2
        (6, 3.25)

        Two particles on springs that pull at each other:

        >>> psi = WaveFunction.packet(at=[1, 0], width=[0.7, 0.7]).evolve(1, lambda x, y: (x**2 + y**2 + (x - y)**2)/2)
        >>> round(psi.mean_position(0), 7), round((cos(1) + cos(sqrt(3)))/2, 7)
        (0.1898729, 0.1898729)
        """
        from .grids import evolved
        self._flat()
        time, mass, hbar = _real(time, "the time"), _positive_number(mass, "mass"), _positive_number(hbar, "hbar")
        each = list(potential) if isinstance(potential, (list, tuple)) else [potential] * self.dimension
        if len(each) != self.dimension:
            raise ValueError(f"here are {len(each)} potentials for {self.dimension} coordinates")
        pairs = [None] * self.dimension if between is None else list(between) if isinstance(between[0], (list, tuple)) else [between] * self.dimension
        if len(pairs) != self.dimension:
            raise ValueError(f"here are {len(pairs)} intervals for {self.dimension} coordinates")
        if not self._factors or self.dimension > 1 and callable(potential):
            return self._moved(time, each if isinstance(potential, (list, tuple)) else potential, mass, hbar, None if between is None else pairs)
        out = []
        for k, f in enumerate(self._factors):
            if not f.axis.line and not (_infinite(f.axis.low) and _infinite(f.axis.high)):
                raise ValueError("this needs a wave function on the whole line. Between walls, use the states of a QuantumBox")
            if not time:
                out.append((f, f.axis, f.slope))
                continue
            slopes = self._slope_products(k)
            wave, slope, middle, spread = evolved(f, f.axis, slopes, time, each[k], mass, hbar, pairs[k])
            low, high, pieces = Num(wave.start), Num(wave.start + wave.length), len(wave.numbers) // 24 + 2
            axis = _Axis(low, high, [low + (high - low) * n / pieces for n in range(1, pieces)], None, middle, spread)
            axis.line = True
            out.append((wave, axis, slope))
        return WaveFunction._made(out)

    def _moved(self, time, potential, mass, hbar, between):
        """The same for functions that don't separate."""
        from .many import Lattice, Turns, moved
        for axis in self._axes:
            if not axis.line and not (_infinite(axis.low) and _infinite(axis.high)):
                raise ValueError("this needs a wave function on the whole space. Between walls, use the states of a QuantumBox")
        if self._cloud and isinstance(self._cloud, Lattice) and isinstance(self._cloud.kernels[0], Turns):
            raise ValueError("this is a wave function of the momentum, not of the place")
        if isinstance(potential, list):
            potential = _sum_over(potential) if any(potential) else None
        if between is not None:
            between = [tuple(sorted(float(_real(c)) for c in pair)) for pair in between]
            if any(a == b for a, b in between):
                raise ValueError("between must be two different places")
        return WaveFunction._on_grid(moved(self, self._means(hbar), potential, float(time), float(mass), float(hbar), between))

    def sample(self, count, seed=None):
        """Random places where the particle is found, as if you looked at many copies. They have x, y and z also in other coordinates.

        >>> spots = QuantumBox(1).state(2).sample(1000, seed=1)
        >>> 0.2 < sum(1 for x in spots if x < 0.25)/1000 < 0.3
        True
        """
        count, rng = _count_of(count, "count"), _randomness(seed)
        if self._factors:
            tables = [_table(f) for f in self._factors]
            found = ([_pick(t, rng.random()) for t in tables] for _ in range(count))
        else:
            from .many import spots
            found = spots(self._as_cloud(), self._axes, count, rng)
        out = []
        for spot in found:
            if self.coordinates == "polar":
                r, a = spot
                spot = [r * floats.cos(a), r * floats.sin(a)]
            elif self.coordinates == "spherical":
                r, t, a = spot
                spot = [r * floats.sin(t) * floats.cos(a), r * floats.sin(t) * floats.sin(a), r * floats.cos(t)]
            out.append(spot[0] if len(spot) == 1 else tuple(spot))
        return out


def _only_one(g, k, n):
    """A function of coordinate k as one of all n."""
    return _with_names(lambda *x: g(x[k]), n)


def _with_names(f, n):
    """f with a fixed number of coordinates."""
    f._names = [f"x{i + 1}" for i in range(n)]
    return f


def _sum_over(functions):
    def value(*x):
        return sum([f(c) for f, c in zip(functions, x) if f is not None], 0)
    return value


def _between(f, g, h):
    if h is None:
        return lambda x: f(x).conjugate() * g(x)
    return lambda x: f(x).conjugate() * g(x) * Num(h(x))


def _times(functions):
    def value(*x):
        out = Num(1)
        for f, c in zip(functions, x):
            out *= Num(f(c))
        return out
    return value


def _bell(a, s, k):
    return lambda x: exp(-(x - a) ** 2 / (4 * s * s) + I * k * x) / sqrt(s * sqrt(2 * pi()))


def _common(a, b):
    """The part of a coordinate where two functions both are."""
    low = b.low if _infinite(a.low) else a.low if _infinite(b.low) else max(a.low, b.low)
    high = b.high if _infinite(a.high) else a.high if _infinite(b.high) else min(a.high, b.high)
    if not _infinite(low) and not _infinite(high) and low >= high:
        return None
    center, scale = None, None
    if a.scale and b.scale:
        small, large = sorted((a, b), key=lambda c: c.scale)
        center = small.center
        scale = small.scale + abs(a.center - b.center) / 4
    elif a.scale or b.scale:
        center, scale = (a.center, a.scale) if a.scale else (b.center, b.scale)
    return _Axis(low, high, a.breaks + b.breaks, a.weight, center, scale)


def _table(f):
    """Places and how likely the particle is before each, as floats."""
    points = sorted((float(x), float(w * abs(f(x)) ** 2)) for x, w in f.axis.rule(max(24, 400 // (len(f.axis.breaks) + 1))))
    places, sums, total = [], [], 0.0
    for x, p in points:
        places.append(x)
        sums.append(total + p / 2)
        total += p
    return places, sums, total


def _pick(table, u):
    places, sums, total = table
    u *= total
    k = min(max(bisect_right(sums, u), 1), len(sums) - 1)
    a, b = sums[k - 1], sums[k]
    part = (u - a) / (b - a) if b > a else 0.5
    return places[k - 1] + min(max(part, 0.0), 1.0) * (places[k] - places[k - 1])


def free_propagator(x, y, time, mass=1, hbar=1):
    """The amplitude for a free particle to go from y to x in some time.

    Parameters
    ----------
    x, y : number, list or Vector
        The two places, with any number of coordinates.
    time : number
        How long. ``-I*t`` gives the kernel of the heat equation.
    mass, hbar : number, optional
        The mass and the reduced Planck constant.

    Returns
    -------
    Num
        ``(mass/(2*pi*i*hbar*time))^(d/2)*exp(i*mass*|x - y|^2/(2*hbar*time))`` in d dimensions.

    Raises
    ------
    ValueError
        If the time is 0 or the places have different numbers of coordinates.

    See Also
    --------
    QuantumOscillator.propagator : With a spring.
    PathIntegral : For any potential.

    Examples
    --------
    >>> free_propagator(1, 0, -2*I) == exp(Num("-0.25"))/sqrt(4*pi())
    True
    """
    x, y = (list(v) if isinstance(v, (list, tuple, Vector)) else [v] for v in (x, y))
    time, factor = Num(time), _positive_number(mass, "mass") / _positive_number(hbar, "hbar")
    if len(x) != len(y):
        raise ValueError("the two places have different numbers of coordinates")
    if not time:
        raise ValueError("the time must not be 0")
    square = sum(((Num(a) - Num(b)) ** 2 for a, b in zip(x, y)), Num(0))
    return sqrt(factor / (2 * pi() * I * time)) ** len(x) * exp(I * factor * square / (2 * time))
