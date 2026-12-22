"""Zeros, poles, residues, series and contour integrals of complex functions, all proven.

The work is done in C++: cpp/analytic.cpp, locate.cpp and contour.cpp. Here f is
turned into a list of steps for it. There is no Python version.
"""

from collections import namedtuple

from ..core.state import _proving, _proving_complex
from ..core.arithmetic import _round
from ..core.num import Num
from ..core.interval import DOWN, UP, Interval
from ..core.complex_interval import ComplexInterval
from ..core.taylor import _Taylor
from ..core.vector import _is_function
from .contours import Path, _as_path

try:
    from .._native import Analytic
except ImportError:            # not built, or built from older code
    Analytic = None

__all__ = ["proven_zeros", "proven_poles", "count_zeros", "count_poles", "proven_residue",
           "proven_taylor", "proven_laurent", "proven_contour_integral"]


# ---------------------------------------------------------------------------
# Reading f
#
# f is called once, with a _Symbol in place of z. Everything done to it is
# written down as a step (kind, place, place, extra), where the places say which
# earlier steps it works on. Rounded numbers would spoil the proof, so the
# constants are boxes: sqrt(2) and pi() in f give a ComplexInterval.
# ---------------------------------------------------------------------------

class _Tape:
    def __init__(self):
        self.steps = []
        self.mirrored = True        # is f(conj(z)) = conj(f(z))? So if all constants are real

    def add(self, kind, a=None, b=None, extra=None):
        self.steps.append((kind, a, b, extra))
        return _Symbol(self, len(self.steps) - 1)


class _Symbol(_Taylor):
    """What f gets instead of a number. You never make these."""

    __slots__ = ("tape", "place")
    __hash__ = None

    def __init__(self, tape, place):
        self.tape, self.place = tape, place

    def __repr__(self):
        return "<z inside a proof>"

    def _step(self, kind, extra=None):
        return self.tape.add(kind, self.place, extra=extra)

    def _other(self, other):
        """other as a step, or None."""
        if isinstance(other, _Symbol):
            return other
        if isinstance(other, (int, float, complex, Num, Interval, ComplexInterval)):
            try:
                value = ComplexInterval(other)
            except ValueError:                  # inf or nan
                return None
            if not value.is_real():
                self.tape.mirrored = False
            return self.tape.add("c", extra=_ends(value))
        return None

    # ---- arithmetic ----

    def __neg__(self):
        return self * -1

    def __add__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self.tape.add("add", self.place, other.place)

    __radd__ = __add__

    def __sub__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self + -other

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self.tape.add("mul", self.place, other.place)

    __rmul__ = __mul__

    def __truediv__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self.tape.add("div", self.place, other.place)

    def __rtruediv__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other / self

    def __pow__(self, other):
        if not isinstance(other, _Symbol):
            if self._other(other) is None:
                return NotImplemented
            n = ComplexInterval(other)
            if n.width == 0 and n.is_real():
                n = n.real.lower
                if n.is_integer():
                    return self._step("power", extra=int(n))
                if n == Num("0.5"):
                    return self.sqrt()
        return (self._other(other) * self.ln()).exp()

    def __rpow__(self, other):
        if self._other(other) is None:
            return NotImplemented
        return (self * ComplexInterval(other).ln()).exp()

    def __abs__(self):
        raise TypeError("abs has no complex derivative, so it can't be used here")

    # ---- functions ----

    def root(self, n):
        if not isinstance(n, int) or n < 1:
            raise ValueError("n must be a whole number, 1 or more")
        return self if n == 1 else self.sqrt() if n == 2 else (self.ln() / n).exp()

    def log(self, base=10):
        if isinstance(base, _Symbol):
            return self.ln() / base.ln()
        return self.ln() / ComplexInterval(base).ln()

    # ---- comparing ----

    def _compared(self, *_):
        raise TypeError("f can't make a choice that depends on z, as with if z == 0")

    __eq__ = __ne__ = __lt__ = __le__ = __gt__ = __ge__ = __bool__ = _compared


def _function_step(name):
    return lambda self: self._step(name)


for _name in ("sqrt exp ln sin cos tan cot sec csc sinh cosh tanh asin atan "
              "asinh acosh atanh").split():
    setattr(_Symbol, _name, _function_step(_name))
del _name
_Symbol.acos = lambda self: ComplexInterval(Interval.pi() / 2) - self.asin()


def _ends(z):
    return z.real._ends, z.imag._ends


def _read(f, p):
    """f as an Analytic, and whether f(conj(z)) = conj(f(z)). Its constants are good
    enough for proofs with p digits, also near zeros of a high order."""
    if Analytic is None:
        raise RuntimeError("this needs ashmath's C++ core, which isn't built. Install a C++ "
                           "compiler and run pip install -e . again (see README.md)")
    if not _is_function(f):
        raise TypeError("f must be a function, like lambda z: 1/(z**2 + 1)")
    tape, old = _Tape(), Num.precision
    z = tape.add("var")
    _proving[0] += 1
    _proving_complex[0] += 1
    Num.precision = 4 * p + 100
    try:
        y = z._other(f(z))
        if y is None:
            raise TypeError("f doesn't return a number")
    except (TypeError, AttributeError) as problem:
        why = "" if "_Symbol" in str(problem) else f" ({problem})"
        raise TypeError("these proofs need a function made of +, -, *, / and **, and functions "
                        "such as sqrt, exp and sin. abs, real, imag, conjugate, special "
                        f"functions and what derivative() returns don't work here{why}"
                        ) from problem
    finally:
        Num.precision = old
        _proving[0] -= 1
        _proving_complex[0] -= 1
    return Analytic(tape.steps[:y.place + 1]), tape.mirrored


# ---------------------------------------------------------------------------
# Numbers in and out
# ---------------------------------------------------------------------------

def _digits(precision, otherwise=None):
    p = precision if precision is not None else otherwise or Num.precision
    if not isinstance(p, int) or isinstance(p, bool) or p < 1:
        raise ValueError("precision must be a whole number, 1 or more")
    return p


def _box(ends):
    return ComplexInterval(Interval._make(ends[0]), Interval._make(ends[1]))


def _outwards(z, p):
    """z with its ends rounded outwards to p digits."""
    return ComplexInterval(*(Interval._make((_round(low, p, DOWN), _round(high, p, UP)))
                             for low, high in _ends(z)))


def _meet(z, w):
    """Do these boxes have a number in common?"""
    return all(x.lower <= y.upper and y.lower <= x.upper
               for x, y in ((z.real, w.real), (z.imag, w.imag)))


class _Region:
    """A rectangle or the inside of a circle, with its edge."""

    def __init__(self, region):
        self.center = None
        if isinstance(region, Path):
            shape = region.shapes[0]
            if len(region.shapes) != 1 or shape[0] != "circle":
                raise ValueError("the region must be a ComplexInterval or a circle")
            self.center, self.radius = ComplexInterval(shape[1]), shape[2]
            side = Interval(-self.radius, self.radius)
            region = self.center + ComplexInterval(side, side)
        self.box = ComplexInterval(region)

    def holds(self, z):
        """True if all of the box z is in here, False if none is, None if it's unclear."""
        if not _meet(z, self.box):
            return False
        if self.center is None:
            return True if z in self.box else None
        distance = abs(z - self.center)
        return (True if distance.upper <= self.radius
                else False if distance.lower > self.radius else None)


# ---------------------------------------------------------------------------
# Zeros and poles
# ---------------------------------------------------------------------------

ProvenPoint = namedtuple("ProvenPoint", ["where", "order"])
ProvenPoint.__doc__ = """where: a ComplexInterval that holds the zero or pole.
order: 1 for a simple one, 2 for a double one and so on. If where isn't a single
point, it could also be several that are extremely close, with this order in all."""

ProvenPoints = namedtuple("ProvenPoints", ["proven", "possible"])
ProvenPoints.__doc__ = """proven: a list of ProvenPoint, each with where and order.
possible: boxes that hold all other ones, if there are any."""


def proven_zeros(f, region, precision=None):
    """Find all the zeros of f in a region of the complex plane, with proof.

        square = ComplexInterval(Interval(-5, 5), Interval(-5, 5))
        proven_zeros(lambda z: z**3 - 1, square).proven
        proven_zeros(lambda z: exp(z) - z, circle(0, 10))

    The region is a rectangle or the inside of a circle, with its edge. The
    answer has two lists:
        proven      the zeros, each with .where (a ComplexInterval) and .order
        possible    any other zeros are in these boxes. Nothing is known about
                    them: each may hold no zero, one or several.

    So if possible is empty, proven has all the zeros there are. In possible you
    find zeros that may be just outside the region, and places where f isn't
    analytic, such as the branch cuts of ln and sqrt.

    order counts how often the zero is repeated: it is 2 for (z - 1)**2 at 1. If
    where isn't a single point, that may also be two zeros very close together. A
    point where f has no value but could be given one, like sin(z)/z at 0, counts
    as if it had that value.

    f can use +, -, *, /, **, sqrt, exp, ln, sin and so on, pi() and e(). A
    constant counts as exactly the number it is, so write z/3 or Interval(1)/3
    rather than Num(1)/3, which is rounded.

    precision is the number of significant digits (Num.precision if left out).
    """
    return _points(f, region, precision, 1)


def proven_poles(f, region, precision=None):
    """Find all the poles of f in a region of the complex plane, with proof.

        proven_poles(lambda z: 1/(z**2 + 1), circle(0, 2))
        proven_poles(tan, ComplexInterval(Interval(0, 10), Interval(-1, 1)))

    The region and the answer are like those of proven_zeros. The order is 2 for
    1/z**2 at 0. An essential singularity, like that of exp(1/z), isn't a pole and
    ends up in possible.
    """
    return _points(f, region, precision, -1)


def count_zeros(f, region):
    """The number of zeros of f in a region, with proof. A double zero counts twice.

        count_zeros(lambda z: z**5 - z + 1, circle(0, 2))        # 5

    It raises a ValueError if the number can't be proven, for example because of
    a zero on the edge. proven_zeros shows where that is.
    """
    return _count(f, region, 1)


def count_poles(f, region):
    """The number of poles of f in a region, with proof. A double pole counts twice.

        count_poles(tan, circle(0, 10))                          # 6

    It raises a ValueError if the number can't be proven, like count_zeros.
    """
    return _count(f, region, -1)


def _points(f, region, precision, sign):
    p, region = _digits(precision), _Region(region)
    function, mirrored = _read(f, p)
    points, unsettled = function.locate(_ends(region.box), p, mirrored)
    proven, possible = [], []
    for ends, order in points:
        if order * sign > 0:
            where = _box(ends)
            place = region.holds(where)
            if place:
                proven.append(ProvenPoint(where, order * sign))
            elif place is None:
                possible.append(where)
    possible += [z for z in map(_box, unsettled) if region.holds(z) is not False]
    # A rounded box could reach a zero next to it.
    rounded = [ProvenPoint(_outwards(z, p), order) for z, order in proven]
    if not any(_meet(a.where, b.where) for i, a in enumerate(rounded) for b in rounded[:i]):
        proven = rounded
    proven.sort(key=lambda point: (point.where.real.lower, point.where.imag.lower))
    possible.sort(key=lambda z: (z.real.lower, z.imag.lower))
    return ProvenPoints(proven, [_outwards(z, min(p, 15)) for z in possible])


def _count(f, region, sign):
    proven, possible = _points(f, region, 15, sign)
    if possible:
        z = possible[0].midpoint
        raise ValueError(f"can't prove how many there are: near {z:.6} it isn't clear. There may "
                         "be a zero or pole on the edge of the region, or f may not be analytic")
    return sum(point.order for point in proven)


# ---------------------------------------------------------------------------
# Series and residues
# ---------------------------------------------------------------------------

def _place(at):
    """The box at, and how close to it a pole is taken to be the one that is meant.
    A rounded number like pi() can only be next to the pole."""
    box = ComplexInterval(at)
    if box.width:
        return box, Num(0)
    return box, max(abs(box).upper, Num(1)) * Num("1e-12")


def proven_residue(f, at, precision=None):
    """The residue of f at a pole, as a ComplexInterval that is sure to hold it.

        proven_residue(lambda z: 1/(z**2 + 1), I)        # -i/2
        proven_residue(lambda z: 1/sin(z), pi())         # -1

    A number as close to a pole as pi() is to the true one stands for that pole:
    closer than 10**-12 (times its size, if above 1). If at is a ComplexInterval,
    you get the residue at the pole inside. Where there is no pole, it is 0.
    Several poles that are too close together to tell apart give the sum of their
    residues.

    For other singularities, as exp(1/z) has at 0, divide
    proven_contour_integral(f, circle(0, 1)) by 2*pi*i.
    """
    p = _digits(precision)
    function, _ = _read(f, p)
    box, near = _place(at)
    return _outwards(_box(function.residue(_ends(box), near._re, p + 2)), p)


def proven_taylor(f, at, last=5, precision=None):
    """The Taylor coefficients of f around a point, from (z - at)**0 to (z - at)**last.

        proven_taylor(exp, 0, 4)                         # 1, 1, 1/2, 1/6, 1/24
        proven_taylor(lambda z: sin(z)/z, 0)             # 1, 0, -1/6, 0, 1/120, 0

    You get a list of ComplexIntervals. Coefficient k is the k-th derivative
    divided by k!. If at is a ComplexInterval, the coefficients hold for every
    point in it.
    """
    p, last = _digits(precision), _last(last, 0)
    function, _ = _read(f, p)
    _, first, c = function.laurent(_ends(ComplexInterval(at)), (-1, 0), last, p + 2)
    if first < 0:
        raise ValueError("f has a pole there; use proven_laurent")
    return [ComplexInterval(0)] * min(first, last + 1) + [_outwards(_box(x), p) for x in c]


class ProvenLaurent:
    """A Laurent series: the sum of series[k] * (z - center)**k.

    series[k]        the coefficient of (z - center)**k, a ComplexInterval
    center           a ComplexInterval that holds the center
    first, last      the exponents of the first and the last coefficient you have
    residue          the same as series[-1]
    """

    def __init__(self, center, first, coefficients, is_all):
        self.center, self.first, self.coefficients = center, first, coefficients
        self.last = first + len(coefficients) - 1
        self._is_all = is_all            # are the ones before the first all 0?

    def __getitem__(self, k):
        if not isinstance(k, int):
            raise TypeError("the exponent must be a whole number")
        if k > self.last or k < self.first and not self._is_all:
            raise IndexError(f"only the coefficients from {self.first} to {self.last} are known")
        return self.coefficients[k - self.first] if k >= self.first else ComplexInterval(0)

    __iter__ = None

    @property
    def residue(self):
        return self[-1]

    def __repr__(self):
        lines = [f"    {k}: {c:.15}" for k, c in enumerate(self.coefficients, self.first)]
        return "\n".join([f"<Laurent series around {self.center.midpoint:.15}:"] + lines) + ">"


def proven_laurent(f, at, last=5, precision=None, *, radius=None, first=-5):
    """The Laurent series of f around a pole, up to (z - at)**last.

        s = proven_laurent(lambda z: 1/(z**2 * (z - 1)), 0)
        s[-2], s[-1], s[0]                               # -1, -1, -1
        proven_laurent(lambda z: 1/sin(z), pi()).residue

    s[k] is a ComplexInterval that is sure to hold the coefficient of
    (z - center)**k. As in proven_residue, a number next to a pole stands for that
    pole, and s.center holds the true one.

    With radius=r you get the series that is right on the circle around at with
    that radius, from the exponent first to last. That works for any singularity
    inside, and for a ring between singularities:

        proven_laurent(lambda z: exp(1/z), 0, 0, radius=1)       # 1/k! at -k
        proven_laurent(lambda z: 1/(z*(z - 1)), 0, radius=2)
    """
    p = _digits(precision)
    if radius is None:
        last = _last(last)
        function, _ = _read(f, p)
        box, near = _place(at)
        center, first, c = function.laurent(_ends(box), near._re, last, p + 2)
        return ProvenLaurent(_outwards(_box(center), p), first,
                             [_outwards(_box(x), p) for x in c], True)
    first = _last(first)
    last = _last(last, first)
    center, r = Num(at), Num(radius)
    if not (r.is_real() and r > 0):
        raise ValueError("radius must be a positive real number")
    function, _ = _read(f, p)
    c = [_outwards(_box(x), p)
         for x in function.laurent_on_circle(center, r._re, first, last, p + 2)]
    return ProvenLaurent(ComplexInterval(center), first, c, False)


def _last(n, least=None):
    if not isinstance(n, int) or isinstance(n, bool):
        raise TypeError("the exponent must be a whole number")
    if least is not None and n < least:
        raise ValueError(f"the last exponent must be {least} or more")
    return n


# ---------------------------------------------------------------------------
# Contour integrals
# ---------------------------------------------------------------------------

def proven_contour_integral(f, path, precision=None):
    """The integral of f(z) dz along a path, as a ComplexInterval sure to hold it.

        proven_contour_integral(lambda z: 1/z, circle(0, 1))             # 2*pi*i
        proven_contour_integral(exp, line(0, 1+I))
        half = arc(0, 9, 0, Interval.pi()) + line(-9, 9)
        proven_contour_integral(lambda z: exp(I*z)/(z**2 + 1), half)     # pi/e

    The paths are those of contour_integral: circle, arc, line, curve or a list of
    points, joined with +. circle is a whole turn exactly. For an arc or a curve
    that ends at the true pi, write Interval.pi(), since pi() is rounded.

    precision is how many digits to aim for, 15 if left out. If that can't be
    reached, the answer is wider, but still sure to hold the integral. f must be
    analytic everywhere on the path. If it may not be, as with a pole or a branch
    cut there, you get a ValueError.

    f can use the same things as in proven_zeros.
    """
    p = _digits(precision, 15)
    function, _ = _read(f, p)
    shapes = [_shape(shape, p) for shape in _as_path(path).shapes]
    return _outwards(_box(function.integral(shapes, p)), p + 1)


def _shape(shape, p):
    kind, *rest = shape
    if kind == "line":
        return (kind, *(_ends(ComplexInterval(z)) for z in rest))
    if kind == "curve":
        z, t0, t1 = rest
        return kind, _read(z, p)[0], Interval(t0)._ends, Interval(t1)._ends
    center, radius, start, end = rest
    return (kind, _ends(ComplexInterval(center)), Interval(radius)._ends, Interval(start)._ends,
            end if kind == "circle" else Interval(end)._ends)
