"""Zeros, poles, residues, series and contour integrals of complex functions, all proven.

The work is done in C++: cpp/analytic.cpp, locate.cpp and contour.cpp. Here f is
turned into a list of steps for it. There is no Python version.
"""

from collections import namedtuple

from ..core.arithmetic import _round
from ..core.num import Num
from ..core.interval import DOWN, UP, Interval
from ..core.complex_interval import ComplexInterval
from ..core.steps import _ends, _made, _reading, _Symbol, _Tape
from ..core.vector import _is_function
from .contours import Path, _as_path

__all__ = ["proven_zeros", "proven_poles", "count_zeros", "count_poles", "proven_residue",
           "proven_taylor", "proven_laurent", "proven_contour_integral"]


# ---------------------------------------------------------------------------
# Reading f, with the _Symbol of core/steps.py
# ---------------------------------------------------------------------------

def _read(f, p):
    """f as an Analytic, and whether f(conj(z)) = conj(f(z)). Its constants are good
    enough for proofs with p digits, also near zeros of a high order."""
    if not _is_function(f):
        raise TypeError("f must be a function, like lambda z: 1/(z**2 + 1)")
    tape = _Tape()
    z = tape.add("var")
    try:
        with _reading(4 * p + 100):
            y = z._other(f(z))
        if y is None:
            raise TypeError("f doesn't return a number")
    except (TypeError, AttributeError) as problem:
        why = "" if "_Symbol" in str(problem) else f" ({problem})"
        raise TypeError("these proofs need a function made of +, -, *, / and **, and functions "
                        "such as sqrt, exp, sin, gamma and zeta. abs, real, imag, conjugate and "
                        f"what derivative() returns don't work here{why}") from problem
    return _made(tape, y), tape.mirrored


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
    """Find all the zeros of a function in a region of the complex plane, with proof.

    Parameters
    ----------
    f : function
        A function of a complex number z.
    region : ComplexInterval or Path
        A rectangle, or a circle for everything inside it. The edge belongs to it.
    precision : int, optional
        How many significant digits to work out, Num.precision if left out.

    Returns
    -------
    ProvenPoints
        Two lists. proven has the zeros, each with where, a ComplexInterval, and order, which says how
        often it is repeated. Any other zeros are in the boxes of possible: each of those may hold no
        zero, one or several.

    Raises
    ------
    TypeError
        If f isn't a function that the proofs can follow.
    ValueError
        If region isn't a rectangle or a circle.
    RuntimeError
        Without the C++ core, which this needs.

    See Also
    --------
    proven_roots : Real roots.
    count_zeros : Only how many there are.
    proven_poles : Where f is infinite.
    find_root : One root, without proof.

    Notes
    -----
    If possible is empty, proven has all the zeros there are. In possible you find zeros that may be just
    outside the region, and places where f isn't analytic, such as the branch cuts of ln and sqrt.

    The order of ``(z - 1)**2`` at 1 is 2. If where isn't a single point, that may also be two zeros very
    close together. A point where f has no value but could be given one, like sin(z)/z at 0, counts as if
    it had that value.

    f can use ``+ - * / **``, sqrt, exp, ln, sin and so on, pi() and e(), and many special functions such as
    gamma, zeta, erf and besselj. A constant counts as exactly the number it is, so write z/3 or
    Interval(1)/3 rather than Num(1)/3, which is rounded.

    Examples
    --------
    >>> found = proven_zeros(lambda z: z**2 + 4, circle(0, 10))
    >>> found.proven
    [ProvenPoint(where=ComplexInterval(Interval('0'), Interval('-2')), order=1), ProvenPoint(where=ComplexInterval(Interval('0'), Interval('2')), order=1)]
    >>> found.possible
    []
    >>> len(proven_zeros(lambda z: exp(z) - z, circle(0, 10)).proven)
    4
    """
    return _points(f, region, precision, 1)


def proven_poles(f, region, precision=None):
    """Find all the poles of a function in a region of the complex plane, with proof.

    Parameters
    ----------
    f : function
        A function of a complex number z, as in proven_zeros.
    region : ComplexInterval or Path
        A rectangle, or a circle for everything inside it. The edge belongs to it.
    precision : int, optional
        How many significant digits to work out, Num.precision if left out.

    Returns
    -------
    ProvenPoints
        Two lists, proven and possible, as in proven_zeros. The order is 2 for ``1/z**2`` at 0.

    Raises
    ------
    TypeError
        If f isn't a function that the proofs can follow.
    ValueError
        If region isn't a rectangle or a circle.
    RuntimeError
        Without the C++ core, which this needs.

    See Also
    --------
    proven_zeros : The zeros, with more about the answer.
    count_poles : Only how many there are.
    proven_residue : The residue at a pole.

    Notes
    -----
    An essential singularity, like that of exp(1/z), isn't a pole and ends up in possible.

    Examples
    --------
    >>> proven_poles(lambda z: 1/z**2, circle(0, 2)).proven
    [ProvenPoint(where=ComplexInterval(Interval('0'), Interval('0')), order=2)]
    >>> len(proven_poles(tan, ComplexInterval(Interval(0, 10), Interval(-1, 1))).proven)
    3
    """
    return _points(f, region, precision, -1)


def count_zeros(f, region):
    """The number of zeros of a function in a region, with proof.

    Parameters
    ----------
    f : function
        A function of a complex number z, as in proven_zeros.
    region : ComplexInterval or Path
        A rectangle, or a circle for everything inside it. The edge belongs to it.

    Returns
    -------
    int
        How many there are. A double zero counts twice.

    Raises
    ------
    ValueError
        If the number can't be proven, for example because of a zero on the edge.
    TypeError
        If f isn't a function that the proofs can follow.
    RuntimeError
        Without the C++ core, which this needs.

    See Also
    --------
    proven_zeros : Where they are.
    count_poles : The number of poles.

    Examples
    --------
    >>> count_zeros(lambda z: z**5 - z + 1, circle(0, 2))
    5
    """
    return _count(f, region, 1)


def count_poles(f, region):
    """The number of poles of a function in a region, with proof.

    Parameters
    ----------
    f : function
        A function of a complex number z, as in proven_zeros.
    region : ComplexInterval or Path
        A rectangle, or a circle for everything inside it. The edge belongs to it.

    Returns
    -------
    int
        How many there are. A double pole counts twice.

    Raises
    ------
    ValueError
        If the number can't be proven, for example because of a pole on the edge.
    TypeError
        If f isn't a function that the proofs can follow.
    RuntimeError
        Without the C++ core, which this needs.

    See Also
    --------
    proven_poles : Where they are.
    count_zeros : The number of zeros.

    Examples
    --------
    >>> count_poles(tan, circle(0, 10))
    6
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
    """The residue of a function at a pole, with proof.

    Parameters
    ----------
    f : function
        A function of a complex number z, as in proven_zeros.
    at : number or ComplexInterval
        The pole, or a rectangle with the pole inside.
    precision : int, optional
        How many significant digits to work out, Num.precision if left out.

    Returns
    -------
    ComplexInterval
        It is sure to hold the residue. Where there is no pole, that is 0.

    Raises
    ------
    TypeError
        If f isn't a function that the proofs can follow.
    ZeroDivisionError
        If f has an essential singularity there, as exp(1/z) has at 0.
    RuntimeError
        Without the C++ core, which this needs.

    See Also
    --------
    proven_laurent : The whole series around a pole.
    proven_poles : Finds the poles.
    proven_contour_integral : An integral around poles is ``2*pi*i`` times the sum of their residues.

    Notes
    -----
    A number as close to a pole as pi() is to the true one stands for that pole: closer than ``10**-12``
    (times its size, if above 1). Several poles that are too close together to tell apart give the sum of
    their residues.

    For other singularities, as exp(1/z) has at 0, divide proven_contour_integral(f, circle(0, 1)) by
    ``2*pi*i``.

    Examples
    --------
    >>> proven_residue(lambda z: 1/(z**2 + 1), I)
    ComplexInterval(Interval('0'), Interval('-0.5'))
    >>> -1 in proven_residue(lambda z: 1/sin(z), pi())
    True
    """
    p = _digits(precision)
    function, _ = _read(f, p)
    box, near = _place(at)
    return _outwards(_box(function.residue(_ends(box), near._re, p + 2)), p)


def proven_taylor(f, at, last=5, precision=None):
    """The Taylor coefficients of a function around a point, with proof.

    Parameters
    ----------
    f : function
        A function of a complex number z, as in proven_zeros.
    at : number or ComplexInterval
        The point. For a ComplexInterval the coefficients hold for every point in it.
    last : int, optional
        The highest power.
    precision : int, optional
        How many significant digits to work out, Num.precision if left out.

    Returns
    -------
    list of ComplexInterval
        The coefficients of ``(z - at)**0`` to ``(z - at)**last``. Coefficient k is the k-th derivative divided
        by k!.

    Raises
    ------
    ValueError
        If f has a pole there. Use proven_laurent for that.
    TypeError
        If f isn't a function that the proofs can follow.
    RuntimeError
        Without the C++ core, which this needs.

    See Also
    --------
    taylor : A polynomial, without proof.
    proven_laurent : Around a pole.

    Examples
    --------
    >>> proven_taylor(exp, 0, 2)
    [ComplexInterval(Interval('1'), Interval('0')), ComplexInterval(Interval('1'), Interval('0')), ComplexInterval(Interval('0.5'), Interval('0'))]
    >>> proven_taylor(lambda z: sin(z)/z, 0, 2, precision=10)
    [ComplexInterval(Interval('1'), Interval('0')), ComplexInterval(Interval('0'), Interval('0')), ComplexInterval(Interval('-0.1666666667', '-0.1666666666'), Interval('0'))]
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
    """The Laurent series of a function around a pole, with proof.

    Parameters
    ----------
    f : function
        A function of a complex number z, as in proven_zeros.
    at : number or ComplexInterval
        The pole, or the center for a radius.
    last : int, optional
        The highest power.
    precision : int, optional
        How many significant digits to work out, Num.precision if left out.
    radius : number, optional
        Gives the series that is right on the circle around at with this radius.
    first : int, optional
        The lowest power, only used with a radius.

    Returns
    -------
    series
        s[k] is a ComplexInterval that is sure to hold the coefficient of ``(z - center)**k``. s.residue is
        s[-1], and s.center holds the true pole.

    Raises
    ------
    TypeError
        If f isn't a function that the proofs can follow.
    ValueError
        If it can't be proven, radius isn't positive, or last is too low.
    RuntimeError
        Without the C++ core, which this needs.

    See Also
    --------
    proven_residue : Only the residue.
    proven_taylor : Where there is no pole.

    Notes
    -----
    As in proven_residue, a number next to a pole stands for that pole.

    With a radius it works for any singularity inside, and for a ring between singularities.

    Examples
    --------
    >>> s = proven_laurent(lambda z: 1/(z**2*(z - 1)), 0)
    >>> s[-2]
    ComplexInterval(Interval('-1'), Interval('0'))
    >>> s.residue
    ComplexInterval(Interval('-1'), Interval('0'))

    The coefficient of ``z**-2`` in exp(1/z) is 1/2:

    >>> 0.5 in proven_laurent(lambda z: exp(1/z), 0, 0, radius=1)[-2]
    True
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
    """The integral of a function along a path in the complex plane, with proof.

    Parameters
    ----------
    f : function
        A function of a complex number z, as in proven_zeros. It must be analytic everywhere on the path.
    path : Path or list of numbers
        A path from circle, arc, line or curve, or a list of points. Join paths with +.
    precision : int, optional
        How many digits to aim for, 15 if left out.

    Returns
    -------
    ComplexInterval
        It holds the integral. If that many digits can't be reached, it is wider, but still right.

    Raises
    ------
    ValueError
        If f may not be analytic on the path, as with a pole or a branch cut there.
    TypeError
        If f isn't a function that the proofs can follow.
    RuntimeError
        Without the C++ core, which this needs.

    See Also
    --------
    contour_integral : A number, without proof.
    proven_residue : Residues.
    proven_integral : Real integrals.

    Notes
    -----
    circle is a whole turn exactly. For an arc or a curve that ends at the true pi, write Interval.pi(),
    since pi() is rounded.

    Examples
    --------
    The first is ``2*pi*i``, the second pi/e:

    >>> proven_contour_integral(lambda z: 1/z, circle(0, 1)).imag
    Interval('6.283185307179586', '6.283185307179587')
    >>> half = arc(0, 9, 0, Interval.pi()) + line(-9, 9)
    >>> proven_contour_integral(lambda z: exp(I*z)/(z**2 + 1), half).real
    Interval('1.155727349790921', '1.155727349790922')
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
