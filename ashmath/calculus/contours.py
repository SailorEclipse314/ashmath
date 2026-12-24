"""Contour integrals in the complex plane."""

from ..core.state import _wanted
from ..core.num import I, Num
from ..core.interval import Interval
from ..core.functions import exp
from ..core.precision import _round_to
from .derivatives import _derivative_once
from .integrals import _integrate_1d, _NoConvergence

__all__ = ["contour_integral", "circle", "arc", "line", "curve", "Path"]


# ---------------------------------------------------------------------------
# Contour integrals
#
# A path is a list of pieces, each a curve z(t) for t from t0 to t1. The
# contour integral of f along it is the sum over the pieces of the ordinary
# integral of f(z(t)) * z'(t) dt, where z'(t) is worked out exactly with
# derivative(). Pieces join with +, and -path goes the other way.
#
# shapes says the same without rounded numbers, for proven_contour_integral.
# There a circle is closed exactly, while a piece ends at a rounded 2*pi.
# ---------------------------------------------------------------------------

class Path:
    """A path in the complex plane, for contour_integral.

    Make one with circle, arc, line or curve rather than with Path itself.

    Parameters
    ----------
    pieces : list
        (z, t0, t1) for each piece: a function of t, and where t starts and ends.
    label : str
        How the path prints.
    shapes : list, optional
        What each piece is, for the proofs. The functions above fill this in.

    See Also
    --------
    circle, arc, line, curve : These make a Path.
    contour_integral : Integrals along a Path.

    Notes
    -----
    For paths p and q, ``p + q`` goes along p and then q, and ``-p`` goes the other way.

    Examples
    --------
    >>> half = arc(0, 1, 0, pi()) + line(-1, 1)
    >>> half
    <path: arc around 0, radius 1 + line -1 to 1>
    >>> contour_integral(lambda z: z**2, half)
    Num('0')
    """

    def __init__(self, pieces, label, shapes=None):
        self.pieces, self.label = pieces, label
        self.shapes = shapes or [("curve", z, t0, t1) for z, t0, t1 in pieces]

    def __add__(self, other):
        other = _as_path(other)
        return Path(self.pieces + other.pieces, f"{self.label} + {other.label}",
                    self.shapes + other.shapes)

    def __radd__(self, other):
        return _as_path(other) + self

    def __neg__(self):
        return Path([(z, t1, t0) for z, t0, t1 in reversed(self.pieces)],
                    f"-({self.label})", [_backwards(shape) for shape in reversed(self.shapes)])

    def __sub__(self, other):
        return self + -_as_path(other)

    def __repr__(self):
        return f"<path: {self.label}>"


def _backwards(shape):
    if shape[0] == "circle":
        return shape[:-1] + (-shape[-1],)          # the number of turns
    return shape[:-2] + (shape[-1], shape[-2])


def _rounded(x):
    """x as a Num. An Interval, such as Interval.pi(), becomes its midpoint."""
    return x.midpoint if isinstance(x, Interval) else Num(x)


def _exactly(x):
    return x if isinstance(x, Interval) else Num(x)


def curve(z, t0, t1):
    """A path in the complex plane given by a function.

    Parameters
    ----------
    z : function
        A function of t that gives the point at t.
    t0, t1 : number
        Where t starts and ends.

    Returns
    -------
    Path
        The path z(t) for t from t0 to t1.

    Raises
    ------
    TypeError
        If z isn't a function.

    See Also
    --------
    contour_integral : Integrals along paths.
    Curve : A curve in space, with its curvature and length.

    Examples
    --------
    An ellipse around 0:

    >>> ellipse = curve(lambda t: 2*cos(t) + I*sin(t), 0, 2*pi())
    >>> contour_integral(lambda z: 1/z, ellipse)
    Num('6.28318530717959i')
    """
    if not callable(z):
        raise TypeError("curve needs a function of t, like curve(lambda t: ..., 0, 1)")
    return Path([(z, _rounded(t0), _rounded(t1))], "curve",
                [("curve", z, _exactly(t0), _exactly(t1))])


def line(a, b):
    """A straight line between two points in the complex plane.

    Parameters
    ----------
    a, b : number
        Where it starts and ends.

    Returns
    -------
    Path
        The line from a to b.

    See Also
    --------
    contour_integral : Integrals along paths.
    arc : Part of a circle.

    Examples
    --------
    >>> line(0, 1 + I)
    <path: line 0 to 1 + i>
    >>> contour_integral(lambda z: z, line(0, 1 + I))
    Num('i')
    """
    a, b = Num(a), Num(b)
    return Path([(lambda t: a + (b - a) * t, Num(0), Num(1))], f"line {a} to {b}",
                [("line", a, b)])


def circle(center, radius):
    """A circle in the complex plane, once around counterclockwise.

    Parameters
    ----------
    center : number
        The center, which can be complex.
    radius : number
        The radius, above 0.

    Returns
    -------
    Path
        The circle, starting at its rightmost point. -circle(...) goes clockwise.

    Raises
    ------
    ValueError
        If radius isn't a positive real number.

    See Also
    --------
    contour_integral : Integrals along paths.
    arc : Part of a circle.
    proven_zeros : Takes a circle as the region to search.

    Examples
    --------
    >>> circle(0, 1)
    <path: circle around 0, radius 1>
    >>> contour_integral(lambda z: 1/z, circle(0, 1))
    Num('6.28318530717959i')
    >>> contour_integral(lambda z: 1/z, -circle(0, 1))
    Num('-6.28318530717959i')
    """
    c, r = Num(center), Num(radius)
    if not (r.is_real() and r > 0):
        raise ValueError("radius must be a positive real number")
    return Path([(lambda t: c + r * exp(I * t), Num(0), 2 * Num.pi())],
                f"circle around {c}, radius {r}", [("circle", c, r, Num(0), 1)])


def arc(center, radius, start, end):
    """Part of a circle in the complex plane.

    Parameters
    ----------
    center : number
        The center of the circle, which can be complex.
    radius : number
        The radius, above 0.
    start, end : number
        The angles where it starts and ends, in radians. It goes counterclockwise if end is above
        start.

    Returns
    -------
    Path
        The arc.

    Raises
    ------
    ValueError
        If radius isn't a positive real number.

    See Also
    --------
    contour_integral : Integrals along paths.
    circle : A whole circle.

    Examples
    --------
    The upper half of a circle:

    >>> contour_integral(lambda z: 1/z, arc(0, 1, 0, pi()))
    Num('3.14159265358979i')
    """
    c, r = Num(center), Num(radius)
    if not (r.is_real() and r > 0):
        raise ValueError("radius must be a positive real number")
    return Path([(lambda t: c + r * exp(I * t), _rounded(start), _rounded(end))],
                f"arc around {c}, radius {r}", [("arc", c, r, _exactly(start), _exactly(end))])


def _as_path(p):
    if isinstance(p, Path):
        return p
    if isinstance(p, (list, tuple)):
        points = [Num(z) for z in p]
        if len(points) < 2:
            raise ValueError("a path of points needs at least two points")
        out = line(points[0], points[1])
        for a, b in zip(points[1:], points[2:]):
            out = out + line(a, b)
        out.label = "points " + ", ".join(str(z) for z in points)
        return out
    raise TypeError("the path must be a circle, arc, line, curve, or a list of points")


def contour_integral(f, path, precision=15):
    """The integral of a function along a path in the complex plane.

    Parameters
    ----------
    f : function
        A function of a complex number z.
    path : Path or list of numbers
        A path from circle, arc, line or curve, or a list of points joined by straight lines. To close
        it, repeat the first point at the end.
    precision : int, optional
        How many significant digits to work out.

    Returns
    -------
    Num
        The integral of f(z) dz.

    Raises
    ------
    ArithmeticError
        If f blows up on the path, or jumps across a branch cut of ln or sqrt there.
    TypeError
        If f isn't a function, or path isn't a path.

    See Also
    --------
    circle, arc, line, curve : The paths.
    proven_contour_integral : The same with proof.
    proven_residue : Residues, which give integrals around poles.
    line_integral : Paths in space.

    Examples
    --------
    >>> contour_integral(lambda z: 1/z, circle(0, 1))
    Num('6.28318530717959i')
    >>> contour_integral(exp, line(0, I))
    Num('-0.45969769413186 + 0.841470984807897i')
    >>> square = [1 + I, -1 + I, -1 - I, 1 - I, 1 + I]
    >>> contour_integral(lambda z: 1/z, square)
    Num('6.28318530717959i')
    """
    if not callable(f):
        raise TypeError("f must be a function, like contour_integral(exp, circle(0, 1))")
    if not isinstance(precision, int) or precision < 1:
        raise ValueError("precision must be a whole number, 1 or more")
    path = _as_path(path)
    wanted_before = _wanted[0]
    _wanted[0] = max(_wanted[0] or 0, precision + 5)   # digits asked of solutions inside
    old = Num.precision
    Num.precision = precision + 15
    try:
        total, size = Num(0), Num(0)
        for z, t0, t1 in path.pieces:
            slope = _derivative_once(z)       # exact dz/dt
            value, s = _integrate_1d(lambda t: f(z(t)) * slope(t), t0, t1,
                                     precision + 5)
            total, size = total + value, size + s
    except (_NoConvergence, ZeroDivisionError):
        raise ArithmeticError(
            f"couldn't get the contour integral to {precision} digits: f may "
            f"blow up on the path (a pole on it), or jump across a branch cut "
            f"(ln, sqrt, non-whole powers jump across the negative real axis). "
            f"Move the path off the pole, or split it where it jumps.") from None
    finally:
        Num.precision = old
        _wanted[0] = wanted_before
    return _round_to(total, size, precision)
