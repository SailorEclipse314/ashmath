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
    """A path in the complex plane, for contour_integral().

    Make one with circle, arc, line or curve, or give a list of points.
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
    """The curve z(t) for t from t0 to t1, e.g. an ellipse:
    curve(lambda t: 2*cos(t) + I*sin(t), 0, 2*pi())."""
    if not callable(z):
        raise TypeError("curve needs a function of t, like curve(lambda t: ..., 0, 1)")
    return Path([(z, _rounded(t0), _rounded(t1))], "curve",
                [("curve", z, _exactly(t0), _exactly(t1))])


def line(a, b):
    """The straight line from a to b."""
    a, b = Num(a), Num(b)
    return Path([(lambda t: a + (b - a) * t, Num(0), Num(1))], f"line {a} to {b}",
                [("line", a, b)])


def circle(center, radius):
    """The circle around center, once counterclockwise (use -circle(...)
    for clockwise)."""
    c, r = Num(center), Num(radius)
    if not (r.is_real() and r > 0):
        raise ValueError("radius must be a positive real number")
    return Path([(lambda t: c + r * exp(I * t), Num(0), 2 * Num.pi())],
                f"circle around {c}, radius {r}", [("circle", c, r, Num(0), 1)])


def arc(center, radius, start, end):
    """Part of a circle, from angle start to angle end (in radians).
    Counterclockwise if end > start."""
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
    """The integral of f(z) dz along a path in the complex plane.

        contour_integral(lambda z: 1/z, circle(0, 1))          # 2*pi*i
        contour_integral(lambda z: 1/(z**2 + 1), circle(I, 1)) # pi (residue at i)
        contour_integral(exp, line(0, I))                      # e**i - 1
        square = [1+I, -1+I, -1-I, 1-I, 1+I]                   # closed: repeat the start
        contour_integral(lambda z: 1/z, square)                # 2*pi*i

    The answer has `precision` correct digits. If f blows up on the path
    (a pole on the circle, say), or jumps across a branch cut of ln or
    sqrt, you get an error rather than a wrong number.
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
