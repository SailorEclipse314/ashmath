"""What all geometric objects share: how they are written, compared and cut with each other."""

from ..core.functions import sqrt
from ..core.num import Num
from ..core.state import _Live
from ..core.vector import Vector

__all__ = []


def _tiny():
    """What counts as 0 next to 1, a few digits above the rounding."""
    return Num(10) ** -(Num.precision * 4 // 5)


def _zero(v, size=1):
    """Is v 0 apart from rounding, where numbers of this size were added to get it?"""
    return abs(v) <= _tiny() * abs(size)


def _number(v, what="this"):
    """v as a real Num."""
    if isinstance(v, _Live):
        raise TypeError("a slider or point of a plot can move, so give p.draw a function with its name, "
                        "like p.draw(lambda A, r: Circle(A, r))")
    v = Num(v)
    if not v.is_real():
        raise ValueError(f"{what} must be a real number")
    return v


def _positive(v, what):
    v = _number(v, what)
    if v <= 0:
        raise ValueError(f"{what} must be more than 0")
    return v


def _point(p, n=None):
    """p, a Vector, tuple or list, as a Vector of real numbers. n is how many it must have, or some
    choices for that."""
    if not isinstance(p, (Vector, tuple, list)):
        if getattr(p, "numbers_of", None):            # a point of a plot
            _number(p.numbers_of[0])
        raise TypeError(f"a point must have coordinates, like (1, 2), not {p!r}")
    p = Vector([_number(c, "a coordinate") for c in p])
    if n is not None and len(p) not in (n if isinstance(n, tuple) else (n,)):
        need = " or ".join(map(str, n if isinstance(n, tuple) else (n,)))
        raise ValueError(f"this point needs {need} coordinates, not {len(p)}")
    return p


def _points(points, n=None):
    """Points in the same space."""
    points = [_point(p, n) for p in points]
    if len({len(p) for p in points}) > 1:
        raise ValueError("the points must all have the same number of coordinates")
    return points


def _square(v):
    return sum((c * c for c in v), Num(0))


def _size(*points):
    """How large the coordinates are, at least 1, to compare rounding errors with."""
    return max([Num(1)] + [abs(c) for p in points for c in p])


def _same(p, q):
    """Are these the same point?"""
    return len(p) == len(q) and _zero(abs(p - q), _size(p, q))


def _alike(first, second):
    """Are these the same points, in any order? No list has repeats."""
    return len(first) == len(second) and all(any(_same(p, q) for q in second) for p in first)


def _alike_around(first, second, same=_same):
    """Are these the same corners in the same order, from any of them and in any direction?"""
    n = len(first)
    return len(second) == n and any(all(same(first[i], second[(start + way * i) % n]) for i in range(n))
                                    for start in range(n) for way in (1, -1))


def _different(points):
    """The points without repeats."""
    found = []
    for p in points:
        if not any(_same(p, q) for q in found):
            found.append(p)
    return found


def _quadratic(a, b, c, reach=0):
    """The real t with a*t**2 + b*t + c = 0, from low to high. A double one comes once. reach is how large t
    can be where the rounding happened, if the equation came from larger numbers than a, b and c."""
    size = max(abs(a), abs(b), abs(c))
    if _zero(a, size):
        return [] if _zero(b, size) else [-c / b]
    inside = b * b - 4 * a * c
    if _zero(inside, max(b * b, abs(4 * a * c), (a * reach) ** 2)):
        return [-b / (2 * a)]
    if inside < 0:
        return []
    root = sqrt(inside)
    far = -(b + (root if b >= 0 else -root)) / 2      # no digits are lost in this sum
    return sorted([far / a, c / far])


def _across(v):
    """v turned a quarter to the left."""
    return Vector(-v[1], v[0])


def _show(v):
    """An input as it's written in Python."""
    if isinstance(v, (Vector, tuple)):
        return f"({', '.join(map(_show, v))}{',' if len(v) == 1 else ''})"
    if isinstance(v, list):
        return f"[{', '.join(map(_show, v))}]"
    return str(v) if isinstance(v, Num) else repr(v)


class _Shape:
    """The base of everything that p.draw can draw. _inputs() is what would make it again."""

    __hash__ = None

    def _inputs(self):
        raise NotImplementedError

    def _made_by(self):
        """(what to call, with which inputs) to make it again, for Plot.save()."""
        return type(self).__name__, self._inputs()

    def __repr__(self):
        return f"{type(self).__name__}({', '.join(map(_show, self._inputs()))})"


class _Flat(_Shape):
    """A shape made of points, that can be cut with others."""

    def __eq__(self, other):
        """Are they the same set of points, apart from rounding?"""
        if self._kind() is not getattr(other, "_kind", lambda: None)():
            return NotImplemented
        return self._matches(other)

    __hash__ = None

    def _kind(self):
        """Only shapes of the same kind can be equal."""
        return type(self)

    def intersection(self, other):
        """What it has in common with another shape, as a list. The list is empty if they don't meet.
        It holds points, but two planes have a Line in common, and spheres and planes a Circle. If they
        lie on top of each other, so that there is no such list, that raises a ValueError."""
        from .intersections import _meeting
        return _meeting(self, other)
