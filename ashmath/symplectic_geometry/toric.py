"""Polytopes of toric manifolds."""

from itertools import combinations

from ..core.fraction import Fraction
from ..core.integers import _gcd
from ..core.num import Num
from ..core.precision import _whole_number

__all__ = ["MomentPolytope"]


def _exact(v):
    if isinstance(v, (int, Fraction)):
        return Fraction(v)
    if isinstance(v, str):
        return Fraction(v)
    v = Num(v)
    if not v.is_real():
        raise ValueError("the numbers must be real")
    return Fraction(str(v))


def _determinant(rows):
    rows, out = [list(map(Fraction, r)) for r in rows], Fraction(1)
    for k in range(len(rows)):
        p = next((i for i in range(k, len(rows)) if rows[i][k]), None)
        if p is None:
            return Fraction(0)
        if p != k:
            rows[k], rows[p], out = rows[p], rows[k], -out
        out *= rows[k][k]
        for i in range(k + 1, len(rows)):
            c = rows[i][k] / rows[k][k]
            rows[i] = [a - c * b for a, b in zip(rows[i], rows[k])]
    return out


def _solution(rows, right):
    """The x with rows*x = right, or None (Cramer's rule, for small systems)."""
    whole = _determinant(rows)
    if not whole:
        return None
    return tuple(_determinant([row[:k] + [b] + row[k + 1:] for row, b in zip(rows, right)]) / whole for k in range(len(rows)))


class MomentPolytope:
    """The polytope of a toric manifold: all values of the moment map, where half as many symmetries as dimensions turn around circles.

    Parameters
    ----------
    sides : list
        A pair (normal, c) for each side, with whole numbers in the normal. The polytope is where normal . x + c >= 0 for all of them, so the normals point
        inside.

    Raises
    ------
    ValueError
        If the sides don't enclose a polytope with a volume.

    See Also
    --------
    SymplecticManifold.moment_map : Moment maps from vector fields.
    SimplicialComplex : The topology of other spaces.

    Notes
    -----
    By a theorem of Atiyah, Guillemin and Sternberg the values of such a moment map are the convex hull of its values at the points that don't move. Delzant showed
    that the polytope determines the manifold, and that it can be any polytope for which at each corner the normals of the sides are a basis of the whole
    numbers. The corners are the points that don't move.

    The dimension of the manifold is twice that of the polytope. Each circle is as long as 2*pi here. The numbers are exact fractions.

    Examples
    --------
    A triangle belongs to the complex projective plane:

    >>> P = MomentPolytope.simplex(2)
    >>> P
    <moment polytope in dimension 2 with 3 sides and 3 corners>
    >>> P.is_delzant(), P.betti_numbers(), P.euler_characteristic()
    (True, [1, 0, 1, 0, 1], 3)
    >>> P.volume(), P.symplectic_volume() == 2*pi()**2
    (Fraction(1, 2), True)

    A triangle that doesn't belong to a smooth manifold:

    >>> MomentPolytope([([1, 0], 0), ([0, 1], 0), ([-1, -2], 2)]).why_not_delzant()
    'at the corner (2, 0) the normals [0, 1] and [-1, -2] have the determinant 1, but at (0, 1) the normals [1, 0] and [-1, -2] have -2'
    """

    def __init__(self, sides):
        self.sides = []
        for side in sides:
            normal, c = side
            normal = [_whole_number(v) if not isinstance(v, int) else v for v in normal]
            if any(v is None for v in normal) or not any(normal):
                raise ValueError("a normal must be a list of whole numbers that aren't all 0")
            g = 0
            for v in normal:
                g = _gcd(g, abs(v))
            self.sides.append(([v // g for v in normal], _exact(c) / g))
        self.dimension = n = len(self.sides[0][0]) if self.sides else 0
        if not n or any(len(v) != n for v, _ in self.sides):
            raise ValueError("all normals must have the same number of parts")
        found = {}
        for some in combinations(range(len(self.sides)), n):
            x = _solution([[Fraction(v) for v in self.sides[k][0]] for k in some], [-self.sides[k][1] for k in some])
            if x is not None and x not in found and all(self._height(k, x) >= 0 for k in range(len(self.sides))):
                found[x] = [k for k in range(len(self.sides)) if not self._height(k, x)]
        needed = [k for k in range(len(self.sides)) if self._is_side(k, found)]
        if len(needed) < len(self.sides):                 # sides that only touch the polytope, or don't even do that
            self.sides = [self.sides[k] for k in needed]
            found = {x: [needed.index(k) for k in at if k in needed] for x, at in found.items()}
        self._corners = found
        if len(found) <= n or not self._is_closed():
            raise ValueError("these sides don't enclose a polytope with a volume")

    def _height(self, k, x):
        normal, c = self.sides[k]
        return sum((a * b for a, b in zip(normal, x)), Fraction(0)) + c

    def _is_side(self, k, corners):
        """Do the corners on this side span something with one dimension less than the polytope?"""
        on = [x for x, at in corners.items() if k in at]
        return _rank([[a - b for a, b in zip(x, on[0])] for x in on[1:]]) == self.dimension - 1 if on else False

    def _is_closed(self):
        """A polytope without end has an edge that begins at a corner and doesn't end at another one."""
        points = list(self._corners)
        if _rank([[a - b for a, b in zip(x, points[0])] for x in points[1:]]) < self.dimension:
            return False
        for x, at in self._corners.items():
            for some in combinations(at, self.dimension - 1):
                direction = _across([self.sides[k][0] for k in some], self.dimension)
                if direction is None:
                    continue
                for sign in (1, -1):
                    way = [sign * v for v in direction]
                    if all(sum(a * b for a, b in zip(self.sides[k][0], way)) >= 0 for k in range(len(self.sides))):
                        return False                      # it goes on forever
        return True

    # ---- well-known ones ----

    @classmethod
    def simplex(cls, n, size=1):
        """x >= 0 with a sum up to size. It belongs to the complex projective space of dimension n."""
        return cls([([int(i == k) for i in range(n)], 0) for k in range(n)] + [([-1] * n, size)])

    @classmethod
    def box(cls, *sides):
        """A box with these sides. It belongs to a product of spheres, and each side is the area of a sphere divided by 2*pi."""
        n = len(sides)
        return cls([([int(i == k) for i in range(n)], 0) for k in range(n)] + [([-int(i == k) for i in range(n)], c) for k, c in enumerate(sides)])

    @classmethod
    def hirzebruch(cls, k, width=1, height=1):
        """The Hirzebruch surface with the number k: a trapezoid with this height, and with this width at the top. At the bottom it is wider by k*height."""
        return cls([([1, 0], 0), ([0, 1], 0), ([0, -1], height), ([-1, -k], _exact(width) + k * _exact(height))])

    # ---- what it says ----

    def __repr__(self):
        return f"<moment polytope in dimension {self.dimension} with {len(self.sides)} sides and {len(self._corners)} corners>"

    @property
    def corners(self):
        """The corners, as tuples of fractions."""
        return sorted(self._corners)

    def is_simple(self):
        """Do only as many sides meet at each corner as there have to be? The manifold is then an orbifold at least."""
        return all(len(at) == self.dimension for at in self._corners.values())

    def why_not_delzant(self):
        """Why no smooth toric manifold belongs to the polytope, or None if one does."""
        good, bad = None, None
        for x in self.corners:
            at = self._corners[x]
            place = "(" + ", ".join(map(str, x)) + ")"
            if len(at) != self.dimension:
                return f"{len(at)} sides meet at the corner {place}, and not {self.dimension}"
            normals = [self.sides[k][0] for k in at]
            d = _determinant(normals)
            if abs(d) != 1:
                bad = bad or (place, " and ".join(map(str, normals)), d)
            else:
                good = (place, " and ".join(map(str, normals)), d)
        if bad is None:
            return None
        if good is None:
            return f"at the corner {bad[0]} the normals {bad[1]} have the determinant {bad[2]}, and not 1 or -1"
        return f"at the corner {good[0]} the normals {good[1]} have the determinant {good[2]}, but at {bad[0]} the normals {bad[1]} have {bad[2]}"

    def is_delzant(self):
        """Does a smooth toric manifold belong to it?"""
        return self.why_not_delzant() is None

    def _need_simple(self):
        if not self.is_simple():
            raise ValueError("this needs a simple polytope, where as many sides meet at each corner as there are dimensions")

    def _edges(self, x):
        """The directions of the edges at a corner. The k-th leaves the k-th side there and stays on the others."""
        rows = [[Fraction(v) for v in self.sides[k][0]] for k in self._corners[x]]
        n = self.dimension
        return [_solution(rows, [Fraction(int(i == k)) for i in range(n)]) for k in range(n)]

    def _slope(self):
        """A direction in which no edge is level."""
        edges = [e for x in self._corners for e in self._edges(x)]
        k = 1
        while True:
            c = [Fraction(k) ** j + Fraction(j, 7) for j in range(self.dimension)]
            if all(sum(a * b for a, b in zip(c, e)) for e in edges):
                return c
            k += 1

    def volume(self):
        """The volume, as a Fraction. It is worked out from the corners alone (Lawrence's formula)."""
        self._need_simple()
        c, n, out = self._slope(), self.dimension, Fraction(0)
        for x in self._corners:
            part = sum(a * b for a, b in zip(c, x)) ** n / abs(_determinant([self.sides[k][0] for k in self._corners[x]]))
            for e in self._edges(x):
                part /= -sum(a * b for a, b in zip(c, e))
            out += part
        for k in range(2, n + 1):
            out /= k
        return out

    def symplectic_volume(self):
        """The volume of the manifold: (2*pi)**n times that of the polytope (Duistermaat and Heckman)."""
        v = self.volume()
        return (2 * Num.pi()) ** self.dimension * v.numerator / v.denominator

    def betti_numbers(self):
        """The Betti numbers of the manifold, from b0 on. Every second one is 0, and the others count the corners with a given number of edges that go down."""
        self._need_simple()
        c, out = self._slope(), [0] * (2 * self.dimension + 1)
        for x in self._corners:
            out[2 * sum(sum(a * b for a, b in zip(c, e)) < 0 for e in self._edges(x))] += 1
        return out

    def euler_characteristic(self):
        """The Euler characteristic of the manifold, which is the number of corners."""
        self._need_simple()
        return len(self._corners)


def _rank(rows):
    rows, rank = [list(map(Fraction, r)) for r in rows], 0
    for j in range(len(rows[0]) if rows else 0):
        p = next((i for i in range(rank, len(rows)) if rows[i][j]), None)
        if p is None:
            continue
        rows[rank], rows[p] = rows[p], rows[rank]
        for i in range(rank + 1, len(rows)):
            c = rows[i][j] / rows[rank][j]
            rows[i] = [a - c * b for a, b in zip(rows[i], rows[rank])]
        rank += 1
    return rank


def _across(normals, n):
    """A direction that is at a right angle to n - 1 vectors, or None if they aren't independent."""
    out = [(-1) ** k * _determinant([list(v[:k]) + list(v[k + 1:]) for v in normals]) if normals else Fraction(1) for k in range(n)]
    return out if any(out) else None
