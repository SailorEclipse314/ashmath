"""Conics, which are ellipses, parabolas and hyperbolas, and the quadrics in space."""

from ..calculus.derivatives import formula
from ..core.expressions import _arity
from ..core.functions import cos, pi, sin, sqrt
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.polynomial import Polynomial
from ..core.vector import dot, Vector
from .euclidean import Line, Plane
from .shapes import _across, _different, _Flat, _number, _point, _points, _positive, _quadratic, _same, _size, _square, _zero

__all__ = ["Conic", "Quadric"]


def _null(rows, n):
    """A vector that all rows are at a right angle to, if they leave only one. Otherwise None."""
    rows = [list(r) for r in rows]
    size = [max(map(abs, r)) for r in rows]
    rows = [[v / s for v in r] for r, s in zip(rows, size) if s]
    left, places = list(range(n)), []
    for k in range(len(rows)):
        best = max(((abs(rows[i][j]), i, j) for i in range(k, len(rows)) for j in left), key=lambda b: b[0])
        if _zero(best[0]):
            break
        _, i, j = best
        rows[k], rows[i] = rows[i], rows[k]
        left.remove(j)
        places.append(j)
        for i in range(len(rows)):
            if i != k:
                t = rows[i][j] / rows[k][j]
                rows[i] = [v - t * w for v, w in zip(rows[i], rows[k])]
    if len(left) != 1:
        return None
    found = [Num(0)] * n
    found[left[0]] = Num(1)
    for k, j in enumerate(places):
        found[j] = -rows[k][left[0]] / rows[k][j]
    return found


class _Form:
    """What the plane needs to know about a conic: its standard form.

    kind is what it is. Its points are origin + x*u + y*v, where for an ellipse
    x**2/a**2 + y**2/b**2 = 1, for a hyperbola x**2/a**2 - y**2/b**2 = 1, and for a parabola
    x**2 = 4*a*y. Two parallel lines are at x = a and x = -a."""

    def __init__(self, kind, origin=None, u=None, a=None, b=None):
        self.kind, self.origin, self.u, self.a, self.b = kind, origin, u, a, b
        self.v = None if u is None else _across(u)


class Conic(_Flat):
    """An ellipse, parabola or hyperbola: the points where
    ``a*x**2 + b*x*y + c*y**2 + d*x + e*y + f = 0``.

    Parameters
    ----------
    a, b, c, d, e, f : number
        The numbers in its equation. Instead you can give one function of x and y that is 0 on it.

    Raises
    ------
    ValueError
        If a, b and c are all 0, or the function isn't a polynomial of degree 2.

    See Also
    --------
    Circle : The simplest one.
    Quadric : The same in space.
    ProjectiveMap : Turns any of these into any other.
    Plot.draw : Draws it.

    Notes
    -----
    The equation can also stand for two lines, one line, a point or nothing. describe() says so.
    Conic.ellipse, Conic.hyperbola, Conic.parabola, Conic.through and Conic.from_focus make one
    from other things that you know.

    Examples
    --------
    >>> c = Conic(lambda x, y: 9*x**2 + 25*y**2 - 225)
    >>> c.describe()
    'ellipse'
    >>> c.foci()
    [Vector(-4, 0), Vector(4, 0)]
    >>> c.eccentricity()
    Num('0.8')
    >>> Conic(0, 1, 0, 0, 0, -1).asymptotes()
    [Line((0, 0), (0, 1)), Line((0, 0), (1, 0))]
    >>> Conic.through((0, 0), (1, 1), (-1, 1), (2, 4), (3, 9)).equation()
    lambda x, y: x**2 - y
    """

    def __init__(self, a, b=None, c=None, d=None, e=None, f=None):
        if callable(a) and not isinstance(a, Num) and b is None:
            numbers = self._read(a)
        else:
            if any(v is None for v in (b, c, d, e, f)):
                raise TypeError("a conic needs 6 numbers, or one function of x and y")
            numbers = [_number(v) for v in (a, b, c, d, e, f)]
        if not any(numbers[:3]):
            raise ValueError("a conic needs x**2, x*y or y**2 in its equation")
        self.numbers = tuple(numbers)
        self._form = None

    @staticmethod
    def _read(f):
        """The six numbers of f(x, y), from its values."""
        if _arity(f) != 2:
            raise ValueError("a conic needs a function of x and y")
        at = lambda x, y: _number(f(Num(x), Num(y)))
        o, r, l, u, d, m = at(0, 0), at(1, 0), at(-1, 0), at(0, 1), at(0, -1), at(1, 1)
        a, c = (r + l) / 2 - o, (u + d) / 2 - o
        p, q = (r - l) / 2, (u - d) / 2
        found = [a, m - a - c - p - q - o, c, p, q, o]
        size = max(map(abs, found))
        for x, y in ((3, -2), (Num("0.3"), 5), (-4, Num("-1.7"))):
            x, y = Num(x), Num(y)
            if not _zero(at(x, y) - _value(found, x, y), 100 * size):
                raise ValueError("this function isn't a polynomial of degree 2")
        return [Num(0) if _zero(v, size) else v for v in found]

    def _matches(self, other):
        return _proportional(self.numbers, other.numbers)

    def _inputs(self):
        return self.numbers

    # ---- making one ----

    @classmethod
    def _made(cls, center, u, xx, yy, y, rest):
        """The conic xx*X**2 + yy*Y**2 + y*Y + rest = 0, where X and Y count from the center along u and
        across it."""
        v = _across(u)
        p, q = -dot(center, u), -dot(center, v)          # X = u*(x, y) + p, Y = v*(x, y) + q
        return cls(xx * u[0] ** 2 + yy * v[0] ** 2, 2 * (xx * u[0] * u[1] + yy * v[0] * v[1]),
                   xx * u[1] ** 2 + yy * v[1] ** 2, 2 * (xx * p * u[0] + yy * q * v[0]) + y * v[0],
                   2 * (xx * p * u[1] + yy * q * v[1]) + y * v[1], xx * p * p + yy * q * q + y * q + rest)

    @staticmethod
    def _way(angle):
        angle = _number(angle)
        return Vector(cos(angle), sin(angle))

    @classmethod
    def ellipse(cls, center, a, b, angle=0):
        """The ellipse with these two half axes. The first one has this angle from the x axis."""
        a, b = _positive(a, "a"), _positive(b, "b")
        return cls._made(_point(center, 2), cls._way(angle), b * b, a * a, 0, -(a * b) ** 2)

    @classmethod
    def hyperbola(cls, center, a, b, angle=0):
        """The hyperbola x**2/a**2 - y**2/b**2 = 1, moved to the center and turned by the angle."""
        a, b = _positive(a, "a"), _positive(b, "b")
        return cls._made(_point(center, 2), cls._way(angle), b * b, -a * a, 0, -(a * b) ** 2)

    @classmethod
    def parabola(cls, vertex, focus):
        """The parabola with this vertex and this focus, two points."""
        vertex, focus = _points([vertex, focus], 2)
        way = focus - vertex
        if not abs(way):
            raise ValueError("the vertex and the focus must be different points")
        return cls._made(vertex, Vector(way[1], -way[0]) / abs(way), 1, 0, -4 * abs(way), 0)

    @classmethod
    def from_focus(cls, focus, directrix, eccentricity):
        """The points whose distance to the focus is that to the directrix, a Line, times the
        eccentricity: below 1 an ellipse, 1 a parabola, above 1 a hyperbola."""
        (x, y), k = _point(focus, 2), _positive(eccentricity, "the eccentricity")
        a, b, c = directrix.coefficients()
        t = k * k / (a * a + b * b)
        return cls(1 - t * a * a, -2 * t * a * b, 1 - t * b * b, -2 * x - 2 * t * a * c,
                   -2 * y - 2 * t * b * c, x * x + y * y - t * c * c)

    @classmethod
    def through(cls, *points):
        """The conic through five points. If four of them are on one line there is more than one, so that
        raises a ValueError."""
        points = _points(points[0] if len(points) == 1 else points, 2)
        if len(points) != 5:
            raise ValueError("five points fix a conic")
        found = _null([[x * x, x * y, y * y, x, y, Num(1)] for x, y in points], 6)
        if found is None:
            raise ValueError("more than one conic goes through these points")
        size = max(map(abs, found))
        found = [Num(0) if _zero(v, size) else v for v in found]
        first = next((v for v in found if v), Num(1))
        return cls(*[v / first for v in found])

    # ---- what it is ----

    def matrix(self):
        """The symmetric Matrix M for which (x, y, 1) M (x, y, 1) = 0 on the conic."""
        a, b, c, d, e, f = self.numbers
        return Matrix([[a, b / 2, d / 2], [b / 2, c, e / 2], [d / 2, e / 2, f]])

    @classmethod
    def from_matrix(cls, matrix):
        """The conic with this symmetric 3 by 3 Matrix."""
        m = [[_number(v) for v in row] for row in (matrix.entries if isinstance(matrix, Matrix) else matrix)]
        return cls(m[0][0], m[0][1] + m[1][0], m[1][1], m[0][2] + m[2][0], m[1][2] + m[2][1], m[2][2])

    def _standard(self):
        """Its _Form."""
        if self._form is None:
            Num.precision += 15                          # so that a radius of 5 isn't 4.99999...
            try:
                self._form = self._found()
            finally:
                Num.precision -= 15
        return self._form

    def _found(self):
        a, b, c, d, e, f = self.numbers
        size = max(abs(a), abs(b), abs(c))
        a, b, c, d, e, f = (v / size for v in self.numbers)
        root = sqrt((a - c) ** 2 + b * b)
        if _zero(root):
            u, big, small = Vector(1, 0), a, c
        else:
            # The larger eigenvalue in size, and its direction.
            big = (a + c + (root if a + c >= 0 else -root)) / 2
            ways = Vector(b / 2, big - a), Vector(big - c, b / 2)
            u = max(ways, key=abs).unit()
            small = a + c - big
        if _zero(small):                                  # nothing with y**2: a parabola or parallel lines
            v = _across(u)
            p, q = d * u[0] + e * u[1], d * v[0] + e * v[1]
            x = -p / (2 * big)
            if not _zero(q, max(Num(1), abs(d), abs(e))):
                y = (p * p / (4 * big) - f) / q
                far = -q / (4 * big)
                if far < 0:
                    u = -u
                return _Form("parabola", u * (x if far > 0 else -x) + v * y, u, abs(far))
            inside = p * p - 4 * big * f
            if _zero(inside, max(p * p, abs(f), Num(1))):
                return _Form("one line", u * x, u, Num(0))
            return _Form("nothing") if inside < 0 else \
                _Form("two parallel lines", u * x, u, sqrt(inside) / (2 * abs(big)))
        below = 4 * a * c - b * b
        center = Vector(b * e - 2 * c * d, b * d - 2 * a * e) / below
        rest = f + (d * center[0] + e * center[1]) / 2
        if _zero(rest, abs(f) + abs(d * center[0]) + abs(e * center[1]) + _tiny_square(center)):
            return _Form("a point" if below > 0 else "two crossing lines", center, u, 1 / sqrt(abs(big)), 1 / sqrt(abs(small)))
        p, q = -rest / big, -rest / small
        if p < 0 and q < 0:
            return _Form("nothing")
        if p > 0 and q > 0:                               # the longer axis first
            if q > p:
                p, q, u = q, p, _across(u)
            return _Form("circle" if _zero(p - q, p) else "ellipse", center, u, sqrt(p), sqrt(q))
        if p < 0:
            p, q, u = q, p, _across(u)
        return _Form("hyperbola", center, u, sqrt(p), sqrt(-q))

    def describe(self):
        """What it is: "ellipse", "circle", "parabola", "hyperbola", "two crossing lines", "two parallel
        lines", "one line", "a point" or "nothing"."""
        return self._standard().kind

    def equation(self):
        """The function of x and y that is 0 on it."""
        a, b, c, d, e, f = self.numbers
        return formula(lambda x, y: a * x**2 + b * x * y + c * y**2 + d * x + e * y + f)

    def _value(self, p):
        return _value(self.numbers, *p)

    def contains(self, p):
        """Is the point p on it?"""
        x, y = p = _point(p, 2)
        a, b, c, d, e, f = self.numbers
        return _zero(self._value(p), abs(a * x * x) + abs(b * x * y) + abs(c * y * y) + abs(d * x) + abs(e * y) + abs(f))

    def encloses(self, p):
        """Is the point p inside, on the side of a focus, and not on it?"""
        form = self._needs("circle", "ellipse", "parabola", "hyperbola")
        if self.contains(p):
            return False
        inside = form.origin if form.kind != "parabola" else form.origin + form.v
        if form.kind == "hyperbola":
            inside = form.origin + form.u * (2 * form.a)
        return (self._value(_point(p, 2)) > 0) == (self._value(inside) > 0)

    def _needs(self, *kinds):
        form = self._standard()
        if form.kind not in kinds:
            raise ValueError(f"this is {form.kind if form.kind[:2] in ('a ', 'on', 'tw', 'no') else 'a conic of the kind ' + form.kind}, "
                             f"and only {' or '.join(kinds)} has this")
        return form

    def center(self):
        """The center of an ellipse or hyperbola, or where two lines cross."""
        return self._needs("circle", "ellipse", "hyperbola", "two crossing lines", "a point").origin

    def semi_axes(self):
        """The half axes (a, b) of an ellipse, the longer one first, or of a hyperbola, first the one that
        goes to its vertices."""
        form = self._needs("circle", "ellipse", "hyperbola")
        return form.a, form.b

    def _focal(self, form):
        """The distance from the center to a focus."""
        return sqrt(form.a ** 2 + (form.b ** 2 if form.kind == "hyperbola" else -form.b ** 2))

    def eccentricity(self):
        """0 for a circle, below 1 for an ellipse, 1 for a parabola, and above 1 for a hyperbola."""
        form = self._needs("circle", "ellipse", "parabola", "hyperbola")
        return Num(int(form.kind == "parabola")) if form.kind in ("circle", "parabola") else self._focal(form) / form.a

    def _both(self, form, far):
        """The points this far from the center, both ways along the first axis."""
        return sorted([form.origin - form.u * far, form.origin + form.u * far], key=lambda p: (p[0], p[1]))

    def foci(self):
        """The foci, as a list: one for a parabola or a circle, else two."""
        form = self._needs("circle", "ellipse", "parabola", "hyperbola")
        if form.kind == "circle":
            return [form.origin]
        return [form.origin + form.v * form.a] if form.kind == "parabola" else self._both(form, self._focal(form))

    def vertices(self):
        """The ends of the longer axis of an ellipse, the closest points of the two parts of a hyperbola,
        or the turning point of a parabola."""
        form = self._needs("circle", "ellipse", "parabola", "hyperbola")
        return [form.origin] if form.kind == "parabola" else self._both(form, form.a)

    def directrices(self):
        """The directrices, as a list of Lines: one for a parabola, else two."""
        form = self._needs("ellipse", "parabola", "hyperbola")
        if form.kind == "parabola":
            start = form.origin - form.v * form.a
            return [Line(start, start + form.u)]
        return [Line(p, p + form.v) for p in self._both(form, form.a ** 2 / self._focal(form))]

    def asymptotes(self):
        """The two Lines that a hyperbola comes closer and closer to."""
        form = self._needs("hyperbola")
        return self._crossing(form)

    def _crossing(self, form):
        found = []
        for sign in (1, -1):
            way = (form.u * form.a + form.v * (form.b * sign)).unit()
            way = Vector([Num(0) if _zero(c) else c for c in way])
            found.append(Line(form.origin, form.origin + way * (-1 if way[0] < 0 or not way[0] and way[1] < 0 else 1)))
        return sorted(found, key=lambda l: (l.direction[0], l.direction[1]))

    def lines(self):
        """The Lines that it's made of, if it is that, and otherwise an empty list."""
        form = self._standard()
        if form.kind == "two crossing lines":
            return self._crossing(form)
        if form.kind in ("two parallel lines", "one line"):
            return [Line(form.origin + form.u * a, form.origin + form.u * a + form.v)
                    for a in ((form.a, -form.a) if form.a else (form.a,))]
        return []

    def area(self):
        """The area inside an ellipse."""
        form = self._needs("circle", "ellipse")
        return pi() * form.a * form.b

    def __call__(self, t):
        """A point of it. For an ellipse t is an angle, from 0 to 2*pi. A parabola and one part of a hyperbola
        take every number t."""
        form, t = self._needs("circle", "ellipse", "parabola", "hyperbola"), _number(t)
        if form.kind == "parabola":
            x, y = 2 * form.a * t, form.a * t * t
        elif form.kind == "hyperbola":
            x, y = form.a * t.cosh(), form.b * t.sinh()
        else:
            x, y = form.a * cos(t), form.b * sin(t)
        return form.origin + form.u * x + form.v * y

    # ---- tangents and poles ----

    def polar(self, p):
        """The polar Line of a point. For a point on the conic that is the tangent there, and for one
        outside it goes through the points where the tangents from there touch."""
        x, y = _point(p, 2)
        a, b, c, d, e, f = self.numbers
        r, s, t = 2 * a * x + b * y + d, b * x + 2 * c * y + e, d * x + e * y + 2 * f
        size = (abs(a) + abs(b) + abs(c)) * _size([x, y]) + abs(d) + abs(e)
        if _zero(r, size) and _zero(s, size):
            raise ValueError("the polar of the center is the line at infinity")
        start = Vector(-r * t, -s * t) / (r * r + s * s)
        if self.contains((x, y)):
            start = Vector(x, y)
        return Line(start, start + Vector(-s, r))

    def pole(self, line):
        """The point whose polar is this Line."""
        a, b, c, d, e, f = self.numbers
        found = _solved([[2 * a, b, d], [b, 2 * c, e], [d, e, 2 * f]], line.coefficients())
        if found is None:
            raise ValueError("two lines, one line and a point have no poles")
        if _zero(found[2], max(map(abs, found))):
            raise ValueError("the pole of a line through the center is at infinity")
        return Vector(found[0], found[1]) / found[2]

    def tangents(self, p):
        """The tangents through a point, as a list of Lines: 1 for a point on the conic, 2 for one outside
        and none for one inside."""
        self._needs("circle", "ellipse", "parabola", "hyperbola")
        p = _point(p, 2)
        if self.contains(p):
            return [self.polar(p)]
        if self.encloses(p):
            return []
        form = self._standard()
        if form.kind == "hyperbola" and _same(p, form.origin):
            return self.asymptotes()
        found = [Line(p, q) for q in self.intersection(self.polar(p))]
        if form.kind == "hyperbola" and len(found) == 1:       # from a point of an asymptote it is one too
            found += [l for l in self.asymptotes() if l.contains(p)]
        return found

    def _along(self, p, u):
        a, b, c, d, e, f = self.numbers
        return (a * u[0] ** 2 + b * u[0] * u[1] + c * u[1] ** 2,
                2 * a * p[0] * u[0] + b * (p[0] * u[1] + p[1] * u[0]) + 2 * c * p[1] * u[1] + d * u[0] + e * u[1],
                self._value(p))


def _tiny_square(p):
    """1, or the square of how far away a point is."""
    return max(Num(1), _square(p))


def _value(numbers, x, y):
    a, b, c, d, e, f = numbers
    return a * x * x + b * x * y + c * y * y + d * x + e * y + f


def _solved(rows, right):
    """The solution of 3 equations by Cramer's rule, or None if there isn't exactly one."""
    def det(m):
        return (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1]) - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
    size = max(abs(v) for row in rows for v in row)
    whole = det(rows)
    if _zero(whole, size ** 3):
        return None
    return [det([[r if j == k else v for j, v in enumerate(row)] for row, r in zip(rows, right)]) / whole
            for k in range(3)]


def _shared(a, b, same):
    """The points on both conics. It works with twice as many digits, because where they only touch,
    half of the digits are lost."""
    if _proportional(a.numbers, b.numbers):
        raise ValueError(same)
    old = Num.precision
    try:
        Num.precision = 2 * old + 20
        found = _common(a, b, same)
    finally:
        Num.precision = old
    found = [Vector([Num(0) if _zero(c, _size(p)) else c * Num(1) for c in p]) for p in found]
    return sorted(found, key=lambda p: (p[0], p[1]))


def _proportional(p, q):
    k = max(range(len(p)), key=lambda k: abs(p[k]))
    return all(_zero(v * p[k] - w * q[k], abs(p[k]) * max(map(abs, q))) for v, w in zip(q, p))


def _common(a, b, same):
    # Turned by an odd angle, so that two of the points are hardly ever above each other. This also makes
    # everything 29 times smaller, so that whole numbers stay whole and double roots are exact.
    c, s = 20, 21
    p, q = [_turned(k.numbers, c, s) for k in (a, b)]
    # Each as r*y**2 + (s*x + t)*y + (u*x**2 + v*x + w): then y is eliminated.
    (r, k, t), (u, v, w) = [(Polynomial([n[2]]), Polynomial([n[4], n[1]]), Polynomial([n[5], n[3], n[0]])) for n in (p, q)]
    rw = r * w - u * t
    whole = rw * rw - (r * v - u * k) * (k * w - v * t)
    size = (max(map(abs, p)) * max(map(abs, q))) ** 2
    numbers = whole.coefficients
    if all(_zero(n, size) for n in numbers):
        raise ValueError(same)
    if _zero(numbers[-1], size):
        while _zero(numbers[-1], size):
            numbers.pop()
        whole = Polynomial(numbers)
    # Where they touch, rounding makes a few roots out of one. Their middle is far more exact.
    near, groups = Num(10) ** -(Num.precision // 12), []
    for x in whole.roots():
        group = next((g for g in groups if abs(g[0] - x) <= near * max(Num(1), abs(x))), None)
        if group is None:
            groups.append([x])
        else:
            group.append(x)
    found, enough = [], Num(10) ** -(Num.precision * 2 // 5 - 8)
    for group in groups:
        x = sum(group, Num(0)) / len(group)
        if abs(x.imag) > enough * max(Num(1), abs(x)):
            continue
        x = x.real
        for y in _heights(p, q, x):
            point = Vector(c * x - s * y, s * x + c * y)
            if all(abs(_value(n.numbers, *point)) <= enough * max(map(abs, n.numbers)) * _size(point) ** 2 for n in (a, b)) and \
                    not any(abs(point - o) <= near * _size(point) for o in found):
                found.append(_better(a, b, point))
    return found


def _heights(p, q, x):
    """The y that may belong to x."""
    (r, s, t), (u, v, w) = [(n[2], n[1] * x + n[4], (n[0] * x + n[3]) * x + n[5]) for n in (p, q)]
    line = r * v - u * s
    if abs(line) > Num(10) ** -(Num.precision // 5) * (abs(r) + abs(u)) * (abs(s) + abs(v)):
        return [-(r * w - u * t) / line]
    found = []
    for a, b, c in ((r, s, t), (u, v, w)):
        inside = b * b - 4 * a * c
        if _zero(a, abs(b) + abs(c)):
            found += [-c / b] if b else []
        else:
            root = sqrt(inside) if inside > 0 else Num(0)
            found += [(-b + root) / (2 * a), (-b - root) / (2 * a)]
    return found


def _better(a, b, p):
    """p after a few steps of Newton's method, if the conics cross there."""
    for _ in range(4):
        rows = []
        for k in (a, b):
            m, n, o, d, e, _f = k.numbers
            rows.append((2 * m * p[0] + n * p[1] + d, n * p[0] + 2 * o * p[1] + e, _value(k.numbers, *p)))
        (r, s, t), (u, v, w) = rows
        below = r * v - s * u
        if abs(below) <= Num(10) ** -(Num.precision // 5) * (abs(r) + abs(s)) * (abs(u) + abs(v)):
            return p
        p = p - Vector(t * v - s * w, r * w - t * u) / below
    return p


def _turned(numbers, c, s):
    """The numbers of the conic in X and Y, where x = c*X - s*Y and y = s*X + c*Y."""
    a, b, k, d, e, f = numbers
    return (a * c * c + b * c * s + k * s * s, 2 * (k - a) * c * s + b * (c * c - s * s),
            a * s * s - b * c * s + k * c * c, d * c + e * s, -d * s + e * c, f)


class Quadric(_Flat):
    """A quadric in space: an ellipsoid, a hyperboloid, a cone, and so on.

    Parameters
    ----------
    f : function or Matrix
        A polynomial of degree 2 in x, y and z that is 0 on it. Or the symmetric 4 by 4 Matrix M for
        which ``(x, y, z, 1) M (x, y, z, 1) = 0``.

    Raises
    ------
    ValueError
        If it isn't a polynomial of degree 2.

    See Also
    --------
    Conic : The same in the plane.
    Sphere : The simplest one.

    Examples
    --------
    >>> q = Quadric(lambda x, y, z: x**2 + y**2 - z**2 - 1)
    >>> q.describe()
    'hyperboloid of one sheet'
    >>> q.intersection(Line((0, 0, 0), (1, 0, 0)))
    [Vector(-1, 0, 0), Vector(1, 0, 0)]
    >>> q.tangent_plane((1, 0, 0)).equation()
    lambda x, y, z: 2*x - 2
    >>> Quadric(lambda x, y, z: x*y - z).describe()
    'hyperbolic paraboloid'
    """

    def __init__(self, f):
        rows = [list(r) for r in f.entries] if isinstance(f, Matrix) else self._read(f)
        if len(rows) != 4 or any(len(r) != 4 for r in rows):
            raise ValueError("the matrix of a quadric must be 4 by 4")
        rows = [[_number(v) for v in r] for r in rows]
        self.rows = [[(rows[i][j] + rows[j][i]) / 2 for j in range(4)] for i in range(4)]
        if not any(v for r in self.rows[:3] for v in r[:3]):
            raise ValueError("a quadric needs a term of degree 2 in its equation")

    @staticmethod
    def _read(f):
        if not callable(f) or _arity(f) != 3:
            raise ValueError("a quadric needs a function of x, y and z, or a 4 by 4 matrix")
        at = lambda *p: _number(f(*map(Num, p)))
        o, unit = at(0, 0, 0), [[int(i == j) for j in range(3)] for i in range(3)]
        rows = [[Num(0)] * 4 for _ in range(4)]
        rows[3][3] = o
        up, down = [at(*u) for u in unit], [at(*[-c for c in u]) for u in unit]
        for i in range(3):
            rows[i][i] = (up[i] + down[i]) / 2 - o
            rows[i][3] = rows[3][i] = (up[i] - down[i]) / 4
        for i, j in ((0, 1), (0, 2), (1, 2)):
            both = at(*[a + b for a, b in zip(unit[i], unit[j])])
            rows[i][j] = rows[j][i] = (both - up[i] - up[j] + o) / 2
        size = max(abs(v) for r in rows for v in r)
        for p in ((3, -2, 5), (Num("0.3"), 5, -4), (-4, Num("-1.7"), 2)):
            p = [Num(c) for c in p]
            if not _zero(at(*p) - _form_value(rows, p), 100 * size):
                raise ValueError("this function isn't a polynomial of degree 2")
        return [[Num(0) if _zero(v, size) else v for v in r] for r in rows]

    def _matches(self, other):
        return _proportional(*[[v for row in q.rows for v in row] for q in (self, other)])

    def _inputs(self):
        return (self.equation(),)

    def __repr__(self):
        return f"Quadric({self.equation()})"

    def matrix(self):
        """The symmetric 4 by 4 Matrix M for which (x, y, z, 1) M (x, y, z, 1) = 0 on it."""
        return Matrix(self.rows)

    def equation(self):
        """The function of x, y and z that is 0 on it."""
        m = self.rows
        return formula(lambda x, y, z: m[0][0] * x**2 + m[1][1] * y**2 + m[2][2] * z**2 + 2 * m[0][1] * x * y
                       + 2 * m[0][2] * x * z + 2 * m[1][2] * y * z + 2 * m[0][3] * x + 2 * m[1][3] * y + 2 * m[2][3] * z + m[3][3])

    def _axes(self):
        """(eigenvalue, direction) of the part of degree 2, with directions at right angles."""
        from ..linear_algebra.eigen import eigenvectors
        from ..linear_algebra.orthogonality import gram_schmidt
        found = []
        for value, _, vectors in eigenvectors(Matrix([r[:3] for r in self.rows[:3]])):
            found += [(value.real, v) for v in gram_schmidt(vectors)]
        return [(k, Vector([c.real for c in v]).unit()) for k, v in found]

    def _standard(self):
        """([(k, direction)] with k not 0, the point it's counted from, the direction and size of what is left of
        degree 1, the rest): k*X**2 + ... + 2*far*T + rest = 0."""
        axes, linear = self._axes(), Vector([self.rows[i][3] for i in range(3)])
        size = max(abs(k) for k, _ in axes)
        most = max([size] + [abs(c) for c in linear])
        real = [(k, v) for k, v in axes if not _zero(k, size)]
        center = Vector(0, 0, 0)
        for k, v in real:
            center = center - v * (dot(linear, v) / k)
        rest = _form_value(self.rows, center)
        left = linear
        for _, v in real:
            left = left - v * dot(left, v)
        far = abs(left)
        if _zero(far, most):
            far = Num(0)
        if _zero(rest, most * _tiny_square(center) + abs(self.rows[3][3])):
            rest = Num(0)
        return real, center, far, rest

    def describe(self):
        """What it is, such as "ellipsoid", "hyperboloid of one sheet", "cone", "elliptic paraboloid",
        "parabolic cylinder", "two crossing planes" or "nothing"."""
        real, _, far, rest = self._standard()
        up = sum(k > 0 for k, _ in real)
        down = len(real) - up
        if far:
            return {3: "", 2: "elliptic paraboloid" if not up or not down else "hyperbolic paraboloid",
                    1: "parabolic cylinder"}[len(real)]
        if rest > 0:
            up, down = down, up                         # now as if the rest is below 0
        if len(real) == 3:
            if not rest:
                return "cone" if up and down else "a point"
            if up == 3:
                same = _zero(max(k for k, _ in real) - min(k for k, _ in real), max(abs(k) for k, _ in real))
                return "sphere" if same else "ellipsoid"
            return ("nothing", "hyperboloid of two sheets", "hyperboloid of one sheet")[up]
        if len(real) == 2:
            if not rest:
                return "two crossing planes" if up and down else "one line"
            return ("nothing", "hyperbolic cylinder", "elliptic cylinder")[up]
        return "one plane" if not rest else "two parallel planes" if up else "nothing"

    def center(self):
        """The point that it's symmetric around. Not all of them have one, and some have many."""
        real, center, _, _ = self._standard()
        if len(real) < 3:
            raise ValueError(f"a quadric like this ({self.describe()}) doesn't have one center")
        return center

    def semi_axes(self):
        """The half axes of an ellipsoid, the longest first."""
        real, _, _, rest = self._standard()
        if self.describe() not in ("ellipsoid", "sphere"):
            raise ValueError(f"only an ellipsoid has half axes, and this is of the kind: {self.describe()}")
        return tuple(sorted((sqrt(-rest / k) for k, _ in real), reverse=True))

    def contains(self, p):
        """Is the point p on it?"""
        p = _point(p, 3)
        return _zero(_form_value(self.rows, p), max(abs(v) for r in self.rows for v in r) * _size(p) ** 2)

    def tangent_plane(self, p):
        """The Plane that touches it at its point p."""
        if not self.contains(p):
            raise ValueError("the point must be on the quadric")
        p = _point(p, 3)
        normal = Vector([2 * sum((r[j] * c for j, c in enumerate(p)), r[3]) for r in self.rows[:3]])
        if _zero(abs(normal), max(abs(v) for r in self.rows for v in r) * _size(p)):
            raise ValueError("it has no tangent plane at this point, like a cone at its tip")
        return Plane(p, normal)

    def _along(self, p, u):
        m = self.rows
        turned = [sum((m[i][j] * u[j] for j in range(3)), Num(0)) for i in range(4)]
        return dot(Vector(turned[:3]), u), 2 * (dot(Vector(turned[:3]), p) + turned[3]), _form_value(m, p)


def _form_value(rows, p):
    p = list(p) + [Num(1)]
    return sum((rows[i][j] * p[i] * p[j] for i in range(4) for j in range(4)), Num(0))
