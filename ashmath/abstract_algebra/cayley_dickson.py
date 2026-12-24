"""Quaternions, octonions, sedenions and so on, by the Cayley-Dickson construction."""

from ..core.functions import acos, atan, cos, cosh, exp, ln, pi, sin, sinh, sqrt
from ..core.matrix import Matrix, det
from ..core.num import Num
from ..core.precision import _whole_number
from ..core.vector import Vector

__all__ = ["CayleyDickson", "quaternion", "octonion", "sedenion", "rotation_quaternion",
           "quaternion_from_matrix", "slerp"]


# ---------------------------------------------------------------------------
# Each step makes pairs (a, b) of the numbers before it, with
#     (a, b)(c, d) = (a c + s d* b, d a + b c*)     and     (a, b)* = (a*, -b),
# where s is the square of the new unit (0, 1): usually -1. Products of the
# units e_i e_j are always one of the units times a number, so there is a table.
# ---------------------------------------------------------------------------

_tables = {}


def _table(squares):
    """rows[i][j] = c with e_i * e_j = c * e_(i xor j)."""
    if squares not in _tables:
        if not squares:
            _tables[squares] = [[1]]
        else:
            s, old = squares[-1], _table(squares[:-1])
            n = len(old)

            def bar(i):
                return -1 if i else 1
            out = [[0] * (2 * n) for _ in range(2 * n)]
            for i in range(n):
                for j in range(n):
                    out[i][j] = old[i][j]                             # a c
                    out[i][n + j] = old[j][i]                         # d a
                    out[n + i][j] = bar(j) * old[i][j]                # b c*
                    out[n + i][n + j] = s * bar(j) * old[j][i]        # s d* b
            _tables[squares] = out
    return _tables[squares]


class CayleyDickson:
    """A number with 1, 2, 4, 8, 16, ... parts.

    Those are the real and complex numbers, quaternions, octonions, sedenions and so on.

    Parameters
    ----------
    parts : list of number
        The parts, starting with the real one. If the number of them isn't a power of 2, zeros
        are added.
    squares : list of number, optional
        The squares of the units e1, e2, e4, ... They are all -1 if you leave it out. A 1 gives
        the split versions, and a 0 the dual ones.

    Raises
    ------
    ValueError
        If there are no parts, or they aren't real.

    See Also
    --------
    quaternion, octonion, sedenion : Shorter ways to make one.
    QuaternionMatrix : Matrices of quaternions.

    Notes
    -----
    ``+ - * /``, powers and abs work. Each time the number of parts doubles, something gets lost:
    complex numbers have no order, for quaternions the order of a product matters, for octonions the
    brackets do, and sedenions have numbers that aren't 0 with product 0.

    .real is the real part, .vector the others, and ``x[2]`` is one part.

    Examples
    --------
    >>> i, j = quaternion(0, 1), quaternion(0, 0, 1)
    >>> i * j
    k
    >>> j * i
    -k
    >>> CayleyDickson([1, 2, 0, 0, 0, 0, 0, 1])
    1 + 2*e1 + e7

    A split complex number, where the square of j is 1:

    >>> CayleyDickson([1, 2], squares=[1])**2
    5 + 4i
    """

    __slots__ = {"parts": "The parts, a tuple of Nums. The real one comes first.",
                 "squares": "The squares of the units e1, e2, e4, ..., a tuple."}

    def __init__(self, parts, squares=None):
        parts = [Num(x) for x in parts]
        if not parts:
            raise ValueError("give at least one part")
        n = 1
        while n < len(parts):
            n *= 2
        if squares is not None:
            squares = tuple(s if isinstance(s, int) else Num(s) for s in squares)
            if 2 ** len(squares) < n:
                raise ValueError(f"{len(parts)} parts need {n.bit_length() - 1} squares")
            n = 2 ** len(squares)
        if any(not x.is_real() for x in parts):
            raise ValueError("the parts must be real numbers")
        self.parts = tuple(parts + [Num(0)] * (n - len(parts)))
        self.squares = squares or (-1,) * (n.bit_length() - 1)

    @staticmethod
    def unit(i, dimension, squares=None):
        """The unit e_i among numbers with this many parts. e_0 is 1."""
        i, n = _whole_number(i, "unit"), _whole_number(dimension, "unit")
        if n < 1 or n & (n - 1):
            raise ValueError("the dimension must be 1, 2, 4, 8, ...")
        if not 0 <= i < n:
            raise ValueError(f"the units are e_0 to e_{n - 1}")
        return CayleyDickson([int(i == j) for j in range(n)], squares)

    @staticmethod
    def multiplication_table(dimension, squares=None):
        """The products of the units e_0, e_1, ... as rows of text."""
        n = _whole_number(dimension, "multiplication_table")
        units = [CayleyDickson.unit(i, n, squares) for i in range(n)]
        return [[repr(a * b) for b in units] for a in units]

    def _of(self, parts):
        x = object.__new__(CayleyDickson)
        x.parts, x.squares = tuple(parts), self.squares
        return x

    def _pair(self, other):
        """Both with the same number of parts, or None."""
        if not isinstance(other, CayleyDickson):
            if isinstance(other, bool) or not isinstance(other, (int, float, Num)):
                return None
            other = Num(other)
            if not other.is_real():
                if self.dimension == 1 or self.squares[0] != -1:
                    return None
                return self, self._of([other.real, other.imag]
                                      + [Num(0)] * (self.dimension - 2))
            return self, self._of([other] + [Num(0)] * (self.dimension - 1))
        a, b = self, other
        if len(a.squares) < len(b.squares):
            a = b._of(a.parts + (Num(0),) * (b.dimension - a.dimension)) \
                if b.squares[:len(a.squares)] == a.squares else None
        elif len(b.squares) < len(a.squares):
            b = a._of(b.parts + (Num(0),) * (a.dimension - b.dimension)) \
                if a.squares[:len(b.squares)] == b.squares else None
        elif a.squares != b.squares:
            a = None
        if a is None or b is None:
            raise ValueError("the units of these two have different squares")
        return a, b

    @property
    def dimension(self):
        """How many parts it has."""
        return len(self.parts)

    @property
    def real(self):
        """The part without a unit."""
        return self.parts[0]

    @property
    def vector(self):
        """The other parts, as a Vector."""
        if self.dimension == 1:
            raise ValueError("a real number has no other parts")
        return Vector(*self.parts[1:])

    def imaginary(self):
        """The same without the real part."""
        return self._of((Num(0),) + self.parts[1:])

    def __getitem__(self, i):
        return self.parts[i]

    def __len__(self):
        return self.dimension

    def __iter__(self):
        return iter(self.parts)

    # -- arithmetic --
    def __add__(self, other):
        both = self._pair(other)
        if both is None:
            return NotImplemented
        return both[0]._of([x + y for x, y in zip(both[0].parts, both[1].parts)])
    __radd__ = __add__

    def __neg__(self):
        return self._of([-x for x in self.parts])

    def __sub__(self, other):
        both = self._pair(other)
        return NotImplemented if both is None else both[0] + -both[1]

    def __rsub__(self, other):
        both = self._pair(other)
        return NotImplemented if both is None else both[1] + -both[0]

    def __mul__(self, other):
        both = self._pair(other)
        return NotImplemented if both is None else both[0]._times(both[1])

    def __rmul__(self, other):
        both = self._pair(other)
        return NotImplemented if both is None else both[1]._times(both[0])

    def _times(self, other):
        table = _table(self.squares)
        out = [Num(0)] * self.dimension
        right = [(j, y) for j, y in enumerate(other.parts) if y]
        for i, x in enumerate(self.parts):
            if x:
                row = table[i]
                for j, y in right:
                    c = row[j]
                    if c == 1:
                        out[i ^ j] += x * y
                    elif c == -1:
                        out[i ^ j] -= x * y
                    elif c:
                        out[i ^ j] += c * x * y
        return self._of(out)

    def conjugate(self):
        """The same, with the sign of everything but the real part changed."""
        return self._of((self.parts[0],) + tuple(-x for x in self.parts[1:]))

    def norm(self):
        """self times its conjugate: the sum of the squares of the parts (with
        other signs in the split versions). For up to 8 parts,
        (x*y).norm() = x.norm() * y.norm()."""
        table = _table(self.squares)
        total = self.parts[0] * self.parts[0]
        for i, x in enumerate(self.parts[1:], 1):
            total -= table[i][i] * x * x
        return total

    def __abs__(self):
        return sqrt(self.norm())

    def inverse(self):
        """The number that gives 1 when you multiply by it. A ZeroDivisionError if there is none."""
        n = self.norm()
        if not n:
            raise ZeroDivisionError("0 has no inverse" if not self
                                    else f"{self!r} has norm 0, and so no inverse")
        return self._of([x / n for x in self.conjugate().parts])

    def __truediv__(self, other):
        """self * other**-1"""
        both = self._pair(other)
        return NotImplemented if both is None else both[0]._times(both[1].inverse())

    def __rtruediv__(self, other):
        both = self._pair(other)
        return NotImplemented if both is None else both[1]._times(both[0].inverse())

    def __pow__(self, n):
        if isinstance(n, Num) and n.is_integer():
            n = int(n)
        if isinstance(n, int) and not isinstance(n, bool):
            x = self if n >= 0 else self.inverse()
            out, n = self._of([Num(1)] + [Num(0)] * (self.dimension - 1)), abs(n)
            while n:                                     # powers of one number associate
                if n & 1:
                    out = out * x
                x, n = x * x if n > 1 else x, n >> 1
            return out
        if isinstance(n, (Num, float)):
            return (self.ln() * n).exp()
        return NotImplemented

    def __eq__(self, other):
        try:
            both = self._pair(other)
        except ValueError:
            return False
        return NotImplemented if both is None else both[0].parts == both[1].parts

    def __hash__(self):
        n = self.dimension                               # equal ones can differ in length
        while n > 1 and not self.parts[n - 1]:
            n -= 1
        return hash(tuple(str(x) for x in self.parts[:n]))

    def __bool__(self):
        return any(bool(x) for x in self.parts)

    def commutator(self, other):
        """self*other - other*self: 0 if the order doesn't matter."""
        return self * other - other * self

    def associator(self, b, c):
        """(self*b)*c - self*(b*c): 0 if the brackets don't matter."""
        return (self * b) * c - self * (b * c)

    # -- functions: every number is in a copy of the complex numbers --
    def _polar(self):
        """(real part, size of the rest, square of its direction, the rest)"""
        rest = self.imaginary()
        n = rest.norm()
        return self.real, sqrt(abs(n)), (-1 if n > 0 else 1 if n < 0 else 0), rest

    def exp(self):
        """e to the power of this."""
        a, b, sign, rest = self._polar()
        size = exp(a)
        if not sign:
            return rest * size + size                    # rest**2 = 0
        c, s = (cos(b), sin(b)) if sign < 0 else (cosh(b), sinh(b))
        return rest * (size * s / b) + size * c

    def ln(self):
        """The logarithm with an angle from 0 to pi."""
        if any(s not in (-1,) for s in self.squares):
            raise ValueError("ln is there only if all the squares are -1")
        a, b, sign, rest = self._polar()
        if not b:
            if a > 0:
                return rest + ln(a)
            if not a:
                raise ValueError("ln(0) is not defined")
            if self.dimension == 1:
                raise ValueError("a negative number has no real logarithm")
            return CayleyDickson.unit(1, self.dimension) * pi() + ln(-a)
        angle = _angle(a, b)
        return rest * (angle / b) + ln(abs(self))

    def sqrt(self):
        """The square root with a real part that is not negative."""
        return (self.ln() / 2).exp() if self else self

    # -- quaternions as rotations --
    def _quaternion(self):
        if self.dimension != 4 or self.squares != (-1, -1):
            raise ValueError("this is for quaternions")
        if not self:
            raise ValueError("the quaternion 0 is not a rotation")
        return self

    def rotate(self, v):
        """The vector v turned by this quaternion: q * v * q**-1."""
        q = self._quaternion()
        v = v if isinstance(v, Vector) else Vector(v)
        if len(v) != 3:
            raise ValueError("rotate needs a vector with 3 parts")
        turned = q * q._of((Num(0),) + tuple(v[i] for i in range(3))) * q.inverse()
        return Vector(*turned.parts[1:])

    def rotation_matrix(self):
        """The 3 x 3 matrix that turns vectors like this quaternion does."""
        q, n = self._quaternion(), self.norm()
        a, b, c, d = q.parts
        return Matrix([
            [(a*a + b*b - c*c - d*d) / n, 2 * (b*c - a*d) / n, 2 * (b*d + a*c) / n],
            [2 * (b*c + a*d) / n, (a*a - b*b + c*c - d*d) / n, 2 * (c*d - a*b) / n],
            [2 * (b*d - a*c) / n, 2 * (c*d + a*b) / n, (a*a - b*b - c*c + d*d) / n]])

    def axis_angle(self):
        """(axis, angle) of the rotation, with an angle from 0 to 2 pi."""
        q = self._quaternion()
        size = sqrt(q.imaginary().norm())
        if not size:
            return Vector(1, 0, 0), Num(0)
        return q.vector / size, 2 * _angle(q.real, size)

    def left_matrix(self):
        """The matrix of x -> self * x. For quaternions, products of numbers
        become products of these."""
        n = self.dimension
        columns = [(self * CayleyDickson.unit(j, n, self.squares)).parts for j in range(n)]
        return Matrix([list(r) for r in zip(*columns)])

    def right_matrix(self):
        """The matrix of x -> x * self."""
        n = self.dimension
        columns = [(CayleyDickson.unit(j, n, self.squares) * self).parts for j in range(n)]
        return Matrix([list(r) for r in zip(*columns)])

    def complex_matrix(self):
        """A quaternion as a 2 x 2 complex matrix, so that products stay
        products. Those of norm 1 become the group SU(2)."""
        if self.dimension != 4 or self.squares != (-1, -1):
            raise ValueError("this is for quaternions")
        a, b, c, d = self.parts
        return Matrix([[Num(a, b), Num(c, d)], [Num(-c, d), Num(a, -b)]])

    @staticmethod
    def zero_divisors(dimension=16):
        """Pairs (x, y) of numbers x = e_a + e_b, y = e_c + e_d or e_c - e_d with
        x * y = 0. There are none below 16 parts."""
        n = _whole_number(dimension, "zero_divisors")
        CayleyDickson.unit(0, n)                         # checks n
        if n > 64:
            raise ValueError("this is for up to 64 parts")
        table = _table((-1,) * (n.bit_length() - 1))
        out = []
        for a in range(1, n):
            for b in range(a + 1, n):
                for c in range(1, n):
                    d = a ^ b ^ c                        # so that the products can cancel
                    if d <= c or c in (a, b):
                        continue
                    for s in (1, -1):
                        if table[a][c] + s * table[b][d] == 0 \
                                and s * table[a][d] + table[b][c] == 0:
                            x = [int(i in (a, b)) for i in range(n)]
                            y = [int(i == c) + s * int(i == d) for i in range(n)]
                            out.append((CayleyDickson(x), CayleyDickson(y)))
        return out

    def __repr__(self):
        n = self.dimension
        names = ["", "i", "j", "k"] if n <= 4 else [""] + [f"e{i}" for i in range(1, n)]
        text = ""
        for x, name in zip(self.parts, names):
            if not x:
                continue
            size = "" if name and abs(x) == 1 else str(abs(x))
            if text:
                text += " - " if x < 0 else " + "
            elif x < 0:
                text = "-"
            text += size + ("*" if size and n > 4 and name else "") + name
        return text or "0"


def _angle(a, b):
    """The angle of the point (a, b), for b > 0, from 0 to pi."""
    if not a:
        return pi() / 2
    angle = atan(b / a)
    return angle if a > 0 else angle + pi()


def _with_parts(parts, n, what):
    if len(parts) == 1 and isinstance(parts[0], (list, tuple, Vector)):
        parts = tuple(parts[0])
    if len(parts) > n:
        raise ValueError(f"{what} has at most {n} parts")
    return CayleyDickson(list(parts) + [0] * (n - len(parts)))


def quaternion(*parts):
    """The quaternion a + b i + c j + d k.

    Parameters
    ----------
    *parts : number
        Up to 4 real numbers a, b, c and d. What you leave out is 0.

    Returns
    -------
    CayleyDickson
        The quaternion.

    Raises
    ------
    ValueError
        If there are more than 4 parts, or they aren't real.

    See Also
    --------
    rotation_quaternion : One that turns vectors.
    CayleyDickson : What you can do with it.
    quaternion_group : The group of the units.

    Examples
    --------
    >>> q = quaternion(1, 2, 3, 4)
    >>> q
    1 + 2i + 3j + 4k
    >>> q * q.conjugate()
    30
    >>> q**2
    -28 + 4i + 6j + 8k
    """
    return _with_parts(parts, 4, "a quaternion")


def octonion(*parts):
    """The octonion with these 8 parts.

    Parameters
    ----------
    *parts : number
        Up to 8 real numbers, for 1, e1, ..., e7. What you leave out is 0.

    Returns
    -------
    CayleyDickson
        The octonion.

    Raises
    ------
    ValueError
        If there are more than 8 parts, or they aren't real.

    See Also
    --------
    CayleyDickson : What you can do with it.

    Examples
    --------
    For octonions the brackets matter:

    >>> x, y, z = octonion(0, 1), octonion(0, 0, 1), octonion(0, 0, 0, 0, 1)
    >>> (x * y) * z
    e7
    >>> x * (y * z)
    -e7
    """
    return _with_parts(parts, 8, "an octonion")


def sedenion(*parts):
    """The sedenion with these 16 parts.

    Parameters
    ----------
    *parts : number
        Up to 16 real numbers, for 1, e1, ..., e15. What you leave out is 0.

    Returns
    -------
    CayleyDickson
        The sedenion.

    Raises
    ------
    ValueError
        If there are more than 16 parts, or they aren't real.

    See Also
    --------
    CayleyDickson.zero_divisors : Sedenions whose product is 0.

    Examples
    --------
    >>> x, y = CayleyDickson.zero_divisors()[0]
    >>> x
    e1 + e10
    >>> y
    e4 - e15
    >>> x * y
    0
    """
    return _with_parts(parts, 16, "a sedenion")


def rotation_quaternion(axis, angle):
    """The quaternion that turns vectors around an axis.

    Parameters
    ----------
    axis : Vector or list
        The direction of the axis. Its length makes no difference.
    angle : number
        How far to turn, in radians, counterclockwise when the axis points at you.

    Returns
    -------
    CayleyDickson
        A quaternion with abs 1. q.rotate(v) turns v.

    Raises
    ------
    ValueError
        If the axis is 0, or doesn't have 3 parts.

    See Also
    --------
    quaternion_from_matrix : From a matrix.
    slerp : From one rotation to another.

    Examples
    --------
    >>> q = rotation_quaternion([0, 0, 1], 2)
    >>> q.axis_angle()
    (Vector(0, 0, 1), Num('2'))

    Half a turn around the z axis:

    >>> quaternion(0, 0, 0, 1).rotate([1, 2, 3])
    Vector(-1, -2, 3)
    """
    axis = axis if isinstance(axis, Vector) else Vector(axis)
    size = sqrt(sum((x * x for x in axis), Num(0)))
    if len(axis) != 3 or not size:
        raise ValueError("the axis must be a vector with 3 parts that is not 0")
    half = Num(angle) / 2
    s = sin(half) / size
    return quaternion(cos(half), *[x * s for x in axis])


def quaternion_from_matrix(R):
    """The quaternion that turns vectors like a rotation matrix does.

    Parameters
    ----------
    R : Matrix
        A 3 x 3 rotation matrix.

    Returns
    -------
    CayleyDickson
        A quaternion with abs 1 and a real part of 0 or more. Minus this one turns the same way.

    Raises
    ------
    ValueError
        If R isn't a rotation matrix.

    See Also
    --------
    rotation_quaternion : From an axis and an angle.

    Examples
    --------
    Half a turn around the z axis:

    >>> quaternion_from_matrix(Matrix([[-1, 0, 0], [0, -1, 0], [0, 0, 1]]))
    k
    """
    R = R if isinstance(R, Matrix) else Matrix(R)
    if R.shape != (3, 3) or not R.is_orthogonal() or det(R) < 0:
        raise ValueError("this is not a 3 x 3 rotation matrix")
    (a, b, c), (d, e, f), (g, h, i) = R.entries
    # 4 q_m times q = q_0 + q_1 i + ...: the row with the largest q_m loses no digits
    _, row = max(enumerate((
        (1 + a + e + i, h - f, c - g, d - b),
        (h - f, 1 + a - e - i, b + d, c + g),
        (c - g, b + d, 1 - a + e - i, f + h),
        (d - b, c + g, f + h, 1 - a - e + i))), key=lambda found: found[1][found[0]])
    size = sqrt(sum((x * x for x in row), Num(0)))
    q = quaternion(*[x / size for x in row])
    return -q if q.real < 0 else q


def slerp(p, q, t):
    """The rotation part of the way between two others.

    Parameters
    ----------
    p, q : CayleyDickson
        Quaternions with abs 1.
    t : number
        How far along: 0 gives p and 1 gives q.

    Returns
    -------
    CayleyDickson
        The quaternion, on the shortest way and at a steady speed.

    See Also
    --------
    sclerp : With moves as well.
    rotation_quaternion : Makes a rotation.

    Examples
    --------
    >>> p = rotation_quaternion([0, 0, 1], 0)
    >>> q = rotation_quaternion([0, 0, 1], 2)
    >>> slerp(p, q, 0.5).axis_angle()[1]
    Num('1')
    """
    dot = sum((x * y for x, y in zip(p, q)), Num(0))
    if dot < 0:
        q, dot = -q, -dot
    if dot >= 1:
        return p
    angle, t = acos(dot), Num(t)
    return p * (sin((1 - t) * angle) / sin(angle)) + q * (sin(t * angle) / sin(angle))
