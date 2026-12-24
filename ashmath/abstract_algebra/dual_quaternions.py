"""Dual quaternions: turning and moving things in space."""

from functools import wraps

from ..core.functions import cos, exp, ln, pi, sin, sqrt
from ..core.matrix import Matrix, _is_number
from ..core.num import Num
from ..core.vector import Vector, cross, dot
from ..linear_algebra.row_reduction import _clean, _round_all
from .cayley_dickson import (
    _angle, CayleyDickson, quaternion, quaternion_from_matrix, rotation_quaternion)

__all__ = ["DualQuaternion", "rigid_motion", "screw_motion", "sclerp"]


# ---------------------------------------------------------------------------
# p + e*q with quaternions p and q, where e commutes with everything and
# e**2 = 0. The motion "turn by the quaternion r, then move by the vector t" is
#     r + e * t * r / 2.
# A function f of a dual number a + e*b is f(a) + e * b * f'(a), and formulas
# for quaternions stay true with dual numbers in them.
# ---------------------------------------------------------------------------

def _guarded(fn):
    """Work with extra digits, round the answer back."""
    @wraps(fn)
    def inner(*args, **kwargs):
        old = Num.precision
        Num.precision = old + 20
        try:
            result = fn(*args, **kwargs)
        finally:
            Num.precision = old
        return _tidy(result)
    return inner


def _tidy(x):
    """Rounded, with what is only rounding noise next to the rest set to 0."""
    if isinstance(x, DualQuaternion):
        return DualQuaternion(_tidy(x.real), _tidy(x.dual))
    if isinstance(x, CayleyDickson):
        size = max(abs(c) for c in x)
        return quaternion(*[_clean(c, size) for c in x])
    if isinstance(x, tuple):
        return tuple(_tidy(c) for c in x)
    return _round_all(x)


def _as_quaternion(x):
    if isinstance(x, CayleyDickson):
        if x.dimension > 4 or any(s != -1 for s in x.squares):
            raise ValueError("the parts of a dual quaternion must be quaternions")
        return x if x.dimension == 4 else quaternion(*x.parts)
    if isinstance(x, (list, tuple, Vector)):
        return quaternion(*x)
    x = Num(x)
    return quaternion(x.real, x.imag)


def _vector(v, what):
    v = v if isinstance(v, Vector) else Vector(v)
    if len(v) != 3:
        raise ValueError(f"{what} must be a vector with 3 parts")
    return v


def _dual_number(a, b):
    return DualQuaternion(quaternion(a), quaternion(b))


class DualQuaternion:
    """A dual quaternion p + e q, where the square of e is 0.

    Parameters
    ----------
    real : CayleyDickson or number
        The quaternion p.
    dual : CayleyDickson or number, optional
        The quaternion q.

    Raises
    ------
    ValueError
        If the parts aren't quaternions.

    See Also
    --------
    rigid_motion, screw_motion : The usual ways to make one.
    sclerp : Between two motions.

    Notes
    -----
    The ones with norm 1 are the ways to turn and move a solid thing in space. ``D.move(point)``
    says where a point goes, ``D * E`` does E first and then D, and ``D**Num("0.5")`` is half of the
    motion.

    e commutes with i, j and k. That is not so for the numbers CayleyDickson makes with a 0 among
    the squares.

    Examples
    --------
    >>> D = rigid_motion(1, [1, 2, 3])
    >>> D
    1 + e*(0.5i + j + 1.5k)
    >>> D.move([0, 0, 0])
    Vector(1, 2, 3)
    >>> (D * D).translation()
    Vector(2, 4, 6)
    """

    __slots__ = {"real": "The part without e, a quaternion.", "dual": "The part with e, a quaternion."}

    def __init__(self, real, dual=0):
        self.real, self.dual = _as_quaternion(real), _as_quaternion(dual)

    # -- arithmetic --
    @staticmethod
    def _lift(x):
        if isinstance(x, DualQuaternion):
            return x
        if isinstance(x, CayleyDickson) or _is_number(x):
            return DualQuaternion(x)
        return None

    def __add__(self, other):
        other = self._lift(other)
        if other is None:
            return NotImplemented
        return DualQuaternion(self.real + other.real, self.dual + other.dual)
    __radd__ = __add__

    def __neg__(self):
        return DualQuaternion(-self.real, -self.dual)

    def __sub__(self, other):
        other = self._lift(other)
        return NotImplemented if other is None else self + -other

    def __rsub__(self, other):
        other = self._lift(other)
        return NotImplemented if other is None else other + -self

    def __mul__(self, other):
        other = self._lift(other)
        if other is None:
            return NotImplemented
        return DualQuaternion(self.real * other.real,
                              self.real * other.dual + self.dual * other.real)

    def __rmul__(self, other):
        other = self._lift(other)
        return NotImplemented if other is None else other * self

    def inverse(self):
        """There is one unless the part without e is 0."""
        if not self.real:
            raise ZeroDivisionError("a dual quaternion whose part without e is 0 has no inverse")
        p = self.real.inverse()
        return DualQuaternion(p, -(p * self.dual * p))

    def __truediv__(self, other):
        """self * other**-1"""
        other = self._lift(other)
        return NotImplemented if other is None else self * other.inverse()

    def __rtruediv__(self, other):
        other = self._lift(other)
        return NotImplemented if other is None else other * self.inverse()

    def __pow__(self, n):
        if isinstance(n, Num) and n.is_integer():
            n = int(n)
        if isinstance(n, int) and not isinstance(n, bool):
            x, n = self if n >= 0 else self.inverse(), abs(n)
            out = DualQuaternion(1)
            while n:
                if n & 1:
                    out = out * x
                n >>= 1
                if n:
                    x = x * x
            return out
        if isinstance(n, (Num, float)):
            return _power(self, n)
        return NotImplemented

    def __eq__(self, other):
        other = self._lift(other)
        if other is None:
            return NotImplemented
        return self.real == other.real and self.dual == other.dual

    def __hash__(self):
        return hash((self.real, self.dual)) if self.dual else hash(self.real)

    def __bool__(self):
        return bool(self.real) or bool(self.dual)

    def __iter__(self):
        """Its 8 parts: those of real, then those of dual."""
        return iter(self.real.parts + self.dual.parts)

    def conjugate(self):
        """Both quaternions replaced by their conjugates. For a motion this is
        its inverse."""
        return DualQuaternion(self.real.conjugate(), self.dual.conjugate())

    def norm(self):
        """self times its conjugate: a + e*b with numbers a and b. It is 1 for
        motions."""
        return self * self.conjugate()

    @_guarded
    def unit(self):
        """This divided by the square root of its norm, so that it is a motion."""
        return self._unit()

    def _unit(self):
        n = self.norm()
        a, b = n.real.real, n.dual.real
        if not a:
            raise ValueError("a dual quaternion whose part without e is 0 is not a motion")
        size = sqrt(a)
        return self * _dual_number(1 / size, -b / (2 * a * size))

    # -- functions --
    @_guarded
    def exp(self):
        """e to the power of this."""
        return self._exp()

    def _exp(self):
        v, w = self.real.imaginary(), self.dual.imaginary()
        size = exp(self.real.real)
        angle = sqrt(v.norm())                           # the size of v + e*w is angle + e*s
        if angle:
            s = dot(v.vector, w.vector) / angle
            c, d = cos(angle), sin(angle)
            out = (DualQuaternion(v, w)
                   * _dual_number(d / angle, s * (angle * c - d) / (angle * angle))
                   + _dual_number(c, -s * d))
        else:
            out = DualQuaternion(1, w)
        return out * _dual_number(size, size * self.dual.real)

    @_guarded
    def ln(self):
        """The logarithm. For a motion it has no real part, and its two vectors say how
        it turns and moves: half the angle times the axis is the first one."""
        return self._ln()

    def _ln(self):
        if not self.real:
            raise ValueError("ln is not defined if the part without e is 0")
        n = self.norm()
        a, b = n.real.real, n.dual.real
        U = self._unit()
        v, w = U.real.imaginary(), U.dual.imaginary()
        d = sqrt(v.norm())
        if d > _small():
            c, along = U.real.real, dot(v.vector, w.vector) / d
            angle = _angle(c, d)
            turn = (DualQuaternion(v, w) * _dual_number(d, along).inverse()
                    * _dual_number(angle, c * along - d * U.dual.real))
        elif U.real.real > 0:
            turn = DualQuaternion(v, w)
        else:                                            # -1 is a whole turn around any axis
            size = sqrt(w.norm())
            axis = w / size if size else quaternion(0, 1)
            turn = DualQuaternion(axis * pi(), -w)
        return turn + _dual_number(ln(a) / 2, b / (2 * a))

    # -- motions --
    def _turn_and_shift(self):
        U = self._unit()
        return U.real, (2 * U.dual * U.real.conjugate()).vector

    @_guarded
    def move(self, point):
        """Where this motion takes a point."""
        turn, shift = self._turn_and_shift()
        return turn.rotate(_vector(point, "a point")) + shift

    @_guarded
    def rotation(self):
        """The turn, as a quaternion. It comes before the translation."""
        return self._unit().real

    @_guarded
    def translation(self):
        """How far it moves after the turn: where it takes the point (0, 0, 0)."""
        return self._turn_and_shift()[1]

    @_guarded
    def matrix(self):
        """The 4 x 4 matrix that takes (x, y, z, 1) to the moved point and a 1."""
        turn, shift = self._turn_and_shift()
        rows = turn.rotation_matrix().entries
        return Matrix([list(r) + [t] for r, t in zip(rows, shift)] + [[0, 0, 0, 1]])

    @_guarded
    def screw(self):
        """(axis, angle, distance, point): every motion is a turn around some line and a
        move along that same line. axis is the direction of the line, and point is
        the point on it that is closest to (0, 0, 0). The angle is from 0 to 2 pi. If
        nothing turns, the axis is the direction of the move, and point is 0."""
        turn, shift = self._turn_and_shift()
        v = turn.vector
        size = abs(v)
        if size <= _small():
            distance = abs(shift)
            axis = shift / distance if distance else Vector(1, 0, 0)
            return axis, Num(0), distance, Vector(0, 0, 0)
        axis = v / size
        distance = dot(axis, shift)
        point = (shift - axis * distance + cross(axis, shift) * (turn.real / size)) / 2
        return axis, 2 * _angle(turn.real, size), distance, point

    def __repr__(self):
        if not self.dual:
            return repr(self.real)
        dual = f"e*({self.dual!r})"
        return f"{self.real!r} + {dual}" if self.real else dual


def _small():
    """Sizes up to this are rounding noise in a number that should be 0."""
    return Num(10) ** -(Num.precision - 25)


@_guarded
def _power(x, t):
    return (x._ln() * Num(t))._exp()


def rigid_motion(rotation, translation=(0, 0, 0)):
    """The motion that turns around (0, 0, 0) and then moves.

    Parameters
    ----------
    rotation : CayleyDickson, Matrix or 1
        The turn, as a quaternion or a 3 x 3 matrix, or 1 for none. A 4 x 4 matrix, as from
        D.matrix(), holds the move as well.
    translation : Vector or list, optional
        How far to move after that.

    Returns
    -------
    DualQuaternion
        The motion.

    Raises
    ------
    ValueError
        If the rotation isn't one, or the translation doesn't have 3 parts.

    See Also
    --------
    screw_motion : Around any line.
    rotation_quaternion : Makes the turn.

    Examples
    --------
    >>> half_turn = quaternion(0, 0, 0, 1)
    >>> D = rigid_motion(half_turn, [1, 0, 0])
    >>> D.move([1, 1, 0])
    Vector(0, -1, 0)
    """
    t = _vector(translation, "the translation")
    if isinstance(rotation, (Matrix, list, tuple)):
        M = rotation if isinstance(rotation, Matrix) else Matrix(rotation)
        if M.shape == (4, 4):
            if any(t):
                raise ValueError("a 4 x 4 matrix already holds a translation")
            if list(M.entries[3]) != [0, 0, 0, 1]:
                raise ValueError("the last row must be 0, 0, 0, 1")
            t = Vector([M[i, 3] for i in range(3)])
            M = Matrix([r[:3] for r in M.entries[:3]])
        r = quaternion_from_matrix(M)
    else:
        r = _as_quaternion(rotation)
    if not r:
        raise ValueError("the quaternion 0 is not a rotation")
    return _turn_then_shift(r, t)


@_guarded
def _turn_then_shift(r, t):
    r = r / abs(r)
    return DualQuaternion(r, quaternion(0, *t) * r / 2)


@_guarded
def screw_motion(axis, angle, distance=0, point=(0, 0, 0)):
    """The motion that turns around a line and moves along it, like a screw.

    Parameters
    ----------
    axis : Vector or list
        The direction of the line.
    angle : number
        How far to turn, in radians.
    distance : number, optional
        How far to move along the line.
    point : Vector or list, optional
        A point on the line.

    Returns
    -------
    DualQuaternion
        The motion.

    Raises
    ------
    ValueError
        If the axis is 0, or a vector doesn't have 3 parts.

    See Also
    --------
    DualQuaternion.screw : Finds these numbers for any motion.
    rigid_motion : A turn and then a move.

    Examples
    --------
    >>> screw_motion([0, 0, 1], pi(), 5, point=[1, 0, 0]).move([0, 0, 0])
    Vector(2, 0, 5)
    """
    axis, point = _vector(axis, "the axis"), _vector(point, "the point")
    r = rotation_quaternion(axis, angle)
    return _turn_then_shift(r, point - r.rotate(point) + axis * (Num(distance) / abs(axis)))


@_guarded
def sclerp(p, q, t):
    """The motion part of the way between two others.

    Parameters
    ----------
    p, q : DualQuaternion
        The motions.
    t : number
        How far along: 0 gives p and 1 gives q.

    Returns
    -------
    DualQuaternion
        The motion. The whole way is one screw at a steady speed, turning the shorter way.

    See Also
    --------
    slerp : Only for rotations.

    Examples
    --------
    >>> p, q = rigid_motion(1, [0, 0, 0]), rigid_motion(1, [2, 4, 6])
    >>> sclerp(p, q, 0.5).translation()
    Vector(1, 2, 3)
    """
    p, q = (DualQuaternion._lift(x) for x in (p, q))
    if p is None or q is None:
        raise TypeError("sclerp needs two dual quaternions")
    p, q = p._unit(), q._unit()
    step = p.conjugate() * q
    if step.real.real < 0:
        step = -step
    return p * (step._ln() * Num(t))._exp()
