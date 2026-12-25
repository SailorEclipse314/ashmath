"""Rigid bodies: moments of inertia, and how things spin."""

from ..core.dual import _Dual
from ..core.expressions import _CantWrite, Expr
from ..core.functions import atan2, cos, sin, sqrt
from ..core.matrix import Matrix, inverse
from ..core.num import Num
from ..core.state import _wanted
from ..core.vector import Vector
from ..differential_equations.ode import solve_ode
from ..linear_algebra.eigen import eigenvectors
from .lagrangian import _si

__all__ = ["RigidBody", "SpinMotion", "rotation_from_euler", "euler_angles"]


# ---------------------------------------------------------------------------
# Euler angles
# ---------------------------------------------------------------------------

def _axes_of(order):
    axes = ["xyz".find(letter) for letter in str(order).lower()]
    if len(axes) != 3 or -1 in axes or axes[0] == axes[1] or axes[1] == axes[2]:
        raise ValueError('order must be three axes like "zxz" or "zyx", with no axis twice in a row')
    return axes


def _around(axis, angle):
    """The matrix that turns by an angle around the axis x, y or z."""
    c, s, i, j = cos(angle), sin(angle), (axis + 1) % 3, (axis + 2) % 3
    rows = [[Num(int(a == b)) for b in range(3)] for a in range(3)]
    rows[i][i], rows[i][j], rows[j][i], rows[j][j] = c, -s, s, c
    return Matrix(rows)


def rotation_from_euler(first, second, third, order="zxz"):
    """The matrix of a rotation that is given by three angles.

    Parameters
    ----------
    first, second, third : number or str
        The angles in radians, or with a unit like "30 deg".
    order : str, optional
        The axes. "zxz" are Euler's angles phi, theta and psi, and "zyx" are the yaw, pitch and roll of
        a plane.

    Returns
    -------
    Matrix
        It turns by the first angle around the first axis, then by the second one around the second axis
        of the body, which has turned along, and so on.

    Raises
    ------
    ValueError
        If the order isn't three axes, with no axis twice in a row.

    See Also
    --------
    euler_angles : The angles of a matrix.
    rotation_quaternion : A rotation around any axis.

    Examples
    --------
    >>> rotation_from_euler("90 deg", 0, 0)
    Matrix([[0, -1, 0],
            [1,  0, 0],
            [0,  0, 1]])
    """
    a, b, c = _axes_of(order)
    old = Num.precision
    Num.precision = old + 10
    try:
        M = _around(a, _si(first)) @ _around(b, _si(second)) @ _around(c, _si(third))
    finally:
        Num.precision = old
    return Matrix([[_clean(v) for v in row] for row in M.entries])


def _clean(v):
    """v rounded, and 0 if it is only a rounding error."""
    v = v + 0
    return Num(0) if abs(v) < Num(10) ** (-Num.precision - 5) else v


def euler_angles(rotation, order="zxz"):
    """The three angles that give a rotation.

    Parameters
    ----------
    rotation : Matrix
        A rotation, 3 by 3.
    order : str, optional
        The axes, as for rotation_from_euler.

    Returns
    -------
    list of Num
        The angles in radians. The second one is from 0 to pi, or from -pi/2 to pi/2 if the three axes
        differ. Where the first and the third axis fall together, the third angle is 0.

    Raises
    ------
    ValueError
        If it isn't a rotation.

    See Also
    --------
    rotation_from_euler : The other way around.

    Examples
    --------
    >>> turn = rotation_from_euler(1, 2, 3)
    >>> [f"{angle:.10}" for angle in euler_angles(turn)]
    ['1', '2', '3']
    """
    i, j, last = _axes_of(order)
    R = rotation if isinstance(rotation, Matrix) else Matrix(rotation)
    small = Num(10) ** (-Num.precision // 2)
    if R.shape != (3, 3) or any(abs(v - int(a == b)) > small
                                for a, row in enumerate((R @ R.T).entries) for b, v in enumerate(row)):
        raise ValueError("this matrix isn't a rotation")
    k = 3 - i - j
    s = 1 if (j - i) % 3 == 1 else -1
    R = R.entries
    if (R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1]) - R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0])
            + R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0])) < 0:
        raise ValueError("this matrix is a reflection, not a rotation")
    one = Num(1)
    if last == i:
        flat = sqrt(R[j][i]**2 + R[k][i]**2)
        second = atan2(flat, R[i][i])
        if flat > small:
            return [atan2(R[j][i], -s * R[k][i]), second, atan2(R[i][j], s * R[i][k])]
    else:
        flat = sqrt(R[i][i]**2 + R[i][j]**2)
        second = atan2(s * min(max(R[i][k], -one), one), flat)
        if flat > small:
            return [atan2(-s * R[j][k], R[k][k]), second, atan2(-s * R[i][j], R[i][i])]
    return [atan2(s * R[k][j], R[j][j]), second, Num(0)]


# ---------------------------------------------------------------------------
# Bodies
# ---------------------------------------------------------------------------

def _vector(v, what="this"):
    if isinstance(v, str):
        v = _si(v)
    elif hasattr(v, "unit") and hasattr(v, "si"):
        v = v.si().value
    elif not isinstance(v, Vector):
        v = Vector([_si(p) for p in v])
    if len(v) != 3:
        raise ValueError(f"{what} needs 3 parts")
    return v


def _positive(*sizes):
    sizes = [_si(v) for v in sizes]
    if any(not v.is_real() or v < 0 for v in sizes):
        raise ValueError("masses and sizes can't be negative")
    return sizes


class RigidBody:
    """Something solid, with its mass and its moments of inertia.

    Parameters
    ----------
    inertia : Matrix or list
        The inertia tensor around the center of mass, or the three moments of inertia for the axes x, y
        and z.
    mass : number, optional
        The mass.
    center : Vector or list, optional
        Where the center of mass is.

    Raises
    ------
    ValueError
        If no body has this inertia: the matrix must be symmetric, and no principal moment can be larger
        than the other two together.

    See Also
    --------
    physics_equations : ``physics_equations("moment of inertia")`` has the formulas for simple shapes.
    rotation_from_euler : Rotations from angles.

    Notes
    -----
    RigidBody.box, ball, shell, ellipsoid, cylinder, cone, rod and torus make simple shapes, and
    RigidBody.of_points makes one of any masses.

    Values can have units. They are turned into SI units, and the answers are plain numbers in SI units.

    Examples
    --------
    A book, 20 cm by 14 cm by 3 cm:

    >>> book = RigidBody.box("0.6 kg", "20 cm", "14 cm", "3 cm")
    >>> book.inertia
    Matrix([[0.001025,        0,       0],
            [       0, 0.002045,       0],
            [       0,        0, 0.00298]])
    >>> book.is_stable("y")
    False
    """

    def __init__(self, inertia, mass=1, center=(0, 0, 0)):
        self.mass, = _positive(mass)
        self.center = _vector(center, "the center")
        if not isinstance(inertia, Matrix):
            rows = list(inertia)
            inertia = Matrix(rows) if isinstance(rows[0], (list, tuple, Vector)) else \
                Matrix.diagonal([_si(v) for v in rows])
        if inertia.shape != (3, 3):
            raise ValueError("the inertia must be a 3 x 3 matrix, or three moments")
        self.inertia = inertia
        rows = inertia.entries
        size = max(abs(v) for row in rows for v in row)
        small = size * Num(10) ** (5 - Num.precision)
        if any(not v.is_real() for row in rows for v in row) or \
                any(abs(rows[i][j] - rows[j][i]) > small for i in range(3) for j in range(i)):
            raise ValueError("the inertia must be a symmetric matrix of real numbers")
        moments = [m for m, _ in self.principal_axes()]
        if moments[0] < -small or moments[2] > moments[0] + moments[1] + small:
            raise ValueError("no body has these moments of inertia: none can be larger than the other two together")

    def __repr__(self):
        return f"<RigidBody: mass {self.mass}, moments {', '.join(str(m) for m, _ in self.principal_axes())}>"

    # ---- making one ----

    @classmethod
    def of_points(cls, points):
        """A body made of small masses.

        Parameters
        ----------
        points : list of tuple
            A mass and its place for each: [(2, (0, 0, 1)), (3, (1, 0, 0))].

        Returns
        -------
        RigidBody
            Its .center is the center of mass.

        Raises
        ------
        ValueError
            If there is no mass.

        Examples
        --------
        >>> dumbbell = RigidBody.of_points([(1, (0, 0, 0)), (3, (4, 0, 0))])
        >>> dumbbell.center
        Vector(3, 0, 0)
        >>> dumbbell.inertia
        Matrix([[0,  0,  0],
                [0, 12,  0],
                [0,  0, 12]])
        """
        points = [(_positive(m)[0], _vector(r, "a place")) for m, r in points]
        total = sum((m for m, _ in points), Num(0))
        if not total:
            raise ValueError("there must be some mass")
        center = Vector([sum(m * r[k] for m, r in points) / total for k in range(3)])
        rows = [[Num(0)] * 3 for _ in range(3)]
        for m, r in points:
            _add_point(rows, m, r - center)
        return cls(Matrix(rows), total, center)

    @classmethod
    def box(cls, mass, a, b, c):
        """A box with the sides a, b and c along the axes x, y and z."""
        m, a, b, c = _positive(mass, a, b, c)
        return cls([m * (b*b + c*c) / 12, m * (a*a + c*c) / 12, m * (a*a + b*b) / 12], m)

    @classmethod
    def ellipsoid(cls, mass, a, b, c):
        """A solid ellipsoid with the half axes a, b and c."""
        m, a, b, c = _positive(mass, a, b, c)
        return cls([m * (b*b + c*c) / 5, m * (a*a + c*c) / 5, m * (a*a + b*b) / 5], m)

    @classmethod
    def ball(cls, mass, R):
        """A solid ball with the radius R."""
        return cls.ellipsoid(mass, R, R, R)

    @classmethod
    def shell(cls, mass, R):
        """A thin hollow ball with the radius R."""
        m, R = _positive(mass, R)
        return cls([2 * m * R * R / 3] * 3, m)

    @classmethod
    def cylinder(cls, mass, R, h):
        """A solid cylinder with the radius R and the height h, around the z axis. With h=0 it is a disk."""
        m, R, h = _positive(mass, R, h)
        side = m * (3 * R * R + h * h) / 12
        return cls([side, side, m * R * R / 2], m)

    @classmethod
    def cone(cls, mass, R, h):
        """A solid cone with the radius R and the height h, around the z axis."""
        m, R, h = _positive(mass, R, h)
        side = 3 * m * (4 * R * R + h * h) / 80
        return cls([side, side, 3 * m * R * R / 10], m)

    @classmethod
    def rod(cls, mass, length):
        """A thin rod along the z axis."""
        return cls.cylinder(mass, 0, length)

    @classmethod
    def torus(cls, mass, R, r):
        """A solid ring around the z axis. R goes from its center to the middle of the tube, and r is the
        radius of the tube. With r=0 it is a thin ring."""
        m, R, r = _positive(mass, R, r)
        side = m * (4 * R * R + 5 * r * r) / 8
        return cls([side, side, m * (4 * R * R + 3 * r * r) / 4], m)

    # ---- moments of inertia ----

    def inertia_about(self, point):
        """The inertia tensor around another point, by the parallel axis theorem.

        Parameters
        ----------
        point : Vector or list
            The point.

        Returns
        -------
        Matrix
            The tensor.

        Examples
        --------
        >>> RigidBody.rod(3, 2).inertia_about((0, 0, 1))
        Matrix([[4, 0, 0],
                [0, 4, 0],
                [0, 0, 0]])
        """
        rows = [list(row) for row in self.inertia.entries]
        _add_point(rows, self.mass, self.center - _vector(point, "the point"))
        return Matrix(rows)

    def moment(self, axis, through=None):
        """The moment of inertia around an axis.

        Parameters
        ----------
        axis : Vector, list or str
            Its direction, or "x", "y" or "z".
        through : Vector or list, optional
            A point on the axis, if it isn't the center of mass.

        Returns
        -------
        Num
            The moment.

        Examples
        --------
        >>> RigidBody.cylinder(2, 3, 1).moment("z")
        Num('9')
        >>> RigidBody.cylinder(2, 3, 1).moment("z", through=(3, 0, 0))
        Num('27')
        """
        n = _direction(axis)
        I = self.inertia if through is None else self.inertia_about(through)
        return n.dot(I @ n) / n.dot(n)

    def principal_axes(self):
        """The axes that it can spin around without wobbling, and their moments of inertia.

        Returns
        -------
        list of tuple
            (moment, axis) three times, with the smallest moment first. The axes are at right angles and
            have the length 1.

        Examples
        --------
        >>> plate = RigidBody([[2, -1, 0], [-1, 2, 0], [0, 0, 4]])
        >>> [moment for moment, axis in plate.principal_axes()]
        [Num('1'), Num('3'), Num('4')]
        """
        rows = self.inertia.entries
        if all(not rows[i][j] for i in range(3) for j in range(3) if i != j):
            units = [Vector([Num(int(i == j)) for j in range(3)]) for i in range(3)]
            return sorted(((rows[i][i], units[i]) for i in range(3)), key=lambda pair: pair[0])
        out = []
        for value, _, vectors in eigenvectors(self.inertia):
            axes = []
            for v in vectors:
                v = Vector([p.real for p in v])
                for w in axes:
                    v = v - w * v.dot(w)
                axes.append(v / abs(v))
            out += [(value.real, v) for v in axes]
        return sorted(out, key=lambda pair: pair[0])

    # ---- spinning ----

    def angular_momentum(self, omega):
        """The angular momentum around the center of mass, for an angular velocity in the axes of the
        body.

        Examples
        --------
        >>> RigidBody([1, 2, 3]).angular_momentum([1, 1, 0])
        Vector(1, 2, 0)
        """
        return self.inertia @ _vector(omega, "omega")

    def kinetic_energy(self, omega, velocity=(0, 0, 0)):
        """The energy of spinning, and of moving along if you give a velocity.

        Examples
        --------
        >>> RigidBody([1, 2, 3], mass=2).kinetic_energy([1, 1, 0], velocity=[0, 0, 3])
        Num('10.5')
        """
        omega, v = _vector(omega, "omega"), _vector(velocity, "the velocity")
        return omega.dot(self.inertia @ omega) / 2 + self.mass * v.dot(v) / 2

    def is_stable(self, axis):
        """Does it keep spinning around one of its principal axes if it is pushed a little?

        That is so for the largest and the smallest moment of inertia, but not for the one in between.

        Parameters
        ----------
        axis : Vector, list or str
            A principal axis, or "x", "y" or "z".

        Returns
        -------
        bool
            Whether it is stable.

        Raises
        ------
        ValueError
            If it isn't a principal axis.

        Examples
        --------
        >>> racket = RigidBody([1, 2, 3])
        >>> racket.is_stable("x"), racket.is_stable("y"), racket.is_stable("z")
        (True, False, True)
        """
        n = _direction(axis)
        moment = self.moment(n)
        size = max(m for m, _ in self.principal_axes())
        small = size * Num(10) ** (5 - Num.precision)
        n = n / abs(n)
        if abs(self.inertia @ n - n * moment) > small:
            raise ValueError("this isn't a principal axis, so it can't spin around it without wobbling")
        low, middle, high = [m for m, _ in self.principal_axes()]
        others = [low, middle, high]
        others.pop(min(range(3), key=lambda k: abs(others[k] - moment)))
        return (others[0] - moment) * (others[1] - moment) > small * size

    def spin(self, omega, torque=None, t0=0, precision=15):
        """Work out how it spins, by Euler's equations.

        Parameters
        ----------
        omega : Vector or list
            The angular velocity at the start, in the axes of the body. At the start, these are the axes
            of space too.
        torque : function, optional
            The torque in the axes of the body, as a list: a function of the time and the three parts of
            omega. Without it the body spins freely.
        t0 : number, optional
            The time at the start.
        precision : int, optional
            How many significant digits you want.

        Returns
        -------
        SpinMotion
            It has the angular velocity and the rotation at any time.

        Raises
        ------
        ValueError
            If a moment of inertia is 0.

        Examples
        --------
        A tennis racket flips over when it spins around its middle axis:

        >>> flip = RigidBody([1, 2, 3]).spin([0, 1, "0.001"])
        >>> f"{flip.omega(14)[1]:.4}"
        '-0.3258'
        """
        start = _vector(omega, "omega")
        old = Num.precision
        Num.precision = max(old, precision + 25)
        try:
            back = inverse(self.inertia).entries
        except (ZeroDivisionError, ValueError):
            raise ValueError("a body with a moment of inertia of 0 has no definite spin") from None
        finally:
            Num.precision = old
        rows = self.inertia.entries

        def slopes(t, x, y, z, a, b, c, d):
            w = [x, y, z]
            L = [_dot(row, w) for row in rows]
            push = [L[1]*z - L[2]*y, L[2]*x - L[0]*z, L[0]*y - L[1]*x]          # L x omega
            if torque is not None:
                push = [p + q for p, q in zip(push, torque(t, x, y, z))]
            return Vector([_dot(row, push) for row in back]
                          + [(-b*x - c*y - d*z) / 2, (a*x + c*z - d*y) / 2,       # q' = q*omega/2
                             (a*y + d*x - b*z) / 2, (a*z + b*y - c*x) / 2])
        solution = solve_ode(slopes, _si(t0), list(start) + [1, 0, 0, 0], precision=precision)
        solution.problem.may_be_stiff = torque is not None
        return SpinMotion(self, solution)


def _dot(row, v):
    """The product, without the parts that are 0."""
    out = None
    for a, b in zip(row, v):
        if a:
            out = a * b if out is None else out + a * b
    return Num(0) if out is None else out


def _direction(axis):
    if isinstance(axis, str) and axis in ("x", "y", "z"):
        return Vector([Num(int(axis == letter)) for letter in "xyz"])
    axis = _vector(axis, "the axis")
    if not abs(axis):
        raise ValueError("the axis needs a direction")
    return axis


def _add_point(rows, m, r):
    """Add the inertia of a mass at r to a matrix."""
    square = r.dot(r)
    for i in range(3):
        for j in range(3):
            rows[i][j] = rows[i][j] + m * ((square if i == j else 0) - r[i] * r[j])


class SpinMotion:
    """How a rigid body spins, from RigidBody.spin.

    See Also
    --------
    RigidBody.spin : How to get one.

    Notes
    -----
    ``motion(t)`` is the same as ``motion.omega(t)``.

    Examples
    --------
    >>> motion = RigidBody([1, 1, 2]).spin([1, 0, 1])
    >>> motion.omega(pi())
    Vector(-1, 0, 1)
    >>> motion.angular_momentum(5)
    Vector(1, 0, 2)
    """

    def __init__(self, body, solution):
        self.body, self.solution = body, solution

    def __repr__(self):
        return f"<spin of a body, starting at t = {self.solution.problem.t0}>"

    def _state(self, t):
        if isinstance(t, (Expr, _Dual)):
            raise _CantWrite
        old, _wanted[0] = _wanted[0], max(_wanted[0] or 0, self.solution.precision + 5)
        try:
            return self.solution.state(_si(t))
        finally:
            _wanted[0] = old

    def _rounded(self, parts):
        """Numbers to the precision of the solution, where tiny ones next to the others are 0."""
        size, old = max(abs(p) for p in parts), Num.precision
        Num.precision = self.solution.precision
        try:
            return [Num(0) if abs(p) <= size * Num(10) ** (1 - Num.precision) else p + 0 for p in parts]
        finally:
            Num.precision = old

    def omega(self, t):
        """The angular velocity at the time t, in the axes of the body."""
        return Vector(self._rounded(self._state(t)[:3]))

    __call__ = omega

    def rotation(self, t):
        """The rotation at the time t: a Matrix that turns places in the body into places in space."""
        flat = self._rounded([v for row in self._matrix(self._state(t)) for v in row])
        return Matrix([flat[:3], flat[3:6], flat[6:]])

    @staticmethod
    def _matrix(state):
        a, b, c, d = state[3:]
        n = a*a + b*b + c*c + d*d
        return [[(a*a + b*b - c*c - d*d) / n, 2 * (b*c - a*d) / n, 2 * (b*d + a*c) / n],
                [2 * (b*c + a*d) / n, (a*a - b*b + c*c - d*d) / n, 2 * (c*d - a*b) / n],
                [2 * (b*d - a*c) / n, 2 * (c*d + a*b) / n, (a*a - b*b - c*c + d*d) / n]]

    def angular_momentum(self, t):
        """The angular momentum at the time t, in the axes of space. Without a torque it stays the
        same."""
        state = self._state(t)
        L = self.body.inertia @ Vector(state[:3])
        return Vector(self._rounded([_dot(row, L) for row in self._matrix(state)]))

    def energy(self, t):
        """The energy of spinning at the time t. Without a torque it stays the same."""
        return self._rounded([self.body.kinetic_energy(Vector(self._state(t)[:3]))])[0]
