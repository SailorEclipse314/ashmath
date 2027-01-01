"""Solid bodies that spin: a racket that flips over, or a top."""

from array import array

from ..core import float_functions as floats
from ..physics.rigid_body import RigidBody
from ..plotting.plot import Plot
from .engine import _number, _place, Simulation
from .showing import _LinesLayer, _SolidLayer

__all__ = ["SpinSimulation"]


class SpinSimulation(Simulation):
    """A solid body that spins freely, or on a support like a top.

    Parameters
    ----------
    body : RigidBody
        Its mass and moments of inertia, in SI units.
    spin : list
        How fast it turns around its own axes x, y and z at the start, in rad/s.
    support : list, optional
        The place in the body that is held, seen from its center of mass, in m. Without it, the body floats and gravity
        doesn't matter.
    tilt : number, optional
        How far the z axis of the body leans from straight up at the start, in degrees.
    gravity : number, str or Quantity, optional
        In m/s^2, for a body with a support. It has a slider.
    pace : number, optional
        How much time passes in the simulation for each second that you watch.

    Raises
    ------
    ValueError
        If the body has no inertia around some axis.

    See Also
    --------
    RigidBody.spin : The same with every digit checked.
    Simulation : What all simulations can do, such as run, show, chart and record.

    Notes
    -----
    The picture is a box with the same mass and moments of inertia, whatever the shape of the body is. The line follows the end
    of its z axis. ``chart`` knows "energy", "tilt" in degrees, and "spin x", "spin y" and "spin z" around the axes of the body.

    SpinSimulation.racket and top make some to start with.

    Examples
    --------
    A body that spins around its middle axis flips over again and again:

    >>> s = SpinSimulation(RigidBody([1, 2, 3]), [0.001, 1, 0])
    >>> turned = [s.run(1).spin[1] < 0 for _ in range(40)]
    >>> turned[0], any(turned)
    (False, True)
    """

    _measures = {"energy": "energy", "tilt": "tilt", "spin x": "_x", "spin y": "_y", "spin z": "_z"}
    _kept = ("_spin", "_turn")

    def __init__(self, body, spin, support=None, tilt=0, gravity="9.80665 m/s^2", pace=1):
        if not isinstance(body, RigidBody):
            raise TypeError("this needs a RigidBody, like RigidBody.box(1, 3, 2, 1)")
        self.body, self._mass = body, float(body.mass)
        axes = body.principal_axes()
        self._moments = [float(m) for m, _ in axes]
        if min(self._moments) <= 0:
            raise ValueError("the body needs some inertia around every axis")
        # Its own axes, turned so that they are right-handed.
        frame = [[float(v) for v in axis] for _, axis in axes]
        if _dot(_cross(frame[0], frame[1]), frame[2]) < 0:
            frame[2] = [-v for v in frame[2]]
        self._frame_ = frame
        self.support = None if support is None else _place(support, "m", "the support", 3)
        held = [0.0] * 3 if self.support is None else [_dot(axis, self.support) for axis in frame]
        self._center = [-v for v in held]            # the center of mass from the support, in the principal axes
        c, m = self._center, self._mass
        self._inertia = [[(self._moments[i] + m * _dot(c, c) if i == j else 0) - m * c[i] * c[j] for j in range(3)] for i in range(3)]
        self._back = _inverse(self._inertia)
        given = _place(spin, "rad/s", "spin", 3)
        self._spin = [_dot(axis, given) for axis in frame]
        # The turn from the principal axes to space, as a quaternion: first the frame, then the tilt around y.
        lean = floats.radians(_number(tilt, "deg", "the tilt"))
        s, k = floats.sin(lean), floats.cos(lean)
        self._turn = _quaternion([[_dot(row, axis) for axis in frame] for row in ((k, 0, s), (0, 1, 0), (-s, 0, k))])
        g = _number(gravity, "m/s^2", "gravity")
        if self.support is not None:
            self._slider("gravity", g, min(0, 2 * g), max(20, 2 * g))
        self._sides = [floats.sqrt(max(1e-9, 6 * (sum(self._moments) - 2 * v) / m)) for v in self._moments]
        self._begin(pace)

    # ---- the motion ----

    def _slopes(self, y):
        """Euler's equations, and how the turn changes."""
        w, q = y[:3], y[3:]
        torque = [0.0] * 3
        if self.support is not None:                 # gravity pulls at the center of mass
            down = [-self._mass * self.gravity * v for v in _matrix(q)[2]]
            torque = _cross(self._center, down)
        L = [_dot(row, w) for row in self._inertia]
        change = [t - c for t, c in zip(torque, _cross(w, L))]
        a, b, c, d = q
        x, y_, z = w
        return [_dot(row, change) for row in self._back] + [
            (-b * x - c * y_ - d * z) / 2, (a * x + c * z - d * y_) / 2, (a * y_ - b * z + d * x) / 2, (a * z + b * y_ - c * x) / 2]

    def _advance(self, duration, budget=0):
        fall = floats.sqrt(self._mass * abs(self.gravity) * floats.sqrt(_dot(self._center, self._center)) / min(self._moments)) \
            if self.support is not None else 0
        y, left = list(self._spin) + list(self._turn), duration
        while left > 1e-12 * duration:
            h = min(left, 0.02 / (floats.sqrt(_dot(y[:3], y[:3])) + fall + 1e-300))
            k1 = self._slopes(y)
            k2 = self._slopes([a + h / 2 * b for a, b in zip(y, k1)])
            k3 = self._slopes([a + h / 2 * b for a, b in zip(y, k2)])
            k4 = self._slopes([a + h * b for a, b in zip(y, k3)])
            y = [a + h / 6 * (p + 2 * (q + r) + s) for a, p, q, r, s in zip(y, k1, k2, k3, k4)]
            size = floats.sqrt(sum(v * v for v in y[3:]))
            y[3:] = [v / size for v in y[3:]]
            left -= h
        self._spin, self._turn = y[:3], y[3:]
        return duration

    # ---- how it is now ----

    @property
    def spin(self):
        """How fast it turns around its own axes x, y and z now, in rad/s."""
        return tuple(sum(w * axis[k] for w, axis in zip(self._spin, self._frame_)) for k in range(3))

    def _x(self):
        return self.spin[0]

    def _y(self):
        return self.spin[1]

    def _z(self):
        return self.spin[2]

    @property
    def rotation(self):
        """The rotation now, as three rows. It turns places in the body into places in space."""
        rows = _matrix(self._turn)
        return [tuple(sum(row[i] * self._frame_[i][j] for i in range(3)) for j in range(3)) for row in rows]

    def tilt(self):
        """How far the z axis of the body leans from straight up now, in degrees."""
        return floats.degrees(floats.acos(max(-1.0, min(1.0, self.rotation[2][2]))))

    def angular_momentum(self):
        """The angular momentum around the support or the center, in the axes of space. For a body that floats it stays the
        same."""
        L = [_dot(row, self._spin) for row in self._inertia]
        return tuple(_dot(row, L) for row in _matrix(self._turn))

    def energy(self):
        """The energy of spinning, and with a support that of the height, in J. It stays the same."""
        spin = _dot(self._spin, [_dot(row, self._spin) for row in self._inertia]) / 2
        if self.support is None:
            return spin
        return spin + self._mass * self.gravity * _dot(_matrix(self._turn)[2], self._center)

    # ---- showing ----

    def _text(self):
        return "spinning body"

    def _tip(self):
        """The end of the z axis of the body, in space."""
        size = max(self._sides) * 0.75
        axis = [row[2] * size for row in self.rotation]
        return [a + b for a, b in zip(self._middle(), axis)]

    def _middle(self):
        return [_dot(row, self._center) for row in _matrix(self._turn)]

    def _bodies(self):
        return self._tip()

    def _faces(self):
        rows, middle, half = _matrix(self._turn), self._middle(), [v / 2 for v in self._sides]
        faces = []
        for d in range(3):
            a, b = (d + 1) % 3, (d + 2) % 3
            for side in (1, -1):
                face = []
                for p, q in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
                    corner = [0.0] * 3
                    corner[d], corner[a], corner[b] = side * half[d], p * half[a] * side, q * half[b]
                    face.append([_dot(row, corner) + m for row, m in zip(rows, middle)])
                faces.append(face)
        return faces

    def _new_plot(self):
        far = 1.1 * (floats.sqrt(_dot(self._center, self._center)) + max(self._sides) * 0.8)
        return Plot(3, (-far, far), (-far, far), (-far, far), equal=True)

    def _layers(self, plot):
        plot._add(_LinesLayer(lambda: {"places": array("d", [v for s in self._shots for v in s])}, 3, plot._changed,
                              {"color": "#d55e00", "width": 2, "opacity": 0.6}, "where the end of its z axis was"))
        plot._add(_LinesLayer(lambda: {"places": array("d", [0.0] * 3 + self._tip() if self.support is not None else
                                                       self._middle() + self._tip())}, 3, plot._changed,
                              {"color": "#d55e00", "width": 4}, "its z axis"))
        plot._add(_SolidLayer(lambda: {"faces": self._faces()}, 3, plot._changed, {"color": "#3a9bd1"},
                              lambda: f"{self._text()} at {self._time_text()}"))

    # ---- some to start with ----

    @classmethod
    def racket(cls, spin=6):
        """A flat body that spins around its middle axis, and so flips over again and again, like a tennis racket that
        is thrown up.

        Parameters
        ----------
        spin : number, optional
            How fast it turns, in rad/s.
        """
        return cls(RigidBody.box(1, 3, 1.6, 0.3), (0.01, _number(spin, "rad/s", "the spin"), 0.01))

    @classmethod
    def top(cls, spin=250, tilt=20):
        """A top. Its axis slowly goes around, because gravity can't tip it over.

        Parameters
        ----------
        spin : number, optional
            How fast it turns around its axis, in rad/s. A slow one falls.
        tilt : number, optional
            How far it leans at the start, in degrees.
        """
        return cls(RigidBody.cylinder("0.1 kg", "3 cm", "2 cm"), (0, 0, spin), support=(0, 0, "-4 cm"), tilt=tilt, pace=0.25)


def _dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def _cross(a, b):
    return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]


def _inverse(rows):
    """The inverse of a symmetric 3 x 3 matrix."""
    a, b, c = rows
    columns = [_cross(b, c), _cross(c, a), _cross(a, b)]
    size = _dot(a, columns[0])
    return [[columns[j][i] / size for j in range(3)] for i in range(3)]


def _matrix(q):
    a, b, c, d = q
    return [[a*a + b*b - c*c - d*d, 2 * (b*c - a*d), 2 * (b*d + a*c)],
            [2 * (b*c + a*d), a*a - b*b + c*c - d*d, 2 * (c*d - a*b)],
            [2 * (b*d - a*c), 2 * (c*d + a*b), a*a - b*b - c*c + d*d]]


def _quaternion(m):
    """The quaternion of a rotation, from its rows."""
    squares = [1 + m[0][0] + m[1][1] + m[2][2], 1 + m[0][0] - m[1][1] - m[2][2],
               1 - m[0][0] + m[1][1] - m[2][2], 1 - m[0][0] - m[1][1] + m[2][2]]
    k = squares.index(max(squares))
    rows = [[squares[0], m[2][1] - m[1][2], m[0][2] - m[2][0], m[1][0] - m[0][1]],
            [m[2][1] - m[1][2], squares[1], m[0][1] + m[1][0], m[0][2] + m[2][0]],
            [m[0][2] - m[2][0], m[0][1] + m[1][0], squares[2], m[1][2] + m[2][1]],
            [m[1][0] - m[0][1], m[0][2] + m[2][0], m[1][2] + m[2][1], squares[3]]]
    size = floats.sqrt(_dot(rows[k], rows[k]))
    return [v / size for v in rows[k]]
