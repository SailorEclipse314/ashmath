"""Lorentz transformations: what someone sees who moves or has turned."""

from ..core.functions import acos, atanh, cos, pi, sin, sqrt
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.vector import Vector
from ..core.matrix import det
from ..physics.given_exactly import angle as read_angle, exact
from ..physics.quantities import Quantity
from .four_vectors import FourVector
from .geometric_units import _has_unit, _velocity

__all__ = ["LorentzTransformation", "lorentz_boost", "lorentz_rotation", "add_velocities", "wigner_rotation"]


class LorentzTransformation:
    """A change to the coordinates of someone who moves, has turned, or both.

    Parameters
    ----------
    matrix : Matrix or list
        The 4 x 4 matrix that multiplies t, x, y, z.

    Raises
    ------
    ValueError
        If the matrix changes the speed of light, so if it isn't a Lorentz transformation.

    See Also
    --------
    lorentz_boost, lorentz_rotation : The usual ones.
    FourVector : What it works on.

    Notes
    -----
    Call it with a FourVector. ``A * B`` does B first, then A, like matrices.

    Examples
    --------
    >>> boost = lorentz_boost("0.6")
    >>> boost(FourVector(1, 0, 0, 0))
    FourVector(1.25, -0.75, 0, 0)
    >>> boost * boost.inverse() == LorentzTransformation(Matrix.identity(4))
    True
    >>> (boost * boost).velocity
    Vector(0.88235294117647058823529411764705882352941176470588, 0, 0)
    """

    def __init__(self, matrix):
        rows = [[Num(c) for c in row] for row in (matrix.entries if isinstance(matrix, Matrix) else matrix)]
        if len(rows) != 4 or any(len(row) != 4 for row in rows):
            raise ValueError("a Lorentz transformation needs a 4 x 4 matrix")
        size = max(abs(c) for row in rows for c in row)
        for i in range(4):
            for j in range(i, 4):
                product = sum(rows[k][i] * rows[k][j] * (-1 if k == 0 else 1) for k in range(4))
                if abs(product - (0 if i != j else -1 if i == 0 else 1)) > size**2 * Num(10)**(8 - Num.precision):
                    raise ValueError("this matrix changes the speed of light, so it is no Lorentz "
                                     "transformation")
        self._rows = rows

    @staticmethod
    def _make(rows):
        L = object.__new__(LorentzTransformation)
        L._rows = rows
        return L

    def _rounded(self):
        return self._make([[c + 0 for c in row] for row in self._rows])

    @property
    def matrix(self):
        """The matrix that multiplies t, x, y, z."""
        return Matrix(self._rows)

    @exact
    def _of(self, parts):
        return [sum(c * part for c, part in zip(row, parts)) for row in self._rows]

    def __call__(self, v):
        if isinstance(v, (list, tuple, Vector)) and len(v) == 4:
            v = FourVector(*v)
        if not isinstance(v, FourVector):
            raise TypeError("this needs a FourVector, like FourVector(1, 0, 0, 0)")
        return FourVector._make(self._of(v._parts), v._unit)

    @exact
    def __mul__(self, other):
        if not isinstance(other, LorentzTransformation):
            return NotImplemented
        columns = list(zip(*other._rows))
        return self._make([[sum(a * b for a, b in zip(row, column)) for column in columns]
                           for row in self._rows])

    def inverse(self):
        """The way back to the coordinates from before."""
        return self._make([[self._rows[j][i] * (-1 if (i == 0) != (j == 0) else 1) for j in range(4)]
                           for i in range(4)])

    @property
    @exact
    def velocity(self):
        """How fast the new frame moves in the old one, in parts of c."""
        return Vector([-c for c in self._rows[0][1:]]) / self._rows[0][0]

    @property
    def gamma(self):
        """The Lorentz factor."""
        return abs(self._rows[0][0])

    @property
    @exact
    def rapidity(self):
        """atanh(v/c). Along a line rapidities simply add up."""
        v = self.velocity
        return atanh(sqrt(sum(c**2 for c in v)))

    def is_proper(self):
        """Does it leave the direction of time, and left and right, as they are?"""
        return self._rows[0][0] > 0 and det(self.matrix) > 0

    @exact
    def split(self):
        """(boost, rotation): this is the boost first and then the rotation."""
        boost = lorentz_boost(self.velocity)
        return boost, self * boost.inverse()

    @exact
    def fields(self, E, B):
        """The electric and the magnetic field at one place for them, as two Vectors.

        Both are in the same unit, so give c*B for fields in SI units.

            lorentz_boost("0.6").fields([0, 0, 0], [0, 0, 1])      # an electric field along -y
        """
        E, B = [[Num(c) for c in field] for field in (E, B)]
        F = [[0, E[0], E[1], E[2]], [-E[0], 0, B[2], -B[1]], [-E[1], -B[2], 0, B[0]], [-E[2], B[1], -B[0], 0]]
        half = [[sum(row[k] * F[k][j] for k in range(4)) for j in range(4)] for row in self._rows]
        F = [[sum(row[k] * other[k] for k in range(4)) for other in self._rows] for row in half]
        return Vector(F[0][1:]), Vector(F[2][3], F[3][1], F[1][2])

    def __eq__(self, other):
        if not isinstance(other, LorentzTransformation):
            return NotImplemented
        size = max(self.gamma, other.gamma)**2
        return all(abs(a - b) <= size * Num(10)**(3 - Num.precision)
                   for one, two in zip(self._rows, other._rows) for a, b in zip(one, two))

    __hash__ = None

    def __repr__(self):
        return f"LorentzTransformation({[[str(c) for c in row] for row in self._rows]})".replace("'", "")


@exact
def lorentz_boost(velocity):
    """Change to the coordinates of someone who moves.

    Parameters
    ----------
    velocity : number, str, Quantity or list
        Their velocity, as a part of c or with a unit. One number is along x, and a list has up to three
        parts.

    Returns
    -------
    LorentzTransformation
        The change. Call it with a FourVector.

    Raises
    ------
    ValueError
        If the velocity isn't below that of light.

    See Also
    --------
    lorentz_rotation : Someone who has turned.
    add_velocities : What becomes of velocities.
    ElectromagneticField.seen_from : The same for whole fields.

    Examples
    --------
    A flash 3 light-seconds away, 5 seconds from now, for someone who flies there at 0.6 c. For them it is
    where they are:

    >>> lorentz_boost("0.6")(FourVector(5, 3, 0, 0))
    FourVector(4, 0, 0, 0)
    >>> f"{lorentz_boost(['100 km/s', '200 km/s', 0]).gamma - 1:.4}"
    '0.0000002782'
    """
    v = _velocity(velocity)
    speed2 = sum(part**2 for part in v)
    gamma = 1 / sqrt(1 - speed2)
    k = gamma**2 / (1 + gamma)                             # (gamma - 1)/v**2, also for v = 0
    rows = [[gamma] + [-gamma * part for part in v]]
    for i in range(3):
        rows.append([-gamma * v[i]] + [k * v[i] * v[j] + (i == j) for j in range(3)])
    return LorentzTransformation._make(rows)


@exact
def lorentz_rotation(angle, axis=(0, 0, 1)):
    """Change to the coordinates of someone who has turned.

    Parameters
    ----------
    angle : number, str or Quantity
        How far they have turned, counterclockwise around the axis. A plain number is in degrees.
    axis : list, optional
        The direction of the axis. Without it, that is z.

    Returns
    -------
    LorentzTransformation
        The change.

    Raises
    ------
    ValueError
        If the axis is 0.

    See Also
    --------
    lorentz_boost : Someone who moves.

    Examples
    --------
    Something to the left is in front of you after you have turned to the left:

    >>> lorentz_rotation(90)(FourVector(0, 0, 1, 0))
    FourVector(0, 1, 0, 0)
    """
    turn = read_angle(angle)
    n = [Num(c) for c in axis]
    size = sqrt(sum(c**2 for c in n))
    if len(n) != 3 or not size:
        raise ValueError("the axis needs three parts that aren't all 0")
    x, y, z = (c / size for c in n)
    c, s = _clean(cos(turn)), _clean(sin(turn))
    k = 1 - c
    return LorentzTransformation._make([[Num(1), Num(0), Num(0), Num(0)],
                                        [Num(0), c + x * x * k, x * y * k + z * s, x * z * k - y * s],
                                        [Num(0), x * y * k - z * s, c + y * y * k, y * z * k + x * s],
                                        [Num(0), x * z * k + y * s, y * z * k - x * s, c + z * z * k]])


def _clean(x):
    return Num(0) if abs(x) < Num(10)**(5 - Num.precision) else x


def add_velocities(u, v):
    """The velocity of something that moves with u for someone who moves with v themselves.

    Parameters
    ----------
    u : number, str, Quantity or list
        How fast the thing moves, as seen from the ship. It can be as fast as light.
    v : number, str, Quantity or list
        How fast the ship moves.

    Returns
    -------
    Vector or Quantity
        How fast the thing moves for us. It has a unit if one was given, and is in parts of c otherwise.

    Raises
    ------
    ValueError
        If the ship isn't slower than light, or the thing is faster.

    See Also
    --------
    lorentz_boost : The change of coordinates behind it.
    wigner_rotation : Why the order matters.

    Examples
    --------
    >>> add_velocities("0.5", "0.5")
    Vector(0.8, 0, 0)
    >>> add_velocities(["0.6", 0, 0], [0, "0.8", 0])
    Vector(0.36, 0.8, 0)
    """
    given = [part for w in (u, v) for part in (w if isinstance(w, (list, tuple)) else [w])]
    unit = next((Quantity(part).unit for part in given if _has_unit(part)), None)
    found = _added(u, v)
    return Quantity(found, "c").to(unit) if unit else found


@exact
def _added(u, v):
    u, v = Vector(_velocity(u, light=True)), Vector(_velocity(v))
    back = lorentz_boost([-part for part in v])
    t, *x = back._of([Num(1), *u])
    return Vector(x) / t


@exact
def wigner_rotation(first, second):
    """How far two boosts in different directions turn something.

    Parameters
    ----------
    first, second : number, str, Quantity or list
        The velocities of the two boosts, one after the other.

    Returns
    -------
    Quantity
        The angle in degrees. It is 0 if both are along the same line. This is also called Thomas rotation,
        and it makes the spins of electrons in atoms turn.

    See Also
    --------
    LorentzTransformation.split : The boost and the rotation themselves.

    Examples
    --------
    >>> f"{wigner_rotation(['0.6', 0, 0], [0, '0.6', 0]):.4}"
    '12.68 deg'
    """
    _, turned = (lorentz_boost(second) * lorentz_boost(first)).split()
    c = (sum(turned._rows[i][i] for i in (1, 2, 3)) - 1) / 2
    return Quantity(acos(min(Num(1), c)) * 180 / pi(), "deg")
