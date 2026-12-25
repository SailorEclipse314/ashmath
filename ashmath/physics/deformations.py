"""Large deformations, the stress in rubber, and checking the balance of forces."""

from ..calculus.derivatives import partial
from ..calculus.vector_calculus import VectorField, _formula_n, _n_part
from ..core.expressions import _var_names
from ..core.functions import acos, cos, ln, sin, sqrt
from ..core.matrix import Matrix, det, inverse as _inverse
from ..core.num import Num
from ..core.vector import Vector
from ..linear_algebra.eigen import eigenvectors
from .given_exactly import angle, exact, in_unit, positive, rounded
from .quantities import Quantity
from .stresses import Stress, _direction
from .viscous_flow import _function, _split

__all__ = ["Deformation", "deformation_field", "HyperelasticMaterial", "equilibrium_residual",
           "strain_rate_field"]


def _symmetric(values, vectors):
    """The matrix with these principal values in these directions."""
    return Matrix([[sum((x*v[i]*v[k] for x, v in zip(values, vectors)), Num(0)) for k in range(3)]
                   for i in range(3)])


class Deformation:
    """How a small piece of a material is stretched, sheared and turned, by any amount.

    Parameters
    ----------
    gradient : list of rows, or Matrix
        The deformation gradient F: a small vector v in the material turns into F*v. Two rows are a
        deformation in the plane.

    Raises
    ------
    ValueError
        If the matrix has a wrong size, or its determinant isn't above 0.

    See Also
    --------
    deformation_field : The deformation everywhere, from where each place goes.
    HyperelasticMaterial : The stress in rubber that is deformed.
    Strain : For small deformations.

    Notes
    -----
    Every deformation is a stretch along three directions at right angles, and then a rotation:
    F = R*U. ``b @ a`` does a first and then b.

    Examples
    --------
    >>> pulled = Deformation.stretching(4)              # 4 times as long, with the same volume
    >>> pulled.stretches
    [Num('4'), Num('0.5'), Num('0.5')]
    >>> pulled.green_strain[0, 0]
    Num('7.5')
    >>> sheared = Deformation([[1, "1.5"], [0, 1]])
    >>> sheared.stretches
    [Num('2'), Num('1'), Num('0.5')]
    >>> sheared.volume_ratio
    Num('1')
    """

    def __init__(self, gradient):
        rows = gradient.entries if isinstance(gradient, Matrix) else gradient
        rows = [[in_unit(x, "", "a deformation gradient") for x in row] for row in rows]
        n = len(rows)
        if n not in (2, 3) or any(len(row) != n for row in rows):
            raise ValueError("a deformation gradient has 3 rows with 3 numbers, or 2 with 2 in the plane")
        if n == 2:
            rows = [rows[0] + [Num(0)], rows[1] + [Num(0)], [Num(0), Num(0), Num(1)]]
        self._F = Matrix(rows)
        self._found = None
        if not det(self._F) > 0:
            raise ValueError("the determinant must be above 0. Nothing can be pressed to no volume or "
                             "turned inside out")

    # ---- making one ----

    @classmethod
    @exact
    def stretching(cls, x, y=None, z=None):
        """A stretch along the axes.

        Parameters
        ----------
        x, y, z : number
            How many times longer it gets along each axis. Those that are left out get what keeps the
            volume the same.

        Returns
        -------
        Deformation
            The stretch.

        Examples
        --------
        >>> Deformation.stretching(2, 2).stretches
        [Num('2'), Num('2'), Num('0.25')]
        """
        x = positive(x, "", "a stretch")
        if y is None and z is not None:
            y = 1/(x*positive(z, "", "a stretch"))
        y = 1/sqrt(x) if y is None else positive(y, "", "a stretch")
        z = 1/(x*y) if z is None else positive(z, "", "a stretch")
        return cls([[x, 0, 0], [0, y, 0], [0, 0, z]])

    @classmethod
    def shearing(cls, amount):
        """Simple shear along x: a place at the height y moves by amount*y.

        Parameters
        ----------
        amount : number
            The way moved, divided by the height.

        Returns
        -------
        Deformation
            The shear.

        Examples
        --------
        >>> Deformation.shearing(2).move([0, 1, 0])
        Vector(2, 1, 0)
        """
        return cls([[1, amount], [0, 1]])

    @classmethod
    @exact
    def turning(cls, turn, axis=(0, 0, 1)):
        """A rotation, which doesn't strain anything.

        Parameters
        ----------
        turn : number or str
            The angle, in degrees and counterclockwise.
        axis : Vector or tuple, optional
            What it turns around. If it is left out, that is the z axis.

        Returns
        -------
        Deformation
            The rotation.

        Examples
        --------
        >>> Deformation.turning(90).move([1, 0, 0])
        Vector(0, 1, 0)
        """
        turn, (a, b, c) = angle(turn), _direction(axis)
        cosine, sine = cos(turn), sin(turn)
        rest = 1 - cosine
        return cls([[cosine + a*a*rest, a*b*rest - c*sine, a*c*rest + b*sine],
                    [a*b*rest + c*sine, cosine + b*b*rest, b*c*rest - a*sine],
                    [a*c*rest - b*sine, b*c*rest + a*sine, cosine + c*c*rest]])

    def _rounded(self):
        tiny = Num(10)**(2 - Num.precision)*max(abs(x) for row in self._F.entries for x in row)
        return Deformation([[x if abs(x) > tiny else 0 for x in row] for row in rounded(self._F).entries])

    def __repr__(self):
        return "Deformation([" + ", ".join(
            "[" + ", ".join(str(x) for x in row) + "]" for row in self._F.entries) + "])"

    def __eq__(self, other):
        return self._F == other._F if isinstance(other, Deformation) else NotImplemented

    __hash__ = None

    def __matmul__(self, first):
        return Deformation(self._F*first._F) if isinstance(first, Deformation) else NotImplemented

    @exact
    def then(self, other):
        """This deformation and then another one.

        Parameters
        ----------
        other : Deformation
            What comes afterwards.

        Returns
        -------
        Deformation
            Both together.

        Examples
        --------
        >>> Deformation.shearing(1).then(Deformation.shearing(2)) == Deformation.shearing(3)
        True
        """
        return other @ self

    @exact
    def inverse(self):
        """The deformation that undoes this one.

        Returns
        -------
        Deformation
            The way back.

        Examples
        --------
        >>> Deformation.shearing(1).inverse() == Deformation.shearing(-1)
        True
        """
        return Deformation(_inverse(self._F))

    # ---- what it is ----

    @property
    def gradient(self):
        """The deformation gradient F, a 3 x 3 Matrix."""
        return self._F

    @property
    @exact
    def volume_ratio(self):
        """How many times larger the volume gets. The density gets that much smaller."""
        return det(self._F)

    @property
    @exact
    def right_cauchy_green(self):
        """C = F^T*F, which doesn't depend on a rotation afterwards."""
        return self._F.T*self._F

    @property
    @exact
    def left_cauchy_green(self):
        """B = F*F^T, which doesn't depend on a rotation before."""
        return self._F*self._F.T

    def _axes(self):
        """The stretches, the largest first, and their directions in the material before."""
        if self._found is None or self._found[0] < Num.precision:
            pairs = []
            C = self._F.T*self._F
            for value, _, vectors in sorted(eigenvectors(C), key=lambda e: -e[0]):
                here = []
                for v in vectors:
                    for w in here:
                        v = v - w*v.dot(w)
                    here.append(v/abs(v))
                pairs += [(sqrt(value), v) for v in here]
            self._found = Num.precision, pairs
        return self._found[1]

    @property
    @exact
    def stretches(self):
        """The three principal stretches, the largest first: how many times longer the material gets
        along the directions where that is largest and smallest."""
        return [value for value, _ in self._axes()]

    @property
    @exact
    def stretch_directions(self):
        """The directions of the stretches in the material before it is deformed, with the length 1."""
        return [v for _, v in self._axes()]

    @property
    @exact
    def invariants(self):
        """I_1, I_2 and I_3 of C. They are the same in all coordinates, and I_3 is the volume ratio squared."""
        C = self._F.T*self._F
        first = sum((C.entries[k][k] for k in range(3)), Num(0))
        squares = sum((x*x for row in C.entries for x in row), Num(0))
        return first, (first*first - squares)/2, det(self._F)**2

    def _of_stretches(self, f):
        pairs = self._axes()
        return _symmetric([f(value) for value, _ in pairs], [v for _, v in pairs])

    @property
    @exact
    def stretch_tensor(self):
        """U in F = R*U, the stretch alone."""
        return self._of_stretches(lambda x: x)

    @property
    @exact
    def rotation(self):
        """R in F = R*U, how the material turns after it is stretched. A 3 x 3 Matrix."""
        return self._F*self._of_stretches(lambda x: 1/x)

    @property
    @exact
    def green_strain(self):
        """The Green-Lagrange strain (C - 1)/2, a Matrix."""
        return (self._F.T*self._F - Matrix.identity(3))*(Num(1)/2)

    @property
    @exact
    def almansi_strain(self):
        """The Euler-Almansi strain (1 - B^-1)/2, a Matrix."""
        return (Matrix.identity(3) - _inverse(self._F*self._F.T))*(Num(1)/2)

    @property
    @exact
    def log_strain(self):
        """The logarithmic strain of Hencky, ln(U), a Matrix. The sum of its diagonal is ln(volume_ratio)."""
        return self._of_stretches(ln)

    # ---- what it does to lines, angles and areas ----

    @exact
    def move(self, v):
        """What a small vector in the material turns into.

        Parameters
        ----------
        v : Vector or list
            The vector, with 2 or 3 parts.

        Returns
        -------
        Vector
            F*v.

        Examples
        --------
        >>> Deformation.stretching(4).move([1, 1, 0])
        Vector(4, 0.5, 0)
        """
        v = [*v, 0] if len(v) == 2 else v
        return self._F*Vector(list(v))

    @exact
    def length_ratio(self, direction):
        """How many times longer a line in this direction gets.

        Parameters
        ----------
        direction : Vector, list or tuple
            The direction before. Its length doesn't matter.

        Returns
        -------
        Num
            The stretch, above 1 if the line gets longer.

        Examples
        --------
        >>> Deformation.stretching(4).length_ratio((0, 1))
        Num('0.5')
        """
        return abs(self._F*_direction(direction))

    @exact
    def angle_between(self, a, b):
        """The angle between two lines after the deformation.

        Parameters
        ----------
        a, b : Vector, list or tuple
            The directions of the lines before.

        Returns
        -------
        Quantity
            The angle, in degrees.

        Examples
        --------
        >>> Deformation.shearing(1).angle_between((1, 0), (0, 1))
        Quantity('45 deg')
        """
        a, b = self._F*_direction(a), self._F*_direction(b)
        cosine = a.dot(b)/(abs(a)*abs(b))
        return Quantity(acos(max(Num(-1), min(Num(1), cosine))), "rad").to("deg")

    @exact
    def area_ratio(self, normal):
        """How many times larger a flat area gets: Nanson's formula.

        Parameters
        ----------
        normal : Vector, list or tuple
            A vector at a right angle to the area before.

        Returns
        -------
        Num
            The area afterwards, divided by the one before.

        Examples
        --------
        >>> Deformation.stretching(4).area_ratio((1, 0, 0))
        Num('0.25')
        """
        return det(self._F)*abs(_inverse(self._F).T*_direction(normal))


def deformation_field(motion):
    """The deformation everywhere, from where each place of a material goes.

    Parameters
    ----------
    motion : VectorField or function
        A function of x, y or x, y, z that returns a list: where that place is afterwards.

    Returns
    -------
    function
        A function of the same variables that returns the Deformation there.

    Raises
    ------
    ValueError
        If it doesn't have one part for each variable.

    See Also
    --------
    Deformation : What you can do with it.
    strain_field : For small deformations, from how far each place moves.

    Examples
    --------
    A block that is bent, so that it gets longer below than above:

    >>> bent = deformation_field(lambda x, y: [(2 - y)*sin(x), 2 - (2 - y)*cos(x)])
    >>> bent(0, 1).length_ratio((1, 0)), bent(0, -1).length_ratio((1, 0))
    (Num('1'), Num('3'))
    """
    parts, names = _parts_of(motion, "the motion")
    n = len(names)
    slopes = [[partial(part, k) for k in range(n)] for part in parts]

    @exact
    def deformation(*x):
        return Deformation([[slope(*x) for slope in row] for row in slopes])
    deformation._names = names
    return deformation


def _parts_of(f, what):
    """The parts of a function of 2 or 3 places that returns as many numbers, and its variables."""
    if isinstance(f, VectorField):
        names = list(f.names)
        parts = [_n_part(part, names) for part in f]
    elif callable(f):
        names = list(_var_names(f))
        parts = [_n_part(lambda *x, k=k: f(*x)[k], names) for k in range(len(names))]
        if len(f(*[Num(k + 1)/7 for k in range(len(names))])) != len(names):
            raise ValueError(f"{what} needs one part for each variable")
    else:
        raise TypeError(f"{what} must be a function that returns a list")
    if len(names) not in (2, 3):
        raise ValueError(f"{what} must be a function of x, y or x, y, z")
    return parts, names


class HyperelasticMaterial:
    """Rubber, and other materials that can be stretched far and keep their volume.

    Parameters
    ----------
    energy : function
        The energy for each volume, in J/m^3, as a function of I1 and I2, the first two invariants of
        the deformation. Both are 3 at the start.
    name : str, optional
        A name to print.

    Raises
    ------
    TypeError
        If the energy isn't a function of two variables.

    See Also
    --------
    Deformation : What it is deformed by.
    Stress : What you get.
    ElasticMaterial : Metals and others that are only stretched a little.

    Notes
    -----
    .neo_hookean, .mooney_rivlin, .yeoh and .gent make the usual ones.

    The volume stays the same, so the deformation alone doesn't say how large the pressure is. If you
    don't give the pressure, the sides at a right angle to z are free, as in a thin sheet. All stresses
    are true ones, the force divided by the area at that moment, except where it says nominal.

    Examples
    --------
    >>> rubber = HyperelasticMaterial.neo_hookean("0.4 MPa")
    >>> rubber.pull(2).to("MPa")
    Quantity('1.4 MPa')
    >>> rubber.pull(2, nominal=True).to("MPa")           # the force divided by the area at the start
    Quantity('0.7 MPa')
    >>> rubber.stress(Deformation.shearing(1)).to("MPa")
    Stress([[0.4, 0.4, 0], [0.4, 0, 0], [0, 0, 0]], 'MPa')

    One of your own:

    >>> HyperelasticMaterial(lambda I1, I2: 1000*(I1 - 3)).shear_modulus
    Quantity('2000 Pa')

    A plot of the force of a rubber band::

        p = Plot(x=(1, 4))
        p.function(lambda stretch: rubber.pull(stretch, nominal=True).value)
        p.show()
    """

    def __init__(self, energy, name=""):
        if not callable(energy) or len(_var_names(energy)) != 2:
            raise TypeError("the energy must be a function of I1 and I2")
        self.energy, self.name = energy, name
        self._slopes = partial(energy, 0), partial(energy, 1)

    def __repr__(self):
        return f"<{self.name or 'hyperelastic material'}: shear modulus {self.shear_modulus:.6}>"

    # ---- the usual ones ----

    @classmethod
    def neo_hookean(cls, shear_modulus):
        """The simplest rubber. It is good up to about twice the length.

        Parameters
        ----------
        shear_modulus : str, Quantity or number
            The shear modulus. A plain number is in Pa.

        Returns
        -------
        HyperelasticMaterial
            With the energy G*(I1 - 3)/2.

        Examples
        --------
        >>> HyperelasticMaterial.neo_hookean("1 MPa").shear_modulus.to("MPa")
        Quantity('1 MPa')
        """
        G = positive(shear_modulus, "Pa", "the shear modulus")
        return cls(lambda I1, I2: G*(I1 - 3)/2, "neo-Hookean material")

    @classmethod
    def mooney_rivlin(cls, C1, C2):
        """Rubber by Mooney and Rivlin, closer to measurements up to about 3 times the length.

        Parameters
        ----------
        C1, C2 : str, Quantity or number
            The two constants. A plain number is in Pa.

        Returns
        -------
        HyperelasticMaterial
            With the energy C1*(I1 - 3) + C2*(I2 - 3).

        Examples
        --------
        >>> HyperelasticMaterial.mooney_rivlin("0.2 MPa", "0.05 MPa").shear_modulus.to("MPa")
        Quantity('0.5 MPa')
        """
        C1, C2 = in_unit(C1, "Pa", "C1"), in_unit(C2, "Pa", "C2")
        return cls(lambda I1, I2: C1*(I1 - 3) + C2*(I2 - 3), "Mooney-Rivlin material")

    @classmethod
    def yeoh(cls, C1, C2, C3):
        """Rubber by Yeoh, which gets stiffer when it is stretched far.

        Parameters
        ----------
        C1, C2, C3 : str, Quantity or number
            The three constants. A plain number is in Pa.

        Returns
        -------
        HyperelasticMaterial
            With the energy C1*(I1 - 3) + C2*(I1 - 3)**2 + C3*(I1 - 3)**3.

        Examples
        --------
        >>> HyperelasticMaterial.yeoh(1000, -10, 1).shear_modulus
        Quantity('2000 Pa')
        """
        C1, C2, C3 = (in_unit(c, "Pa", "a constant") for c in (C1, C2, C3))
        return cls(lambda I1, I2: C1*(I1 - 3) + C2*(I1 - 3)**2 + C3*(I1 - 3)**3, "Yeoh material")

    @classmethod
    def gent(cls, shear_modulus, limit):
        """Rubber by Gent, which can't be stretched further than an end.

        Parameters
        ----------
        shear_modulus : str, Quantity or number
            The shear modulus. A plain number is in Pa.
        limit : number
            The largest I1 - 3, about 100 for soft rubber.

        Returns
        -------
        HyperelasticMaterial
            With the energy -G*limit*ln(1 - (I1 - 3)/limit)/2.

        Examples
        --------
        >>> HyperelasticMaterial.gent("1 MPa", 100).pull(20)
        Traceback (most recent call last):
            ...
        ValueError: the material can't be stretched this far
        """
        G, limit = positive(shear_modulus, "Pa", "the shear modulus"), positive(limit, "", "the limit")

        def energy(I1, I2):
            left = 1 - (I1 - 3)/limit
            if isinstance(left, Num) and left <= 0:
                raise ValueError("the material can't be stretched this far")
            return -G*limit*ln(left)/2
        material = cls(energy, "Gent material")

        def slope(I1, I2):
            if I1 - 3 >= limit:
                raise ValueError("the material can't be stretched this far")
            return G*limit/(limit - I1 + 3)/2
        material._slopes = slope, lambda I1, I2: Num(0)
        return material

    @property
    @exact
    def shear_modulus(self):
        """The shear modulus for small deformations."""
        first, second = (f(Num(3), Num(3)) for f in self._slopes)
        return Quantity(2*(first + second), "Pa")

    # ---- stresses ----

    @staticmethod
    def _checked(deformation):
        if not isinstance(deformation, Deformation):
            deformation = Deformation(deformation)
        if abs(det(deformation._F) - 1) > Num("1e-12"):
            raise ValueError("this material keeps its volume, but the deformation changes it by a factor "
                             f"of {det(deformation._F):.6}. Deformation.stretching finds the other sides")
        return deformation

    @exact
    def energy_density(self, deformation):
        """The energy that is stored in each volume.

        Parameters
        ----------
        deformation : Deformation or list of rows
            The deformation, which must keep the volume.

        Returns
        -------
        Quantity
            In J/m^3.

        Raises
        ------
        ValueError
            If the deformation changes the volume.

        Examples
        --------
        >>> HyperelasticMaterial.neo_hookean(1000).energy_density(Deformation.shearing(2))
        Quantity('2000 J/m^3')
        """
        first, second, _ = self._checked(deformation).invariants
        return Quantity(self.energy(first, second), "J/m^3")

    @exact
    def stress(self, deformation, pressure=None):
        """The true stress for a deformation.

        Parameters
        ----------
        deformation : Deformation or list of rows
            The deformation, which must keep the volume.
        pressure : str, Quantity or number, optional
            The pressure, minus the average of the normal stresses. Without it, nothing pulls or
            presses along z.

        Returns
        -------
        Stress
            In Pa.

        Raises
        ------
        ValueError
            If the deformation changes the volume.

        Examples
        --------
        >>> HyperelasticMaterial.neo_hookean(1000).stress(Deformation.stretching(2)).principal[0]
        Quantity('3500 Pa')
        """
        deformation = self._checked(deformation)
        I1, I2, _ = deformation.invariants
        first, second = (f(I1, I2) for f in self._slopes)
        B = deformation._F*deformation._F.T
        found = B*(2*first) - _inverse(B)*(2*second)
        away = found[2, 2] if pressure is None else \
            sum((found[k, k] for k in range(3)), Num(0))/3 + in_unit(pressure, "Pa", "the pressure")
        rows = [[found[i, k] - (away if i == k else 0) for k in range(3)] for i in range(3)]
        return Stress([[(rows[i][k] + rows[k][i])/2 for k in range(3)] for i in range(3)])

    @exact
    def _pulled(self, deformation, stretch, nominal):
        found = self.stress(deformation)._matrix[0, 0]
        return Quantity(found/stretch if nominal else found, "Pa")

    @exact
    def pull(self, stretch, nominal=False):
        """The stress in a band that is pulled, with free sides.

        Parameters
        ----------
        stretch : number
            How many times longer it is.
        nominal : bool, optional
            True for the force divided by the area at the start.

        Returns
        -------
        Quantity
            The stress along the band, below 0 if it is pressed.

        Examples
        --------
        >>> HyperelasticMaterial.neo_hookean(1000).pull("0.5")
        Quantity('-1750 Pa')
        """
        stretch = positive(stretch, "", "the stretch")
        return self._pulled(Deformation.stretching(stretch), stretch, nominal)

    @exact
    def pull_both_ways(self, stretch, nominal=False):
        """The stress in a sheet that is stretched the same way in all of its directions.

        Parameters
        ----------
        stretch : number
            How many times longer it is in each direction of the sheet.
        nominal : bool, optional
            True for the force divided by the area at the start.

        Returns
        -------
        Quantity
            The stress in the sheet.

        Examples
        --------
        >>> HyperelasticMaterial.neo_hookean(1600).pull_both_ways(2)
        Quantity('6300 Pa')
        """
        stretch = positive(stretch, "", "the stretch")
        return self._pulled(Deformation.stretching(stretch, stretch), stretch, nominal)

    @exact
    def balloon_pressure(self, stretch, radius, thickness):
        """The pressure in a round balloon with a thin skin.

        Parameters
        ----------
        stretch : number
            The radius, divided by the radius at the start.
        radius, thickness : str, Quantity or number
            The radius and the thickness of the skin at the start. Plain numbers are in m.

        Returns
        -------
        Quantity
            How much higher the pressure is inside than outside.

        Examples
        --------
        Blowing it up gets easier after the start:

        >>> rubber = HyperelasticMaterial.neo_hookean("0.4 MPa")
        >>> [f"{rubber.balloon_pressure(s, '2 cm', '0.2 mm').to('kPa'):.3}" for s in ("1.2", "1.4", 3)]
        ['4.43 kPa', '4.96 kPa', '2.66 kPa']
        """
        stretch = positive(stretch, "", "the stretch")
        r, h = positive(radius, "m", "the radius"), positive(thickness, "m", "the thickness")
        return self.pull_both_ways(stretch)*(2*h/(r*stretch**3))


# ---------------------------------------------------------------------------
# Forces and velocities everywhere
# ---------------------------------------------------------------------------

def equilibrium_residual(stress, force=None):
    """What is left of the balance of forces in a material at rest. If it is 0, the stress is possible.

    Parameters
    ----------
    stress : function
        A function of x, y or x, y, z that returns the rows of the stress tensor, 2 x 2 or 3 x 3.
    force : list of numbers or functions, optional
        Other forces for each volume, such as [0, -rho*g].

    Returns
    -------
    list of functions
        One for each direction: divergence(stress) + force.

    Raises
    ------
    ValueError
        If the stress has a wrong size or isn't symmetric.

    See Also
    --------
    navier_stokes_residual : The same for fluids that move.
    Stress : The stress at one place.

    Examples
    --------
    A wall that carries its own weight, 5 for each volume, with its top at y = 0:

    >>> equilibrium_residual(lambda x, y: [[0, 0], [0, 5*y]], force=[0, -5])
    [lambda x, y: 0, lambda x, y: 0]

    A beam that is bent needs shear stresses if the bending changes along it:

    >>> equilibrium_residual(lambda x, y: [[x*y, 0], [0, 0]])[0]
    lambda x, y: y
    >>> equilibrium_residual(lambda x, y: [[x*y, (1 - y**2)/2], [(1 - y**2)/2, 0]])[0]
    lambda x, y: 0
    """
    if not callable(stress):
        raise TypeError("the stress must be a function that returns rows, like lambda x, y: [[y, 0], [0, 0]]")
    names = list(_var_names(stress))
    n = len(names)
    if n not in (2, 3):
        raise ValueError("the stress must be a function of x, y or x, y, z")

    def rows(*x):
        found = stress(*x)
        return found.entries if isinstance(found, Matrix) else found
    some = rows(*[Num(3*k + 2)/7 for k in range(n)])
    if len(some) != n or any(len(row) != n for row in some):
        raise ValueError(f"the stress needs {n} rows with {n} numbers")
    if any(abs(Num(some[i][k]) - Num(some[k][i])) > Num("1e-12")*(1 + abs(Num(some[i][k])))
           for i in range(n) for k in range(i)):
        raise ValueError("a stress must be symmetric")
    force = [0]*n if force is None else list(force)
    if len(force) != n:
        raise ValueError(f"the force needs {n} parts, not {len(force)}")
    force = [_function(part, names, "the force") for part in force]
    left = []
    for i in range(n):
        slopes = [partial(_n_part(lambda *x, i=i, k=k: rows(*x)[i][k] + Num(0), names), k) for k in range(n)]
        left.append(_formula_n(_n_part(
            lambda *x, slopes=slopes, own=force[i]: sum(slope(*x) for slope in slopes) + own(*x), names)))
    return left


def strain_rate_field(velocity):
    """How fast a material or a fluid is deformed at each place, without how fast it turns.

    Parameters
    ----------
    velocity : VectorField or function
        The velocity: a function of x, y or x, y, z that returns a list. If it changes with time,
        t must be its last variable.

    Returns
    -------
    function
        A function of the same variables that returns the rate of strain, a Matrix in 1/s: the
        symmetric part of the velocity's derivatives.

    Raises
    ------
    ValueError
        If the velocity doesn't have one part for each direction.

    See Also
    --------
    curl : How fast it turns, times 2.
    strain_field : The strain from how far each place moves.
    navier_stokes_residual : Newton's second law for a fluid.

    Notes
    -----
    In a fluid like water the stress is -p + 2*eta times this.

    Examples
    --------
    A fluid that turns like a wheel isn't deformed, and one that is sheared is:

    >>> strain_rate_field(lambda x, y: [-y, x])(1, 2)
    Matrix([[0, 0],
            [0, 0]])
    >>> strain_rate_field(lambda x, y: [4*y, 0])(1, 2)
    Matrix([[0, 2],
            [2, 0]])
    """
    parts, names, places = _split(velocity)
    slopes = [[partial(part, k) for k in range(places)] for part in parts]

    @exact
    def rate(*x):
        found = [[slope(*x) for slope in row] for row in slopes]
        return Matrix([[(found[i][k] + found[k][i])/2 for k in range(places)] for i in range(places)])
    rate._names = names
    return rate
