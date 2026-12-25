"""Stress and strain in all directions, and materials that connect the two."""

from ..calculus.derivatives import partial
from ..calculus.vector_calculus import VectorField, _n_part
from ..core.expressions import _var_names
from ..core.functions import cos, sin, sqrt
from ..core.matrix import Matrix, solve
from ..core.num import Num
from ..core.vector import Vector
from ..geometry.euclidean import Circle
from ..linear_algebra.eigen import eigenvalues, eigenvectors
from .given_exactly import angle, exact, in_unit, positive, rounded
from .quantities import Quantity

__all__ = ["Stress", "Strain", "strain_field", "ElasticMaterial", "elastic_material",
           "elastic_materials"]


def _direction(v):
    """A vector in space with the length 1."""
    v = Vector(v) if not isinstance(v, Vector) else v
    if len(v) == 2:
        v = Vector(v[0], v[1], 0)
    size = abs(v)
    if len(v) != 3 or not size:
        raise ValueError("a direction has 2 or 3 numbers that aren't all 0")
    return v/size


class _Symmetric:
    """What Stress and Strain have in common: a symmetric 3 x 3 matrix in one unit."""

    _what = ""

    def _read(self, entries, unit):
        if isinstance(entries, Matrix):
            entries = entries.entries
        rows = [[row] if not isinstance(row, (list, tuple, Vector)) else list(row) for row in entries]
        if all(len(row) == 1 for row in rows):                      # only the diagonal
            rows = [[row[0] if i == k else 0 for k in range(len(rows))] for i, row in enumerate(rows)]
        n = len(rows)
        if n not in (2, 3) or any(len(row) != n for row in rows):
            raise ValueError(f"a {self._what} has 3 rows with 3 numbers, or 2 with 2 in the plane")
        rows = [[in_unit(x, unit, f"a {self._what}") for x in row] for row in rows]
        for i in range(n):
            for k in range(i):
                if abs(rows[i][k] - rows[k][i]) > Num(10)**(5 - Num.precision)*(abs(rows[i][k]) + 1):
                    raise ValueError(f"a {self._what} must be symmetric: row {k + 1} column {i + 1} and "
                                     f"row {i + 1} column {k + 1} differ")
        if n == 2:
            rows = [rows[0] + [Num(0)], rows[1] + [Num(0)], [Num(0)]*3]
        self._matrix, self._unit = Matrix(rows), unit

    def _new(self, matrix):
        other = object.__new__(type(self))
        rows = matrix.entries
        other._matrix = Matrix([[(rows[i][k] + rows[k][i])/2 for k in range(3)] for i in range(3)])
        other._unit = self._unit
        other._principal = None
        return other

    def _rounded(self):
        return self._new(rounded(self._matrix))

    def _with_unit(self, number):
        return Quantity(number, self._unit) if self._unit else number

    @property
    def matrix(self):
        """The 3 x 3 Matrix of its numbers, without the unit."""
        return self._matrix

    @property
    def unit(self):
        """The unit of the numbers, as text. It is empty for strains."""
        return self._unit

    def __repr__(self):
        rows = [[str(x) for x in row] for row in self._matrix.entries]
        text = "[" + ", ".join("[" + ", ".join(row) + "]" for row in rows) + "]"
        return f"{type(self).__name__}({text}" + (f", '{self._unit}')" if self._unit else ")")

    # ---- arithmetic ----

    def _fitting(self, other):
        return other.to(self._unit)._matrix if self._unit else other._matrix

    def __add__(self, other):
        if type(other) is not type(self):
            return NotImplemented
        return self._new(self._matrix + self._fitting(other))

    def __sub__(self, other):
        if type(other) is not type(self):
            return NotImplemented
        return self._new(self._matrix - self._fitting(other))

    def __mul__(self, number):
        return self._new(self._matrix*Num(number))

    __rmul__ = __mul__

    def __truediv__(self, number):
        return self._new(self._matrix*(1/Num(number)))

    def __neg__(self):
        return self*-1

    def __eq__(self, other):
        if type(other) is not type(self):
            return NotImplemented
        return self._matrix == self._fitting(other)

    __hash__ = None

    # ---- what it is like in all directions ----

    def _values(self):
        """The principal values as Nums, the largest first."""
        if self._principal is None or self._principal[0] < Num.precision:
            self._principal = Num.precision, sorted(eigenvalues(self._matrix), reverse=True)
        return self._principal[1]

    @property
    @exact
    def principal(self):
        """The three principal values, the largest first. In their directions there is no shear."""
        return [self._with_unit(x) for x in self._values()]

    @property
    @exact
    def principal_directions(self):
        """The directions of the principal values, as Vectors with the length 1 that are at right
        angles to each other."""
        found = []
        for value, _, vectors in sorted(eigenvectors(self._matrix), key=lambda e: -e[0]):
            here = []
            for v in vectors:                 # equal values can have vectors that aren't at right angles
                for w in here:
                    v = v - w*v.dot(w)
                here.append(v/abs(v))
            found += here
        return found

    @property
    @exact
    def trace(self):
        """The sum of the diagonal, which is the same in all coordinates."""
        return self._with_unit(self._sum())

    def _sum(self):
        return sum((self._matrix.entries[k][k] for k in range(3)), Num(0))

    @property
    @exact
    def deviator(self):
        """The part that changes the shape and not the volume: this minus its average."""
        return self._new(self._matrix - Matrix.identity(3)*(self._sum()/3))

    @exact
    def rotated(self, turn, axis=(0, 0, 1)):
        """The same in other coordinates.

        Parameters
        ----------
        turn : number or str
            The angle by which the new axes are turned, in degrees and counterclockwise.
        axis : Vector or tuple, optional
            What they turn around. If it is left out, that is the z axis.

        Returns
        -------
        Stress or Strain
            What it looks like with the new axes.

        Examples
        --------
        A pull along x is half pull and half shear at 45 degrees:

        >>> Stress([[10, 0], [0, 0]], "MPa").rotated(45).matrix[0, 1]
        Num('-5')
        """
        turn, (a, b, c) = angle(turn), _direction(axis)
        cosine, sine = cos(turn), sin(turn)
        rest = 1 - cosine
        # the columns are the new axes
        R = Matrix([[cosine + a*a*rest, a*b*rest - c*sine, a*c*rest + b*sine],
                    [a*b*rest + c*sine, cosine + b*b*rest, b*c*rest - a*sine],
                    [a*c*rest - b*sine, b*c*rest + a*sine, cosine + c*c*rest]])
        return self._new(R.T*self._matrix*R)

    def _in_direction(self, direction):
        """The part along a direction, and the size of the part across it."""
        n = _direction(direction)
        pull = self._matrix*n
        along = pull.dot(n)
        return along, abs(pull - n*along)


class Stress(_Symmetric):
    """The stress at a point: the forces for each area in all directions.

    Parameters
    ----------
    entries : list of rows, Matrix or list of 3 numbers
        The stress tensor: normal stresses on the diagonal and shear stresses beside it. Two rows are a
        stress in the plane, and three numbers are the normal stresses alone. The entries can be numbers
        or have a unit of their own, like "50 MPa".
    unit : str, optional
        The unit of the numbers.

    Raises
    ------
    ValueError
        If the matrix isn't symmetric, has a wrong size, or its units aren't those of a pressure.

    See Also
    --------
    Strain : How far a material is deformed.
    ElasticMaterial : Goes from stress to strain and back.
    Beam : The forces and stresses in a beam.

    Notes
    -----
    A pull is positive and a push negative. ``+ - * /`` work.

    Examples
    --------
    >>> s = Stress([[80, 30], [30, 0]], "MPa")
    >>> s.principal
    [Quantity('90 MPa'), Quantity('0 MPa'), Quantity('-10 MPa')]
    >>> s.max_shear
    Quantity('50 MPa')
    >>> f"{s.von_mises:.5}"
    '95.394 MPa'
    >>> f"{s.safety_factor('250 MPa'):.3}"
    '2.62'

    A plot of Mohr's circles, with the normal stress to the right and the shear stress up::

        p = Plot(equal=True)
        p.draw(*s.mohr_circles())
        p.show()
    """

    _what = "stress"

    def __init__(self, entries, unit="Pa"):
        Quantity(1, unit).to("Pa")
        self._read(entries, unit)
        self._principal = None

    @exact
    def to(self, unit):
        """The same stress in another unit.

        Parameters
        ----------
        unit : str
            A unit of pressure.

        Returns
        -------
        Stress
            In that unit.

        Examples
        --------
        >>> Stress([1, 2, 3], "MPa").to("kPa").trace
        Quantity('6000 kPa')
        """
        if unit == self._unit:
            return self
        other = self._new(self._matrix*Quantity(1, self._unit).to(unit).value)
        other._unit = unit
        return other

    @property
    @exact
    def pressure(self):
        """Minus the average of the normal stresses. In water at rest this is the pressure."""
        return self._with_unit(-self._sum()/3)

    @property
    @exact
    def max_shear(self):
        """The largest shear stress in any direction."""
        values = self._values()
        return self._with_unit((values[0] - values[2])/2)

    @property
    @exact
    def von_mises(self):
        """The von Mises stress. Metal starts to flow when it reaches the yield strength."""
        (a, d, e), (_, b, f), (_, _, c) = self._matrix.entries
        return self._with_unit(sqrt(((a - b)**2 + (b - c)**2 + (c - a)**2)/2 + 3*(d*d + e*e + f*f)))

    @property
    @exact
    def tresca(self):
        """The Tresca stress, twice the largest shear stress. It is a more careful rule than von Mises."""
        values = self._values()
        return self._with_unit(values[0] - values[2])

    @exact
    def on_plane(self, normal):
        """The force for each area on a plane through the point.

        Parameters
        ----------
        normal : Vector, list or tuple
            A vector at a right angle to the plane. Its length doesn't matter.

        Returns
        -------
        Quantity
            The traction, a Vector with a unit.

        Examples
        --------
        >>> Stress([10, 20, 30], "MPa").on_plane((0, 0, 1))
        Quantity(Vector(0, 0, 30), 'MPa')
        """
        return Quantity(self._matrix*_direction(normal), self._unit)

    @exact
    def normal_stress(self, normal):
        """The part of on_plane that pulls straight at the plane.

        Parameters
        ----------
        normal : Vector, list or tuple
            A vector at a right angle to the plane.

        Returns
        -------
        Quantity
            Above 0 for a pull.

        Examples
        --------
        >>> Stress([[0, 5], [5, 0]], "MPa").normal_stress((1, 1))
        Quantity('5 MPa')
        """
        return self._with_unit(self._in_direction(normal)[0])

    @exact
    def shear_stress(self, normal):
        """The part of on_plane that goes along the plane.

        Parameters
        ----------
        normal : Vector, list or tuple
            A vector at a right angle to the plane.

        Returns
        -------
        Quantity
            How large it is, never below 0.

        Examples
        --------
        >>> Stress([[0, 5], [5, 0]], "MPa").shear_stress((1, 0))
        Quantity('5 MPa')
        """
        return self._with_unit(self._in_direction(normal)[1])

    @exact
    def safety_factor(self, yield_strength, rule="von Mises"):
        """How many times larger the stress could be until the material flows.

        Parameters
        ----------
        yield_strength : str, Quantity or number
            The yield strength, or an ElasticMaterial that has one. A plain number is in this stress's
            unit.
        rule : str, optional
            "von Mises" or "Tresca" for metals.

        Returns
        -------
        Num
            Above 1 it holds.

        Raises
        ------
        ValueError
            If there is no such rule, the material has no yield strength, or the stress is the same in all
            directions, so that it can't make anything flow.

        Examples
        --------
        >>> Stress([100, 0, 0], "MPa").safety_factor("250 MPa", rule="Tresca")
        Num('2.5')
        """
        if isinstance(yield_strength, ElasticMaterial):
            yield_strength = yield_strength._need("yield_strength")
        rules = {"vonmises": "von_mises", "tresca": "tresca"}
        name = rules.get(rule.lower().replace(" ", "").replace("_", ""))
        if name is None:
            raise ValueError(f'the rule must be "von Mises" or "Tresca", not {rule!r}')
        stress = getattr(self, name).value
        if not stress:
            raise ValueError("there is no stress that changes the shape, so it holds in any case")
        return positive(yield_strength, self._unit, "the yield strength")/stress

    def mohr_circles(self):
        """Mohr's circles: every normal and shear stress that some plane has lies between them.

        Returns
        -------
        list of Circle
            The largest one first, in the stress's unit. A circle with the radius 0 is left out.

        Examples
        --------
        >>> Stress([[80, 30], [30, 0]], "MPa").mohr_circles()[0]
        Circle((40, 0), 50)
        """
        a, b, c = self._values()
        tiny = Num(10)**(5 - Num.precision)*(abs(a) + abs(c))
        return [Circle(((high + low)/2, 0), (high - low)/2)
                for high, low in ((a, c), (a, b), (b, c)) if high - low > tiny]


class Strain(_Symmetric):
    """The strain at a point: how much a material is stretched and sheared in all directions.

    Parameters
    ----------
    entries : list of rows, Matrix or list of 3 numbers
        The strain tensor: how much longer it gets along each axis on the diagonal, and half of the shear
        angles beside it. Two rows are a strain in the plane, and three numbers are the diagonal alone.

    Raises
    ------
    ValueError
        If the matrix isn't symmetric or has a wrong size.

    See Also
    --------
    Stress : The forces that belong to it.
    strain_field : The strain from how far each place moves.
    ElasticMaterial : Goes from strain to stress and back.

    Notes
    -----
    The entries beside the diagonal are half of the angle gamma that many books call the shear strain.
    This holds for small strains.

    Examples
    --------
    >>> e = Strain([["0.001", "0.0005"], ["0.0005", 0]])
    >>> e.volume_change
    Num('0.001')
    >>> f"{e.principal[0]:.4}, {e.max_shear:.4}"
    '0.001207, 0.001414'
    """

    _what = "strain"

    def __init__(self, entries):
        self._read(entries, "")
        self._principal = None

    @classmethod
    @exact
    def from_gauges(cls, angles, readings):
        """The strain in the plane from three strain gauges.

        Parameters
        ----------
        angles : list of numbers
            The direction of each gauge from the x axis, in degrees.
        readings : list of numbers
            The strain that each one shows.

        Returns
        -------
        Strain
            The strain.

        Raises
        ------
        ValueError
            If there aren't three gauges in three directions.

        Examples
        --------
        >>> Strain.from_gauges([0, 45, 90], ["0.0004", "0.0005", "0.0002"])
        Strain([[0.0004, 0.0002, 0], [0.0002, 0.0002, 0], [0, 0, 0]])
        """
        if not len(angles) == len(readings) == 3:
            raise ValueError("this needs three gauges")
        turns = [angle(a) for a in angles]
        if any(abs(sin(turns[i] - turns[k])) < 1e-9 for i, k in ((0, 1), (0, 2), (1, 2))):
            raise ValueError("the gauges must have three different directions")
        rows = Matrix([[cos(t)**2, sin(t)**2, 2*sin(t)*cos(t)] for t in turns])
        x, y, xy = solve(rows, Vector([in_unit(r, "", "a strain") for r in readings]))
        return cls([[x, xy], [xy, y]])

    @property
    @exact
    def volume_change(self):
        """How much the volume grows, as a part of it."""
        return self._sum()

    @property
    @exact
    def max_shear(self):
        """The largest shear angle in any direction, in radians."""
        values = self._values()
        return values[0] - values[2]

    @exact
    def along(self, direction):
        """How much longer the material gets in a direction.

        Parameters
        ----------
        direction : Vector, list or tuple
            The direction. Its length doesn't matter.

        Returns
        -------
        Num
            The strain, below 0 if it gets shorter.

        Examples
        --------
        >>> Strain([["0.001", 0], [0, "0.003"]]).along((1, 1))
        Num('0.002')
        """
        return self._in_direction(direction)[0]


def strain_field(displacement):
    """The strain everywhere, from how far each place of a material moves.

    Parameters
    ----------
    displacement : VectorField or function
        A function of x, y or x, y, z that returns a list: how far each place moves in each direction.

    Returns
    -------
    function
        A function of the same variables that returns the Strain there.

    Raises
    ------
    ValueError
        If it doesn't have one part for each variable.

    See Also
    --------
    Strain : What you can do with a strain.
    ElasticMaterial : The stress that belongs to it.
    jacobian : All partial derivatives.

    Examples
    --------
    A block that is sheared:

    >>> strain_field(lambda x, y: [y/100, 0])(1, 2)
    Strain([[0, 0.005, 0], [0.005, 0, 0], [0, 0, 0]])
    """
    if isinstance(displacement, VectorField):
        parts, names = list(displacement), list(displacement.names)
    elif callable(displacement):
        names = _var_names(displacement)
        parts = [_n_part(lambda *x, k=k: displacement(*x)[k], names) for k in range(len(names))]
        if len(displacement(*[Num(k + 1)/7 for k in range(len(names))])) != len(names):
            raise ValueError("the displacement needs one part for each variable")
    else:
        raise TypeError("the displacement must be a function that returns a list")
    if len(names) not in (2, 3):
        raise ValueError("the displacement must be a function of x, y or x, y, z")
    n = len(names)
    slopes = [[partial(_n_part(part, names), k) for k in range(n)] for part in parts]

    @exact
    def strain(*x):
        values = [[slope(*x) for slope in row] for row in slopes]
        return Strain([[(values[i][k] + values[k][i])/2 for k in range(n)] for i in range(n)])
    strain._names = names
    return strain


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------

def _from_pair(given):
    """(K, G) from any two of the elastic constants."""
    pair = "".join(sorted(given, key=["E", "G", "K", "nu", "lame", "M"].index))
    a, b = (given[name] for name in sorted(given, key=["E", "G", "K", "nu", "lame", "M"].index))
    if pair == "EG":
        return a*b/(3*(3*b - a)), b
    if pair == "EK":
        return b, 3*b*a/(9*b - a)
    if pair == "Enu":
        return a/(3*(1 - 2*b)), a/(2*(1 + b))
    if pair == "Elame":
        root = sqrt(a*a + 9*b*b + 2*a*b)
        return (a + 3*b + root)/6, (a - 3*b + root)/4
    if pair == "EM":                          # there are two, of which this has nu above 0
        root = sqrt(a*a + 9*b*b - 10*a*b)
        return (3*b - a + root)/6, (3*b + a - root)/8
    if pair == "GK":
        return b, a
    if pair == "Gnu":
        return 2*a*(1 + b)/(3*(1 - 2*b)), a
    if pair == "Glame":
        return b + 2*a/3, a
    if pair == "GM":
        return b - 4*a/3, a
    if pair == "Knu":
        return a, 3*a*(1 - 2*b)/(2*(1 + b))
    if pair == "Klame":
        return a, 3*(a - b)/2
    if pair == "KM":
        return a, 3*(b - a)/4
    if pair == "nulame":
        return b*(1 + a)/(3*a), b*(1 - 2*a)/(2*a)
    if pair == "nuM":
        return b*(1 + a)/(3*(1 - a)), b*(1 - 2*a)/(2*(1 - a))
    return (2*a + b)/3, (b - a)/2             # lame and M


class ElasticMaterial:
    """A material that springs back and is the same in all directions, such as steel.

    Parameters
    ----------
    **constants
        Two of these: E (Young's modulus), G (shear modulus), K (bulk modulus), nu (Poisson's ratio),
        lame (Lame's first parameter) and M (P-wave modulus). A plain number is in Pa.
        These can be left out: density, yield_strength, tensile_strength, expansion (for each kelvin) and
        name.

    Raises
    ------
    ValueError
        If there aren't exactly two of them, or if no stable material has these.
    TypeError
        If there is no such constant.

    See Also
    --------
    elastic_material : Steel, aluminum and other ready-made ones.
    Stress, Strain : What it goes between.
    Beam : Takes a material too.
    physics_equations : Has the equations, with the topic "elasticity".

    Notes
    -----
    .E, .G, .K, .nu, .lame and .M are all of the constants, whichever two you gave.

    With E and M there can be two materials. You get the one with the larger nu.

    Examples
    --------
    >>> steel = ElasticMaterial(E="200 GPa", nu="0.25", density="7850 kg/m^3")
    >>> steel.G.to("GPa")
    Quantity('80 GPa')
    >>> f"{steel.p_wave_speed:.5}"
    '5529.3 m/s'

    A rod that is pulled gets longer, and thinner:

    >>> steel.strain(Stress(["100 MPa", 0, 0]))
    Strain([[0.0005, 0, 0], [0, -0.000125, 0], [0, 0, -0.000125]])
    >>> steel.stress(_).principal[0].to("MPa")
    Quantity('100 MPa')
    """

    _UNITS = {"E": "Pa", "G": "Pa", "K": "Pa", "nu": "", "lame": "Pa", "M": "Pa"}
    _EXTRA = {"density": "kg/m^3", "yield_strength": "Pa", "tensile_strength": "Pa", "expansion": "1/K"}

    def __init__(self, **constants):
        self.name = constants.pop("name", "")
        for name in self._EXTRA:
            given = constants.pop(name, None)
            unit = self._EXTRA[name]
            what = f"the {name.replace('_', ' ')}"
            read = in_unit if name == "expansion" else positive
            setattr(self, "_" + name, None if given is None else read(given, unit, what))
        for name in constants:
            if name not in self._UNITS:
                raise TypeError(f"there is no constant {name}. Two of {', '.join(self._UNITS)} are needed, "
                                f"and there can be {', '.join(self._EXTRA)} and name")
        if len(constants) != 2:
            raise ValueError(f"give two of {', '.join(self._UNITS)}, not {len(constants)}")
        given = {name: in_unit(x, self._UNITS[name], name) for name, x in constants.items()}
        try:
            self._given = given
            fits = self._K.is_real() and self._G.is_real() and self._K > 0 and self._G > 0
        except ZeroDivisionError:
            fits = False
        if not fits:
            raise ValueError("no stable material has these constants. nu must be between -1 and 0.5")

    @property
    def _K(self):
        return _from_pair(self._given)[0]

    @property
    def _G(self):
        return _from_pair(self._given)[1]

    def _constant(self, name, value):
        return Quantity(self._given.get(name, value), "Pa")

    @property
    @exact
    def E(self):
        """Young's modulus: stress divided by strain when a rod is pulled."""
        return self._constant("E", 9*self._K*self._G/(3*self._K + self._G))

    @property
    @exact
    def G(self):
        """The shear modulus."""
        return self._constant("G", self._G)

    @property
    @exact
    def K(self):
        """The bulk modulus: pressure divided by how much smaller the volume gets."""
        return self._constant("K", self._K)

    @property
    @exact
    def nu(self):
        """Poisson's ratio: how much thinner a rod gets, divided by how much longer."""
        return self._given.get("nu", (3*self._K - 2*self._G)/(2*(3*self._K + self._G)))

    @property
    @exact
    def lame(self):
        """Lame's first parameter. The second one is G."""
        return self._constant("lame", self._K - 2*self._G/3)

    @property
    @exact
    def M(self):
        """The P-wave modulus: stress divided by strain if the sides can't move."""
        return self._constant("M", self._K + 4*self._G/3)

    def _extra(self, name):
        value = getattr(self, "_" + name)
        return None if value is None else Quantity(value, self._EXTRA[name])

    @property
    def density(self):
        """The density, or None if it isn't known."""
        return self._extra("density")

    @property
    def yield_strength(self):
        """The stress at which it stays deformed, or None if it isn't known."""
        return self._extra("yield_strength")

    @property
    def tensile_strength(self):
        """The stress at which it breaks when it is pulled, or None if it isn't known."""
        return self._extra("tensile_strength")

    @property
    def expansion(self):
        """How much longer it gets for each kelvin, or None if that isn't known."""
        return self._extra("expansion")

    def _need(self, name):
        value = self._extra(name)
        if value is None:
            raise ValueError(f"this material has no {name}. Give it like ElasticMaterial(..., "
                             f'{name}="... {self._EXTRA[name]}")')
        return value

    def __repr__(self):
        name = f"{self.name}: " if self.name else ""
        return f"<{name}E = {self.E.to('GPa'):.4}, nu = {self.nu:.3}>"

    def _heating(self, heating):
        """The strain in all directions from getting warmer."""
        heating = in_unit(heating, "K", "the heating")
        return self._need("expansion").value*heating if heating else Num(0)

    @exact
    def stress(self, strain, heating=0):
        """The stress for a strain, by Hooke's law.

        Parameters
        ----------
        strain : Strain or list
            The strain.
        heating : str, Quantity or number, optional
            How much warmer the material got, in kelvins. It needs an expansion for this.

        Returns
        -------
        Stress
            The stress in Pa.

        Examples
        --------
        A block that can't get larger, 50 kelvins warmer:

        >>> steel = ElasticMaterial(E="200 GPa", nu="0.25", expansion="12e-6 1/K")
        >>> steel.stress([0, 0, 0], heating=50).pressure.to("MPa")
        Quantity('240 MPa')
        """
        strain = strain if isinstance(strain, Strain) else Strain(strain)
        same = self.lame.value*strain._sum() - 3*self._K*self._heating(heating)
        return Stress(strain._matrix*(2*self._G) + Matrix.identity(3)*same, "Pa")

    @exact
    def strain(self, stress, heating=0):
        """The strain for a stress, by Hooke's law.

        Parameters
        ----------
        stress : Stress or list
            The stress. Plain numbers are in Pa.
        heating : str, Quantity or number, optional
            How much warmer the material got, in kelvins. It needs an expansion for this.

        Returns
        -------
        Strain
            The strain.

        Examples
        --------
        >>> rubber = ElasticMaterial(G="1 MPa", K="2 GPa")
        >>> rubber.strain([[0, "0.1 MPa"], ["0.1 MPa", 0]]).max_shear
        Num('0.1')
        """
        stress = stress.to("Pa") if isinstance(stress, Stress) else Stress(stress)
        average = stress._sum()/3
        same = average/(3*self._K) - average/(2*self._G) + self._heating(heating)
        return Strain(stress._matrix*(1/(2*self._G)) + Matrix.identity(3)*same)

    @exact
    def energy_density(self, stress):
        """The elastic energy in each volume.

        Parameters
        ----------
        stress : Stress or list
            The stress. Plain numbers are in Pa.

        Returns
        -------
        Quantity
            In J/m^3.

        Examples
        --------
        >>> ElasticMaterial(E="200 GPa", nu="0.3").energy_density(["100 MPa", 0, 0])
        Quantity('25000 J/m^3')
        """
        stress = stress.to("Pa") if isinstance(stress, Stress) else Stress(stress)
        strain = self.strain(stress)
        rows = zip(stress._matrix.entries, strain._matrix.entries)
        return Quantity(sum(a*b for row, other in rows for a, b in zip(row, other))/2, "J/m^3")

    def _wave(self, modulus):
        return Quantity(sqrt(modulus/self._need("density").value), "m/s")

    @property
    @exact
    def p_wave_speed(self):
        """The speed of waves that press and pull, through a large block. It needs a density."""
        return self._wave(self.M.value)

    @property
    @exact
    def s_wave_speed(self):
        """The speed of waves that shake sideways. It needs a density."""
        return self._wave(self._G)

    @property
    @exact
    def rod_wave_speed(self):
        """The speed of sound along a thin rod. It needs a density."""
        return self._wave(self.E.value)

    @property
    @exact
    def plate_modulus(self):
        """E/(1 - nu**2), for wide plates in place of E."""
        return Quantity(self.E.value/(1 - self.nu**2), "Pa")


# E in GPa, nu, density in kg/m^3, yield and tensile strength in MPa, expansion in 1e-6/K
_MATERIALS = {
    "aluminum 6061-T6": ("68.9", "0.33", 2700, 276, 310, "23.6"),
    "brass": (110, "0.34", 8530, None, None, 19),
    "bronze": (110, "0.34", 8800, None, None, 18),
    "concrete": (30, "0.2", 2400, None, None, 10),
    "copper": (117, "0.34", 8960, None, None, "16.5"),
    "diamond": (1140, "0.07", 3515, None, None, 1),
    "epoxy": (3, "0.35", 1200, None, None, 55),
    "glass": (70, "0.22", 2500, None, None, 9),
    "gold": (78, "0.44", 19300, None, None, "14.2"),
    "gray cast iron": (100, "0.26", 7200, None, None, "10.8"),
    "ice": (9, "0.33", 917, None, None, 51),
    "iron": (211, "0.29", 7870, None, None, "11.8"),
    "lead": (16, "0.44", 11340, None, None, "28.9"),
    "magnesium": (45, "0.29", 1740, None, None, "24.8"),
    "nickel": (200, "0.31", 8900, None, None, "13.4"),
    "nylon": ("2.7", "0.39", 1140, None, None, 80),
    "acrylic glass": (3, "0.37", 1180, None, None, 70),
    "polycarbonate": ("2.4", "0.37", 1200, None, None, 68),
    "silver": (83, "0.37", 10490, None, None, "18.9"),
    "stainless steel 304": (193, "0.29", 8000, 215, 505, "17.3"),
    "steel": (200, "0.3", 7850, 250, 400, 12),
    "titanium": (116, "0.32", 4506, None, None, "8.6"),
    "titanium Ti-6Al-4V": (114, "0.34", 4430, 880, 950, "8.6"),
    "tungsten": (411, "0.28", 19300, None, None, "4.5"),
}


def elastic_material(name):
    """A common material with typical values.

    Parameters
    ----------
    name : str
        The name, such as "steel". A part of it is enough if only one fits.

    Returns
    -------
    ElasticMaterial
        The material, with its density and thermal expansion, and for some also the strengths.

    Raises
    ------
    ValueError
        If none or several fit. The error lists the names.

    See Also
    --------
    elastic_materials : Lists all of them.
    ElasticMaterial : To make your own.

    Notes
    -----
    Real pieces differ by some percent, and their strengths by much more, depending on how they were
    made. For anything that must hold, use the values of its maker. "steel" is ordinary structural steel
    (A36).

    Examples
    --------
    >>> steel = elastic_material("steel")
    >>> steel
    <steel: E = 200 GPa, nu = 0.3>
    >>> steel.yield_strength.to("MPa")
    Quantity('250 MPa')
    """
    def plain(text):
        return text.lower().replace("aluminium", "aluminum").replace("-", " ").strip()
    word = plain(name)
    found = [n for n in _MATERIALS if plain(n) == word] or [n for n in _MATERIALS if word in plain(n)]
    if len(found) != 1:
        raise ValueError(f"{name!r} could be any of these: {', '.join(found)}" if found else
                         f"no material is called {name!r}. There are {', '.join(_MATERIALS)}")
    E, nu, density, flows, breaks, expansion = _MATERIALS[found[0]]
    return ElasticMaterial(name=found[0], E=Num(E)*10**9, nu=nu, density=density,
                           yield_strength=flows and flows*10**6, tensile_strength=breaks and breaks*10**6,
                           expansion=Num(expansion)/10**6)


def elastic_materials():
    """The names of all materials that elastic_material knows.

    Returns
    -------
    list of str
        The names, for elastic_material.

    See Also
    --------
    elastic_material : Gets one of them.

    Examples
    --------
    The stiffest one:

    >>> max(elastic_materials(), key=lambda name: elastic_material(name).E)
    'diamond'
    """
    return sorted(_MATERIALS, key=str.lower)
