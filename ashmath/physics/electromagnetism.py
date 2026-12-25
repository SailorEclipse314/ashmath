"""Electric and magnetic fields, and Maxwell's equations for them."""

from ..calculus.derivatives import partial
from ..calculus.integrals import _gauss_nodes, integral
from ..calculus.vector_calculus import VectorField, _formula_n, _n_part, line_integral
from ..constants.physical import speed_of_light, vacuum_permeability
from ..core.dual import _primal
from ..core.expressions import _arity, _Formula, _simplify, _text, _trace, _var_names
from ..core.functions import cos, pi, sin, sqrt
from ..core.matrix import Matrix
from ..core.num import I, Num
from ..core.precision import _round_to
from ..core.vector import Vector, VectorFunction, _is_function, cross, dot
from ..differential_equations.ode import solve_ode
from .equations import _ALL
from .given import settled, to_si, to_si_vector
from .quantities import Quantity

__all__ = ["ElectromagneticField", "Medium", "solve_maxwell", "flux"]

NAMES = ["x", "y", "z", "t"]


class Medium:
    """What a field is in: empty space, glass, water, a metal.

    Parameters
    ----------
    epsilon_r : number, optional
        The relative permittivity, also called the dielectric constant. 1 is empty space.
    mu_r : number, optional
        The relative permeability. It is 1 for nearly everything that isn't a magnet.
    conductivity : str, Quantity or number, optional
        How well it conducts, in S/m.

    Raises
    ------
    ValueError
        If epsilon_r or mu_r isn't more than 0, or the conductivity is negative.

    See Also
    --------
    ElectromagneticField : A field, which can be in a medium.
    OpticalMaterial : The index of refraction of real glasses and crystals.

    Notes
    -----
    .epsilon, .mu, .speed, .index and .impedance are plain numbers in SI units, where the last three
    are for waves without the conductivity.

    ``Medium.natural()`` is empty space in units where c, epsilon_0 and mu_0 are 1. Formulas are
    much shorter there.

    In SI units mu_0 is the measured value, and epsilon_0 is 1/(mu_0 c**2), so that light has exactly
    the speed c.

    Examples
    --------
    >>> glass = Medium(epsilon_r="2.25")
    >>> glass.index
    Num('1.5')
    >>> copper = Medium(conductivity="5.96e7 S/m")
    >>> f"{copper.skin_depth('50 Hz').to('mm'):.3}"
    '9.22 mm'
    """

    def __init__(self, epsilon_r=1, mu_r=1, conductivity=0):
        self.epsilon_r = to_si(epsilon_r, "", "epsilon_r", above=0)
        self.mu_r = to_si(mu_r, "", "mu_r", above=0)
        self.conductivity = to_si(conductivity, "S/m", "the conductivity", low=0)
        self._natural = False

    @staticmethod
    def natural():
        """Empty space in units where c, epsilon_0 and mu_0 are 1."""
        medium = Medium()
        medium._natural = True
        return medium

    def __repr__(self):
        if self._natural:
            return "Medium.natural()"
        return f"Medium(epsilon_r={self.epsilon_r}, mu_r={self.mu_r}, conductivity={self.conductivity})"

    @property
    def mu(self):
        """The permeability, in H/m."""
        return self.mu_r if self._natural else self.mu_r * vacuum_permeability.value

    @property
    def epsilon(self):
        """The permittivity, in F/m."""
        if self._natural:
            return self.epsilon_r
        return self.epsilon_r / (vacuum_permeability.value * speed_of_light.value ** 2)

    @property
    def index(self):
        """The index of refraction: how many times slower than in empty space light is."""
        return sqrt(self.epsilon_r * self.mu_r)

    @property
    def speed(self):
        """The speed of light in it, in m/s."""
        return (Num(1) if self._natural else speed_of_light.value) / self.index

    @property
    def impedance(self):
        """E divided by H in a wave, in ohms. It is about 377 in empty space."""
        return self.mu * self.speed

    def wave_number(self, frequency):
        """The complex wave number k of a wave exp(i(k z - omega t)), in 1/m.

        Parameters
        ----------
        frequency : str, Quantity or number
            The frequency, in Hz.

        Returns
        -------
        Num
            The real part is 2 pi divided by the wavelength. The imaginary part says how fast the
            wave gets weaker.

        Examples
        --------
        >>> f"{Medium(4).wave_number('1 GHz'):.6}"
        '41.9169'
        """
        w = 2 * pi() * to_si(frequency, "Hz", "the frequency", above=0)
        return sqrt(self.mu * w * (self.epsilon * w + I * self.conductivity))

    def skin_depth(self, frequency):
        """How deep a wave gets before it is 1/e as strong.

        Parameters
        ----------
        frequency : str, Quantity or number
            The frequency, in Hz.

        Returns
        -------
        Quantity
            The depth, right for good and bad conductors.

        Examples
        --------
        Radio doesn't reach submarines, unless its frequency is very low:

        >>> sea = Medium(epsilon_r=81, conductivity="4 S/m")
        >>> [f"{sea.skin_depth(f).to('cm'):.3}" for f in ("100 MHz", "3 kHz")]
        ['2.66 cm', '459 cm']
        """
        weaker = self.wave_number(frequency).imag
        if not weaker:
            raise ValueError("a wave doesn't get weaker without a conductivity")
        return Quantity(1 / weaker, "m")


# ---------------------------------------------------------------------------
# Functions of x, y, z and t with three parts
# ---------------------------------------------------------------------------

class _Parts:
    """A vector with three parts that are functions of x, y, z and t."""

    def __init__(self, parts, names):
        self.parts, self._names = tuple(parts), list(names)

    def __call__(self, *x):
        return Vector([part(*x) for part in self.parts])

    def __getitem__(self, i):
        return self.parts[i]

    def __iter__(self):
        return iter(self.parts)

    def __len__(self):
        return 3

    def __repr__(self):
        texts = []
        for part in self.parts:
            tree, _ = _trace(part)
            texts.append("<function>" if tree is None else _text(_simplify(tree), self._names)[0])
        return f"lambda {', '.join(self._names)}: Vector({', '.join(texts)})"


def _names_of(*fields):
    """The names of x, y, z and t in the first of these that has its own."""
    for f in fields:
        if isinstance(f, VectorField) and len(f) == 3:
            return list(f.names) + ["t"]
        if isinstance(f, _Parts):
            return f._names
        if _is_function(f) and not isinstance(f, (VectorField, VectorFunction)) and _arity(f) in (3, 4):
            names = list(_var_names(f))
            return names if len(names) == 4 else names + ["t" if "t" not in names else "time"]
    return NAMES


def _scalar(f, names, what="this"):
    """f, a number or a function of x, y, z and perhaps t, as a function of these four."""
    if not _is_function(f):
        value = Num(f)
        return _formula_n(_n_part(lambda *x: value, names))
    if _arity(f) not in (3, 4):
        raise ValueError(f"{what} must be a function of x, y, z, or of x, y, z, t")
    return f if _arity(f) == 4 and isinstance(f, _Formula) else _written(
        (lambda *x: f(*x[:3])) if _arity(f) == 3 else f, names)


def _written(f, names):
    return _formula_n(_n_part(f, names))


def _vector(F, names, what):
    """F as _Parts: a function that gives three numbers, a VectorField, or a constant vector."""
    if isinstance(F, _Parts):
        return F
    if isinstance(F, (Vector, VectorField, VectorFunction, list, tuple)):
        if len(F) != 3:
            raise ValueError(f"{what} needs 3 parts, not {len(F)}")
        return _Parts([_scalar(part, names, what) for part in F], names)
    if not _is_function(F):
        if Num(F) == 0:
            return _Parts([_scalar(0, names)] * 3, names)
        raise TypeError(f"{what} must be a function that gives a Vector with 3 parts")
    if _arity(F) not in (3, 4):
        raise ValueError(f"{what} must be a function of x, y, z, or of x, y, z, t")
    takes = _arity(F)

    def part(i):
        def g(*x):
            value = F(*x[:takes])
            if not isinstance(value, (Vector, list, tuple)) or len(value) != 3:
                raise TypeError(f"{what} must give a Vector with 3 parts")
            return value[i]
        return _written(g, names)
    return _Parts([part(i) for i in range(3)], names)


def _slope(f, k, names):
    """The partial derivative of f by its variable k, as a function."""
    g = partial(f, k)
    return g if isinstance(g, _Formula) else _n_part(g, names)


def _curl(F):
    d = [[_slope(F[i], j, F._names) for j in range(3)] for i in range(3)]
    return _Parts([_written(lambda *x, a=a, b=b: d[b][a](*x) - d[a][b](*x), F._names)
                   for a, b in ((1, 2), (2, 0), (0, 1))], F._names)


def _divergence(F):
    d = [_slope(F[i], i, F._names) for i in range(3)]
    return _written(lambda *x: d[0](*x) + d[1](*x) + d[2](*x), F._names)


def _by_time(F):
    return _Parts([_slope(part, 3, F._names) for part in F], F._names)


def _joined(how, *fields):
    """how(Vector, Vector, ...) of several _Parts, as _Parts."""
    names = fields[0]._names
    return _Parts([_written(lambda *x, i=i: how(*[F(*x) for F in fields])[i], names)
                   for i in range(3)], names)


def _places(where, speed):
    """Points to try a formula at."""
    if where is not None:
        return [[Num(c) for c in place] + [Num(0)] * (4 - len(place)) for place in where]
    some = [("0.31", "-0.72", "0.53", "0.44"), ("-0.83", "0.27", "0.61", "1.13"),
            ("1.37", "0.92", "-0.48", "0.71")]
    return [[Num(c) * size for c in place[:3]] + [Num(place[3]) * size / speed]
            for size in (Num(1), Num("1e-3"), Num("1e-7")) for place in some]


def _is_nothing(leftover, terms, places):
    """Is this function 0, next to the size of its terms, at every place where it has a value?"""
    tried = 0
    for x in places:
        try:
            value = leftover(*x)
            size = sum((abs(term(*x)) for term in terms), Num(0))
        except (ZeroDivisionError, OverflowError):
            continue
        tried += 1
        if abs(value) > size * Num("1e-9"):
            return False
    if not tried:
        raise ValueError("the field has no value at the places that were tried. Give others with where=")
    return True


# ---------------------------------------------------------------------------
# The field
# ---------------------------------------------------------------------------

class ElectromagneticField:
    """An electric and a magnetic field together, with Maxwell's equations to use on them.

    Parameters
    ----------
    E, B : function, VectorField, Vector or 0
        The electric field in V/m and the magnetic field in T. Each is a function of x, y, z, or of
        x, y, z, t, that gives a Vector with 3 parts.
    medium : Medium, optional
        What the fields are in. Without it that is empty space.

    Raises
    ------
    ValueError
        If a field doesn't have 3 parts or takes other variables.
    TypeError
        If a field isn't a function or a vector.

    See Also
    --------
    solve_maxwell : How a field goes on from its start.
    field_of_charges, field_of_wire, field_of_dipole, field_of_moving_charge : Fields of sources.
    plane_wave, Waveguide : Fields of waves.
    Medium : Glass, metals, and units where c is 1.

    Notes
    -----
    Everything is in SI units without writing them: meters, seconds, V/m, T, C/m^3, A/m^2. .at gives
    numbers with units. ``medium=Medium.natural()`` makes c, epsilon_0 and mu_0 equal to 1.

    .E and .B are the fields, .medium what they are in. .potentials is (V, A) if the field was made
    from them, or None. Fields can be added and multiplied by numbers.

    In a medium, charges and currents are the free ones, and the current of the conductivity is one
    of them.

    Examples
    --------
    A wave of light, in units where c is 1. It needs no charges and no currents:

    >>> light = ElectromagneticField(lambda x, y, z, t: Vector(0, cos(x - t), 0),
    ...                              lambda x, y, z, t: Vector(0, 0, cos(x - t)), Medium.natural())
    >>> light.obeys_maxwell()
    True
    >>> light.poynting()
    lambda x, y, z, t: Vector(cos(x - t)**2, 0, 0)

    If only the electric field is there, Maxwell's equations don't agree, and say where:

    >>> wrong = ElectromagneticField(light.E, 0, Medium.natural())
    >>> wrong.maxwell()["faraday"]
    lambda x, y, z, t: Vector(0, 0, -sin(x - t))

    The charge that makes a field:

    >>> ElectromagneticField(lambda x, y, z: Vector(x**3, 0, 0), 0, Medium.natural()).charge_density()
    lambda x, y, z, t: 3*x**2
    """

    def __init__(self, E, B=0, medium=None):
        self.medium = _medium(medium)
        names = _names_of(E, B)
        self.E, self.B = _vector(E, names, "E"), _vector(B, names, "B")
        self.potentials = None

    @staticmethod
    def from_potentials(V, A=0, medium=None):
        """The field of a voltage V and a vector potential A.

        Parameters
        ----------
        V : function or number
            The electric potential in V, a function of x, y, z, or of x, y, z, t.
        A : function, VectorField, Vector or 0
            The vector potential in T m, with 3 parts.
        medium : Medium, optional
            What the fields are in.

        Returns
        -------
        ElectromagneticField
            E is -gradient(V) - dA/dt, and B is curl(A). Two of Maxwell's equations are then always
            right.

        Examples
        --------
        >>> f = ElectromagneticField.from_potentials(lambda x, y, z: x*y, lambda x, y, z: Vector(-y, x, 0))
        >>> f.E
        lambda x, y, z, t: Vector(-y, -x, 0)
        >>> f.B
        lambda x, y, z, t: Vector(0, 0, 2)
        """
        names = _names_of(A) if _names_of(A) is not NAMES or not _is_function(V) else None
        if names is None:
            names = list(_var_names(V))
            names = names if len(names) == 4 else names + ["t"]
        V, A = _scalar(V, names, "V"), _vector(A, names, "A")
        dV = [_slope(V, k, names) for k in range(3)]
        dA = _by_time(A)
        E = _Parts([_written(lambda *x, k=k: -dV[k](*x) - dA[k](*x), names) for k in range(3)], names)
        field = ElectromagneticField(E, _curl(A), medium)
        field.potentials = V, A
        return field

    def __repr__(self):
        return f"<electromagnetic field: E = {self.E}, B = {self.B}>"

    def at(self, place, time=0):
        """Both fields at one place and time, with units.

        Parameters
        ----------
        place : list or Quantity
            Where, with 3 parts. Plain numbers are in m.
        time : str, Quantity or number, optional
            When. A plain number is in s.

        Returns
        -------
        tuple of Quantity
            E in V/m and B in T, each with a Vector as its value.

        Examples
        --------
        >>> E, B = field_of_charges([("1 nC", [0, 0, 0])]).at(["10 cm", 0, 0])
        >>> f"{abs(E):.4}"
        '898.8 V/m'
        """
        x = [*to_si_vector(place, "m", "the place"), to_si(time, "s", "the time")]
        return Quantity(self.E(*x), "V/m"), Quantity(self.B(*x), "T")

    # ---- adding ----

    def __add__(self, other):
        if not isinstance(other, ElectromagneticField):
            return NotImplemented
        if repr(self.medium) != repr(other.medium):
            raise ValueError("these fields are in different mediums")
        return ElectromagneticField(_joined(lambda a, b: a + b, self.E, other.E),
                                    _joined(lambda a, b: a + b, self.B, other.B), self.medium)

    def __mul__(self, k):
        k = Num(k)
        return ElectromagneticField(_joined(lambda a: a * k, self.E),
                                    _joined(lambda a: a * k, self.B), self.medium)

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -other if isinstance(other, ElectromagneticField) else NotImplemented

    # ---- Maxwell's equations ----

    def maxwell(self, charge=0, current=0):
        """What is left of each of Maxwell's equations, left side minus right side.

        Parameters
        ----------
        charge : function or number, optional
            The charge for each volume, in C/m^3.
        current : function, VectorField, Vector or 0, optional
            The current through each area, in A/m^2.

        Returns
        -------
        dict
            ``"gauss"``: divergence(E) - charge/epsilon. ``"no poles"``: divergence(B).
            ``"faraday"``: curl(E) + dB/dt. ``"ampere"``: curl(B) - mu*(current + epsilon*dE/dt).
            An equation holds where its function is 0.

        Examples
        --------
        >>> f = ElectromagneticField(lambda x, y, z, t: Vector(0, 0, x*t), 0, Medium.natural())
        >>> for name, left in f.maxwell().items():
        ...     print(name, left)
        gauss lambda x, y, z, t: 0
        no poles lambda x, y, z, t: 0
        faraday lambda x, y, z, t: Vector(0, -t, 0)
        ampere lambda x, y, z, t: Vector(0, 0, -x)
        """
        m, names = self.medium, self.E._names
        charge, current = _scalar(charge, names, "the charge"), _vector(current, names, "the current")
        div_E = _divergence(self.E)
        return {"gauss": _written(lambda *x: div_E(*x) - charge(*x) / m.epsilon, names),
                "no poles": _divergence(self.B),
                "faraday": _joined(lambda a, b: a + b, _curl(self.E), _by_time(self.B)),
                "ampere": _joined(lambda a, b, j: a - m.mu * m.epsilon * b - m.mu * j,
                                  _curl(self.B), _by_time(self.E), current)}

    def obeys_maxwell(self, charge=0, current=0, where=None):
        """Do these fields, with these charges and currents, obey all four of Maxwell's equations?

        Parameters
        ----------
        charge : function or number, optional
            The charge for each volume, in C/m^3.
        current : function, VectorField, Vector or 0, optional
            The current through each area, in A/m^2.
        where : list, optional
            The places to try, each as [x, y, z] or [x, y, z, t]. Without it there are 9 of them,
            from 1e-7 to 1 m away from the middle.

        Returns
        -------
        bool
            True if all four hold to 9 digits at every place that was tried. This isn't a proof.

        Examples
        --------
        >>> E = lambda x, y, z: Vector(x, y, z)
        >>> ball = ElectromagneticField(E, 0, Medium.natural())
        >>> ball.obeys_maxwell(), ball.obeys_maxwell(charge=3)
        (False, True)
        """
        m, names = self.medium, self.E._names
        left = self.maxwell(charge, current)
        charge, current = _scalar(charge, names), _vector(current, names, "the current")
        slopes_E, slopes_B = ([_slope(part, k, names) for part in F for k in range(3)]
                              for F in (self.E, self.B))
        dE = [_n_part(lambda *x, g=g: m.mu * m.epsilon * g(*x), names) for g in _by_time(self.E)]
        sources = [_n_part(lambda *x, g=g: m.mu * g(*x), names) for g in current]
        terms = {"gauss": slopes_E + [_n_part(lambda *x: charge(*x) / m.epsilon, names)],
                 "no poles": slopes_B, "faraday": slopes_E + list(_by_time(self.B)),
                 "ampere": slopes_B + dE + sources}
        places = _places(where, m.speed)
        return all(_is_nothing(part, terms[name], places) for name, f in left.items()
                   for part in (f if isinstance(f, _Parts) else [f]))

    def charge_density(self):
        """The charge for each volume that this electric field needs, by Gauss's law.

        Returns
        -------
        function
            epsilon*divergence(E) in C/m^3, a function of x, y, z, t.
        """
        div, epsilon = _divergence(self.E), self.medium.epsilon
        return _written(lambda *x: epsilon * div(*x), self.E._names)

    def current_density(self):
        """The current through each area that these fields need, by Ampere's law.

        Returns
        -------
        function
            curl(B)/mu - epsilon*dE/dt in A/m^2, a function of x, y, z, t with 3 parts.

        Examples
        --------
        >>> f = ElectromagneticField(0, lambda x, y, z: Vector(-y, x, 0), Medium.natural())
        >>> f.current_density()
        lambda x, y, z, t: Vector(0, 0, 2)
        """
        m = self.medium
        return _joined(lambda a, b: a / m.mu - m.epsilon * b, _curl(self.B), _by_time(self.E))

    def charge_inside(self, center, radius, time=0, precision=10):
        """The charge in a ball, from the flux out of it: Gauss's law with an integral.

        Parameters
        ----------
        center : list or Quantity
            The middle of the ball, in m.
        radius : str, Quantity or number
            Its radius, in m.
        time : str, Quantity or number, optional
            When, in s.
        precision : int, optional
            How many digits to work out.

        Returns
        -------
        Quantity
            The charge, in C.

        Examples
        --------
        >>> two = field_of_charges([("3 nC", [0, 0, 0]), ("5 nC", [2, 0, 0])])
        >>> two.charge_inside([0, 0, 0], "1 m").to("nC")
        Quantity('3 nC')
        """
        a, r = to_si_vector(center, "m", "the center"), to_si(radius, "m", "the radius", above=0)
        t = to_si(time, "s", "the time")

        def pieces(n):
            return [weight * dot(self.E(*(a + r * normal), t), normal) for normal, weight in _sphere(n)]
        size = sum(map(abs, pieces(8)))
        through = settled(lambda n: [sum(pieces(n))], precision + 1, most=100, size=size)[0]
        area = 4 * pi() * r * r * self.medium.epsilon
        return Quantity(_round_to(area * through, area * size, precision), "C")

    def current_through(self, loop, start=None, end=None, time=0, precision=10):
        """The current through a loop, from the magnetic field along it: Ampere's law with an integral.

        Parameters
        ----------
        loop : VectorFunction or list of points
            The closed loop, as line_integral takes it.
        start, end : number, optional
            Where t starts and ends, for a vector function.
        time : str, Quantity or number, optional
            When, in s.
        precision : int, optional
            How many digits to work out.

        Returns
        -------
        Quantity
            The current in A, where a changing electric field counts as a current too. It is
            positive if it goes the way your right thumb points, with the fingers along the loop.

        Examples
        --------
        >>> wire = field_of_wire([(0, 0, -1000), (0, 0, 1000)], current="2 A")
        >>> f"{wire.current_through(Vector(cos, sin, 0), 0, 2*pi()):.4}"
        '2 A'
        """
        t = to_si(time, "s", "the time")
        B = VectorField(*[_n_part(lambda x, y, z, g=g: g(x, y, z, t), self.B._names[:3]) for g in self.B])
        return Quantity(line_integral(B, loop, start, end, precision) / self.medium.mu, "A")

    # ---- energy and force ----

    def energy_density(self):
        """The energy of the fields for each volume.

        Returns
        -------
        function
            epsilon*E**2/2 + B**2/(2*mu) in J/m^3, a function of x, y, z, t.

        Examples
        --------
        >>> ElectromagneticField(lambda x, y, z: Vector(x, 0, 0), [0, 0, 2], Medium.natural()).energy_density()
        lambda x, y, z, t: x**2/2 + 2
        """
        m = self.medium
        return _written(lambda *x: m.epsilon * dot(self.E(*x), self.E(*x)) / 2
                        + dot(self.B(*x), self.B(*x)) / (2 * m.mu), self.E._names)

    def poynting(self):
        """The Poynting vector: how much power flows through each area, and where to.

        Returns
        -------
        function
            cross(E, B)/mu in W/m^2, a function of x, y, z, t with 3 parts.
        """
        return _joined(lambda E, B: cross(E, B) / self.medium.mu, self.E, self.B)

    def stress_tensor(self, place, time=0):
        """Maxwell's stress tensor at a place: the pull and push of the fields.

        Parameters
        ----------
        place : list or Quantity
            Where, in m.
        time : str, Quantity or number, optional
            When, in s.

        Returns
        -------
        Matrix
            3 by 3, in Pa. Times a normal it is the force on each area.

        Examples
        --------
        Field lines pull along themselves, and push to the sides:

        >>> ElectromagneticField([2, 0, 0], 0, Medium.natural()).stress_tensor([0, 0, 0])
        Matrix([[2,  0,  0],
                [0, -2,  0],
                [0,  0, -2]])
        """
        x, m = [*to_si_vector(place, "m", "the place"), to_si(time, "s", "the time")], self.medium
        E, B, u = self.E(*x), self.B(*x), self.energy_density()(*x)
        return Matrix([[m.epsilon * E[i] * E[j] + B[i] * B[j] / m.mu - (u if i == j else 0)
                        for j in range(3)] for i in range(3)])

    def force(self, charge, velocity, place, time=0):
        """The Lorentz force on a charge: q*(E + v x B).

        Parameters
        ----------
        charge : str, Quantity, PhysicalConstant or number
            The charge, in C.
        velocity : list or Quantity
            Its velocity, in m/s.
        place : list or Quantity
            Where it is, in m.
        time : str, Quantity or number, optional
            When, in s.

        Returns
        -------
        Quantity
            The force as a vector, in N.

        Examples
        --------
        >>> ElectromagneticField(0, [0, 0, 1]).force("2 C", [3, 0, 0], [0, 0, 0])
        Quantity(Vector(0, -6, 0), 'N')
        """
        x = [*to_si_vector(place, "m", "the place"), to_si(time, "s", "the time")]
        q, v = to_si(charge, "C", "the charge"), to_si_vector(velocity, "m/s", "the velocity")
        return Quantity(q * (self.E(*x) + cross(v, self.B(*x))), "N")

    def motion(self, charge, mass, place, velocity, relativistic=False, precision=12):
        """How a charge moves in this field.

        Parameters
        ----------
        charge : str, Quantity, PhysicalConstant or number
            The charge, in C.
        mass : str, Quantity, PhysicalConstant or number
            Its mass, in kg.
        place, velocity : list or Quantity
            Where it is at time 0, in m, and its velocity there, in m/s.
        relativistic : bool, optional
            True for speeds near that of light.
        precision : int, optional
            How many digits you want.

        Returns
        -------
        function
            Gives the place in m, as a Vector, at a time in s. The field that the charge makes
            itself isn't in it.

        Examples
        --------
        An electron goes around in a circle. After half a turn it is one diameter away:

        >>> magnet = ElectromagneticField(0, [0, 0, "0.001"])
        >>> path = magnet.motion(-elementary_charge.value, electron_mass, [0, 0, 0], ["1e6 m/s", 0, 0])
        >>> half = pi() * electron_mass.value / (elementary_charge.value * Num("0.001"))
        >>> f"{Quantity(path(half)[1], 'm').to('mm'):.4}"
        '11.37 mm'
        """
        q, m = to_si(charge, "C", "the charge"), to_si(mass, "kg", "the mass", above=0)
        r, v = to_si_vector(place, "m", "the place"), to_si_vector(velocity, "m/s", "the velocity")
        c = self.medium.speed * self.medium.index
        if relativistic and abs(v) >= c:
            raise ValueError("nothing is as fast as light")
        if relativistic:
            v = v / sqrt(1 - dot(v, v) / c ** 2)              # momentum divided by the mass

        # Lengths and times are measured by how the motion starts, so that all numbers are about 1.
        push = abs(self.E(*r, Num(0)) + cross(v, self.B(*r, Num(0)))) * abs(q / m)
        fast = abs(v) or sqrt(push) or Num(1)
        long = fast / push if push else Num(1)
        size = fast * long

        def change(s, x, y, z, a, b, w):
            u = Vector(a, b, w) * fast
            real = u / sqrt(1 + dot(u, u) / c ** 2) if relativistic else u
            x = [r[0] + x * size, r[1] + y * size, r[2] + z * size, s * long]
            push = (self.E(*x) + cross(real, self.B(*x))) * (q / m)
            return Vector([*(real / fast), *(push * (long / fast))])
        found = solve_ode(change, 0, [0, 0, 0, *(v / fast)], precision=precision)

        def path(t):
            moved = Vector(list(found(to_si(t, "s", "the time") / long))[:3]) * size
            return Vector([a if not b else a + b for a, b in zip(r, moved)])
        return path

    # ---- relativity ----

    def seen_from(self, velocity):
        """The fields as someone sees them who moves.

        Parameters
        ----------
        velocity : list or Quantity
            How fast they move, in m/s. The field must be in empty space.

        Returns
        -------
        ElectromagneticField
            The fields in their coordinates, which are the same as the old ones at x = y = z = t = 0.

        Raises
        ------
        ValueError
            If the speed isn't below that of light, or the field is in a medium.

        Examples
        --------
        Who moves past a magnet sees an electric field:

        >>> magnet = ElectromagneticField(0, [0, 0, 1], Medium.natural())
        >>> magnet.seen_from(["0.6", 0, 0]).E
        lambda x, y, z, t: Vector(0, -0.75, 0)
        """
        if self.medium.index != 1 or self.medium.conductivity:
            raise ValueError("this works only for fields in empty space")
        v, c = to_si_vector(velocity, "m/s", "the velocity"), self.medium.speed
        speed2 = dot(v, v)
        if speed2 >= c * c:
            raise ValueError("nothing is as fast as light")
        if not speed2:
            return self
        g = 1 / sqrt(1 - speed2 / c ** 2)

        def back(x):
            """Their place and time in the old coordinates."""
            r, t = Vector(x[:3]), x[3]
            along = dot(r, v)
            r = r + v * ((g - 1) * along / speed2 + g * t)
            return [*r, g * (t + along / c ** 2)]

        def turned(F, G, sign):
            """gamma*(F + sign*v x G) without the part along v, which stays."""
            def f(*x):
                old = back(x)
                a, b = F(*old), G(*old)
                return g * (a + sign * cross(v, b)) - v * ((g - 1) * dot(a, v) / speed2)
            return _Parts([_written(lambda *x, i=i: f(*x)[i], F._names) for i in range(3)], F._names)
        return ElectromagneticField(turned(self.E, self.B, 1),
                                    turned(self.B, self.E, -1 / c ** 2), self.medium)

    def invariants(self):
        """The two numbers that everybody agrees on, however they move.

        Returns
        -------
        tuple of function
            E**2 - c**2 B**2 and dot(E, B), functions of x, y, z, t. Both are 0 for light.

        Examples
        --------
        >>> plane_wave([1, 0, 0], [0, 1, 0], wavelength=1, medium=Medium.natural()).invariants()
        (lambda x, y, z, t: 0, lambda x, y, z, t: 0)
        """
        c2 = self.medium.speed ** 2
        return (_written(lambda *x: dot(self.E(*x), self.E(*x)) - c2 * dot(self.B(*x), self.B(*x)),
                         self.E._names),
                _written(lambda *x: dot(self.E(*x), self.B(*x)), self.E._names))


def _medium(medium):
    if medium is None:
        return Medium()
    if not isinstance(medium, Medium):
        raise TypeError("the medium must be a Medium, like Medium(epsilon_r=2)")
    return medium


def _sphere(n):
    """Points on the unit sphere with weights that add up to 1, exact for polynomials."""
    rows = []
    for u, w in _gauss_nodes(n, Num.precision):
        rows += [(u, w)] if not u else [(u, w), (-u, w)]
    turns = [(cos(2 * pi() * k / (2 * n)), sin(2 * pi() * k / (2 * n))) for k in range(2 * n)]
    return [(Vector(sqrt(1 - u * u) * a, sqrt(1 - u * u) * b, u), w / (4 * n))
            for u, w in rows for a, b in turns]


# ---------------------------------------------------------------------------
# Solving Maxwell's equations in time
#
# Without charges and currents both fields obey the wave equation. If the
# Laplacian only multiplies a field by a number, or turns it to 0 after a few
# times, the answer is a formula. Otherwise Kirchhoff's formula gives the
# field at a place from the start on a sphere around it with the radius c*t.
# ---------------------------------------------------------------------------

def _laplacian(F):
    parts = []
    for f in F:
        second = [_slope(_slope(f, k, F._names), k, F._names) for k in range(3)]
        parts.append(_written(lambda *x, s=second: s[0](*x) + s[1](*x) + s[2](*x), F._names))
    return _Parts(parts, F._names)


def _is_zero_field(F, places):
    one = _n_part(lambda *x: Num(1), F._names)
    return all(_is_nothing(part, [one], places) for part in F)


def _factor(F, G, places):
    """The number k with G = k*F, or None."""
    for x in places:
        a, b = F(*x), G(*x)
        i = max(range(3), key=lambda i: abs(a[i]))
        if abs(a[i]) > Num("1e-6"):
            k = b[i] / a[i]
            rest = _joined(lambda a, b: b - k * a, F, G)
            return k if all(_is_nothing(part, list(F) + list(G), places) for part in rest) else None
    return None


def _in_time(F, G, speed, places):
    """The solution of the wave equation that starts as F with the rate of change G, as a formula,
    or None."""
    if not all(isinstance(part, _Formula) for H in (F, G) for part in H):
        return None
    terms, now = [], (F, G)
    for k in range(5):
        if all(_is_zero_field(H, places) for H in now):
            terms = terms or [now]

            def series(*x):
                t, total, size = x[3], Vector(0, 0, 0), Num(1)
                for n, (a, b) in enumerate(terms):
                    total = total + a(*x) * size + b(*x) * (size * t / (2 * n + 1))
                    size = size * (speed * t) ** 2 / ((2 * n + 1) * (2 * n + 2))
                return total
            return series
        terms.append(now)
        now = tuple(_laplacian(H) for H in now)
        if not all(isinstance(part, _Formula) for H in now for part in H):
            return None
        if k == 0:
            factors = [_factor(H, L, places) for H, L in zip((F, G), now) if not _is_zero_field(H, places)]
            if factors and factors[0] is not None and factors[0] < 0 and all(
                    k is not None and abs(k - factors[0]) <= abs(k) * Num("1e-30") for k in factors):
                w = speed * sqrt(-_tidy(factors[0]))
                return lambda *x: F(*x) * cos(w * x[3]) + G(*x) * (sin(w * x[3]) / w)
    return None


def _tidy(x):
    """x without the last digits, where rounding can be."""
    return Num(format(x, f".{Num.precision - 8}"))


def _by_spheres(F, G, speed, digits):
    """The same with numbers, by Kirchhoff's formula."""
    slopes = [[_slope(f, k, F._names) for k in range(3)] for f in F]

    def field(*x):
        r, t = Vector(x[:3]), x[3]
        far = speed * t

        def mean(n):
            total = Vector(0, 0, 0)
            for normal, weight in _sphere(n):
                place = [*(r + normal * far), 0]
                outward = Vector([sum(slopes[i][k](*place) * normal[k] for k in range(3)) for i in range(3)])
                total = total + (F(*place) + outward * far + G(*place) * t) * weight
            return list(total)
        plain, now = Vector([_primal(a) for a in r]), _primal(t)
        size = Num(0)
        for normal, weight in _sphere(6):
            place = [*(plain + normal * (speed * now)), Num(0)]
            size += weight * (abs(F(*place)) + abs(G(*place) * now))
        return Vector(settled(mean, digits, 6, 80, size))
    return field


def solve_maxwell(E, B=0, medium=None, precision=8):
    """Solve Maxwell's equations without charges and currents, from the fields at time 0.

    Parameters
    ----------
    E, B : function, VectorField, Vector or 0
        The fields at the start, in V/m and T: functions of x, y, z that give a Vector with 3 parts.
    medium : Medium, optional
        What the fields are in, without a conductivity. Without it that is empty space.
    precision : int, optional
        How many digits you want, where there is no formula.

    Returns
    -------
    ElectromagneticField
        The fields at every place and time, before and after 0. They are formulas where the start is
        a standing wave of one color or a polynomial, and otherwise worked out when you call them.

    Raises
    ------
    ValueError
        If a field starts or ends somewhere at the start, because that needs a charge, or if the
        medium conducts.

    See Also
    --------
    ElectromagneticField : What you can do with the answer.
    simulate_light : A pulse of light that meets glass, water or metal.
    field_of_moving_charge, field_of_dipole : Fields that have sources.

    Notes
    -----
    Every part of the fields obeys the wave equation. For that, Kirchhoff's formula gives the field
    at a place and a time t from the start on the sphere around the place with the radius c*t.

    Examples
    --------
    In units where c is 1:

    >>> start = lambda x, y, z: Vector(0, sin(x), 0)
    >>> solve_maxwell(start, 0, Medium.natural())
    <electromagnetic field: E = lambda x, y, z, t: Vector(0, sin(x)*cos(t), 0), B = lambda x, y, z, t: Vector(0, 0, -cos(x)*sin(t))>

    A ring of electric field, which spreads:

    >>> ring = lambda x, y, z: Vector(-y, x, 0) * exp(-x**2 - y**2 - z**2)
    >>> light = solve_maxwell(ring, 0, Medium.natural())
    >>> light.E(1, 0, 0, 0)[1], light.E(1, 0, 0, 1)[1]
    (Num('0.36787944'), Num('-0.20878981'))
    """
    m = _medium(medium)
    if m.conductivity:
        raise ValueError("solve_maxwell needs a medium that doesn't conduct. simulate_light can do that")
    field = ElectromagneticField(E, B, m)
    names = field.E._names
    if any(_arity(F) == 4 for F in (E, B) if _is_function(F) and not isinstance(
            F, (VectorField, VectorFunction))):
        start = [_Parts([_written(lambda *x, g=g: g(*x[:3], Num(0)), names) for g in F], names)
                 for F in (field.E, field.B)]
        field = ElectromagneticField(*start, m)
    E, B, places = field.E, field.B, _places(None, m.speed)
    for F, name in ((E, "E"), (B, "B")):
        slopes = [_slope(part, k, names) for part in F for k in range(3)]
        if not _is_nothing(_divergence(F), slopes, places):
            raise ValueError(f"the divergence of {name} isn't 0 at the start, so there " + (
                "are charges" if name == "E" else "would be magnetic poles"))
    c2 = m.speed ** 2
    rates = _joined(lambda a: a * c2, _curl(B)), _joined(lambda a: -a, _curl(E))
    found = []
    for F, G in zip((E, B), rates):
        f = _in_time(F, G, m.speed, places)
        found.append(_vector(_n_part(f, names), names, "the answer") if f else _Rounded(
            _by_spheres(F, G, m.speed, precision + 1), names, precision))
    return ElectromagneticField(*found, m)


class _Rounded(_Parts):
    """Three parts that are worked out together by numbers, and rounded if precision is given."""

    def __init__(self, f, names, precision=None):
        super().__init__([_n_part(lambda *x, i=i: self(*x)[i], names) for i in range(3)], names)
        self._f, self._digits, self._last = f, precision, (None, None)

    def __call__(self, *x):
        if self._last[0] is None or len(x) != len(self._last[0]) or any(
                a is not b for a, b in zip(x, self._last[0])):
            self._last = x, self._f(*[Num(v) if isinstance(v, (int, float, str)) else v for v in x])
        value = self._last[1]
        if self._digits is None or not all(isinstance(part, Num) for part in value):
            return value                                   # or inside a derivative
        size = max(abs(part) for part in value)
        return Vector([_round_to(part, size, self._digits) for part in value])

    def __repr__(self):
        return f"<function of {', '.join(self._names)}>"


def flux(F, surface, u, v, precision=10):
    """How much of a field goes through a surface.

    Parameters
    ----------
    F : function or VectorField
        The field, a function of x, y, z that gives a Vector with 3 parts.
    surface : function
        The surface: a function of u and v that gives a point [x, y, z].
    u, v : tuple
        From where to where u and v go. The limits of v can be functions of u.
    precision : int, optional
        How many digits to work out.

    Returns
    -------
    Num
        The integral of F . dA. The side where cross(d/du, d/dv) points counts as positive.

    Raises
    ------
    ArithmeticError
        If the integral can't be worked out.

    See Also
    --------
    line_integral : Along a path.
    divergence : The flux out of a small box, divided by its volume.
    ElectromagneticField.charge_inside : The flux out of a ball, as a charge.

    Examples
    --------
    Through the upper half of a sphere:

    >>> half = lambda u, v: [sin(u)*cos(v), sin(u)*sin(v), cos(u)]
    >>> flux(lambda x, y, z: Vector(0, 0, 1), half, (0, pi()/2), (0, 2*pi()))
    Num('3.141592654')
    """
    F = _vector(F, _names_of(F), "the field")
    parts = [_written(lambda a, b, i=i: surface(a, b)[i], ["u", "v"]) for i in range(3)]
    by = [[partial(part, k) for part in parts] for k in (0, 1)]

    def through(a, b):
        normal = cross(*[Vector([slope(a, b) for slope in slopes]) for slopes in by])
        return dot(F(*[part(a, b) for part in parts], Num(0)), normal)
    return integral([u[0], v[0]], [u[1], v[1]], through, n=2, precision=precision)


# ---------------------------------------------------------------------------
# Maxwell's equations in the list of equations
# ---------------------------------------------------------------------------

def _worked_out(name, given):
    """What a law of Maxwell says about the fields that are given, or None."""
    def field(E=0, B=0):
        return ElectromagneticField(E, B)
    what = set(given)
    if name == "maxwell_gauss_law" and what == {"E"}:
        return field(**given).charge_density()
    if name == "maxwell_gauss_law_for_magnetism" and what == {"B"}:
        return field(**given).maxwell()["no poles"]
    if name == "maxwell_faraday_law" and what == {"E"}:
        return _joined(lambda a: -a, _curl(field(**given).E))
    if name == "maxwell_ampere_law" and "B" in what and what <= {"E", "B"}:
        return field(**given).current_density()
    return None


for _name in ("maxwell_gauss_law", "maxwell_gauss_law_for_magnetism", "maxwell_faraday_law",
              "maxwell_ampere_law"):
    _ALL[_name]._work_out = _worked_out
del _name
