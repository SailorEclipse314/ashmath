"""Magnetohydrodynamics: waves, flows of liquid metal, plasmas held by magnetic fields, and stellar winds."""

from ..core import float_functions as floats
from ..constants.physical import (
    boltzmann_constant, gravitational_constant, proton_mass, vacuum_permeability)
from ..core.functions import atan, cos, cosh, exp, ln, pi, sin, sinh, sqrt
from ..core.matrix import solve
from ..core.num import Num
from ..core.precision import _log10_size
from ..core.vector import Vector
from ..special.lambert_agm import lambertw
from ..calculus.derivatives import partial
from .electromagnetism import _curl, _divergence, _names_of, _Parts, _scalar, _slope, _vector, _written
from .given_exactly import angle, exact, in_unit, positive
from .plasmas import _quantity
from .quantities import Quantity

__all__ = ["MagnetizedFluid", "mhd_residual", "HartmannFlow", "ScrewPinch", "grad_shafranov_residual",
           "TokamakEquilibrium", "ParkerWind"]


class MagnetizedFluid:
    """A fluid that conducts perfectly, in a magnetic field: its waves and pressures.

    Parameters
    ----------
    density : str, Quantity or number
        The density. A plain number is in kg/m^3.
    pressure : str, Quantity or number
        The pressure. A plain number is in Pa.
    field : str, Quantity or number
        The strength of the magnetic field. A plain number is in T.
    gamma : number, optional
        The heat capacity ratio.

    Raises
    ------
    ValueError
        If something isn't above 0, gamma isn't above 1, or a unit doesn't fit.

    See Also
    --------
    Plasma : Has the density and the pressure of a plasma.
    mhd_residual : The equations of motion.
    physics_equations : Has the topics "magnetohydrodynamics", "mhd waves" and "mhd in nature and machines".

    Notes
    -----
    There are three waves: the Alfven wave, which only bends the field lines, and a fast and a slow wave,
    which also squeeze the fluid.

    Examples
    --------
    The corona of the Sun:

    >>> corona = MagnetizedFluid("1.7e-12 kg/m^3", "0.03 Pa", "1 mT")
    >>> f"{corona.alfven_speed.to('km/s'):.4}, {corona.sound_speed.to('km/s'):.4}, {corona.beta:.3}"
    '684.2 km/s, 171.5 km/s, 0.0754'
    >>> f"{corona.fast_speed(90).to('km/s'):.4}"
    '705.3 km/s'
    """

    def __init__(self, density, pressure, field, gamma=Num(5)/3):
        self._rho = positive(density, "kg/m^3", "the density")
        self._p = positive(pressure, "Pa", "the pressure")
        self._B = positive(field, "T", "the field")
        self.gamma = Num(gamma)
        if not self.gamma > 1:
            raise ValueError("gamma must be above 1")

    def __repr__(self):
        return f"<MagnetizedFluid: rho = {self._rho:.4} kg/m^3, p = {self._p:.4} Pa, B = {self._B:.4} T>"

    @_quantity("m/s")
    def alfven_speed(self):
        """The speed of the Alfven wave along the field."""
        return self._B/sqrt(vacuum_permeability.value*self._rho)

    @_quantity("m/s")
    def sound_speed(self):
        """The speed of sound without the field."""
        return sqrt(self.gamma*self._p/self._rho)

    @_quantity("Pa")
    def magnetic_pressure(self):
        """The pressure of the field."""
        return self._B**2/(2*vacuum_permeability.value)

    @_quantity("Pa")
    def total_pressure(self):
        """The pressure of the fluid and the field together, which is the same on both sides of an edge."""
        return self._p + self.magnetic_pressure.value

    @property
    @exact
    def beta(self):
        """The pressure of the fluid divided by that of the field."""
        return self._p/self.magnetic_pressure.value

    @exact
    def alfven_wave_speed(self, direction=0):
        """How fast the Alfven wave goes in this direction.

        Parameters
        ----------
        direction : number or str, optional
            The angle between the wave and the field, in degrees.

        Returns
        -------
        Quantity
            The speed of its crests. Its energy always goes along the field.

        Examples
        --------
        >>> f"{MagnetizedFluid(1000, 1e5, 1).alfven_wave_speed(60):.4}"
        '14.1 m/s'
        """
        return Quantity(self.alfven_speed.value*abs(cos(angle(direction))), "m/s")

    def _squeezing(self, direction):
        sound, bend = self.sound_speed.value**2, self.alfven_speed.value**2
        half = (sound + bend)/2
        fast = half + sqrt((sound - bend)**2/4 + sound*bend*sin(angle(direction))**2)
        return fast, sound*bend*cos(angle(direction))**2/fast

    @exact
    def fast_speed(self, direction=0):
        """How fast the fast wave goes in this direction.

        Parameters
        ----------
        direction : number or str, optional
            The angle between the wave and the field, in degrees.

        Returns
        -------
        Quantity
            The speed.

        Examples
        --------
        >>> f"{MagnetizedFluid(1, 1e5, 1).fast_speed(45):.5}"
        '942.2 m/s'
        """
        return Quantity(sqrt(self._squeezing(direction)[0]), "m/s")

    @exact
    def slow_speed(self, direction=0):
        """How fast the slow wave goes in this direction. Across the field it stands still.

        Parameters
        ----------
        direction : number or str, optional
            The angle between the wave and the field, in degrees.

        Returns
        -------
        Quantity
            The speed.

        Examples
        --------
        >>> f"{MagnetizedFluid(1, 1e5, 1).slow_speed(45):.5}"
        '273.31 m/s'
        """
        return Quantity(sqrt(self._squeezing(direction)[1]), "m/s")


def mhd_residual(velocity, field, pressure, density=1, viscosity=0, resistivity=0, force=None, mu_0=1):
    """What is left of the equations of magnetohydrodynamics. If all of it is 0, this can happen in nature.

    Parameters
    ----------
    velocity, field : function, VectorField, list or 0
        The velocity and the magnetic field: functions of x, y, z or x, y, z, t that give a list of three.
    pressure : function or number
        The pressure, a function of the same variables.
    density : number, optional
        The density, which is the same everywhere.
    viscosity : number, optional
        The dynamic viscosity.
    resistivity : number, optional
        The resistivity of the fluid, 1/sigma. 0 is a perfect conductor.
    force : function or list, optional
        Other forces for each volume, such as [0, 0, -rho*g].
    mu_0 : number, optional
        The magnetic constant. It is 1 here, so give vacuum_permeability.value for a field in T.

    Returns
    -------
    dict
        "momentum" and "field" are lists of three functions, and "flow out" and "field out" are the
        divergences of the velocity and the magnetic field, one function each.

    Raises
    ------
    TypeError
        If something isn't a function that gives three numbers.
    ValueError
        If the variables don't fit together.

    See Also
    --------
    navier_stokes_residual : The same without a magnetic field.
    MagnetizedFluid : The waves of these equations.

    Notes
    -----
    "momentum" is rho*Dv/Dt + gradient(p) - curl(B) x B/mu_0 - viscosity*laplacian(v) - force, and "field"
    is dB/dt - curl(v x B - resistivity*curl(B)/mu_0). The fluid keeps its density.

    Examples
    --------
    An Alfven wave of any size, which is an exact solution:

    >>> wave = lambda x, y, z, t: [cos(z - t), sin(z - t), 0]
    >>> v = lambda x, y, z, t: [-cos(z - t), -sin(z - t), 0]
    >>> B = lambda x, y, z, t: [cos(z - t), sin(z - t), 1]
    >>> left = mhd_residual(v, B, 0)
    >>> all(abs(f(1, 2, 3, "0.4")) < 1e-45 for f in left["momentum"] + left["field"])
    True

    A field that a flow stretches doesn't stay the same:

    >>> mhd_residual(lambda x, y, z: [x, -y, 0], lambda x, y, z: [1, 0, 0], 0)["field"][0]
    lambda x, y, z, t: -1
    """
    names = _names_of(velocity, field, pressure, *([] if force is None else [force]))
    v, B = _vector(velocity, names, "the velocity"), _vector(field, names, "the field")
    p = _scalar(pressure, names, "the pressure")
    F = _vector([0, 0, 0] if force is None else force, names, "the force")
    density, viscosity, resistivity, mu = (Num(c) for c in (density, viscosity, resistivity, mu_0))
    twist = _curl(B)
    slopes = [[_slope(v[i], k, names) for k in range(4)] for i in range(3)]
    bends = [[_slope(slopes[i][k], k, names) for k in range(3)] for i in range(3)] if viscosity else None

    def momentum(i):
        j, k = (i + 1) % 3, (i + 2) % 3
        push = _slope(p, i, names)

        def rest(*x):
            change = slopes[i][3](*x) + sum(v[n](*x)*slopes[i][n](*x) for n in range(3))
            found = density*change + push(*x) - (twist[j](*x)*B[k](*x) - twist[k](*x)*B[j](*x))/mu - F[i](*x)
            return found - viscosity*sum(bend(*x) for bend in bends[i]) if viscosity else found
        return _written(rest, names)

    def electric(i):                                        # -E, from Ohm's law
        j, k = (i + 1) % 3, (i + 2) % 3
        return _written(lambda *x: v[j](*x)*B[k](*x) - v[k](*x)*B[j](*x) - resistivity*twist[i](*x)/mu, names)

    around = _curl(_Parts([electric(i) for i in range(3)], names))
    by_time = [_slope(B[i], 3, names) for i in range(3)]
    return {"momentum": [momentum(i) for i in range(3)],
            "field": [_written(lambda *x, i=i: by_time[i](*x) - around[i](*x), names) for i in range(3)],
            "flow out": _divergence(v), "field out": _divergence(B)}


class HartmannFlow:
    """Liquid metal that is pushed between two plates, with a magnetic field across them.

    Parameters
    ----------
    half_width : str, Quantity or number
        Half the distance between the plates. A plain number is in m.
    field : str, Quantity or number
        The magnetic field from one plate to the other. A plain number is in T.
    viscosity : str, Quantity or number
        The dynamic viscosity. A plain number is in Pa s.
    conductivity : str, Quantity or number
        The conductivity of the fluid. A plain number is in S/m.
    slope : str, Quantity or number
        How much the pressure falls per length. A plain number is in Pa/m.

    Raises
    ------
    ValueError
        If something isn't above 0 (the field can be 0), or a unit doesn't fit.

    See Also
    --------
    mhd_residual : Checks such flows.
    physics_equation : Has the "hartmann number" and the "hartmann layer".

    Notes
    -----
    The plates don't conduct, so the current flows back near them. The field makes the flow flat in the
    middle, with thin layers at the plates. y is 0 in the middle.

    Examples
    --------
    >>> mercury = HartmannFlow("1 cm", "0.5 T", "1.5 mPa s", "1e6 S/m", "100 Pa/m")
    >>> f"{mercury.number:.5}"
    '129.1'
    >>> f"{mercury.speed(0):.4}, {mercury.speed('9.9 mm'):.4}, {mercury.mean_speed:.4}"
    '0.05164 m/s, 0.03744 m/s, 0.05124 m/s'

    Without the field it would be much faster:

    >>> f"{HartmannFlow('1 cm', 0, '1.5 mPa s', '1e6 S/m', '100 Pa/m').speed(0):.4}"
    '3.333 m/s'
    """

    def __init__(self, half_width, field, viscosity, conductivity, slope):
        self._a = positive(half_width, "m", "the half width")
        self._B = in_unit(field, "T", "the field")
        self._eta = positive(viscosity, "Pa s", "the viscosity")
        self._sigma = positive(conductivity, "S/m", "the conductivity")
        self._G = positive(slope, "Pa/m", "the slope")
        if self._B < 0:
            raise ValueError("the field can't be below 0")

    def __repr__(self):
        return f"<HartmannFlow: Ha = {self.number:.4}, mean speed {self.mean_speed:.4}>"

    def _Ha(self):
        return self._B*self._a*sqrt(self._sigma/self._eta)

    @property
    @exact
    def number(self):
        """The Hartmann number. Its square is the magnetic force divided by friction."""
        return self._Ha()

    def _place(self, y):
        y = in_unit(y, "m", "the place")
        if abs(y) > self._a:
            raise ValueError("this place is behind a plate")
        return y/self._a

    def _scale(self):
        """The speed that everything is a part of: G*a**2/(eta*Ha*tanh(Ha))."""
        Ha = self._Ha()
        return self._G*self._a**2*cosh(Ha)/(self._eta*Ha*sinh(Ha))

    @exact
    def speed(self, y):
        """How fast the fluid flows.

        Parameters
        ----------
        y : str, Quantity or number
            The place, from -half_width to half_width. A plain number is in m.

        Returns
        -------
        Quantity
            The speed.

        Raises
        ------
        ValueError
            If the place isn't between the plates.

        Examples
        --------
        >>> f"{HartmannFlow(1, 2, 1, 1, 1).speed(0):.5}"
        '0.3808 m/s'
        """
        place, Ha = self._place(y), self._Ha()
        if not Ha:
            return Quantity(self._G*self._a**2*(1 - place**2)/(2*self._eta), "m/s")
        return Quantity(self._scale()*(1 - cosh(Ha*place)/cosh(Ha)), "m/s")

    @_quantity("m/s")
    def mean_speed(self):
        """The average speed of the fluid."""
        Ha = self._Ha()
        if not Ha:
            return self._G*self._a**2/(3*self._eta)
        return self._scale()*(1 - sinh(Ha)/cosh(Ha)/Ha)

    @exact
    def induced_field(self, y):
        """The magnetic field along the flow, which the moving fluid makes.

        Parameters
        ----------
        y : str, Quantity or number
            The place, from -half_width to half_width. A plain number is in m.

        Returns
        -------
        Quantity
            The field. It is 0 at the plates and in the middle.

        Raises
        ------
        ValueError
            If the place isn't between the plates.

        Examples
        --------
        >>> f"{HartmannFlow('1 cm', '0.5 T', '1.5 mPa s', '1e6 S/m', '100 Pa/m').induced_field('5 mm').to('uT'):.4}"
        '-1.257 uT'
        """
        place, Ha = self._place(y), self._Ha()
        if not Ha:
            return Quantity(0, "T")
        return Quantity(vacuum_permeability.value*self._G*self._a/self._B*(sinh(Ha*place)/sinh(Ha) - place), "T")


class ScrewPinch:
    """A straight column of plasma that its own current holds together, maybe with a field along it.

    Parameters
    ----------
    radius : str, Quantity or number
        The radius of the plasma. A plain number is in m.
    current : str, Quantity or number
        The current along it. A plain number is in A.
    field : str, Quantity or number, optional
        The field along it, the same everywhere. A plain number is in T.
    length : str, Quantity or number, optional
        Its length, after which it closes, for .safety_factor. A ring has 2*pi times its large radius.
        A plain number is in m.
    peaking : int, optional
        How much the current is in the middle: its density is like (1 - (r/radius)**2)**peaking.

    Raises
    ------
    ValueError
        If something isn't above 0, or a unit doesn't fit.

    See Also
    --------
    TokamakEquilibrium : A ring that is bent, and not round.
    physics_equation : Has the "bennett pinch" and the "kruskal shafranov limit".

    Notes
    -----
    The pressure is worked out from dp/dr = -J*B, and is 0 at the edge. Without a field along it, such a
    column (a Z-pinch) is not stable.

    Examples
    --------
    >>> pinch = ScrewPinch("1 cm", "100 kA")
    >>> f"{pinch.field_around('1 cm'):.4}, {pinch.pressure(0).to('MPa'):.4}"
    '2 T, 3.183 MPa'

    The field lines of a small tokamak:

    >>> ring = ScrewPinch("20 cm", "100 kA", "2 T", length=2*pi()*1, peaking=2)
    >>> f"{ring.safety_factor(0):.4}, {ring.safety_factor('20 cm'):.4}"
    '1.333, 4'
    """

    def __init__(self, radius, current, field=0, length=None, peaking=0):
        self._a = positive(radius, "m", "the radius")
        self._I = positive(current, "A", "the current")
        self._Bz = in_unit(field, "T", "the field")
        self._length = None if length is None else positive(length, "m", "the length")
        peaking = Num(peaking)
        if not peaking.is_integer() or not 0 <= peaking <= 1000:
            raise ValueError("peaking must be a whole number from 0 to 1000")
        self.peaking = int(peaking)

    def __repr__(self):
        return f"<ScrewPinch: radius {self._a:.4} m, current {self._I:.4} A, field {self._Bz:.4} T>"

    def _place(self, r):
        r = in_unit(r, "m", "the place")
        if r < 0:
            raise ValueError("the distance from the middle can't be below 0")
        return r

    def _outside(self, r):
        """1 - (r/a)**2, or 0 outside."""
        return max(1 - (r/self._a)**2, Num(0))

    @exact
    def current_density(self, r):
        """The current per area.

        Parameters
        ----------
        r : str, Quantity or number
            The distance from the middle. A plain number is in m.

        Returns
        -------
        Quantity
            The current density. Outside it is 0.

        Examples
        --------
        >>> f"{ScrewPinch(1, 100, peaking=1).current_density(0):.4}"
        '63.66 A/m^2'
        """
        r = self._place(r)
        if r > self._a:
            return Quantity(0, "A/m^2")
        return Quantity(self._I*(self.peaking + 1)/(pi()*self._a**2)*self._outside(r)**self.peaking, "A/m^2")

    @exact
    def field_around(self, r):
        """The magnetic field around the column, which the current makes.

        Parameters
        ----------
        r : str, Quantity or number
            The distance from the middle. A plain number is in m.

        Returns
        -------
        Quantity
            The field.

        Examples
        --------
        >>> f"{ScrewPinch('1 cm', '100 kA').field_around('5 mm'):.4}"
        '1 T'
        """
        r = self._place(r)
        if not r:
            return Quantity(0, "T")
        inside = self._I*(1 - self._outside(r)**(self.peaking + 1))
        return Quantity(vacuum_permeability.value*inside/(2*pi()*r), "T")

    @exact
    def pressure(self, r):
        """The pressure of the plasma.

        Parameters
        ----------
        r : str, Quantity or number
            The distance from the middle. A plain number is in m.

        Returns
        -------
        Quantity
            The pressure. Outside it is 0.

        Examples
        --------
        >>> f"{ScrewPinch('1 cm', '100 kA', peaking=1).pressure('5 mm').to('MPa'):.4}"
        '2.686 MPa'
        """
        n, s = self.peaking, self._outside(self._place(r))
        total = sum((s**(n + k + 1)/(n + k + 1) for k in range(n + 1)), Num(0))
        return Quantity(vacuum_permeability.value*self._I**2*(n + 1)/(4*pi()**2*self._a**2)*total, "Pa")

    @exact
    def safety_factor(self, r):
        """How often a field line goes the whole length for one turn around the middle.

        Parameters
        ----------
        r : str, Quantity or number
            The distance from the middle. A plain number is in m.

        Returns
        -------
        Num
            The safety factor q. If it is below 1 at the edge, the column bends and breaks out.

        Raises
        ------
        ValueError
            If the length wasn't given.

        Examples
        --------
        >>> f"{ScrewPinch('1 m', '1 MA', '5 T', '20 m').safety_factor('1 m'):.4}"
        '7.854'
        """
        if self._length is None:
            raise ValueError("this needs the length of the column")
        r = self._place(r)
        if not r:
            slope = vacuum_permeability.value*self._I*(self.peaking + 1)/(2*pi()*self._a**2)
        else:
            slope = self.field_around(r).value/r
        return 2*pi()*self._Bz/(self._length*slope)


# ---------------------------------------------------------------------------
# Rings of plasma
# ---------------------------------------------------------------------------

def grad_shafranov_residual(flux, pressure_slope, current_slope, mu_0=1):
    """What is left of the Grad-Shafranov equation. If it is 0, the plasma ring stays as it is.

    Parameters
    ----------
    flux : function
        The magnetic flux psi, divided by 2*pi, as a function of the distance R from the axis and the
        height z.
    pressure_slope : function or number
        dp/dpsi, as a function of psi.
    current_slope : function or number
        F*dF/dpsi, as a function of psi, where F is R times the field around the axis.
    mu_0 : number, optional
        The magnetic constant. It is 1 here, so give vacuum_permeability.value for SI units.

    Returns
    -------
    function
        The Grad-Shafranov operator of psi, plus mu_0*R**2*dp/dpsi + F*dF/dpsi, as a function of R and z.

    See Also
    --------
    TokamakEquilibrium : A solution in the shape of a tokamak.

    Notes
    -----
    The operator is R*d/dR(1/R*dpsi/dR) + d2psi/dz2.

    Examples
    --------
    Solov'ev's solution, where both slopes are the same everywhere:

    >>> left = grad_shafranov_residual(lambda R, z: R**4/8 + z**2, -1, -2)
    >>> left(3, 2)
    0
    """
    names = ["R", "z"]
    first, second, up = partial(flux, 0), partial(flux, 0, 0), partial(flux, 1, 1)
    push = pressure_slope if callable(pressure_slope) else lambda psi: Num(pressure_slope)
    turn = current_slope if callable(current_slope) else lambda psi: Num(current_slope)
    return _written(lambda R, z: second(R, z) - first(R, z)/R + up(R, z)
                    + Num(mu_0)*R*R*push(flux(R, z)) + turn(flux(R, z)), names)


# The solutions of the equation without a plasma that Cerfon and Freidberg use: {(m, n, k): c} is the
# sum of c*x**m*y**n*ln(x)**k
_EMPTY = [{(0, 0, 0): 1}, {(2, 0, 0): 1}, {(0, 2, 0): 1, (2, 0, 1): -1}, {(4, 0, 0): 1, (2, 2, 0): -4},
          {(0, 4, 0): 2, (2, 2, 0): -9, (4, 0, 1): 3, (2, 2, 1): -12},
          {(6, 0, 0): 1, (4, 2, 0): -12, (2, 4, 0): 8},
          {(0, 6, 0): 8, (2, 4, 0): -140, (4, 2, 0): 75, (6, 0, 1): -15, (4, 2, 1): 180, (2, 4, 1): -120}]


def _by_x(terms):
    found = {}
    for (m, n, k), c in terms.items():
        for key, value in (((m - 1, n, k), c*m), ((m - 1, n, k - 1), c*k)):
            if value:
                found[key] = found.get(key, 0) + value
    return found


def _by_y(terms):
    return {(m, n - 1, k): c*n for (m, n, k), c in terms.items() if n}


def _at(terms, x, y, log=ln):
    logarithm = log(x)
    return sum(c*x**m*y**n*(logarithm if k else 1) for (m, n, k), c in terms.items())


class TokamakEquilibrium:
    """A ring of plasma that magnetic fields hold, in the shape of a tokamak.

    Parameters
    ----------
    major_radius : str, Quantity or number
        From the axis of the ring to the middle of the plasma. A plain number is in m.
    minor_radius : str, Quantity or number
        Half the width of the plasma. A plain number is in m.
    field : str, Quantity or number
        The field around the axis at the major radius, without the plasma. A plain number is in T.
    current : str, Quantity or number
        The current in the plasma. A plain number is in A.
    elongation : number, optional
        The height of the plasma divided by its width.
    triangularity : number, optional
        How far the highest point is further in than the middle, divided by the minor radius.
    A : number, optional
        How the current is spread. With less of it, the plasma has more pressure. For 1 it has none.

    Raises
    ------
    ValueError
        If something isn't above 0, there is no such shape, or the field is too weak for the current.

    See Also
    --------
    grad_shafranov_residual : The equation that this solves.
    ScrewPinch : A straight column, which is simpler.

    Notes
    -----
    This is the solution of Cerfon and Freidberg, "One size fits all" analytic solutions to the
    Grad-Shafranov equation, Physics of Plasmas 17, 032502 (2010). The pressure and F**2 fall evenly with
    the flux, so the current has a jump at the edge. All answers have Num.precision digits: the integrals
    around the plasma use more and more places until nothing changes any more.

    The magnetic field is that of a current which flows in the same direction as the field around the axis.

    Examples
    --------
    ITER:

    >>> iter_ = TokamakEquilibrium("6.2 m", "2 m", "5.3 T", "15 MA", elongation=1.7, triangularity=0.33)
    >>> R, z = iter_.axis
    >>> f"{R:.4}, {iter_.pressure(R, z).to('MPa'):.3}, {iter_.beta:.3}"
    '6.487 m, 0.968 MPa, 0.0422'
    >>> f"{iter_.safety_factor(0):.3}, {iter_.safety_factor('0.95'):.3}"
    '1.8, 2.88'
    """

    @exact
    def __init__(self, major_radius, minor_radius, field, current, elongation=1, triangularity=0, A=0):
        self._R = positive(major_radius, "m", "the major radius")
        self._a = positive(minor_radius, "m", "the minor radius")
        self._B = positive(field, "T", "the field")
        self._I = positive(current, "A", "the current")
        self.elongation, self.triangularity, self.A = Num(elongation), Num(triangularity), Num(A)
        if not self._a < self._R:
            raise ValueError("the minor radius must be below the major radius")
        if not self.elongation > 0 or not -1 < self.triangularity < 1:
            raise ValueError("the elongation must be above 0, and the triangularity between -1 and 1")
        if self.A > 1:
            raise ValueError("A can't be above 1, because the pressure would be below 0")
        self._digits = 0
        self._ready()
        if self._F2(_at(self._terms, *self._middle)) <= 0:
            raise ValueError("the field is too weak for this much current")

    def _ready(self):
        """Work out the flux, again if more digits are wanted than last time."""
        if Num.precision <= self._digits:
            return
        self._digits, self._found, old = Num.precision, {}, Num.precision
        try:
            Num.precision += self._lost()
            self._terms = self._solve()
            self._slopes = _by_x(self._terms), _by_y(self._terms)
            self._rough = [{key: float(c) for key, c in t.items()} for t in (self._terms, *self._slopes)]
            self._middle = self._find_axis()
            spread, _, _ = self._edge_integrals()
            self._size = -vacuum_permeability.value*self._I*self._R/spread
        finally:
            Num.precision = old

    def _lost(self):
        """How many digits a thin ring loses, because its terms cancel."""
        return 4*max(_log10_size(self._R/self._a), 0)

    def _solve(self):
        """The flux in units of _size, 0 at the edge and below 0 inside, with lengths in major radii."""
        A, e = self.A, self._a/self._R
        kappa, delta = self.elongation, self.triangularity
        own = {(4, 0, 0): (1 - A)/8, (2, 0, 1): A/2}
        tilt = atan(delta/sqrt(1 - delta**2))
        out, into, top = (1 + e, Num(0)), (1 - e, Num(0)), (1 - delta*e, kappa*e)
        bend = [-(1 + tilt)**2/(e*kappa**2), (1 - tilt)**2/(e*kappa**2), -kappa/(e*(1 - delta**2))]

        def rules(t):
            x, y = _by_x(t), _by_y(t)
            return [_at(t, *out), _at(t, *into), _at(t, *top), _at(x, *top),
                    _at(_by_y(y), *out) + bend[0]*_at(x, *out), _at(_by_y(y), *into) + bend[1]*_at(x, *into),
                    _at(_by_x(x), *top) + bend[2]*_at(y, *top)]
        columns = [rules(t) for t in _EMPTY]
        found = solve([[c[i] for c in columns] for i in range(7)], [-c for c in rules(own)])
        for c, terms in zip(found, _EMPTY):
            for key, value in terms.items():
                own[key] = own.get(key, 0) + c*value
        return own

    def _find_axis(self):
        """Where the flux is lowest."""
        low, high = 1 - self._a/self._R, 1 + self._a/self._R
        slope = self._slopes[0]
        x = Num(1)
        if not (_at(slope, low, Num(0)) < 0 < _at(slope, high, Num(0)) and _at(self._terms, x, Num(0)) < 0):
            raise ValueError("there is no such shape")
        bend = _by_x(slope)
        for _ in range(500):
            here = _at(slope, x, Num(0))
            low, high = (x, high) if here < 0 else (low, x)
            step = x - here/_at(bend, x, Num(0))
            new = step if low < step < high else (low + high)/2
            if abs(new - x) < Num(10)**(4 - Num.precision):
                break
            x = new
        return new, Num(0)

    def _ray(self, turn, part):
        """The place at this angle from the axis where the flux has risen by this part, as floats."""
        t, tx, ty = self._rough[:3]
        x0 = float(self._middle[0])
        c, s = floats.cos(turn), floats.sin(turn)
        aim = _at(t, x0, 0.0, floats.log)*(1 - part)
        low, high = 0.0, float(self._a/self._R)/8

        def rise(r):
            return _at(t, x0 + r*c, r*s, floats.log) - aim
        while rise(high) < 0:                               # go outward to the first place that is over it
            low, high = high, high + float(self._a/self._R)/8
            if high > 20 or x0 + high*c <= 0:
                raise ValueError("there is no such shape")
        r = (low + high)/2
        for _ in range(100):
            here = rise(r)
            low, high = (r, high) if here < 0 else (low, r)
            slope = c*_at(tx, x0 + r*c, r*s, floats.log) + s*_at(ty, x0 + r*c, r*s, floats.log)
            new = r - here/slope if slope > 0 else low
            if not low < new < high:
                new = (low + high)/2
            if abs(new - r) < 1e-15:
                break
            r = new
        return r

    def _places(self, part, n, old):
        """n places around the surface from the axis, as (x, y, slopes of the flux by x and y, cos and sin of the angle, distance).
        old are those of n/2 places."""
        x0, out = self._middle[0], []
        aim = _at(self._terms, x0, Num(0))*(1 - part)
        turns = [2*Num.pi()*k/n for k in range(1 if old else 0, n, 2 if old else 1)]
        near = Num(10)**(-(Num.precision//2) - 2)
        for turn in turns:
            c, s = cos(turn), sin(turn)
            r = Num(repr(self._ray(float(turn), float(part))))
            for _ in range(60):
                flux, a, b = self._flux_and_slopes(x0 + r*c, r*s)
                step = (flux - aim)/(a*c + b*s)
                r -= step
                if abs(step) <= near*r:               # the next step would be the square of this one
                    break
            x, y = x0 + r*c, r*s
            _, a, b = self._flux_and_slopes(x, y)
            out.append((x, y, a, b, c, s, r))
        return [v for pair in zip(old, out) for v in pair] if old else out

    def _flux_and_slopes(self, x, y):
        """The flux and its slopes by x and y, all at once."""
        logarithm, square, low = ln(x), y*y, 1/x
        powers = {0: Num(1), 1: x, -1: low}
        for m in range(2, 7):
            powers[m] = powers[m - 1]*x
        heights = {0: Num(1), 1: y}
        for n in range(2, 7):
            heights[n] = heights[n - 2]*square
        out = []
        for terms in (self._terms, *self._slopes):
            plain = curved = Num(0)
            for (m, n, k), c in terms.items():
                v = c*powers[m]*heights[n]
                if k:
                    curved += v
                else:
                    plain += v
            out.append(plain + curved*logarithm)
        return out

    def _loops(self, part, *functions):
        """The integrals of these functions of a place over the angle, all the way around. The rule is a plain sum, which gets twice
        as many right digits from twice as many places."""
        places, last, n = [], None, 64
        while True:
            places = self._places(part, n, places)
            found = [sum(f(*place) for place in places)*2*Num.pi()/n for f in functions]
            if last is not None and all(abs(v - w) <= Num(10)**(-(Num.precision*11//20) - 3)*abs(v) for v, w in zip(found, last)):
                return found
            if n >= 1 << 15:
                raise ArithmeticError("this surface is too sharp for so many digits")
            last, n = found, 2*n

    def _edge_integrals(self):
        """The integrals over the cross-section of the current, of x and of x*flux, as integrals around the edge."""
        if "edge" not in self._found:
            A, inside = self.A, {}
            for (m, n, k), c in self._terms.items():   # x*flux, integrated over x
                m += 2
                inside[m, n, k] = inside.get((m, n, k), 0) + c/m
                if k:
                    inside[m, n, 0] = inside.get((m, n, 0), 0) - c/m**2

            def along(f):
                # dy for each part of the angle
                return lambda x, y, a, b, c, s, r: f(x, y)*(r*c - r*s*(b*c - a*s)/(a*c + b*s))
            self._found["edge"] = self._loops(Num(1), along(lambda x, y: (1 - A)*x*x/2 + A*ln(x)), along(lambda x, y: x*x/2),
                                              along(lambda x, y: _at(inside, x, y)))
        return self._found["edge"]

    def __repr__(self):
        return (f"<TokamakEquilibrium: R = {self._R:.4} m, a = {self._a:.4} m, B = {self._B:.4} T, "
                f"I = {self._I:.4} A>")

    def _F2(self, psi):
        return self._R**2*self._B**2 - 2*self._size**2*self.A*psi/self._R**2

    def _place(self, R, z):
        R, z = in_unit(R, "m", "R"), in_unit(z, "m", "z")
        if not R > 0:
            raise ValueError("R must be above 0")
        self._ready()
        return R/self._R, z/self._R

    def _inside(self, x, y):
        wide = self._a/self._R
        if (x - 1)**2 > wide**2 or y*y > (self.elongation*wide)**2:
            return False
        return _at(self._terms, x, y) <= 0

    @property
    @exact
    def axis(self):
        """R and z of the middle of the surfaces, which the pressure pushes outward."""
        self._ready()
        return Quantity(self._middle[0]*self._R, "m"), Quantity(0, "m")

    @exact
    def flux(self, R, z):
        """The magnetic flux through a circle around the axis, divided by 2*pi.

        Parameters
        ----------
        R, z : str, Quantity or number
            The distance from the axis, and the height. Plain numbers are in m.

        Returns
        -------
        Quantity
            The flux. At the edge of the plasma it is 0, and inside it is above 0.

        Examples
        --------
        >>> ring = TokamakEquilibrium(3, 1, 3, 1e6)
        >>> f"{ring.flux(3, 0):.4}, {ring.flux(4, 0):.4}"
        '0.2968 Wb, 0 Wb'
        """
        found = self._size*_at(self._terms, *self._place(R, z))
        return Quantity(found if found**2 > (self._size*Num(10)**(15 - Num.precision))**2 else 0, "Wb")

    @exact
    def pressure(self, R, z):
        """The pressure of the plasma.

        Parameters
        ----------
        R, z : str, Quantity or number
            The distance from the axis, and the height. Plain numbers are in m.

        Returns
        -------
        Quantity
            The pressure. Outside of the plasma it is 0.

        Examples
        --------
        >>> f"{TokamakEquilibrium(3, 1, 3, 1e6).pressure(3, 0).to('kPa'):.4}"
        '31.5 kPa'
        """
        x, y = self._place(R, z)
        if not self._inside(x, y):
            return Quantity(0, "Pa")
        return Quantity(-self._size**2*(1 - self.A)*_at(self._terms, x, y)
                        / (vacuum_permeability.value*self._R**4), "Pa")

    @exact
    def field(self, R, z):
        """The magnetic field in the plasma.

        Parameters
        ----------
        R, z : str, Quantity or number
            The distance from the axis, and the height. Plain numbers are in m.

        Returns
        -------
        Quantity
            A Vector of its parts outward, around the axis, and up.

        Raises
        ------
        ValueError
            If the place is outside of the plasma, where the field depends on the coils.

        Examples
        --------
        >>> outward, around, up = TokamakEquilibrium(3, 1, 3, 1e6).field(3.5, 0).value
        >>> f"{around:.4}, {up:.4}"
        '2.571, -0.07394'
        """
        x, y = self._place(R, z)
        if not self._inside(x, y) and self.flux(R, z).value:
            raise ValueError("this place is outside of the plasma")
        here, scale = x*self._R, self._size/self._R
        return Quantity(Vector([-scale*_at(self._slopes[1], x, y)/here, sqrt(self._F2(_at(self._terms, x, y)))/here,
                                scale*_at(self._slopes[0], x, y)/here]), "T")

    def surface(self, part=1, points=100):
        """One of the surfaces that the field lines lie on, to draw it.

        Parameters
        ----------
        part : number, optional
            0 is the axis and 1 the edge of the plasma. Between them it is the part of the flux.
        points : int, optional
            How many points.

        Returns
        -------
        list of tuple
            R and z of the points in m, as floats. The last one is the first one again.

        Raises
        ------
        ValueError
            If the part isn't above 0 and at most 1.

        Examples
        --------
        >>> TokamakEquilibrium(3, 1, 3, 1e6).surface(points=4)[0]
        (4.0, 0.0)
        """
        part = self._part(part)
        if not part:
            raise ValueError("the axis is a single point: .axis")
        size, x0, found = float(self._R), float(self._middle[0]), []
        for k in range(points):
            turn = 2*floats.pi*k/points
            r = self._ray(turn, part)
            found.append((round((x0 + r*floats.cos(turn))*size, 12), round(r*floats.sin(turn)*size, 12) + 0.0))
        return found + found[:1]

    @staticmethod
    def _part(part):
        part = float(Num(part))
        if not 0 <= part <= 1:
            raise ValueError("the part of the flux must be from 0 to 1")
        return part

    @exact
    def safety_factor(self, part):
        """How often a field line goes around the axis of the ring for one turn the short way.

        Parameters
        ----------
        part : number
            The surface: 0 is the axis and 1 the edge of the plasma. Between them it is the part of the flux.

        Returns
        -------
        Num
            The safety factor q.

        Raises
        ------
        ValueError
            If the part isn't from 0 to 1.

        Examples
        --------
        >>> f"{TokamakEquilibrium(3, 1, 3, 1e6).safety_factor(1):.4}"
        '6.149'
        """
        part = Num(part)
        if not 0 <= part <= 1:
            raise ValueError("the part of the flux must be from 0 to 1")
        self._ready()
        old = Num.precision
        try:                                               # close to the axis the slopes are small, and lose digits
            Num.precision += self._lost() + (max(-_log10_size(part), 0) if part else 0)
            self._ready()
            x0 = self._middle[0]
            F = sqrt(self._F2(_at(self._terms, x0, Num(0))*(1 - part)))
            if part:
                loop, = self._loops(part, lambda x, y, a, b, c, s, r: r/(x*(c*a + s*b)))
            else:
                loop = 2*Num.pi()/(x0*sqrt(_at(_by_x(self._slopes[0]), x0, Num(0))*_at(_by_y(self._slopes[1]), x0, Num(0))))
            return F*loop*self._R/(2*Num.pi()*abs(self._size))
        finally:
            Num.precision = old

    @property
    @exact
    def volume(self):
        """The volume of the plasma."""
        self._ready()
        return Quantity(2*Num.pi()*self._R**3*self._edge_integrals()[1], "m^3")

    @property
    @exact
    def beta(self):
        """The average pressure divided by that of the field at the major radius."""
        self._ready()
        _, volume, flux = self._edge_integrals()
        return -2*self._size**2*(1 - self.A)*flux/(volume*self._R**4*self._B**2)


# ---------------------------------------------------------------------------
# Winds of stars
# ---------------------------------------------------------------------------

class ParkerWind:
    """The wind of a star with a hot corona, which starts slowly and gets faster than sound.

    Parameters
    ----------
    temperature : str, Quantity or number
        The temperature of the corona, the same everywhere. A plain number is in K.
    mass : str, Quantity, PhysicalConstant or number
        The mass of the star. A plain number is in kg.
    particle_mass : str, Quantity, PhysicalConstant or number, optional
        The average mass of the particles. Without it, that is half a proton: hydrogen without its electrons.

    Raises
    ------
    ValueError
        If something isn't above 0, or a unit doesn't fit.

    See Also
    --------
    lambertw : Solves Parker's equation.
    physics_equation : Has the "parker spiral" and the "magnetopause".

    Notes
    -----
    This is Parker's wind from 1958. The field doesn't slow it down here.

    Examples
    --------
    >>> wind = ParkerWind("1e6 K", solar_mass)
    >>> f"{wind.critical_radius.to('m')/solar_radius:.4}, {wind.speed(astronomical_unit).to('km/s'):.4}"
    '5.778, 484.7 km/s'
    >>> f"{wind.spiral_angle(astronomical_unit, '25.38 d'):.4}"
    '41.49 deg'
    """

    def __init__(self, temperature, mass, particle_mass=None):
        self._T = positive(temperature, "K", "the temperature")
        self._M = positive(mass, "kg", "the mass")
        self._m = proton_mass.value/2 if particle_mass is None else positive(particle_mass, "kg", "the particle mass")

    def __repr__(self):
        return f"<ParkerWind: T = {self._T:.4} K, critical radius {self.critical_radius:.4}>"

    @_quantity("m/s")
    def sound_speed(self):
        """The speed of sound at a constant temperature."""
        return sqrt(boltzmann_constant.value*self._T/self._m)

    @_quantity("m")
    def critical_radius(self):
        """Where the wind gets faster than sound."""
        return gravitational_constant.value*self._M/(2*self.sound_speed.value**2)

    @exact
    def speed(self, r):
        """How fast the wind is.

        Parameters
        ----------
        r : str, Quantity, PhysicalConstant or number
            The distance from the middle of the star. A plain number is in m.

        Returns
        -------
        Quantity
            The speed.

        Examples
        --------
        >>> wind = ParkerWind("1e6 K", solar_mass)
        >>> f"{wind.speed(wind.critical_radius)/wind.sound_speed:.10}"
        '1'
        """
        ratio = positive(r, "m", "the distance")/self.critical_radius.value
        if abs(ratio - 1) < Num(10)**(12 - Num.precision):
            return self.sound_speed
        power = 3 - 4*ln(ratio) - 4/ratio
        if power < -10**6:
            raise ValueError("this is too close to the middle of the star")
        found = lambertw(-exp(power), 0 if ratio < 1 else -1)
        return Quantity(self.sound_speed.value*sqrt(-found.real), "m/s")

    @exact
    def spiral_angle(self, r, turn, polar=90):
        """How far the magnetic field is turned away from the way out, because the star turns.

        Parameters
        ----------
        r : str, Quantity, PhysicalConstant or number
            The distance from the middle of the star. A plain number is in m.
        turn : str, Quantity or number
            How long the star needs for one turn. A plain number is in s.
        polar : number or str, optional
            The angle from the axis of the star, in degrees.

        Returns
        -------
        Quantity
            The angle, in degrees.

        Examples
        --------
        >>> f"{ParkerWind('1.5e6 K', solar_mass).spiral_angle('5.2 au', '25.38 d'):.4}"
        '71.36 deg'
        """
        place = positive(r, "m", "the distance")
        around = 2*pi()/positive(turn, "s", "the turn")*place*sin(angle(polar))
        return Quantity(atan(around/self.speed(place).value)*180/pi(), "deg")
