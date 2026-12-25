"""The standard atmosphere, and air that is faster than sound: shocks, corners and nozzles."""

from ..core.functions import acos, asin, atan, cos, exp, pi, sin, sqrt, tan
from ..core.num import Num
from .given_exactly import angle, exact, in_unit, positive
from .quantities import Quantity

__all__ = ["StandardAir", "GasFlow", "diamond_airfoil"]

_G, _RADIUS = "9.80665", "6356766"              # m/s^2, and the Earth's radius in this model, in m
_R, _M = "8.31432", "0.0289644"                 # the gas constant and the molar mass that the model uses
# where each layer starts, in m of geopotential height, and how fast it gets warmer, in K/m
_LAYERS = [(-5000, "-0.0065"), (11000, "0"), (20000, "0.001"), (32000, "0.0028"), (47000, "0"),
           (51000, "-0.0028"), (71000, "-0.002")]
_TOP = 86000


def _bases():
    """(height, temperature, pressure, warming) at the start of each layer. Height 0 is known."""
    found = []
    T, p, h = Num("288.15"), Num(101325), Num(0)
    for k, (start, slope) in enumerate(_LAYERS):
        slope = Num(slope)
        if k:
            T, p = _go(T, p, _LAYERS[k - 1][1], start - h)
            h = Num(start)
        found.append((h, T, p, slope))
    return found


def _go(T, p, slope, way):
    slope, k = Num(slope), Num(_G)*Num(_M)/Num(_R)
    if not slope:
        return T, p*exp(-k*way/T)
    warmer = T + slope*way
    return warmer, p*(T/warmer)**(k/slope)


class StandardAir:
    """The air at a height, in the US Standard Atmosphere of 1976.

    Parameters
    ----------
    height : str, Quantity or number, optional
        The height above the sea, from -5 km to 86 km. A plain number is in m.
    warmer : number or str, optional
        How much warmer than usual it is, in K, at the same pressure.

    Raises
    ------
    ValueError
        If the height is outside of the model.

    See Also
    --------
    GasFlow : Fast flows of air.
    physics_equation : Has the "barometric formula with a lapse rate".

    Notes
    -----
    .height, .T, .p, .rho, .speed_of_sound, .viscosity and .g have units. Above 80 km the model lets the
    molar mass fall by up to 0.04 %, which is left out here.

    Examples
    --------
    >>> air = StandardAir("11 km")
    >>> f"{air.T:.5}, {air.p.to('kPa'):.5}, {air.rho:.4}"
    '216.77 K, 22.7 kPa, 0.3648 kg/m^3'
    >>> f"{StandardAir().speed_of_sound:.5}"
    '340.29 m/s'

    A plot of the temperature::

        p = Plot(x=(0, 86000))
        p.function(lambda h: StandardAir(h).T.value)
        p.show()
    """

    def __init__(self, height=0, warmer=0):
        height, warmer = in_unit(height, "m", "the height"), in_unit(warmer, "K", "how much warmer it is")
        if not -5000 <= height <= _TOP:
            raise ValueError("the standard atmosphere goes from -5 km to 86 km")
        self.height = Quantity(height, "m")
        self._work_out(height, warmer)

    @exact
    def _values(self, height, warmer):
        h = height*Num(_RADIUS)/(height + Num(_RADIUS))          # geopotential: gravity gets weaker
        start, T, p, slope = [base for k, base in enumerate(_bases()) if not k or base[0] <= h][-1]
        T, p = _go(T, p, slope, h - start)
        T = T + warmer
        if not T > 0:
            raise ValueError("this is colder than 0 K")
        r = Num(_R)/Num(_M)
        return [T, p, p/(r*T), sqrt(Num("1.4")*r*T), Num("1.458e-6")*T*sqrt(T)/(T + Num("110.4")),
                Num(_G)*(Num(_RADIUS)/(Num(_RADIUS) + height))**2]

    def _work_out(self, height, warmer):
        self.T, self.p, self.rho, self.speed_of_sound, self.viscosity, self.g = (
            Quantity(value, unit) for value, unit in
            zip(self._values(height, warmer), ("K", "Pa", "kg/m^3", "m/s", "Pa s", "m/s^2")))

    def __repr__(self):
        return f"<air at {self.height.to('km'):.6}: T = {self.T:.5}, p = {self.p:.5}, rho = {self.rho:.4}>"

    @classmethod
    @exact
    def at_pressure(cls, pressure):
        """The air where the pressure has this value, which is what an altimeter measures.

        Parameters
        ----------
        pressure : str, Quantity or number
            The pressure. A plain number is in Pa.

        Returns
        -------
        StandardAir
            The air there. .height is the pressure altitude.

        Raises
        ------
        ValueError
            If no height up to 86 km has this pressure.

        Examples
        --------
        >>> f"{StandardAir.at_pressure('250 hPa').height.to('km'):.4}"
        '10.38 km'
        """
        p = positive(pressure, "Pa", "the pressure")
        low, high = Num(-5000), Num(_TOP)
        if not cls(high).p.value <= p <= cls(low).p.value:
            raise ValueError("the pressure must be one between -5 km and 86 km")
        layers = _bases()
        start, T, base, slope = [b for k, b in enumerate(layers) if not k or b[2] >= p][-1]
        k = Num(_G)*Num(_M)/Num(_R)
        way = -T/k*(p/base).ln() if not slope else T*((base/p)**(slope/k) - 1)/slope
        h = start + way
        return cls(h*Num(_RADIUS)/(Num(_RADIUS) - h) + 0)


def _root(f, low, high):
    """Where f, which rises or falls all the way, is 0. f gives the value and the slope."""
    rising = f(high)[0] > 0
    x = (low + high)/2
    for _ in range(8*Num.precision):
        value, slope = f(x)
        if (value > 0) == rising:
            high = x
        else:
            low = x
        step = value/slope if slope else high - low
        after = x - step
        if not low < after < high:
            after = (low + high)/2
        if abs(after - x) <= abs(x)*Num(10)**(1 - Num.precision):
            return after
        x = after
    return x


class GasFlow:
    """A fast gas, such as the air around a supersonic airplane, before and after shocks.

    Parameters
    ----------
    Ma : number
        The Mach number.
    p, T : str, Quantity or number, optional
        The pressure and the temperature of the gas that moves. Plain numbers are in Pa and K. Without
        them it is air at sea level.
    gamma : number, optional
        The heat capacity ratio.
    molar_mass : str, Quantity or number, optional
        The molar mass. A plain number is in kg/mol.

    Raises
    ------
    ValueError
        If a value isn't above 0, or gamma isn't above 1.

    See Also
    --------
    StandardAir : The air at each height.
    diamond_airfoil : A wing that is faster than sound.
    physics_equations : Has the equations of the topic "compressible flow".

    Notes
    -----
    .Ma, .p, .T, .rho, .speed and .speed_of_sound describe the gas as it moves, and .p_0, .T_0 and
    .rho_0 what it would be after it is stopped without a shock. The gas is ideal and has no friction.

    The functions give the flow behind something as a new GasFlow, so you can put them in a row.

    Examples
    --------
    >>> flow = GasFlow(2, p="1 bar")
    >>> behind = flow.normal_shock()
    >>> behind.p
    Quantity('450000 Pa')
    >>> f"{behind.Ma:.4}"
    '0.5774'

    A wedge turns the flow by 10 degrees, and then a corner turns it back:

    >>> f"{flow.shock_angle(10):.5}"
    '39.314 deg'
    >>> f"{flow.turn(10).Ma:.4}, {flow.turn(10).turn(-10).Ma:.4}"
    '1.641, 1.988'
    """

    def __init__(self, Ma, p="1 atm", T="288.15 K", gamma="1.4", molar_mass="0.0289644 kg/mol"):
        self.Ma = positive(Ma, "", "the Mach number")
        self.gamma = in_unit(gamma, "", "gamma")
        if not self.gamma > 1:
            raise ValueError("gamma must be above 1")
        self._p, self._T = positive(p, "Pa", "the pressure"), positive(
            Quantity(T).to("K") if isinstance(T, (str, Quantity)) and Quantity(T).unit else T, "K", "the temperature")
        self._M = positive(molar_mass, "kg/mol", "the molar mass")

    def _after(self, Ma, p, T):
        return GasFlow(Ma, p, T, self.gamma, self._M)

    def _rounded(self):
        return self._after(self.Ma + 0, self._p + 0, self._T + 0)

    def __repr__(self):
        return f"<GasFlow: Ma = {self.Ma:.5}, p = {self.p:.5}, T = {self.T:.5}>"

    # ---- the gas ----

    @property
    def p(self):
        """The pressure."""
        return Quantity(self._p, "Pa")

    @property
    def T(self):
        """The temperature."""
        return Quantity(self._T, "K")

    def _gas(self):
        from ..constants.physical import gas_constant
        return gas_constant.value/self._M

    @property
    @exact
    def rho(self):
        """The density."""
        return Quantity(self._p/(self._gas()*self._T), "kg/m^3")

    @property
    @exact
    def speed_of_sound(self):
        """The speed of sound in the gas."""
        return Quantity(sqrt(self.gamma*self._gas()*self._T), "m/s")

    @property
    @exact
    def speed(self):
        """How fast the gas is."""
        return self.speed_of_sound*self.Ma

    def _warmer(self, Ma=None):
        Ma = self.Ma if Ma is None else Ma
        return 1 + (self.gamma - 1)*Ma*Ma/2

    @property
    @exact
    def T_0(self):
        """The stagnation temperature, where the gas is stopped. A shock doesn't change it."""
        return Quantity(self._T*self._warmer(), "K")

    @property
    @exact
    def p_0(self):
        """The stagnation pressure, where the gas is stopped without a shock. Every shock lowers it."""
        return Quantity(self._p*self._warmer()**(self.gamma/(self.gamma - 1)), "Pa")

    @property
    @exact
    def rho_0(self):
        """The stagnation density."""
        return Quantity(self.rho.value*self._warmer()**(1/(self.gamma - 1)), "kg/m^3")

    def _need_supersonic(self):
        if not self.Ma >= 1:
            raise ValueError("this only happens faster than sound, but Ma is below 1")

    @property
    @exact
    def mach_angle(self):
        """The angle of the cone of sound behind something small."""
        self._need_supersonic()
        return Quantity(asin(1/self.Ma), "rad").to("deg")

    def _turned(self, Ma):
        k = sqrt((self.gamma + 1)/(self.gamma - 1))
        root = sqrt(Ma*Ma - 1)
        return k*atan(root/k) - atan(root)

    @property
    @exact
    def prandtl_meyer_angle(self):
        """How far the flow has turned around a corner, if it had Ma = 1 before."""
        self._need_supersonic()
        return Quantity(self._turned(self.Ma), "rad").to("deg")

    # ---- shocks ----

    def _shock(self, across):
        """(pressure, temperature) after a shock with this Mach number across it, and that number after."""
        g, square = self.gamma, across*across
        p = 1 + 2*g*(square - 1)/(g + 1)
        rho = (g + 1)*square/((g - 1)*square + 2)
        return self._p*p, self._T*p/rho, sqrt((1 + (g - 1)*square/2)/(g*square - (g - 1)/2))

    @exact
    def normal_shock(self):
        """The gas behind a shock at a right angle to the flow, such as in front of a blunt nose.

        Returns
        -------
        GasFlow
            Slower than sound, with a higher pressure and temperature.

        Raises
        ------
        ValueError
            If the flow is slower than sound.

        Examples
        --------
        >>> flow = GasFlow(3)
        >>> f"{flow.normal_shock().p_0/flow.p_0:.4}"           # what is left of the stagnation pressure
        '0.3283'
        """
        self._need_supersonic()
        p, T, Ma = self._shock(self.Ma)
        return self._after(Ma, p, T)

    def _steepest(self):
        """The angle of the shock that turns the flow most."""
        g, m = self.gamma, self.Ma*self.Ma
        inside = (g + 1)*(1 + (g - 1)*m/2 + (g + 1)*m*m/16)
        return asin(sqrt(((g + 1)*m/4 - 1 + sqrt(inside))/(g*m)))

    def _wedge(self, beta):
        """How far a shock with this angle turns the flow, in radians."""
        m, s = self.Ma*self.Ma, sin(beta)
        return atan(2*(m*s*s - 1)/(tan(beta)*(m*(self.gamma + cos(2*beta)) + 2)))

    @property
    @exact
    def max_turn(self):
        """The largest angle by which a shock at a sharp edge can turn the flow. Behind a blunter wedge,
        the shock stands in front of it."""
        self._need_supersonic()
        return Quantity(self._wedge(self._steepest()), "rad").to("deg")

    def _beta(self, turn, strong):
        self._need_supersonic()
        if not turn:
            return pi()/2 if strong else asin(1/self.Ma)
        if turn > self._wedge(self._steepest()):
            raise ValueError(f"the flow can turn by {self.max_turn:.4} at most. The shock stands in front "
                             "of the edge, almost like .normal_shock()")
        g, m, t = self.gamma, self.Ma*self.Ma, tan(turn)**2
        a, b = 1 + (g - 1)*m/2, 1 + (g + 1)*m/2
        size = sqrt((m - 1)**2 - 3*a*b*t)
        x = ((m - 1)**3 - 9*a*(a + (g + 1)*m*m/4)*t)/size**3
        third = acos(max(Num(-1), min(Num(1), x)))
        return atan((m - 1 + 2*size*cos((0 if strong else 4*pi())/3 + third/3))/(3*a*tan(turn)))

    @exact
    def shock_angle(self, turn, strong=False):
        """The angle between the flow and the shock at a wedge.

        Parameters
        ----------
        turn : number or str
            The angle by which the wedge turns the flow, in degrees.
        strong : bool, optional
            True for the steeper of the two shocks, which needs a high pressure behind it.

        Returns
        -------
        Quantity
            The angle, in degrees.

        Raises
        ------
        ValueError
            If the flow can't turn this far, or is slower than sound.

        Examples
        --------
        >>> f"{GasFlow(3).shock_angle(20):.5}, {GasFlow(3).shock_angle(20, strong=True):.5}"
        '37.764 deg, 82.147 deg'
        """
        turn = angle(turn, "the turn")
        if turn < 0:
            raise ValueError("there is no shock where the flow turns away. .turn makes an expansion")
        return Quantity(self._beta(turn, strong), "rad").to("deg")

    @exact
    def turn(self, by, strong=False):
        """The gas after a corner.

        Parameters
        ----------
        by : number or str
            The angle by which the wall turns, in degrees. Above 0 it turns into the flow, which makes a
            shock. Below 0 it turns away, and the gas gets faster.
        strong : bool, optional
            True for the stronger of the two shocks.

        Returns
        -------
        GasFlow
            The flow along the wall after the corner.

        Raises
        ------
        ValueError
            If the flow can't turn this far, or is slower than sound.

        Examples
        --------
        >>> GasFlow(2, p="1 bar").turn(-10)
        <GasFlow: Ma = 2.3849, p = 54797 Pa, T = 242.65 K>
        """
        by = angle(by, "the turn")
        self._need_supersonic()
        if by >= 0:
            if not by and not strong:
                return self
            beta = self._beta(by, strong)
            p, T, across = self._shock(self.Ma*sin(beta))
            return self._after(across/sin(beta - by), p, T)
        k = sqrt((self.gamma + 1)/(self.gamma - 1))
        goal = self._turned(self.Ma) - by
        if goal >= (k - 1)*pi()/2:
            raise ValueError("the flow can't turn this far. It would leave empty space at the wall")

        def miss(x):                      # x = 1/Ma is between 0 and 1
            Ma = 1/x
            return self._turned(Ma) - goal, -Ma*sqrt(Ma*Ma - 1)/self._warmer(Ma)
        return self._to_mach(1/_root(miss, Num(0) + Num(10)**-9, 1/self.Ma))

    def _to_mach(self, Ma):
        ratio = self._warmer()/self._warmer(Ma)
        return self._after(Ma, self._p*ratio**(self.gamma/(self.gamma - 1)), self._T*ratio)

    # ---- without shocks ----

    @exact
    def to_mach(self, Ma):
        """The same gas at another Mach number, if nothing is lost on the way, as in a good nozzle.

        Parameters
        ----------
        Ma : number
            The new Mach number.

        Returns
        -------
        GasFlow
            With the same stagnation pressure and temperature.

        Examples
        --------
        >>> f"{GasFlow(2, p='1 bar').to_mach(1).p.to('bar'):.4}"
        '4.134 bar'
        """
        return self._to_mach(positive(Ma, "", "the Mach number"))

    def _area(self, Ma):
        g = self.gamma
        return (2*self._warmer(Ma)/(g + 1))**((g + 1)/(2*(g - 1)))/Ma

    @property
    @exact
    def area_ratio(self):
        """The area of a nozzle here, divided by the area where Ma is 1."""
        return self._area(self.Ma)

    @exact
    def at_area(self, ratio, supersonic=None):
        """The gas where a pipe or nozzle has another area.

        Parameters
        ----------
        ratio : number
            The area there, divided by the area here.
        supersonic : bool, optional
            Is the flow faster than sound there? Without it, it stays on the side of 1 where it is.

        Returns
        -------
        GasFlow
            The flow there, without shocks.

        Raises
        ------
        ValueError
            If the area is too small for the gas to fit through.

        Examples
        --------
        >>> f"{GasFlow(1).at_area(4, supersonic=True).Ma:.5}"
        '2.9402'
        """
        goal = self._area(self.Ma)*positive(ratio, "", "the ratio")
        supersonic = self.Ma > 1 if supersonic is None else supersonic
        if goal < 1 - Num("1e-30"):
            raise ValueError(f"the gas doesn't fit through. The smallest ratio is {1/self._area(self.Ma):.6}")
        if goal <= 1 + Num("1e-30"):
            return self._to_mach(Num(1))

        def miss(x):
            Ma = 1/x if supersonic else x
            slope = self._area(Ma)*(Ma*Ma - 1)/(Ma*self._warmer(Ma))
            return self._area(Ma) - goal, slope*(-Ma*Ma if supersonic else 1)
        x = _root(miss, Num(10)**-9, Num(1))
        return self._to_mach(1/x if supersonic else x)


@exact
def diamond_airfoil(Ma, attack=0, half_angle=0, gamma="1.4"):
    """Lift and drag of a thin wing that is faster than sound, from its shocks and expansions.

    Parameters
    ----------
    Ma : number
        The Mach number, above 1.
    attack : number or str, optional
        The angle of attack, in degrees.
    half_angle : number or str, optional
        Half of the angle at the front edge, in degrees. The wing is a diamond that is thickest in the
        middle, and 0 is a flat plate.
    gamma : number, optional
        The heat capacity ratio.

    Returns
    -------
    dict
        "lift" and "drag" are the coefficients, and "pressures" has the pressure coefficients of the
        four sides: front above, back above, front below and back below.

    Raises
    ------
    ValueError
        If the shock doesn't stay at the front edge.

    See Also
    --------
    GasFlow : The shocks and expansions one by one.
    Wing : Wings that are slower than sound.

    Notes
    -----
    The drag is the wave drag. Friction comes on top of it.

    Examples
    --------
    >>> plate = diamond_airfoil(3, attack=5)
    >>> f"{plate['lift']:.4}, {plate['drag']:.4}"
    '0.1243, 0.01088'
    """
    a, w = angle(attack), angle(half_angle)
    if w < 0 or w >= pi()/4:
        raise ValueError("the half angle must be from 0 to 45 degrees")
    air = GasFlow(Ma, 1, 1, gamma)
    air._need_supersonic()
    turn = Quantity(1, "rad")
    above = air.turn(turn*(w - a))
    below = air.turn(turn*(w + a))
    sides = [above, above.turn(turn*(-2*w)), below, below.turn(turn*(-2*w))]
    push = air.gamma*air.Ma**2/2
    front_up, back_up, front_down, back_down = ((side._p - 1)/push for side in sides)
    normal = (front_down + back_down - front_up - back_up)/2
    along = tan(w)*(front_up + front_down - back_up - back_down)/2
    return {"lift": normal*cos(a) - along*sin(a), "drag": normal*sin(a) + along*cos(a),
            "pressures": [front_up, back_up, front_down, back_down]}
