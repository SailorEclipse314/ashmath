"""Flows without friction in the plane: around cylinders and airfoils, from sources and vortices."""

from ..calculus.roots import polyroots
from ..calculus.vector_calculus import VectorField, _formula_n, _n_part
from ..core.functions import asin, atan2, cos, ln, pi, sin, sqrt
from ..core.num import I, Num
from ..core.vector import Vector
from .given_exactly import angle, exact

__all__ = ["PotentialFlow", "JoukowskiAirfoil"]


# Complex numbers as pairs (real, imaginary), so that sliders and symbols work in them.

def _times(a, b):
    return a[0]*b[0] - a[1]*b[1], a[0]*b[1] + a[1]*b[0]


def _over_one(a):
    size = a[0]*a[0] + a[1]*a[1]
    return a[0]/size, -a[1]/size


def _power(a, n):
    if n < 0:
        a, n = _over_one(a), -n
    result = a if n else (1, 0)
    for _ in range(n - 1):
        result = _times(result, a)
    return result


def _number(x):
    """x as a Num, but a slider or a symbol stays as it is."""
    return Num(x) if isinstance(x, (int, float, str)) else x


def _zero(x):
    return isinstance(x, (int, Num)) and x == 0


def _place(at):
    if len(at) != 2:
        raise ValueError("a place in the plane has two numbers, like (1, 0)")
    return _number(at[0]), _number(at[1])


class PotentialFlow:
    """A flow in the plane without friction and without turning, such as water around a cylinder.

    Make simple flows with the functions below and add them up. The sum is a flow too.

    Parameters
    ----------
    terms : list, optional
        For the functions below. PotentialFlow() is a fluid at rest.

    See Also
    --------
    JoukowskiAirfoil : The flow around a wing.
    BoundaryLayer : What friction does near a wall.
    navier_stokes_residual : Checks any flow, also with friction.
    VectorField : What .velocity is.

    Notes
    -----
    The flows are in plain numbers, so use one system of units, such as SI. Angles are in degrees.

    .velocity is a VectorField, and .potential, .stream, .speed and .pressure_coefficient are
    functions of x and y, so all of them can be plotted, differentiated and printed. The fluid moves
    along the lines where .stream is constant. The potential and the stream function jump on the line
    to the left of a source or vortex, but the velocity doesn't.

    Circulation counts as positive if it goes around counterclockwise. In a stream to the right, the
    lift points up if the circulation is negative.

    Examples
    --------
    >>> flow = PotentialFlow.cylinder(speed=1, radius=1)
    >>> flow.velocity(0, 1)
    Vector(2, 0)
    >>> flow.stagnation_points()
    [Vector(-1, 0), Vector(1, 0)]
    >>> flow.pressure_coefficient(0, 1)
    Num('-3')

    A source in a stream, which makes the shape of a round nose:

    >>> nose = PotentialFlow.uniform(2) + PotentialFlow.source(4*pi())
    >>> nose.stagnation_points()
    [Vector(-1, 0)]

    A plot of the paths of the fluid::

        p = Plot(x=(-3, 3), y=(-2, 2))
        p.flow(flow.velocity)
        p.draw(Circle((0, 0), 1))
        p.show()
    """

    # u - iv is the sum of c*(z - a)**n over all terms (c, a, n), with c and a as pairs.

    def __init__(self, terms=()):
        self._terms = [t for t in terms if not (_zero(t[0][0]) and _zero(t[0][1]))]

    # ---- simple flows ----

    @classmethod
    def uniform(cls, speed, direction=0):
        """The same velocity everywhere.

        Parameters
        ----------
        speed : number
            How fast it is.
        direction : number or str, optional
            The angle from the x axis, in degrees.

        Returns
        -------
        PotentialFlow
            The flow.

        Examples
        --------
        >>> PotentialFlow.uniform(3).velocity(5, 7)
        Vector(3, 0)
        """
        speed, turn = _number(speed), angle(direction)
        return cls([((speed*cos(turn), -speed*sin(turn)), (Num(0), Num(0)), 0)])

    @classmethod
    def source(cls, strength, at=(0, 0)):
        """Fluid that comes out of a point, or goes into it if the strength is negative.

        Parameters
        ----------
        strength : number
            The area that comes out per time.
        at : tuple, optional
            Where it is.

        Returns
        -------
        PotentialFlow
            The flow.

        Examples
        --------
        >>> PotentialFlow.source(2*pi()).velocity(2, 0)
        Vector(0.5, 0)
        """
        return cls([((_number(strength)/(2*pi()), Num(0)), _place(at), -1)])

    @classmethod
    def vortex(cls, circulation, at=(0, 0)):
        """Fluid that goes around a point.

        Parameters
        ----------
        circulation : number
            Speed times the length of the circle. Above 0 it is counterclockwise.
        at : tuple, optional
            Where it is.

        Returns
        -------
        PotentialFlow
            The flow.

        Examples
        --------
        >>> PotentialFlow.vortex(2*pi()).velocity(2, 0)
        Vector(0, 0.5)
        """
        return cls([((Num(0), -_number(circulation)/(2*pi())), _place(at), -1)])

    @classmethod
    def doublet(cls, strength, direction=0, at=(0, 0)):
        """A source and an equally strong sink that are very close together.

        Parameters
        ----------
        strength : number
            How much flows, times the distance from the sink to the source.
        direction : number or str, optional
            The angle of the line from the sink to the source, in degrees.
        at : tuple, optional
            Where it is.

        Returns
        -------
        PotentialFlow
            The flow.

        Examples
        --------
        >>> PotentialFlow.doublet(2*pi()).velocity(2, 0)
        Vector(0.25, 0)
        """
        size, turn = _number(strength)/(2*pi()), angle(direction)
        return cls([((size*cos(turn), size*sin(turn)), _place(at), -2)])

    @classmethod
    def corner(cls, strength, n=2):
        """The flow in a corner of 180/n degrees, between the x axis and another wall.

        Parameters
        ----------
        strength : number
            The potential is strength*r**n on the x axis.
        n : int, optional
            1 or more. For 2, the walls are the x axis and the y axis, or it is a stream that meets
            a flat wall.

        Returns
        -------
        PotentialFlow
            The flow.

        Raises
        ------
        ValueError
            If n isn't a whole number above 0.

        Examples
        --------
        >>> PotentialFlow.corner(1).velocity
        lambda x, y: Vector(2*x, -2*y)
        """
        if n != int(n) or n < 1:
            raise ValueError("n must be a whole number above 0")
        return cls([((int(n)*_number(strength), Num(0)), (Num(0), Num(0)), int(n) - 1)])

    @classmethod
    def cylinder(cls, speed, radius, circulation=0):
        """A stream to the right around a cylinder at (0, 0).

        Parameters
        ----------
        speed : number
            The speed far away.
        radius : number
            The radius of the cylinder.
        circulation : number, optional
            How much fluid goes around it, for a cylinder that spins.

        Returns
        -------
        PotentialFlow
            The flow. What it says about the inside of the cylinder means nothing.

        Examples
        --------
        The lift of a cylinder that spins clockwise, with rho = 1.2:

        >>> PotentialFlow.cylinder(speed=10, radius=1, circulation=-5).force(density="1.2")
        Vector(0, 60)
        """
        return cls.uniform(speed).around_cylinder(radius) + cls.vortex(circulation)

    # ---- making new flows from others ----

    def __add__(self, other):
        if not isinstance(other, PotentialFlow):
            return NotImplemented
        return PotentialFlow(self._terms + other._terms)

    def __mul__(self, number):
        number = _number(number)
        return PotentialFlow([((c[0]*number, c[1]*number), a, n) for c, a, n in self._terms])

    __rmul__ = __mul__

    def __neg__(self):
        return self * -1

    def __sub__(self, other):
        return self + -other if isinstance(other, PotentialFlow) else NotImplemented

    def __repr__(self):
        return f"<PotentialFlow: {self.velocity!r}>" if self._terms else "<PotentialFlow: at rest>"

    def with_wall(self):
        """The same flow above a wall along the x axis, by the method of images.

        Returns
        -------
        PotentialFlow
            The flow with a mirror image of every source, vortex and doublet below the wall.

        Raises
        ------
        ValueError
            If a stream goes through the wall.

        Examples
        --------
        A vortex above the ground moves along it, because of its image:

        >>> flow = PotentialFlow.vortex(1, at=(0, 1)).with_wall()
        >>> flow.velocity(3, 0)[1]
        Num('0')
        """
        images = []
        for c, a, n in self._terms:
            if n < 0:
                images.append(((c[0], -c[1]), (a[0], -a[1]), n))
            elif not _zero(c[1]):
                raise ValueError("a stream goes through the wall. Only one along the x axis fits")
        return PotentialFlow(self._terms + images)

    def around_cylinder(self, radius):
        """The same flow with a cylinder at (0, 0) in it, by the circle theorem.

        Parameters
        ----------
        radius : number
            The radius of the cylinder. All sources and vortices must be outside.

        Returns
        -------
        PotentialFlow
            The flow around the cylinder.

        Raises
        ------
        ValueError
            If a source or vortex is inside the cylinder, or if there is a doublet or a corner.

        Examples
        --------
        >>> flow = PotentialFlow.source(1, at=(2, 0)).around_cylinder(1)
        >>> x, y = Num("0.6"), Num("0.8")
        >>> abs(flow.velocity(x, y).dot(Vector(x, y))) < 1e-45      # nothing flows into it
        True
        """
        square = _number(radius)**2
        new = []
        for (re, im), a, n in self._terms:
            middle = (Num(0), Num(0))
            if n == 0:
                new.append(((-re*square, im*square), middle, -2))
            elif n == -1:
                size = a[0]*a[0] + a[1]*a[1]
                if isinstance(size, Num) and isinstance(square, Num) and size <= square:
                    raise ValueError("a source or vortex is inside the cylinder")
                new.append(((re, -im), (a[0]*square/size, a[1]*square/size), -1))
                new.append(((-re, im), middle, -1))
            else:
                raise ValueError("this works for streams, sources and vortices, "
                                 "not for doublets and corners")
        return PotentialFlow(self._terms + new)

    # ---- what the flow does at each place ----

    def _parts(self, x, y):
        """The velocity as (u, -v)."""
        re = im = Num(0)
        for c, a, n in self._terms:
            part = c if n == 0 else _times(c, _power((x - a[0], y - a[1]), n))
            re, im = re + part[0], im + part[1]
        return re, im

    def _whole(self, x, y, which):
        """The potential (0) or the stream function (1)."""
        total = Num(0)
        for c, a, n in self._terms:
            z = x - a[0], y - a[1]
            if n == -1:                       # each half only where it is needed: it jumps
                size, turn = (lambda: ln(z[0]**2 + z[1]**2)/2), (lambda: atan2(z[1], z[0]))
                first, second = (size, turn) if which == 0 else (turn, size)
                if not _zero(c[0]):
                    total = total + c[0]*first()
                if not _zero(c[1]):
                    total = total + (-c[1] if which == 0 else c[1])*second()
            else:
                part = _times(c, _power(z, n + 1))
                total = total + part[which]/(n + 1)
        return total

    @staticmethod
    def _function(f):
        return _formula_n(_n_part(f, ["x", "y"]))

    @property
    def velocity(self):
        """The velocity, a VectorField."""
        return VectorField(self._function(lambda x, y: self._parts(x, y)[0]),
                           self._function(lambda x, y: -self._parts(x, y)[1]))

    @property
    def potential(self):
        """The potential, a function of x and y. The velocity is its gradient."""
        return self._function(lambda x, y: self._whole(x, y, 0))

    @property
    def stream(self):
        """The stream function of x and y. It is constant along the paths of the fluid, and its
        difference between two paths is what flows between them."""
        return self._function(lambda x, y: self._whole(x, y, 1))

    @property
    def speed(self):
        """The speed, a function of x and y."""
        def f(x, y):
            u, v = self._parts(x, y)
            return sqrt(u*u + v*v)
        return self._function(f)

    def _far(self):
        """The velocity far away, as (u, -v)."""
        if any(n > 0 for c, a, n in self._terms):
            raise ValueError("far away the speed of this flow has no limit")
        terms = [c for c, a, n in self._terms if n == 0]
        return sum((c[0] for c in terms), Num(0)), sum((c[1] for c in terms), Num(0))

    @property
    def pressure_coefficient(self):
        """The pressure without units, a function of x and y: 1 where the fluid stops, 0 where it is
        as fast as far away, and below 0 where it is faster."""
        u, v = self._far()
        square = u*u + v*v
        if _zero(square):
            raise ValueError("this needs a stream that goes on far away. Add PotentialFlow.uniform")

        def f(x, y):
            a, b = self._parts(x, y)
            return 1 - (a*a + b*b)/square
        return self._function(f)

    def pressure(self, density, stagnation=0):
        """The pressure from Bernoulli's equation.

        Parameters
        ----------
        density : number
            The density of the fluid.
        stagnation : number, optional
            The pressure where the fluid stops.

        Returns
        -------
        function
            The pressure, a function of x and y.

        Examples
        --------
        >>> PotentialFlow.uniform(2).pressure(density=1000, stagnation=101325)(0, 0)
        Num('99325')
        """
        density, stagnation = _number(density), _number(stagnation)

        def f(x, y):
            a, b = self._parts(x, y)
            return stagnation - density*(a*a + b*b)/2
        return self._function(f)

    # ---- the flow as a whole ----

    @property
    def circulation(self):
        """How much fluid goes around everything, counterclockwise."""
        return -2*pi()*sum((c[1] for c, a, n in self._terms if n == -1), Num(0))

    @property
    def outflow(self):
        """How much fluid comes out of all sources together."""
        return 2*pi()*sum((c[0] for c, a, n in self._terms if n == -1), Num(0))

    def force(self, density):
        """The force on a body in a stream, for each unit of its length: Kutta and Joukowski.

        Parameters
        ----------
        density : number
            The density of the fluid.

        Returns
        -------
        Vector
            The force. It is at a right angle to the stream, so there is no drag, which real fluids
            have because of friction.

        Raises
        ------
        ValueError
            If more comes out of the sources than goes in, so that there is no closed body.

        Notes
        -----
        The body is what holds all sources, vortices and doublets.

        Examples
        --------
        >>> PotentialFlow.cylinder(speed=10, radius=1).force(density=1000)
        Vector(0, 0)
        """
        u, v = self._far()
        out = self.outflow
        if abs(out) > Num(10)**(5 - Num.precision)*(1 + abs(self.circulation)):
            raise ValueError("fluid comes out of the sources, so there is no closed body")
        size = _number(density)*self.circulation
        return Vector(-size*v, -size*u)

    def stagnation_points(self):
        """Where the fluid stops.

        Returns
        -------
        list of Vector
            The places where the velocity is 0, from left to right. For a cylinder that spins fast,
            one of the two is inside it.

        Examples
        --------
        >>> PotentialFlow.cylinder(speed=1, radius=1, circulation=-4*pi()).stagnation_points()
        [Vector(0, -1)]
        """
        old = Num.precision
        Num.precision = 2*old + 10             # double roots lose half of the digits
        try:
            groups, near = [], Num(10)**(3 - old//2)
            for z in self._stops():
                group = next((g for g in groups if abs(z - g[0]) <= near*abs(z)), None)
                if group:
                    group.append(z)
                else:
                    groups.append([z])
            found = [sum(group)/len(group) for group in groups]
            Num.precision = old - 3            # pi and what you gave have old digits
            tiny = Num(10)**(3 - old)
            points = [Vector(*(Num(0) if abs(part) < tiny else part + 0 for part in (z.real, z.imag)))
                      for z in found]
        finally:
            Num.precision = old
        return sorted(points, key=lambda p: (p[0], p[1]))

    def _stops(self):
        """The roots of the velocity times all (z - a)**n below it."""
        terms = [(c[0] + I*c[1], a[0] + I*a[1], n) for c, a, n in self._terms]
        below = {}
        for c, a, n in terms:
            if n < 0:
                below[a] = max(below.get(a, 0), -n)
        total = [Num(0)]
        for c, a, n in terms:
            part = [c]
            for b, power in below.items():
                for _ in range(power - (-n if n < 0 and b == a else 0)):
                    part = _longer(part, b)
            for _ in range(max(n, 0)):
                part = _longer(part, a)
            total = [(total[k] if k < len(total) else 0) + (part[k] if k < len(part) else 0)
                     for k in range(max(len(total), len(part)))]
        size = max(abs(c) for c in total)
        while total and abs(total[-1]) <= size*Num(10)**(10 - Num.precision):
            total.pop()
        if len(total) < 2:
            return []
        near = Num(10)**(-Num.precision//3)
        return [z for z in polyroots(total[::-1]) if all(abs(z - a) > near for a in below)]


def _longer(p, a):
    """The polynomial p (constant part first) times (z - a)."""
    return [(p[k - 1] if k else 0) - (a*p[k] if k < len(p) else 0) for k in range(len(p) + 1)]


class JoukowskiAirfoil:
    """A wing in a flow without friction, made from a circle by Joukowski's map z + 1/z.

    Parameters
    ----------
    thickness : number, optional
        How far the center of the circle is left of 0. 0 is a thin plate, and 0.1 makes a wing about
        12 % as thick as long.
    camber : number, optional
        How far the center is above 0. It bends the wing.

    Raises
    ------
    ValueError
        If the thickness is below 0 or both are 1 or more.

    See Also
    --------
    PotentialFlow : Flows around cylinders, and from sources and vortices.
    physics_equations : Has the lift of thin wings and much more.

    Notes
    -----
    The sharp trailing edge is at (2, 0), and the wing is about 4 long. .chord is its exact length from
    left to right. The stream comes from the left with the speed 1, at an angle of attack in degrees.

    The circulation is the one for which the flow leaves the trailing edge smoothly, which is the Kutta
    condition. Real wings behave like this up to about 10 to 15 degrees, and then they stall.

    Examples
    --------
    >>> wing = JoukowskiAirfoil(thickness="0.1", camber="0.1")
    >>> f"{wing.lift_coefficient(5):.5}"
    '1.2181'

    Without thickness and camber it is a plate, whose lift is 2 pi sin(angle):

    >>> plate = JoukowskiAirfoil(0, 0)
    >>> plate.lift_coefficient(30) == pi()
    True
    >>> plate.surface(180)
    Vector(-2, 0)

    A plot of the wing::

        p = Plot()
        p.parametric(wing.surface, t=(0, 360))
        p.show()
    """

    def __init__(self, thickness=0.1, camber=0):
        self.thickness, self.camber = Num(thickness), Num(camber)
        if self.thickness < 0:
            raise ValueError("the thickness can't be below 0")
        if self.thickness >= 1 or abs(self.camber) >= 1:
            raise ValueError("the thickness and the camber must be below 1")
        self._center = -self.thickness + I*self.camber

    @property
    @exact
    def radius(self):
        """The radius of the circle that the map turns into the wing."""
        return abs(1 - self._center)

    def __repr__(self):
        return f"JoukowskiAirfoil(thickness={self.thickness}, camber={self.camber})"

    def _on_circle(self, t):
        turn = angle(t, "t")
        return self._center + self.radius*(cos(turn) + I*sin(turn))

    @property
    def surface(self):
        """The points of the wing, a function of the angle t on the circle, from 0 to 360 degrees. It
        starts near the trailing edge and goes over the top first."""
        @exact
        def place(t):
            z = self._on_circle(t)
            z = z + 1/z
            return Vector(z.real, z.imag)
        place._names = ["t"]
        return place

    @property
    @exact
    def chord(self):
        """How long the wing is, from its leftmost point to the trailing edge."""
        if self.camber == 0:
            front = 1 + 2*self.thickness
            return 2 + front + 1/front
        low, high = Num(90), Num(270)         # the slope of x along the circle changes its sign once

        def slope(t):
            z = self._on_circle(t)
            return ((1 - 1/z**2)*I*(z - self._center)).real
        for _ in range(4*Num.precision):
            middle = (low + high)/2
            low, high = (middle, high) if slope(middle) < 0 else (low, middle)
        return 2 - self.surface(low)[0]

    @exact
    def circulation(self, attack):
        """The circulation around the wing, for a stream with the speed 1.

        Parameters
        ----------
        attack : number or str
            The angle of attack, in degrees.

        Returns
        -------
        Num
            The circulation. It is below 0, so clockwise, if the lift points up.

        Examples
        --------
        >>> JoukowskiAirfoil(0).circulation(30) == -2*pi()
        True
        """
        return -4*pi()*self.radius*sin(angle(attack) + asin(self.camber/self.radius))

    @exact
    def lift_coefficient(self, attack):
        """The lift, divided by rho*v**2/2 and the length of the wing.

        Parameters
        ----------
        attack : number or str
            The angle of attack, in degrees.

        Returns
        -------
        Num
            The lift coefficient.

        Examples
        --------
        A wing without camber has no lift if the stream comes straight from the front:

        >>> JoukowskiAirfoil(0.1).lift_coefficient(0)
        Num('0')
        """
        return -2*self.circulation(attack)/self.chord

    def _speed(self, z, attack):
        """u - iv at a place z on or outside the circle."""
        turn = angle(attack)
        stream = cos(turn) - I*sin(turn)
        from_center = z - self._center
        on_circle = (stream - self.radius**2*(cos(turn) + I*sin(turn))/from_center**2
                     - I*self.circulation(attack)/(2*pi()*from_center))
        return on_circle/(1 - 1/z**2)

    @exact
    def velocity(self, x, y, attack=0):
        """The velocity at a place outside the wing, for a stream with the speed 1.

        Parameters
        ----------
        x, y : number
            The place.
        attack : number or str, optional
            The angle of attack, in degrees.

        Returns
        -------
        Vector
            The velocity.

        Raises
        ------
        ValueError
            If the place is inside the wing.

        Examples
        --------
        >>> above, below = (JoukowskiAirfoil().velocity(0, y, attack=5) for y in (1, -1))
        >>> above[0] > 1 > below[0]
        True
        """
        z = Num(x) + I*Num(y)
        root = sqrt(z*z/4 - 1)
        z = max((z/2 + root, z/2 - root), key=lambda place: abs(place - self._center))
        if abs(z - self._center) < self.radius*(1 - Num(10)**(5 - Num.precision)):
            raise ValueError("this place is inside the wing")
        speed = self._speed(z, attack)
        return Vector(speed.real, -speed.imag)

    @exact
    def pressure_coefficient(self, t, attack=0):
        """The pressure at a point of the surface: 1 where the fluid stops, below 0 where it is fast.

        Parameters
        ----------
        t : number
            Which point, as in surface(t).
        attack : number or str, optional
            The angle of attack, in degrees.

        Returns
        -------
        Num
            The pressure coefficient.

        Examples
        --------
        >>> JoukowskiAirfoil(0.1).pressure_coefficient(180)     # the front
        Num('1')
        """
        return 1 - abs(self._speed(self._on_circle(t), attack))**2
