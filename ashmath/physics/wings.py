"""Wings that are slower than sound: thin airfoils, airfoils of any shape, and whole wings."""

from ..calculus.derivatives import derivative
from ..calculus.integrals import integral
from ..core import float_functions as floats
from ..core.functions import cos, pi, sin, sqrt
from ..core.matrix import Matrix, solve
from ..core.num import Num
from ..core.vector import Vector
from .given_exactly import angle, exact, in_unit, positive
from .quantities import Quantity

__all__ = ["ThinAirfoil", "Airfoil", "Wing"]


def _naca(digits):
    """The numbers in a NACA name: the camber, its place and the thickness, as parts of the chord."""
    text = str(digits).upper().replace("NACA", "").strip()
    if len(text) != 4 or not text.isdigit():
        raise ValueError('this needs the four digits of a NACA airfoil, like "2412"')
    m, p, t = Num(int(text[0]))/100, Num(int(text[1]))/10, Num(int(text[2:]))/100
    if m and not p:
        raise ValueError("the second digit says where the camber is, so it can't be 0 here")
    return text, m, p if m else Num(0), t


def _camber(m, p, x):
    """The height and the slope of the middle line of a NACA airfoil."""
    if not m:
        return 0*x, 0*x
    if x < p:
        return m*(2*p*x - x*x)/(p*p), 2*m*(p - x)/(p*p)
    rest = (1 - p)*(1 - p)
    return m*(1 - 2*p + 2*p*x - x*x)/rest, 2*m*(p - x)/rest


class ThinAirfoil:
    """The lift of a thin wing from the shape of its middle line, by the theory of Glauert.

    Parameters
    ----------
    camber : function, optional
        The height of the middle line as a function of x, which goes from 0 at the front to 1 at the
        back. Without it, the wing is flat.
    corners : list of numbers, optional
        Where between 0 and 1 the function changes its formula, such as the hinge of a flap.

    Raises
    ------
    TypeError
        If camber isn't a function.

    See Also
    --------
    Airfoil : Airfoils with a thickness, and the pressure on them.
    Wing : Wings that end somewhere.
    JoukowskiAirfoil : A shape whose flow is known exactly.

    Notes
    -----
    The lift coefficient is 2*pi*(attack - zero_lift_angle). It is good for thin wings up to about 10
    degrees. .moment_coefficient is around the quarter chord, where it doesn't depend on the angle, and
    is below 0 if it turns the nose down.

    Examples
    --------
    >>> wing = ThinAirfoil.naca("2412")
    >>> f"{wing.zero_lift_angle:.4}, {wing.moment_coefficient:.4}"
    '-2.077 deg, -0.05312'
    >>> f"{wing.lift_coefficient(4):.4}"
    '0.6664'

    A curved plate that is 4 % high in the middle:

    >>> curved = ThinAirfoil(lambda x: 4*Num("0.04")*x*(1 - x))
    >>> f"{curved.lift_coefficient(0)/pi():.6}"
    '0.16'
    """

    def __init__(self, camber=None, corners=()):
        if camber is not None and not callable(camber):
            raise TypeError("the camber must be a function of x, like lambda x: x*(1 - x)/10")
        self.camber = camber or (lambda x: 0*x)
        self._slope = derivative(self.camber) if camber else (lambda x: Num(0))
        self._corners = sorted(Num(c) for c in corners)
        if any(not 0 < c < 1 for c in self._corners):
            raise ValueError("the corners must be between 0 and 1")
        self._found = {}

    @classmethod
    def naca(cls, digits):
        """The middle line of a NACA airfoil with four digits.

        Parameters
        ----------
        digits : str
            Such as "2412". The thickness, the last two digits, doesn't matter here.

        Returns
        -------
        ThinAirfoil
            The airfoil.

        Raises
        ------
        ValueError
            If it isn't four digits.

        Examples
        --------
        >>> ThinAirfoil.naca("0012").lift_coefficient(0)
        0
        """
        _, m, p, _ = _naca(digits)
        if not m:
            return cls()
        wing = cls(lambda x: _camber(m, p, x)[0], [p])
        wing._slope = lambda x: _camber(m, p, x)[1]
        return wing

    @classmethod
    def with_flap(cls, hinge, down):
        """A flat wing whose back part is turned down, such as a flap or a rudder.

        Parameters
        ----------
        hinge : number
            Where the flap starts, as a part of the chord from the front.
        down : number or str
            The angle of the flap, in degrees.

        Returns
        -------
        ThinAirfoil
            The airfoil.

        Examples
        --------
        >>> f"{ThinAirfoil.with_flap(0.8, down=10).lift_coefficient(0):.4}"
        '0.6029'
        """
        hinge, slope = in_unit(hinge, "", "the hinge"), -angle(down)
        wing = cls(lambda x: slope*(x - hinge) if x > hinge else 0*x, [hinge])
        wing._slope = lambda x: slope if x > hinge else Num(0)
        return wing

    def _mean(self, weight):
        """1/pi times the integral of the slope times weight(theta), from 0 to pi, x = (1 - cos(theta))/2."""
        ends = [Num(0), *((1 - 2*c).acos() for c in self._corners), pi()]
        total = Num(0)
        for low, high in zip(ends, ends[1:]):
            # one formula is used in each part, also right at its ends
            tiny = (high - low)*Num(10)**(-Num.precision//2)
            first, last = ((1 - cos(t))/2 for t in (low + tiny, high - tiny))

            def f(t):
                x = (1 - cos(t))/2
                return self._slope(max(first, min(last, x)))*weight(t)
            total += integral(low, high, f)
        return total/pi()

    def _kept(self, name, weight):
        if name not in self._found:
            self._found[name] = self._mean(weight)
        return self._found[name]

    def coefficient(self, n):
        """Glauert's coefficient A_n of the vortices, for n of 1 or more.

        Parameters
        ----------
        n : int
            Which one.

        Returns
        -------
        Num
            It doesn't depend on the angle of attack, which is only in A_0.

        Examples
        --------
        >>> f"{ThinAirfoil(lambda x: x*(1 - x)/5).coefficient(1):.6}"
        '0.2'
        """
        if n != int(n) or n < 1:
            raise ValueError("n must be a whole number above 0")
        return self._kept(int(n), lambda t: 2*cos(int(n)*t))

    @property
    def zero_lift_angle(self):
        """The angle of attack where there is no lift, below 0 if the wing is bent up."""
        return Quantity(self._kept("zero", lambda t: 1 - cos(t)), "rad").to("deg")

    def lift_coefficient(self, attack):
        """The lift, divided by rho*v**2/2 and the area.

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
        >>> f"{ThinAirfoil().lift_coefficient(5):.4}"
        '0.5483'
        """
        return 2*pi()*(angle(attack) - angle(self.zero_lift_angle))

    @property
    def moment_coefficient(self):
        """The moment around the quarter chord, divided by rho*v**2/2, the area and the chord."""
        return pi()*(self.coefficient(2) - self.coefficient(1))/4

    def center_of_pressure(self, attack):
        """Where the lift acts, as a part of the chord from the front.

        Parameters
        ----------
        attack : number or str
            The angle of attack, in degrees.

        Returns
        -------
        Num
            0.25 for a flat wing. It can be behind or in front of the wing.

        Examples
        --------
        >>> ThinAirfoil().center_of_pressure(5)
        0.25
        """
        return Num(1)/4 - self.moment_coefficient/self.lift_coefficient(attack)


class Airfoil:
    """The flow around a wing of any shape, without friction: lift, moment and the pressure on it.

    Parameters
    ----------
    points : list of (x, y)
        Points around the shape, from the trailing edge once around and back to it. About 100 of them,
        closer together at both ends, are enough. The trailing edge must be a corner.
    name : str, optional
        A name to print.

    Raises
    ------
    ValueError
        If there are fewer than 10 points, if it isn't closed, if two neighbors are the same, or if
        there is no corner where it starts.

    See Also
    --------
    ThinAirfoil : The theory for thin wings.
    JoukowskiAirfoil : A shape whose flow is known exactly.
    Wing : Wings that end somewhere.

    Notes
    -----
    Vortices along the straight lines between the points stop the air from going through, and it leaves
    the trailing edge smoothly (Kutta's condition). This is a vortex panel method. With 200 points the
    lift is right to about half a percent, or 2 percent if the back ends in a cusp. The answers are
    rounded to 6 digits. There is no friction, so there is no drag and no stall.

    .chord is the length from the front to the trailing edge, and .points are the points.

    Examples
    --------
    >>> wing = Airfoil.naca("2412")
    >>> f"{wing.lift_coefficient(4):.3}, {wing.zero_lift_angle:.3}"
    '0.739, -2.15 deg'

    A plot of the pressure, with low pressure up::

        places, pressures = zip(*wing.pressures(attack=4))
        p = Plot(title="Pressure coefficient, times -1")
        p.points([x for x, y in places], [-c for c in pressures], line=True)
        p.show()
    """

    def __init__(self, points, name=""):
        places = [(float(Num(p[0])), float(Num(p[1]))) for p in points]
        if len(places) < 10:
            raise ValueError("an airfoil needs at least 10 points")
        size = max(x for x, _ in places) - min(x for x, _ in places)
        if floats.dist(places[0], places[-1]) > size/100:
            raise ValueError("the points must go once around, from the trailing edge back to it")
        places[-1] = places[0]
        if any(floats.dist(a, b) < size*1e-9 for a, b in zip(places, places[1:])):
            raise ValueError("two neighboring points are the same")
        turned = sum(a[0]*b[1] - b[0]*a[1] for a, b in zip(places, places[1:]))
        if turned > 0:
            places.reverse()                 # clockwise, so along the lower side first
        up, down = (floats.atan2(places[k][1] - places[0][1], places[0][0] - places[k][0]) for k in (-2, 1))
        if abs(floats.remainder(up - down, 2*floats.pi)) > floats.pi/2:
            raise ValueError("the points must start at the trailing edge, where the two sides meet in a corner")
        self._places, self.name = places, name
        self._flows = None
        self.chord = Num(repr(max(floats.dist(p, places[0]) for p in places)))

    @classmethod
    def naca(cls, digits, points=201):
        """A NACA airfoil with four digits.

        Parameters
        ----------
        digits : str
            "2412" has a camber of 2 % at 40 % of the chord, and is 12 % thick.
        points : int, optional
            How many points to use.

        Returns
        -------
        Airfoil
            With the chord 1 and a sharp trailing edge.

        Raises
        ------
        ValueError
            If it isn't four digits, or the thickness is 0.

        Examples
        --------
        >>> Airfoil.naca("0012")
        <NACA 0012: 201 points>
        """
        text, m, p, t = _naca(digits)
        if not t:
            raise ValueError("a flat airfoil has no inside. Use ThinAirfoil.naca")
        if points != int(points) or points < 11:
            raise ValueError("this needs at least 11 points")
        m, p, t = float(m), float(p), float(t)
        found, half = [], int(points)//2
        for k in range(-half, half + 1):
            x = (1 + floats.cos(floats.pi*(1 - abs(k)/half)))/2
            y = 5*t*(0.2969*floats.sqrt(x) - 0.1260*x - 0.3516*x**2 + 0.2843*x**3 - 0.1036*x**4)
            height, slope = _camber(m, p, x)
            turn = floats.atan(slope)
            side = 1 if k > 0 else -1
            found.append((x - side*y*floats.sin(turn), height + side*y*floats.cos(turn)))
        return cls(found, f"NACA {text}")

    def __repr__(self):
        return f"<{self.name or 'Airfoil'}: {len(self._places)} points>"

    @property
    def points(self):
        """The points around the shape, as Vectors. They go along the lower side first."""
        return [Vector(x, y) for x, y in self._places]

    # ---- the flow ----

    def _solve(self):
        """For a wind along x and one along y with the speed 1: the speed along each line. The flow for
        any angle is made of these two."""
        if self._flows is not None:
            return self._flows
        ends = self._places
        n = len(ends) - 1
        middle = [((a[0] + b[0])/2, (a[1] + b[1])/2) for a, b in zip(ends, ends[1:])]
        long = [floats.dist(a, b) for a, b in zip(ends, ends[1:])]
        way = [floats.atan2(b[1] - a[1], b[0] - a[0]) for a, b in zip(ends, ends[1:])]
        across = [[0.0]*(n + 1) for _ in range(n + 1)]        # what each vortex does, through and along
        along = [[0.0]*(n + 1) for _ in range(n)]
        for i in range(n):
            for j in range(n):
                if i == j:
                    n1, n2, t1, t2 = -1.0, 1.0, floats.pi/2, floats.pi/2
                else:                                         # Kuethe and Chow
                    dx, dy, s = middle[i][0] - ends[j][0], middle[i][1] - ends[j][1], long[j]
                    cj, sj = floats.cos(way[j]), floats.sin(way[j])
                    A, B = -dx*cj - dy*sj, dx*dx + dy*dy
                    C, D = floats.sin(way[i] - way[j]), floats.cos(way[i] - way[j])
                    E = dx*sj - dy*cj
                    F = floats.log(1 + s*(s + 2*A)/B)
                    G = floats.atan2(E*s, B + A*s)
                    twice = way[i] - 2*way[j]
                    P = dx*floats.sin(twice) + dy*floats.cos(twice)
                    Q = dx*floats.cos(twice) - dy*floats.sin(twice)
                    n2 = D + Q*F/(2*s) - (A*C + D*E)*G/s
                    n1 = D*F/2 + C*G - n2
                    t2 = C + P*F/(2*s) + (A*D - C*E)*G/s
                    t1 = C*F/2 - D*G - t2
                across[i][j] += n1
                across[i][j + 1] += n2
                along[i][j] += t1
                along[i][j + 1] += t2
        across[n][0] = across[n][n] = 1.0                      # Kutta's condition
        right = [[floats.sin(w) for w in way] + [0.0], [-floats.cos(w) for w in way] + [0.0]]
        strengths = _solve_floats(across, right)
        self._flows = [[(floats.cos(w) if k == 0 else floats.sin(w))
                        + sum(a*g for a, g in zip(row, strengths[k])) for w, row in zip(way, along)]
                       for k in range(2)], middle, long, way
        return self._flows

    def _pressures(self, attack):
        turn = float(angle(attack))
        (first, second), *rest = self._solve()
        c, s = floats.cos(turn), floats.sin(turn)
        return [1 - (c*u + s*v)**2 for u, v in zip(first, second)], c, s, rest

    def pressures(self, attack=0):
        """The pressure around the wing.

        Parameters
        ----------
        attack : number or str, optional
            The angle of attack, in degrees.

        Returns
        -------
        list of (Vector, Num)
            Places on the surface and the pressure coefficient there: 1 where the air stops, below 0
            where it is faster than far away. They go along the lower side first.

        Examples
        --------
        >>> lowest = min(c for place, c in Airfoil.naca("0012").pressures(attack=8))
        >>> f"{lowest:.2}"
        '-4.1'
        """
        found, _, _, (middle, _, _) = self._pressures(attack)
        return [(Vector(x, y), _six(c)) for (x, y), c in zip(middle, found)]

    def _forces(self, attack):
        """The force along x and y, and the moment around the quarter chord, nose up."""
        found, c, s, (middle, long, way) = self._pressures(attack)
        size = float(self.chord)
        front = max(self._places, key=lambda p: floats.dist(p, self._places[0]))
        back = self._places[0]
        quarter = [front[k] + (back[k] - front[k])/4 for k in range(2)]
        fx = fy = moment = 0.0
        for cp, (x, y), length, w in zip(found, middle, long, way):
            px, py = cp*floats.sin(w)*length, -cp*floats.cos(w)*length        # inward, as they go clockwise
            fx, fy = fx + px, fy + py
            moment += (y - quarter[1])*px - (x - quarter[0])*py
        return fx/size, fy/size, moment/size**2, c, s

    def lift_coefficient(self, attack):
        """The lift, divided by rho*v**2/2 and the area.

        Parameters
        ----------
        attack : number or str
            The angle of attack, in degrees.

        Returns
        -------
        Num
            The lift coefficient, from the circulation.

        Examples
        --------
        >>> abs(Airfoil.naca("0012").lift_coefficient(0)) < 1e-5
        True
        """
        turn = float(angle(attack))
        return _six(self._slopes()[0]*floats.cos(turn) + self._slopes()[1]*floats.sin(turn))

    def _slopes(self):
        """The lift coefficients for the two winds: twice the circulation divided by the chord."""
        flows, _, long, _ = self._solve()
        return [2*sum(v*s for v, s in zip(flow, long))/float(self.chord) for flow in flows]

    @property
    def zero_lift_angle(self):
        """The angle of attack where there is no lift."""
        along, up = self._slopes()
        return Quantity(_six(floats.degrees(floats.atan(-along/up))), "deg")

    def moment_coefficient(self, attack=0):
        """The moment around the quarter chord, divided by rho*v**2/2, the area and the chord.

        Parameters
        ----------
        attack : number or str, optional
            The angle of attack, in degrees.

        Returns
        -------
        Num
            Below 0 if it turns the nose down.

        Examples
        --------
        >>> f"{Airfoil.naca('2412').moment_coefficient(4):.2}"
        '-0.061'
        """
        return _six(self._forces(attack)[2])


def _six(x):
    """A float as a Num with 6 digits."""
    return Num(f"{x:.6g}") if abs(x) > 1e-12 else Num(0)


def _solve_floats(rows, rights):
    """Gauss for one matrix and several right sides, with floats."""
    n = len(rows)
    rows = [row[:] + [right[i] for right in rights] for i, row in enumerate(rows)]
    for k in range(n):
        best = max(range(k, n), key=lambda i: abs(rows[i][k]))
        rows[k], rows[best] = rows[best], rows[k]
        top = rows[k]
        for i in range(k + 1, n):
            part = rows[i][k]/top[k]
            if part:
                rows[i] = [0.0]*(k + 1) + [a - part*b for a, b in zip(rows[i][k + 1:], top[k + 1:])]
    found = [[0.0]*n for _ in rights]
    for r, x in enumerate(found):
        for k in range(n - 1, -1, -1):
            x[k] = (rows[k][n + r] - sum(rows[k][j]*x[j] for j in range(k + 1, n)))/rows[k][k]
    return found


class Wing:
    """A whole wing with two ends, by Prandtl's lifting line: its lift and its induced drag.

    Parameters
    ----------
    span : str, Quantity or number
        The distance between the tips. A plain number is in m.
    chord : str, Quantity, number or function
        The length from front to back at the middle. It can be a function of the distance from the
        middle, with plain numbers in m.
    taper : number, optional
        The chord at the tips, divided by the one in the middle.
    twist : number, str or function, optional
        How much further the tips are turned up than the middle, in degrees. It is usually below 0. Or a
        function of the distance from the middle that gives degrees.
    airfoil : ThinAirfoil, Airfoil or JoukowskiAirfoil, optional
        What the wing looks like from the side. Without it, it is thin and flat.
    terms : int, optional
        How many terms the answer has. More are more exact.

    Raises
    ------
    ValueError
        If a length isn't above 0.

    See Also
    --------
    Airfoil : A wing from the side.
    physics_equations : Has the topics "aerodynamics" and "flight".

    Notes
    -----
    This is for straight wings that are slow, and at least about 4 times as long as wide. Both halves
    are the same.

    .span, .area and .aspect_ratio have the units that fit.

    Examples
    --------
    >>> wing = Wing("10 m", "2 m", taper=0.4)
    >>> wing.area
    Quantity('14 m^2')
    >>> f"{wing.lift_coefficient(5):.4}, {wing.efficiency(5):.4}"
    '0.4244, 0.9889'

    The ellipse has the least drag for its lift:

    >>> best = Wing.elliptic("10 m", "14 m^2")
    >>> best.efficiency(5)
    1
    >>> f"{best.lift(5, '50 m/s', '1.225 kg/m^3').to('kN'):.4}"
    '9.183 kN'
    """

    def __init__(self, span, chord, taper=1, twist=0, airfoil=None, terms=25):
        self._span = positive(span, "m", "the span")
        if terms != int(terms) or terms < 1:
            raise ValueError("this needs at least 1 term")
        self._terms = int(terms)
        if callable(chord) and not isinstance(chord, Num):
            if taper != 1:
                raise ValueError("a chord that is a function has its taper in it")
            self._chord = lambda y: in_unit(chord(y), "m", "the chord")
        else:
            root, taper = positive(chord, "m", "the chord"), in_unit(taper, "", "the taper")
            if taper < 0:
                raise ValueError("the taper can't be below 0")
            self._chord = lambda y: root*(1 - (1 - taper)*2*y/self._span)
        if callable(twist) and not isinstance(twist, Num):
            self._twist = lambda y: angle(twist(y))
        else:
            turn = angle(twist)
            self._twist = lambda y: turn*2*y/self._span
        slope, zero = 2*pi(), Num(0)
        if isinstance(airfoil, Airfoil):
            zero, slope = angle(airfoil.zero_lift_angle), floats.hypot(*airfoil._slopes())
        elif isinstance(airfoil, ThinAirfoil):
            zero = angle(airfoil.zero_lift_angle)
        elif airfoil is not None:
            zero = -(airfoil.camber/airfoil.radius).asin()
            slope = 8*pi()*airfoil.radius/airfoil.chord
        self._slope, self._zero = Num(slope), zero
        self._area = self._found = None

    @classmethod
    def elliptic(cls, span, area, **options):
        """A wing whose chord is an ellipse.

        Parameters
        ----------
        span : str, Quantity or number
            The distance between the tips. A plain number is in m.
        area : str, Quantity or number
            The area. A plain number is in m^2.
        **options
            twist, airfoil and terms, as for every Wing.

        Returns
        -------
        Wing
            The wing.

        Examples
        --------
        >>> f"{Wing.elliptic(8, 8).aspect_ratio:.6}"
        '8'
        """
        b, S = positive(span, "m", "the span"), positive(area, "m^2", "the area")
        wing = cls(b, lambda y: 4*S/(pi()*b)*sqrt(max(Num(0), 1 - (2*y/b)**2)), **options)
        wing._area = S
        return wing

    @property
    def span(self):
        """The distance between the tips."""
        return Quantity(self._span, "m")

    def _surface(self):
        if self._area is None:
            self._area = 2*integral(0, self._span/2, self._chord)
        return self._area

    @property
    def area(self):
        """The area, seen from above."""
        return Quantity(self._surface(), "m^2")

    @property
    @exact
    def aspect_ratio(self):
        """span**2/area, which is how long and thin it is."""
        return self._span**2/self._surface()

    def __repr__(self):
        return f"<Wing: span {self.span:.5}, area {self.area:.5}>"

    def _parts(self):
        """The coefficients for 1 radian of attack, and those from the twist and the camber."""
        if self._found is None or self._found[0] < Num.precision:
            n = self._terms
            rows, lift, bent = [], [], []
            for i in range(1, n + 1):
                t = pi()*i/(2*n)
                y = self._span/2*cos(t)
                if i == n:
                    y = Num(0)
                size = self._chord(y)*self._slope/(4*self._span)
                rows.append([sin(k*t)*(k*size + sin(t)) for k in range(1, 2*n, 2)])
                lift.append(size*sin(t))
                bent.append(size*sin(t)*(self._twist(y) - self._zero))
            A = Matrix(rows)
            self._found = Num.precision, list(solve(A, Vector(lift))), list(solve(A, Vector(bent)))
        return self._found[1:]

    def _coefficients(self, attack):
        turn = angle(attack)
        return [a*turn + b for a, b in zip(*self._parts())]

    @exact
    def lift_coefficient(self, attack):
        """The lift, divided by rho*v**2/2 and the area.

        Parameters
        ----------
        attack : number or str
            The angle of attack in the middle, in degrees.

        Returns
        -------
        Num
            The lift coefficient.

        Examples
        --------
        >>> f"{Wing(6, 1).lift_coefficient(5):.4}"
        '0.3954'
        """
        return pi()*self.aspect_ratio*self._coefficients(attack)[0]

    @property
    @exact
    def lift_slope(self):
        """How fast the lift coefficient rises, for 1 radian. It is 2*pi for a wing without ends."""
        return pi()*self.aspect_ratio*self._parts()[0][0]

    @property
    @exact
    def zero_lift_angle(self):
        """The angle of attack where the whole wing has no lift."""
        first, second = self._parts()
        return Quantity(-second[0]/first[0], "rad").to("deg")

    @exact
    def induced_drag_coefficient(self, attack):
        """The drag that comes with the lift, divided by rho*v**2/2 and the area. Friction isn't in it.

        Parameters
        ----------
        attack : number or str
            The angle of attack in the middle, in degrees.

        Returns
        -------
        Num
            The drag coefficient.

        Examples
        --------
        >>> f"{Wing(6, 1).induced_drag_coefficient(5):.4}"
        '0.008693'
        """
        return pi()*self.aspect_ratio*sum((2*k + 1)*a*a for k, a in enumerate(self._coefficients(attack)))

    @exact
    def efficiency(self, attack):
        """The least drag that is possible with this lift and span, divided by the induced drag.

        Parameters
        ----------
        attack : number or str
            The angle of attack in the middle, in degrees. Without twist it doesn't matter.

        Returns
        -------
        Num
            The span efficiency, 1 for an ellipse.

        Raises
        ------
        ValueError
            If there is no lift at this angle.

        Examples
        --------
        >>> f"{Wing(6, 1).efficiency(5):.3}"
        '0.954'
        """
        found = self._coefficients(attack)
        if not any(found):
            raise ValueError("there is no lift at this angle")
        return found[0]**2/sum((2*k + 1)*a*a for k, a in enumerate(found))

    @exact
    def section_lift(self, y, attack):
        """The lift coefficient of the airfoil at one place of the wing. It stalls first where this is
        largest.

        Parameters
        ----------
        y : str, Quantity or number
            The distance from the middle. A plain number is in m.
        attack : number or str
            The angle of attack in the middle, in degrees.

        Returns
        -------
        Num
            The local lift coefficient.

        Raises
        ------
        ValueError
            If this place isn't on the wing.

        Examples
        --------
        >>> wing = Wing(6, 1)
        >>> wing.section_lift(0, 5) > wing.section_lift(2.5, 5)
        True
        """
        y = abs(in_unit(y, "m", "the place"))
        if not y < self._span/2:
            raise ValueError("this place isn't on the wing")
        t = (2*y/self._span).acos()
        return 4*self._span/self._chord(y)*sum(
            a*sin((2*k + 1)*t) for k, a in enumerate(self._coefficients(attack)))

    def _force(self, coefficient, speed, density):
        v, rho = in_unit(speed, "m/s", "the speed"), positive(density, "kg/m^3", "the density")
        return Quantity(coefficient*rho*v*v*self._surface()/2, "N")

    @exact
    def lift(self, attack, speed, density):
        """The lift.

        Parameters
        ----------
        attack : number or str
            The angle of attack in the middle, in degrees.
        speed, density : str, Quantity or number
            The speed, and the density of the air. Plain numbers are in m/s and kg/m^3.

        Returns
        -------
        Quantity
            In N.

        Examples
        --------
        >>> f"{Wing(6, 1).lift(5, 40, StandardAir().rho):.4}"
        '2325 N'
        """
        return self._force(self.lift_coefficient(attack), speed, density)

    @exact
    def induced_drag(self, attack, speed, density):
        """The drag that comes with the lift.

        Parameters
        ----------
        attack : number or str
            The angle of attack in the middle, in degrees.
        speed, density : str, Quantity or number
            The speed, and the density of the air. Plain numbers are in m/s and kg/m^3.

        Returns
        -------
        Quantity
            In N. Friction isn't in it.

        Examples
        --------
        >>> f"{Wing(6, 1).induced_drag(5, 40, StandardAir().rho):.4}"
        '51.11 N'
        """
        return self._force(self.induced_drag_coefficient(attack), speed, density)
