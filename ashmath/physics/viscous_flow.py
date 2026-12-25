"""Flows with friction: checking the Navier-Stokes equations, and the boundary layer on a wall."""

from ..calculus.derivatives import partial
from ..calculus.vector_calculus import VectorField, _formula_n, _n_part
from ..core.expressions import _var_names
from ..core.functions import log, sqrt
from ..core.num import Num
from ..core.vector import Vector

__all__ = ["material_derivative", "navier_stokes_residual", "BoundaryLayer"]


def _split(velocity):
    """The parts of a velocity as functions, its variables, and how many of them are places."""
    if isinstance(velocity, VectorField):
        return [_n_part(part, velocity.names) for part in velocity], list(velocity.names), len(velocity)
    if not callable(velocity):
        raise TypeError("the velocity must be a function that returns a list, like lambda x, y: [-y, x]")
    names = _var_names(velocity)
    places = len(names) - (names[-1] == "t")
    count = _count(velocity, len(names))
    if count != places:
        raise ValueError(f"the velocity needs one part for each direction: {places}, not {count}. "
                         "Time must be the last variable, and called t")
    return [_n_part(lambda *x, k=k: velocity(*x)[k], names) for k in range(places)], names, places


def _count(f, n):
    """How many parts f returns."""
    for start in ("0.37", "1.21", "0.011"):
        try:
            value = f(*[Num(start) + Num(k)/7 for k in range(n)])
            return len(value) if isinstance(value, (Vector, list, tuple)) else 1
        except (ArithmeticError, ValueError):
            pass
    raise ValueError("the velocity has no value at the places that were tried")


def _function(f, names, what):
    """f as a function of these variables. It can be a number, or leave out the time."""
    if not callable(f):
        f = Num(f)
        return _n_part(lambda *x: f, names)
    own = len(_var_names(f))
    if own not in (len(names), len(names) - (names[-1] == "t")):
        raise ValueError(f"{what} must be a function of {', '.join(names)}")
    return _n_part(lambda *x: f(*x[:own]), names)


def _along(f, parts, names, places):
    """How fast f changes for someone who moves with the fluid, as a plain function."""
    slopes = [partial(f, k) for k in range(len(names))]

    def total(*x):
        result = slopes[-1](*x) if len(names) > places else Num(0)
        for k in range(places):
            result = result + parts[k](*x)*slopes[k](*x)
        return result
    return total


def material_derivative(f, velocity):
    """How fast something changes for a bit of fluid that moves along.

    Parameters
    ----------
    f : function
        What changes, such as a temperature, as a function of the places and maybe the time.
    velocity : VectorField or function
        The velocity: a function of x, y or x, y, z that returns a list. If it changes with time,
        t must be its last variable.

    Returns
    -------
    function
        df/dt + u . gradient(f).

    Raises
    ------
    ValueError
        If the variables of f and of the velocity don't fit.

    See Also
    --------
    navier_stokes_residual : Newton's second law for a fluid.
    directional_derivative : The rate of change in one direction.
    curl, divergence : How a velocity turns and spreads.

    Examples
    --------
    It gets warmer to the right by 2 degrees per meter, and a wind blows there with 3 m/s:

    >>> material_derivative(lambda x, y: 2*x, lambda x, y: [3, 0])
    lambda x, y: 6

    The acceleration of a fluid that turns like a wheel points to the middle:

    >>> material_derivative(lambda x, y: -y, lambda x, y: [-y, x])
    lambda x, y: -x
    """
    parts, names, places = _split(velocity)
    if callable(f) and len(_var_names(f)) == len(names) + 1:             # only f has a time
        names = names + ["t"]
        parts = [_n_part(lambda *x, part=part: part(*x[:-1]), names) for part in parts]
    return _formula_n(_n_part(_along(_function(f, names, "f"), parts, names, places), names))


def navier_stokes_residual(velocity, pressure, density=1, viscosity=1, force=None):
    """What is left of the Navier-Stokes equations for a flow. If it is 0, the flow is a solution.

    Parameters
    ----------
    velocity : VectorField or function
        The velocity: a function of x, y or x, y, z that returns a list. If it changes with time,
        t must be its last variable.
    pressure : function or number
        The pressure, a function of the same variables.
    density : number, optional
        The density, which is the same everywhere.
    viscosity : number, optional
        The dynamic viscosity eta. For 0 these are Euler's equations.
    force : list of numbers or functions, optional
        Other forces for each volume, such as [0, -rho*g].

    Returns
    -------
    list of functions
        One for each direction, rho*Du/Dt + gradient(p) - eta*laplacian(u) - force, and the last one
        is the divergence of the velocity. All of them are 0 for a flow that nature allows.

    Raises
    ------
    ValueError
        If the number of parts or the variables don't fit together.

    See Also
    --------
    material_derivative : The part of it that is the acceleration.
    PotentialFlow : Flows without friction.
    solve_pde : Solves partial differential equations.

    Notes
    -----
    This checks a solution that you have. The functions print as formulas if that is possible. What is 0
    may print as a longer formula that is 0 everywhere, so also try some places.

    Examples
    --------
    The flow between two plates at y = 0 and y = 1, which is pushed by a pressure that falls:

    >>> navier_stokes_residual(lambda x, y: [y*(1 - y), 0], lambda x, y: -2*x)
    [lambda x, y: 0, lambda x, y: 0, lambda x, y: 0]

    With twice the pressure it isn't a solution anymore:

    >>> navier_stokes_residual(lambda x, y: [y*(1 - y), 0], lambda x, y: -4*x)[0]
    lambda x, y: -2

    Swirls that fade with time, found by Taylor and Green:

    >>> u = lambda x, y, t: [sin(x)*cos(y)*exp(-2*t), -cos(x)*sin(y)*exp(-2*t)]
    >>> p = lambda x, y, t: (cos(2*x) + cos(2*y))*exp(-4*t)/4
    >>> all(abs(part(1, 2, "0.3")) < 1e-45 for part in navier_stokes_residual(u, p))
    True
    """
    parts, names, places = _split(velocity)
    pressure = _function(pressure, names, "the pressure")
    density, viscosity = Num(density), Num(viscosity)
    force = [0]*places if force is None else list(force)
    if len(force) != places:
        raise ValueError(f"the force needs {places} parts, not {len(force)}")
    force = [_function(part, names, "the force") for part in force]
    left = []
    for k, part in enumerate(parts):
        change = _along(part, parts, names, places)
        push = partial(pressure, k)
        bends = [partial(part, j, j) for j in range(places)]

        def rest(*x, change=change, push=push, bends=bends, own=force[k]):
            return (density*change(*x) + push(*x) - viscosity*sum(bend(*x) for bend in bends)
                    - own(*x))
        left.append(rest)
    spreads = [partial(part, k) for k, part in enumerate(parts)]
    left.append(lambda *x: sum(spread(*x) for spread in spreads))
    return [_formula_n(_n_part(f, names)) for f in left]


_SOLVED = {}          # what BoundaryLayer has worked out, by m and digits


class BoundaryLayer:
    """The thin layer at a wall in which friction slows a flow: Blasius, Falkner and Skan.

    Parameters
    ----------
    m : number, optional
        How the speed outside grows: like x**m along the wall. 0 is a flat plate (Blasius), 1 a flow
        that hits a wall, and m = b/(2 - b) a wedge with the angle b*180 degrees.

    Raises
    ------
    ValueError
        If m is below 0, where the flow slows down and there can be several solutions, or above 100.

    See Also
    --------
    physics_equation : Has the usual formulas, like "boundary layer thickness".
    navier_stokes_residual : The equations that this simplifies.

    Notes
    -----
    Distances from the wall are given as eta = y*sqrt(U/(nu*x)), where U is the speed outside, nu the
    kinematic viscosity and x the distance along the wall. This solves::

        f''' + (m + 1)/2*f*f'' + m*(1 - f'**2) = 0,    f(0) = f'(0) = 0,  f'(infinity) = 1

    to Num.precision digits. That takes a moment the first time.

    .wall_slope is f''(0), and the friction at the wall is wall_slope*rho*U**2*sqrt(nu/(U*x)). .displacement
    and .momentum are the two usual thicknesses, in eta, and .shape_factor is their ratio. The layer is
    smooth only up to a Reynolds number U*x/nu of about 500000 on a flat plate.

    Examples
    --------
    >>> plate = BoundaryLayer()
    >>> f"{plate.wall_slope:.10}"
    '0.3320573362'
    >>> f"{plate.velocity(3):.6}"                 # part of the speed outside
    '0.846044'
    >>> f"{plate.thickness():.5}"                 # where it reaches 99 %
    '4.91'
    >>> f"{plate.displacement:.6}, {plate.momentum:.6}, {plate.shape_factor:.6}"
    '1.72079, 0.664115, 2.5911'

    A flow straight onto a wall:

    >>> f"{BoundaryLayer(1).wall_slope:.10}"
    '1.232587657'
    """

    def __init__(self, m=0):
        self.m = Num(m)
        if not 0 <= self.m <= 100:
            raise ValueError("m must be from 0 to 100")
        digits = Num.precision
        if (self.m, digits) not in _SOLVED:
            Num.precision += 15
            try:
                _SOLVED[self.m, digits] = self._solve()
            finally:
                Num.precision = digits
        self._slope, self._steps, self._end, self._displacement = _SOLVED[self.m, digits]
        self.wall_slope = self._slope + 0
        self.displacement = self._displacement + 0
        # Integrating the equation once gives the other thickness.
        self.momentum = (self.wall_slope - self.m*self.displacement)*2/(3*self.m + 1)
        self.shape_factor = self.displacement/self.momentum

    def __repr__(self):
        return f"BoundaryLayer({self.m})"

    # ---- solving ----

    def _series(self, state, count, m):
        """The Taylor coefficients of f from f, f' and f'' at a place."""
        f, slope, bend = state
        a, b, c = [f, slope, bend/2], [slope, bend], [bend]         # of f, f' and f''
        half = (m + 1)/2
        for n in range(count - 3):
            total = half*sum(a[k]*c[n - k] for k in range(n + 1))
            if m:
                squares = 2*sum(b[k]*b[n - k] for k in range((n + 1)//2))
                if n % 2 == 0:
                    squares += b[n//2]*b[n//2]
                total += m*((1 if n == 0 else 0) - squares)
            c.append(-total/(n + 1))
            b.append(c[-1]/(n + 2))
            a.append(b[-1]/(n + 3))
        return a

    def _run(self, slope, end, digits, keep=None):
        """Go from the wall to end in steps, and return the last f, f' and f''. It stops early where f'
        or f'' shows that the slope is too large or too small. keep collects the steps."""
        zero, one = slope*0, slope*0 + 1               # floats while looking for the start, then Nums
        m = float(self.m) if isinstance(slope, float) else self.m
        x, state = zero, (zero, zero, slope)
        count = digits*3//4 + 12
        while x < end:
            a = self._series(state, count, m)
            last = max(abs(a[-1]), abs(a[-2]))             # steps for which the last terms are small
            step = min(end - x, one)
            if last:
                step = min(step, (one/10)**((digits + log(last))/(count - 2)))
            if keep is not None:
                keep.append((x, a))
            state = _at(a, step)
            x += step
            if keep is None and (state[1] > 1.1 or state[2] < -0.1):
                break
        return state

    def _solve(self):
        digits = Num.precision
        m = float(self.m)
        low, high = 0.3, 1.3*(1 + m)**0.5
        near = 2 + (80/(m + 1))**0.5
        for _ in range(30):                                # halving, until straight lines work
            middle = (low + high)/2
            if self._run(middle, near, 15)[1] > 1:
                high = middle
            else:
                low = middle
        end = 2 + sqrt(Num(10*digits)/(self.m + 1))        # f' is 1 from here, to all digits
        a, b = Num(low), Num(high)
        fa, fb = (self._run(slope, end, digits)[1] - 1 for slope in (a, b))
        for _ in range(12):
            if fa == fb or abs(b - a) < Num(10)**(3 - digits):
                break
            a, b, fa = b, b - fb*(b - a)/(fb - fa), fb
            fb = self._run(b, end, digits)[1] - 1
        steps = []
        last = self._run(b, end, digits, steps)
        return b, steps, end, end - last[0]

    def _state(self, eta):
        """f, f' and f'' at a distance from the wall."""
        eta = Num(eta)
        if eta < 0:
            raise ValueError("the distance from the wall can't be below 0")
        if eta >= self._end:
            return eta - self._displacement, Num(1), Num(0)
        x, a = next(step for step in reversed(self._steps) if step[0] <= eta)
        return _at(a, eta - x)

    # ---- what it is like ----

    def stream(self, eta):
        """The function f, whose derivative is the velocity.

        Parameters
        ----------
        eta : number
            The distance from the wall, y*sqrt(U/(nu*x)).

        Returns
        -------
        Num
            f(eta). The stream function is f*sqrt(nu*U*x).

        Examples
        --------
        >>> BoundaryLayer(1).stream(0)
        Num('0')
        """
        return self._state(eta)[0]

    def velocity(self, eta):
        """The velocity along the wall, divided by the speed outside.

        Parameters
        ----------
        eta : number
            The distance from the wall, y*sqrt(U/(nu*x)).

        Returns
        -------
        Num
            From 0 at the wall to 1.

        Examples
        --------
        >>> BoundaryLayer(1).velocity(100)
        Num('1')
        """
        return self._state(eta)[1]

    def shear(self, eta):
        """How fast the velocity rises with the distance from the wall, which gives the friction.

        Parameters
        ----------
        eta : number
            The distance from the wall, y*sqrt(U/(nu*x)).

        Returns
        -------
        Num
            f''(eta). At the wall it is .wall_slope.

        Examples
        --------
        >>> flow = BoundaryLayer(1)
        >>> flow.shear(0) == flow.wall_slope
        True
        """
        return self._state(eta)[2]

    def thickness(self, part=0.99):
        """The distance from the wall where the velocity reaches a part of the speed outside.

        Parameters
        ----------
        part : number, optional
            Which part, between 0 and 1.

        Returns
        -------
        Num
            eta, the distance times sqrt(U/(nu*x)).

        Raises
        ------
        ValueError
            If part isn't between 0 and 1.

        Examples
        --------
        >>> f"{BoundaryLayer(1).thickness():.4}"
        '2.379'
        """
        part = Num(part)
        if not 0 < part < 1:
            raise ValueError("part must be between 0 and 1")
        x = value = slope = Num(0)
        low, high = Num(0), self._end
        for _ in range(4*Num.precision):           # Newton's steps, or halving where they leave
            x = (low + high)/2 if low == 0 or high == self._end else x - (value - part)/slope
            if not low < x < high:
                x = (low + high)/2
            f, value, slope = self._state(x)
            if value < part:
                low = x
            else:
                high = x
            if abs(value - part) <= Num(10)**(2 - Num.precision)*max(slope, Num(10)**-9):
                break
        return x


def _at(a, step):
    """f, f' and f'' a step away from where these Taylor coefficients belong to."""
    f = slope = bend = 0*step
    for k in range(len(a) - 1, -1, -1):
        f = f*step + a[k]
        if k >= 1:
            slope = slope*step + k*a[k]
        if k >= 2:
            bend = bend*step + k*(k - 1)*a[k]
    return f, slope, bend
