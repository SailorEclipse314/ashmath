"""The WKB method: waves in a medium that changes slowly, energy levels and tunneling."""

from ..calculus.antiderivatives import antiderivative
from ..calculus.derivatives import derivative
from ..calculus.integrals import integral
from ..calculus.optimization import minimize
from ..calculus.roots import find_root
from ..core.expressions import _Formula
from ..core.functions import cos, exp, root, sin, sqrt
from ..core.num import Num
from ..core.precision import _round_to, _whole_number
from ..core.state import LIBRARY
from ..core.vector import _is_function
from .expansions import _tree
from .perturbation import _crossing

__all__ = ["wkb", "WKBSolution", "bohr_sommerfeld", "tunneling_probability"]

_DIGITS = 15


class WKBSolution:
    """The two solutions of eps**2*y'' = Q(x)*y for a small eps, as wkb finds them.

    See Also
    --------
    wkb : How to get one.

    Notes
    -----
    ``s(x)`` is the pair of solutions at x: the growing and the falling one where Q is above 0, and one like cos and one like sin where it is below 0.
    ``s.uniform(x)`` is a pair that is also right where Q goes through 0, made from the Airy functions. The first one dies away on the side where Q is above
    0. ``s.error(x)`` is about how far off they are.

    Examples
    --------
    >>> s = wkb(lambda x: x, eps=1)                       # Airy's equation, with its turning point at 0
    >>> s
    <WKB solutions of y'' = x*y, from x = 0>
    >>> s(4)[1] / (2*sqrt(pi())*airyai(4)) - 1 < 0.02
    True
    >>> round(s.uniform(1)[0] - airyai(1), 14), round(s.uniform(-2)[1] - airybi(-2), 14)
    (Num('0'), Num('0'))
    """

    def __init__(self, Q, tree, var, eps, start, order):
        self._Q, self._var, self.eps, self.start, self.order = Q, var, eps, start, order
        self._slope = derivative(Q)
        self._bend = derivative(Q, 2)
        size = max(abs(Num(Q(start + h))) for h in (Num("-0.1"), Num("0.1")))
        self.turning_point = abs(Num(Q(start))) <= Num(10) ** (10 - Num.precision) * max(size, Num(10) ** (-20))
        self._areas = {}
        for sign in (1, -1):                                  # formulas for the integral of sqrt(abs(Q))
            try:
                self._areas[sign] = antiderivative(_Formula(_root_of(tree, sign), [var]))
            except (ArithmeticError, ValueError, TypeError):
                self._areas[sign] = None

    def __repr__(self):
        square = "" if self.eps == 1 else f"{self.eps}**2*"
        text = self._Q.text
        return f"<WKB solutions of {square}y'' = {text if not any(c in text for c in '+- ') else f'({text})'}*y, from {self._var} = {self.start:.10}>"

    def _sign(self, x):
        v = Num(self._Q(x))
        if not v.is_real():
            raise ValueError("Q must be real")
        if not v:
            raise ZeroDivisionError("Q is 0 here, so use uniform")
        return 1 if v > 0 else -1

    def exponent(self, x):
        """The integral of sqrt(abs(Q)) from the start to x, divided by eps."""
        x = Num(x)
        if x == self.start:
            return Num(0)
        sign = self._sign(x)
        F = self._areas[sign]
        if F is not None:
            try:
                v = Num(F(x)) - Num(F(self.start))
                if v.is_real() and v * (x - self.start) > 0:
                    return v / self.eps
            except (ArithmeticError, ValueError):
                pass
        return integral(self.start, x, lambda t: _root(sign * Num(self._Q(t))), precision=_DIGITS + 3) / self.eps

    def _correction(self, x):
        """The next term of the exponent."""
        def f(t):
            q, a, b = abs(Num(self._Q(t))), Num(self._slope(t)), Num(self._bend(t))
            sign = self._sign(t)
            return sign * b / (8 * q * sqrt(q)) - 5 * a * a / (32 * q * q * sqrt(q))
        if x == self.start:
            return Num(0)
        return self.eps * integral(self.start, x, f, precision=_DIGITS)

    def __call__(self, x):
        x = Num(x)
        sign = self._sign(x)
        S = self.exponent(x)
        if self.order == 2:
            S = S + sign * self._correction(x) if sign < 0 else S + self._correction(x)
        front = 1 / sqrt(sqrt(abs(Num(self._Q(x)))))
        return (front * exp(S), front * exp(-S)) if sign > 0 else (front * cos(S), front * sin(S))

    def uniform(self, x):
        """Two solutions made from the Airy functions, which are also right at the turning point where they start."""
        if not self.turning_point:
            raise ValueError("this needs start= to be a place where Q goes through 0")
        x, up = Num(x), Num(self._slope(self.start))
        if not up:
            raise ValueError("Q only touches 0 at the start, so the Airy functions don't fit")
        q = Num(self._Q(x))
        if abs(x - self.start) <= Num("1e-12") * max(1, abs(self.start)) or not q:
            z, front = Num(0), 1 / root(root(abs(up) * self.eps ** 2, 3), 4)         # (z/Q)**(1/4), because z is about x*(Q'/eps**2)**(1/3)
        else:
            z = (Num(3) / 2 * abs(self.exponent(x))) ** (Num(2) / 3)
            front = sqrt(sqrt(z / abs(q)))
            z = z if q > 0 else -z
        return tuple(_round_to(v, abs(v), _DIGITS) for v in (front * LIBRARY["airyai"](z), front * LIBRARY["airybi"](z)))

    def error(self, x):
        """About how large the relative error of the solutions near x is. They need this to be small, so they fail close to a turning point."""
        q, a = Num(self._Q(x)), Num(self._slope(x))
        if not q:
            return LIBRARY["inf"]
        first = abs(self.eps * a / (4 * abs(q) * sqrt(abs(q))))
        return _round_to(first if self.order == 1 else first * first, first, 3) if first else first


def _root(v):
    """The square root of a number that should not be below 0."""
    return sqrt(v) if v > 0 else Num(0)


def _root_of(tree, sign):
    from ..core.expressions import _call, _simplify
    return _call("sqrt", _simplify(tree if sign > 0 else -tree))


def wkb(Q, eps=1, start=0, order=1):
    """Solve eps**2*y'' = Q(x)*y for a small eps, or a Q that changes slowly.

    Parameters
    ----------
    Q : function
        A formula of x with real values. For Schrodinger's equation it is 2*m*(V(x) - E), and eps is the reduced Planck constant.
    eps : number, optional
        The small number, above 0.
    start : number, optional
        Where the integral in the exponent starts. If Q is 0 there, it is a turning point, and there are solutions made from Airy functions too.
    order : int, optional
        1, or 2 for one more term in the exponent. That needs a start where Q isn't 0.

    Returns
    -------
    WKBSolution
        The two solutions, which you can call.

    Raises
    ------
    ValueError
        If Q isn't a formula, or an option can't be used.

    See Also
    --------
    bohr_sommerfeld : Energy levels.
    tunneling_probability : Through a barrier.
    solve_ode : Exact solutions from starting values.

    Notes
    -----
    The solutions are ``Q**(-1/4)*exp(S)`` and ``Q**(-1/4)*exp(-S)``, where S is the integral of sqrt(Q)/eps, and cos(S) and sin(S) with abs(Q) where Q
    is below 0. The method has its name from Wentzel, Kramers and Brillouin, and is also called that of Liouville and Green.

    Examples
    --------
    >>> s = wkb(lambda x: (1 + x)**2, eps=0.1)
    >>> s.exponent(1)
    Num('15')
    >>> y = solve_ode(lambda x, y, dy: 100*(1 + x)**2*y, 0, [1, 10])
    >>> round(y(1)/s(1)[0], 1)
    Num('1')
    """
    tree, var = _tree(Q)
    eps, start = Num(eps), Num(start)
    if not eps.is_real() or eps <= 0:
        raise ValueError("eps must be above 0")
    if order not in (1, 2):
        raise ValueError("order must be 1 or 2")
    out = WKBSolution(_Formula(tree, var), tree, var[0], eps, start, order)
    if order == 2 and out.turning_point:
        raise ValueError("order=2 needs a start where Q isn't 0")
    return out


def _turning_points(V, E, low, high, bottom):
    """The places on both sides of the bottom where V goes through E."""
    out = []
    for end, sign in ((low, -1), (high, 1)):
        step, x = Num("0.01") * max(1, abs(bottom)), bottom
        for _ in range(400):
            y = x + sign * step
            if end is not None and (y - end) * sign >= 0:
                y = end
            if Num(V(y)) >= E:
                out.append(find_root(lambda t: Num(V(t)) - E, tuple(sorted((x, y))), precision=_DIGITS + 8))
                break
            if y == end:
                out.append(end)                                # a wall
                break
            x, step = y, step * Num("1.2")
        else:
            raise ValueError(f"the potential doesn't get as high as {E:.6}, so nothing is held there")
    return out


def bohr_sommerfeld(potential, n, near=0, mass=1, hbar=1, walls=None):
    """The energy levels in a valley, about, from the rule that n + 1/2 waves must fit.

    Parameters
    ----------
    potential : function
        The potential energy V(x). It must rise on both sides of its lowest place.
    n : int
        Which level, from 0.
    near : number, optional
        A place close to the bottom of the valley.
    mass, hbar : number, optional
        The mass and the reduced Planck constant.
    walls : (number, number), optional
        Hard walls that nothing gets through.

    Returns
    -------
    Num
        The energy.

    Raises
    ------
    ValueError
        If the valley isn't deep enough for this level.

    See Also
    --------
    SchrodingerOperator : The exact levels.
    wkb : The waves themselves.

    Notes
    -----
    The rule is that the integral of the momentum sqrt(2*m*(E - V)) between the turning points is (n + 1/2)*pi*hbar. A hard wall takes another 1/4, so
    between two walls it is n + 1. It is best for large n, and exact for ``x**2``.

    Examples
    --------
    >>> bohr_sommerfeld(lambda x: x**2/2, 3)
    Num('3.5')

    For ``x**4`` the exact levels are 1.0604 and 16.2618 (with hbar = 1 and mass 1/2):

    >>> [round(bohr_sommerfeld(lambda x: x**4, n, mass=0.5), 4) for n in (0, 4)]
    [Num('0.8671'), Num('16.2336')]
    """
    n = _whole_number(n, "n")
    if n < 0:
        raise ValueError("n must be 0 or more")
    if not _is_function(potential):
        raise TypeError("the potential must be a function")
    mass, hbar = Num(mass), Num(hbar)
    if mass <= 0 or hbar <= 0:
        raise ValueError("mass and hbar must be above 0")
    low, high = (None, None) if walls is None else sorted(map(Num, walls))
    old = Num.precision
    Num.precision = _DIGITS + 15
    try:
        try:
            bottom = Num(minimize(potential, Num(near) if walls is None else (low, high), precision=_DIGITS + 3).x)
        except (ArithmeticError, ValueError):
            bottom = Num(near)
        lowest = Num(potential(bottom))

        def action(E, digits=_DIGITS + 2):
            """The integral of the momentum, and how many quarters of a wave the ends take."""
            a, b = _turning_points(potential, E, low, high, bottom)
            soft = sum(1 for x, end in ((a, low), (b, high)) if end is None or Num(potential(x)) >= E - Num(10) ** -_DIGITS * max(1, abs(E)))
            total = Num(0)
            for x, sign in ((a, 1), (b, -1)):                 # x = a + u**2 takes the root at the end away
                total += integral(0, sqrt(abs(bottom - x)), lambda u: _root(2 * mass * (E - Num(potential(x + sign * u * u)))) * 2 * u,
                                  precision=digits) if x != bottom else Num(0)
            return total, soft

        def missing(E):
            total, soft = action(E)
            return total / (Num.pi() * hbar) - (n + 1 - Num(soft) / 4)
        step, E = hbar * hbar / mass, lowest
        for _ in range(200):                                  # a level lies between E and E + step
            if missing(E + step) >= 0:
                break
            E, step = E + step, step * Num("1.5")
        else:
            raise ValueError("couldn't find this level")
        a, b = E, E + step
        fa = Num(-1) if a == lowest else missing(a)
        while missing((a + b) / 2) >= 0 and a == lowest:
            b = (a + b) / 2
        if a == lowest:
            a = (a + b) / 2
            fa = missing(a)
        c = _crossing(missing, a, b, fa, missing(b), Num(10) ** (1 - _DIGITS))
    finally:
        Num.precision = old
    return _round_to(c, max(abs(c), abs(c - lowest)), _DIGITS - 2)


def tunneling_probability(potential, energy, between, mass=1, hbar=1):
    """How likely a particle gets through a barrier that is higher than its energy, about.

    Parameters
    ----------
    potential : function
        The potential energy V(x).
    energy : number
        The energy of the particle.
    between : (number, number)
        Two places, one on each side of the barrier.
    mass, hbar : number, optional
        The mass and the reduced Planck constant.

    Returns
    -------
    Num
        The probability, from 0 to 1.

    Raises
    ------
    ValueError
        If V isn't above the energy anywhere between these places.

    See Also
    --------
    wkb : The waves.
    QuantumSimulation : Watch it happen.

    Notes
    -----
    It is 1/(1 + exp(2*S)), where S is the integral of sqrt(2*m*(V - E))/hbar over where V is above E. This is Kemble's formula. It is exact for a barrier like
    ``-x**2``, and close to exp(-2*S) for high ones. For barriers with steep sides the factor in front is off.

    Examples
    --------
    >>> round(tunneling_probability(lambda x: 5 - x**2/2, 3, (-5, 5)) - 1/(1 + exp(4*pi())), 14)
    Num('0')
    """
    if not _is_function(potential):
        raise TypeError("the potential must be a function")
    E, mass, hbar = Num(energy), Num(mass), Num(hbar)
    if mass <= 0 or hbar <= 0:
        raise ValueError("mass and hbar must be above 0")
    a, b = sorted(map(Num, between))
    old = Num.precision
    Num.precision = _DIGITS + 15
    try:
        n = 400
        x = [a + (b - a) * k / n for k in range(n + 1)]
        above = [Num(potential(t)) > E for t in x]
        if not any(above):
            raise ValueError("the potential isn't above the energy anywhere between these places")
        total, start = Num(0), a if above[0] else None
        for k in range(n):
            if above[k] == above[k + 1]:
                continue
            edge = _edge(lambda t: Num(potential(t)) - E, x[k], x[k + 1])
            if above[k + 1]:
                start = edge
            else:
                total += _under(potential, E, start, edge, mass)
        if above[-1]:
            total += _under(potential, E, start, b, mass)
        out = 1 / (1 + exp(2 * total / hbar))
    finally:
        Num.precision = old
    return _round_to(out, out, _DIGITS)


def _edge(f, a, b):
    try:
        return find_root(f, (a, b), precision=_DIGITS + 8)
    except (ArithmeticError, ValueError):                     # a jump
        up = f(b) > 0
        for _ in range(100):
            c = (a + b) / 2
            if (f(c) > 0) == up:
                b = c
            else:
                a = c
        return b if up else a


def _under(V, E, a, b, mass):
    middle = (a + b) / 2
    size = sqrt(middle - a)
    return sum((integral(0, size, lambda u: _root(2 * mass * (Num(V(x + sign * u * u)) - E)) * 2 * u, precision=_DIGITS + 2)
                for x, sign in ((a, 1), (b, -1))), Num(0))
