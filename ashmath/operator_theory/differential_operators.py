"""Differential operators of second order: Sturm-Liouville problems and Schrodinger operators, with their eigenvalues."""

from ..calculus.derivatives import derivative
from ..calculus.quadrature import gauss_rule
from ..calculus.series import inf as _inf
from ..core.functions import asinh, cosh, exp, pi, sin, sinh, sqrt
from ..core.matrix import Matrix, solve
from ..core.num import Num
from ..core.vector import Vector
from ..functional_analysis.spaces import _value
from ..linear_algebra.decompositions import cholesky
from ..measure_theory.integrating import _as_set, _ends, _infinite, _integrate, _real, _rounded, _where_positive
from .integral_operators import _eigen, _settled

__all__ = ["SturmLiouvilleOperator", "SchrodingerOperator"]


def _constant(f):
    return f if callable(f) else (lambda x, c=Num(f): c)


def _above(f):
    """The square root of a function where it's above 0, and 0 elsewhere."""
    def g(x):
        v = Num(f(x))
        return sqrt(v) if v > 0 else Num(0)
    return g


class SturmLiouvilleOperator:
    """The operator u -> (-(p*u')' + q*u)/w on an interval, with conditions at the ends.

    Parameters
    ----------
    p, q, w : function or number, optional
        The coefficients. p and w must be above 0 inside the interval.
    on : str or pair, optional
        The interval, which must be finite.
    left, right : str or pair, optional
        The conditions. "dirichlet" is u = 0, "neumann" is p*u' = 0, and a pair (c, d) is c*u + d*p*u' = 0. If p is 0 at an end,
        use "neumann": it then only says that u stays finite.
    periodic : bool or str, optional
        True for u and p*u' the same at both ends, and "anti" for the opposite sign. Then left and right don't count.

    See Also
    --------
    SchrodingerOperator : On the whole line or half of it.
    solve_bvp : Solves one equation, not only linear ones.
    hill_bands : For a periodic q on the whole line.
    IntegralOperator : What its inverse is.

    Notes
    -----
    It's self-adjoint in L^2 with the weight w. The eigenvalues are real, go up to infinity, and the eigenfunction number n is 0
    at n - 1 places inside (Sturm). They come from Legendre polynomials, more and more of them until 15 digits stay the same.

    Examples
    --------
    A string between 0 and pi, whose eigenvalues are 1, 4, 9:

    >>> L = SturmLiouvilleOperator(on=(0, pi()))
    >>> L.eigenvalues(3)
    [Num('1'), Num('4'), Num('9')]
    >>> u = L.solve(lambda x: 1)                           # -u'' = 1
    >>> round(u(1) - (pi() - 1)/2, 14)
    Num('0')

    Legendre's equation has the eigenvalues n*(n + 1):

    >>> SturmLiouvilleOperator(lambda x: 1 - x**2, on="[-1, 1]", left="neumann", right="neumann").eigenvalues(4)
    [Num('0'), Num('2'), Num('6'), Num('12')]
    """

    def __init__(self, p=1, q=0, w=1, on="[0, 1]", left="dirichlet", right="dirichlet", periodic=False):
        ends = list(_ends(_as_set(on)))
        if len(ends) != 1 or _infinite(ends[0][0]) or _infinite(ends[0][1]):
            raise ValueError("this needs one finite interval")
        self.a, self.b = ends[0]
        self.p, self.q, self.w = _constant(p), _constant(q), _constant(w)
        if periodic not in (True, False, "anti"):
            raise ValueError('periodic must be True, False or "anti"')
        self.periodic = periodic
        self.left, self.right = _condition(left), _condition(right)
        self._known = {}

    def __repr__(self):
        return f"<Sturm-Liouville operator on [{self.a}, {self.b}]>"

    def __call__(self, u):
        du = derivative(u)
        flux = derivative(lambda x: self.p(x) * du(x))
        return lambda x: (-flux(x) + self.q(x) * _value(u, x)) / self.w(x)

    def _recipe(self, n):
        """Which Legendre polynomials to combine: a list of {degree: number}, so that each fits the conditions u = 0."""
        if self.periodic == "anti":
            return [{k: 1} if k % 2 else {k: 1, 0: -1} for k in range(1, n + 1)]
        if self.periodic:
            return [{0: 1}] + [{k: 1, k % 2: -1} if k % 2 else {k: 1, 0: -1} for k in range(2, n + 1)]
        if not self.left[1] and not self.right[1]:
            return [{k: 1, k + 2: -1} for k in range(n)]
        if not self.left[1]:
            return [{k: 1, k + 1: 1} for k in range(n)]
        if not self.right[1]:
            return [{k: 1, k + 1: -1} for k in range(n)]
        return [{k: 1} for k in range(n)]

    def _system(self, n):
        """(stiffness, mass, values(x)) of the basis with n functions."""
        if n in self._known:
            return self._known[n]
        recipe, half, middle = self._recipe(n), (self.b - self.a) / 2, (self.a + self.b) / 2
        top = max(max(r) for r in recipe)

        def values(t, slopes=False):
            P, D = _legendre(top, t)
            one = [sum((P[k] * c for k, c in r.items()), Num(0)) for r in recipe]
            return (one, [sum((D[k] * c for k, c in r.items()), Num(0)) / half for r in recipe]) if slopes else one
        points, weights = gauss_rule("legendre", n + 12)
        U, V, first, second, third = [], [], [], [], []
        for t, c in zip(points, weights):
            x = middle + half * t
            one, slope = values(t, True)
            U.append(one)
            V.append(slope)
            first.append(half * c * Num(self.p(x)))
            second.append(half * c * Num(self.q(x)))
            third.append(half * c * Num(self.w(x)))
        U, V = Matrix(U), Matrix(V)
        A = V.T @ _scaled_rows(V, first) + U.T @ _scaled_rows(U, second)
        M = U.T @ _scaled_rows(U, third)
        A, M = (A + A.T) * (Num(1) / 2), (M + M.T) * (Num(1) / 2)
        if not self.periodic:                             # c*u + d*p*u' = 0 puts u*v at the end into the energy
            for (c, d), t, sign in ((self.left, Num(-1), -1), (self.right, Num(1), 1)):
                if c and d:
                    e = values(t)
                    A = A + Matrix([[sign * c / d * x * y for y in e] for x in e])
        self._known[n] = A, M, values
        return self._known[n]

    def _solutions(self, n, count=None):
        """[(eigenvalue, numbers in the basis)] with the smallest eigenvalues first."""
        A, M, _ = self._system(n)
        L = cholesky(M)
        X = solve(L, A)
        pairs = sorted(_eigen(solve(L, X.H).H, True), key=lambda pair: pair[0])
        return pairs[:count], L

    def eigenvalues(self, count=5):
        """The smallest eigenvalues, in order."""
        start = max(16, 2 * count + 8)
        sizes = [start, start * 3 // 2, start * 2, start * 3]
        return _settled(lambda n: [v for v, _ in self._solutions(n, count)[0]], sizes=sizes)

    def eigenfunctions(self, count=5):
        """[(eigenvalue, function)] for the smallest eigenvalues. The integral of ``w*u**2`` is 1."""
        values = self.eigenvalues(count)
        n = max(32, 3 * count + 20)
        pairs, L = self._solutions(n, count)
        out = []
        for value, (_, vector) in zip(values, pairs):
            f = self._function(n, solve(L.T, vector()))
            spots = [self.a + (self.b - self.a) * Num(k) / 40 for k in range(1, 40)]
            looks = [f(s) for s in spots]
            top = max(abs(v) for v in looks)
            sign = next(1 if v > 0 else -1 for v in looks if abs(v) > top / 2)       # its first large bump goes up
            out.append((value, lambda s, f=f, sign=sign: _rounded(sign * f(s), 14, 1)))
        return out

    def _function(self, n, numbers):
        values = self._system(n)[2]
        half, middle = (self.b - self.a) / 2, (self.a + self.b) / 2
        return lambda x: sum((c * v for c, v in zip(numbers, values((Num(x) - middle) / half))), Num(0))

    def solve(self, f, value=0):
        """The function u with -(p*u')' + q*u - value*w*u = f that fits the conditions.

        There is exactly one unless ``value`` is an eigenvalue. Then it's a ZeroDivisionError."""
        value, half, middle = Num(value), (self.b - self.a) / 2, (self.a + self.b) / 2
        looks = [self.a + (self.b - self.a) * Num(s) for s in ("0.07", "0.36", "0.71", "0.95")]
        old, size = None, Num(0)
        for n in (20, 30, 45, 64):
            A, M, values = self._system(n)
            points, weights = gauss_rule("legendre", n + 12)
            right = [Num(0)] * n
            for t, c in zip(points, weights):
                g = half * c * _value(f, middle + half * t)
                right = [r + g * v for r, v in zip(right, values(t))]
            u = self._function(n, solve(A - M * value, Vector(right)))
            new = [u(s) for s in looks]
            size = max(abs(v) for v in new)
            if size > Num("1e20") * max(abs(r) for r in right) > 0:
                raise ZeroDivisionError("that value is an eigenvalue, so there is no solution, or more than one")
            if old and all(abs(a - b) <= Num("1e-16") * size for a, b in zip(old, new)):
                break
            old = new
        return lambda x: _rounded(u(x), 15, size)

    def green_function(self, value=0):
        """Green's function G(s, t), the kernel of the inverse of the operator minus ``value``: u(s) = integral of G(s, t)*f(t).

        It's for conditions at each end, and for p above 0 at the ends too."""
        if self.periodic:
            raise ValueError("this needs conditions at each end")
        from ..differential_equations.ode import solve_ode
        value = Num(value)

        def slopes(x, u, z):                              # z = p*u'
            return Vector(z / self.p(x), (self.q(x) - value * self.w(x)) * u)
        one = solve_ode(slopes, self.a, [-self.left[1], self.left[0]])
        two = solve_ode(slopes, self.b, [-self.right[1], self.right[0]])
        middle = (self.a + self.b) / 2
        (u, du), (v, dv) = one(middle), two(middle)
        flux = du * v - u * dv
        if abs(flux) <= Num("1e-12") * (abs(du * v) + abs(u * dv)):
            raise ZeroDivisionError("that value is an eigenvalue, so there is no Green's function")

        def G(s, t):
            s, t = Num(s), Num(t)
            return _rounded(one(min(s, t))[0] * two(max(s, t))[0] / flux, 13)
        return G

    def weyl_count(self, value):
        """About how many eigenvalues are below a value, by Weyl's law: the integral of sqrt((value*w - q)/p)/pi."""
        value = _real(value, "the value")
        return _rounded(_integrate(_above(lambda x: (value * self.w(x) - self.q(x)) / self.p(x)),
                                   _as_set((self.a, self.b)), precision=10) / pi(), 10)

    def rayleigh_quotient(self, u):
        """(the integral of p*u'**2 + q*u**2, and what the ends add) / (the integral of w*u**2). It's never below the
        smallest eigenvalue if u fits the conditions."""
        du, S = derivative(u), _as_set((self.a, self.b))
        top = _integrate(lambda x: self.p(x) * du(x) ** 2 + self.q(x) * _value(u, x) ** 2, S)
        for (c, d), x, sign in ((self.left, self.a, -1), (self.right, self.b, 1)):
            if c and d and not self.periodic:
                top += sign * c / d * _value(u, x) ** 2
        return _rounded(top / _integrate(lambda x: self.w(x) * _value(u, x) ** 2, S), 14)


def _condition(c):
    if c == "dirichlet":
        return Num(1), Num(0)
    if c == "neumann":
        return Num(0), Num(1)
    if isinstance(c, (tuple, list)) and len(c) == 2 and any(Num(x) for x in c):
        return tuple(_real(x, "the condition") for x in c)
    raise ValueError('a condition must be "dirichlet", "neumann" or a pair (c, d) for c*u + d*p*u\' = 0')


def _legendre(n, t):
    """The Legendre polynomials up to degree n at t, and their derivatives."""
    P, D = [Num(1), t], [Num(0), Num(1)]
    for k in range(1, n):
        P.append(((2 * k + 1) * t * P[k] - k * P[k - 1]) / (k + 1))
        D.append(D[k - 1] + (2 * k + 1) * P[k])
    return P[:n + 1], D[:n + 1]


def _scaled_rows(A, numbers):
    return Matrix([[c * x for x in row] for c, row in zip(numbers, A.entries)])


class SchrodingerOperator:
    """The operator u -> -kinetic*u'' + V*u on the line, or on the half line with u(0) = 0.

    Parameters
    ----------
    V : function
        The potential. It must be smooth.
    on : str, optional
        "(-inf, inf)", or "(0, inf)" for the radial equation. There V can go to infinity at 0, but more slowly than 1/x**2.
    kinetic : number, optional
        What -u'' is multiplied with, like 1/2 in atomic units.

    See Also
    --------
    SturmLiouvilleOperator : On finite intervals.
    JacobiOperator : The same on a chain of points.
    norm_inequality : "sobolev" and "heisenberg" say why there is a lowest energy.

    Notes
    -----
    It finds the eigenvalues below the bottom of the essential spectrum, which is the lower limit of V far out. If V grows without
    end, all the spectrum is eigenvalues. It uses sinc functions on a grid, finer and finer, until 13 digits stay the same.

    Examples
    --------
    The harmonic oscillator, and one with x**4:

    >>> SchrodingerOperator(lambda x: x**2).eigenvalues(3)
    [Num('1'), Num('3'), Num('5')]
    >>> SchrodingerOperator(lambda x: x**4).eigenvalues(1)
    [Num('1.060362090484')]

    The hydrogen atom has the energies -1/2, -1/8, -1/18:

    >>> SchrodingerOperator(lambda r: -1/r, "(0, inf)", kinetic=0.5).eigenvalues(2)
    [Num('-0.5'), Num('-0.125')]
    """

    def __init__(self, V, on="(-inf, inf)", kinetic=1):
        ends = list(_ends(_as_set(on)))
        if len(ends) != 1 or not _infinite(ends[0][1]) or not _infinite(ends[0][0]) and ends[0][0]:
            raise ValueError('this works on "(-inf, inf)" and "(0, inf)"')
        self.half_line = not _infinite(ends[0][0])
        self.potential, self.kinetic = _constant(V), _real(kinetic, "kinetic")
        if self.kinetic <= 0:
            raise ValueError("kinetic must be above 0")
        self._known = {}

    def __repr__(self):
        return f"<Schrodinger operator on {'(0, inf)' if self.half_line else '(-inf, inf)'}>"

    def __call__(self, u):
        d2 = derivative(u, 2)
        return lambda x: -self.kinetic * d2(x) + self.potential(x) * _value(u, x)

    @property
    def threshold(self):
        """The bottom of the essential spectrum: the lower limit of V far out. It's inf if V grows without end."""
        if "threshold" not in self._known:
            sides = []
            for sign in ((1,) if self.half_line else (1, -1)):
                near, far, farther = (Num(self.potential(sign * Num(10) ** k)) for k in (3, 6, 9))
                if far > 2 * abs(near) and farther > 2 * abs(far) and farther > 100:
                    sides.append(_inf)
                elif farther < -100 and farther < 2 * far:
                    raise ValueError("V goes to -infinity far out, so the operator isn't bounded below")
                else:
                    sides.append(_rounded(farther, 5) if abs(farther) > Num("1e-5") else Num(0))
            finite = [s for s in sides if s is not _inf]
            self._known["threshold"] = min(finite) if finite else _inf
        return self._known["threshold"]

    def _lowest(self):
        """About the lowest value of V."""
        return min(Num(self.potential(sign * Num(2) ** (Num(k) / 2))) for k in range(-20, 21)
                   for sign in ((1,) if self.half_line else (1, -1)))

    def _shape(self):
        """How the grid or the basis is stretched."""
        if "shape" in self._known:
            return self._known["shape"]
        V, threshold = self.potential, self.threshold
        if self.half_line:                                # the best basis for the lowest energies with 14 functions
            def energy(k):
                pairs = self._solved(14, Num(2) ** k)[0][:3]
                return sum(p[0] for p in pairs)
            shape = Num(2) ** min(range(-6, 9), key=energy)
        elif threshold is _inf:
            shape = Num(1)
        else:                                             # x = s*sinh(t), with s as wide as the well
            half = (threshold + self._lowest()) / 2
            wide = [Num(2) ** k for k in range(-20, 31) if min(Num(V(Num(2) ** k)), Num(V(-Num(2) ** k))) < half]
            s, far = max(wide, default=Num(1)), Num(6)
            pairs = [p for p in self._solved(40, (s, far))[0] if p[0] < threshold and _dies_away(p[1]())]
            if pairs:
                rate = sqrt((threshold - pairs[-1][0]) / self.kinetic)
                far = min(far, max(Num(3), asinh(16 / (rate * s))))
            shape = s, far
        self._known["shape"] = shape
        return shape

    def _solved(self, n, shape=None):
        """(pairs of an eigenvalue and numbers, what _value_at needs)"""
        shape = self._shape() if shape is None else shape
        if (n, shape) not in self._known:
            make = self._laguerre if self.half_line else self._room if self.threshold is _inf else self._stretched
            A, more = make(n, shape)
            self._known[n, shape] = sorted(_eigen(A, True), key=lambda pair: pair[0]), more
        return self._known[n, shape]

    def _room(self, n, shape):
        """sinc functions with as much room in space as in momentum: V(L) - lowest = kinetic*(pi/h)**2, with L = n*h/2."""
        V, low, high, lowest = self.potential, Num("1e-6"), Num("1e6"), self._lowest()
        for _ in range(60):
            h = sqrt(low * high)
            size = min(Num(V(n * h / 2)), Num(V(-n * h / 2))) - lowest
            low, high = (low, h) if size > self.kinetic * (pi() / h) ** 2 else (h, high)
        t = [h * (Num(k) - Num(n - 1) / 2) for k in range(n)]
        k = self.kinetic
        return Matrix([[k * pi() ** 2 / (3 * h * h) + Num(V(t[i])) if i == j else 2 * k * (-1) ** (i - j) / (h * (i - j)) ** 2
                        for j in range(n)] for i in range(n)]), (t, h)

    def _stretched(self, n, shape):
        """sinc functions of t, for x = s*sinh(t). -u'' is then -(1/sqrt(J)) d/dt (1/J) d/dt (1/sqrt(J)) with J = x'(t)."""
        (s, far), more = shape, 12
        h = 2 * far / (n - 1)
        t = [h * k - far for k in range(-more, n + more)]
        J = [s * cosh(c) for c in t]
        D = Matrix([[Num(0) if i == j + more else (-1) ** (i - j - more) / (h * (i - j - more)) / sqrt(J[j + more])
                     for j in range(n)] for i in range(n + 2 * more)])
        T = D.T @ _scaled_rows(D, [self.kinetic / c for c in J])
        t = t[more:n + more]
        return T + Matrix([[Num(self.potential(s * sinh(c))) if i == j else Num(0) for j in range(n)] for i, c in enumerate(t)]), (t, h)

    def _laguerre(self, n, shape):
        """The functions x*exp(-y/2)*L_k(y) with y = shape*x, and Laguerre polynomials for the weight y**2*exp(-y)."""
        points, weights = gauss_rule("laguerre", n + 2)
        S = []
        for y in points:
            L, D = _laguerres(n, y)
            S.append([a * (1 - y / 2) + y * b for a, b in zip(L, D)])
        S = Matrix(S)
        T = S.T @ _scaled_rows(S, [self.kinetic * shape ** 2 * c for c in weights])
        points, weights = gauss_rule("laguerre", n + 10)
        U = Matrix([_laguerres(n, y)[0] for y in points])
        return T + U.T @ _scaled_rows(U, [c * y * y * Num(self.potential(y / shape)) for y, c in zip(points, weights)]), shape

    def eigenvalues(self, count=5):
        """The smallest eigenvalues, in order, as many as there are below the threshold."""
        def work(n):
            pairs = self._solved(n)[0][:count]
            if self.threshold is not _inf:
                pairs = [p for p in pairs if p[0] < self.threshold and (self.half_line or _dies_away(p[1]()))]
            return [v for v, _ in pairs]
        start = max(24, 16 + 3 * count)
        return _settled(work, 13, [start, start * 3 // 2, start * 2, start * 5 // 2, start * 3])

    def eigenfunctions(self, count=5):
        """[(eigenvalue, function)] for the smallest eigenvalues, with the integral of ``u**2`` equal to 1."""
        values, out = self.eigenvalues(count), []
        shape = self._shape()
        n = max(k[0] for k in self._known if isinstance(k, tuple) and k[1] == shape)
        pairs, more = self._solved(n)
        for value, (_, vector) in zip(values, pairs):
            v = vector()
            looks = [self._value_at(Num(2) ** (Num(k) / 4), v, more) for k in range(-12, 17)]
            top = max(abs(c) for c in looks)
            v = v * next(1 if c > 0 else -1 for c in looks if abs(c) > top / 2)       # its first large bump at x > 0 goes up
            out.append((value, lambda x, v=v: _rounded(self._value_at(Num(x), v, more), 13, 1)))
        return out

    def _value_at(self, x, v, more):
        if self.half_line:
            y = more * x
            if x <= 0:
                return Num(0)
            return sqrt(more) * y * exp(-y / 2) * sum((c * b for c, b in zip(v, _laguerres(len(v), y)[0])), Num(0))
        t, h = more
        place, J = x, Num(1)
        if self.threshold is not _inf:
            s = self._shape()[0]
            place = asinh(x / s)
            J = s * cosh(place)
        total = Num(0)
        for c, a in zip(v, t):
            z = pi() * (place - a) / h
            total += c * (sin(z) / z if z else 1)
        return total / sqrt(h * J)

    def weyl_count(self, value):
        """About how many eigenvalues are below a value: the integral of sqrt((value - V)/kinetic)/pi over where V is below it."""
        value = _real(value, "the value")
        if self.threshold is not _inf and value >= self.threshold:
            return _inf
        S = _where_positive(lambda x: value - Num(self.potential(x)), _as_set("(0, inf)" if self.half_line else "(-inf, inf)"))
        return _rounded(_integrate(_above(lambda x: (value - self.potential(x)) / self.kinetic), S, precision=8) / pi(), 8)


def _laguerres(n, y):
    """The first n polynomials that are orthonormal for the weight y**2*exp(-y), at y, and their derivatives."""
    L, D = [Num(1), 3 - y], [Num(0), Num(-1)]
    for k in range(1, n):
        L.append(((2 * k + 3 - y) * L[k] - (k + 2) * L[k - 1]) / (k + 1))
        D.append(((2 * k + 3 - y) * D[k] - L[k] - (k + 2) * D[k - 1]) / (k + 1))
    sizes = [1 / sqrt(Num((k + 1) * (k + 2))) for k in range(n)]
    return [a * c for a, c in zip(L, sizes)], [a * c for a, c in zip(D, sizes)]


def _dies_away(v):
    """Is a vector close to 0 at both ends?"""
    return max(abs(v[0]), abs(v[len(v) - 1])) < Num("1e-2") * max(abs(c) for c in v)
