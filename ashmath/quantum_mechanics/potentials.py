"""Energy levels and scattering in potentials that depend on the distance, and energy levels in any potential."""

from functools import lru_cache
from itertools import product

from ..calculus.quadrature import gauss_rule
from ..calculus.series import inf
from ..core import float_functions as floats
from ..core.functions import atan, cos, exp, pi, sin, sqrt
from ..core.matrix import Matrix, solve
from ..core.num import I, Num
from ..core.vector import Vector
from ..measure_theory.integrating import _as_set, _integrate, _real, _rounded
from ..operator_theory.integral_operators import _settled
from ..stochastic_processes.chances import _count_of, _positive_number

try:
    from .. import _native
except ImportError:                      # not built
    _native = None

__all__ = ["RadialPotential", "ScatteredWave", "energy_levels"]

MOST_PANELS = 600


# ----- solving u'' = (l(l - 1)/r^2 + U) u from the middle outward -----

@lru_cache(maxsize=32)
def _chebyshev(n, precision):
    """The points of Chebyshev from 0 to 1, and the matrix that takes values there to slopes."""
    x = [(1 - cos(pi() * k / n)) / 2 for k in range(n + 1)]
    c = [Num(2 if k in (0, n) else 1) * (-1) ** k for k in range(n + 1)]
    D = [[c[i] / c[j] / (x[i] - x[j]) if i != j else Num(0) for j in range(n + 1)] for i in range(n + 1)]
    for i in range(n + 1):
        D[i][i] = -sum(D[i], Num(0))
    D2 = (Matrix(D) @ Matrix(D)).entries
    return x, D, D2


@lru_cache(maxsize=1024)
def _stretched(n, h, precision):
    """The matrices for slopes on a piece of length h."""
    _, D, D2 = _chebyshev(n, precision)
    return [[c / h for c in row] for row in D], [[c / (h * h) for c in row] for row in D2]


def _panel(W, a, b, start, n):
    """(values, points, value at b, slope at b) of the solution of ``u'' = W(r)*u`` from a to b, with (u, u') = start at a.

    With start None it's the regular one from 0: u = r^k*g with k = W.power, g(0) = 1, and the values are those of g."""
    x = _chebyshev(n, Num.precision)[0]
    h = b - a
    D, D2 = _stretched(n, h, Num.precision)
    points = [a + h * t for t in x]
    rows, right = [], [Num(0)] * (n + 1)
    if start is None:
        k = 2 * W.power
        for i, r in enumerate(points[:-1]):
            row = [r * c + k * d for c, d in zip(D2[i], D[i])]
            row[i] -= W.times_r(r)
            rows.append(row)
        rows.append([Num(1)] + [Num(0)] * n)
        right[-1] = Num(1)
    else:
        for i, r in enumerate(points[1:-1], 1):
            row = list(D2[i])
            row[i] -= W(r)
            rows.append(row)
        rows += [[Num(1)] + [Num(0)] * n, D[0]]
        right[-2:] = start
    u = list(solve(Matrix(rows), Vector(right)))
    slope = sum((c * v for c, v in zip(D[n], u)), Num(0))
    return u, points, u[n], slope


def zero_between(f, a, b, small="1e-16"):
    """A place where f is 0 between a and b, where it has different signs, by secants that stay between."""
    fa, fb, small = f(a), f(b), Num(small)
    for step in range(200):
        c = (a * fb - b * fa) / (fb - fa) if step % 4 != 3 else (a + b) / 2
        fc = f(c)
        if not fc or abs(b - a) <= small * max(abs(a), abs(b)):
            return c
        if (fc > 0) == (fb > 0):
            b, fb, fa = c, fc, fa / 2
        else:
            a, b, fa, fb = b, c, fb, fc
        if abs(b - a) <= small * max(abs(a), abs(b)):
            return b
    return b


class _Strength:
    """The function W = k(k - 1)/r^2 + 2m/hbar^2*(V - E), where u = r^k*(something smooth)."""

    def __init__(self, V, factor, power, energy):
        self.V, self.factor, self.power, self.energy = V, factor, power, energy

    def __call__(self, r):
        return self.power * (self.power - 1) / (r * r) + self.factor * (self.V(r) - self.energy)

    def times_r(self, r):
        r = r or Num(10) ** -Num.precision
        return r * self.factor * (self.V(r) - self.energy)


class _Lowest:
    """The lowest eigenvalues of a symmetric matrix, first as floats and then with all digits. No two may be equal."""

    def __init__(self, A):
        self.A, self.floats, self.known = A, _float_eigenvalues(_rows(A)), {}

    def pair(self, k):
        """(eigenvalue, unit eigenvector)"""
        if k not in self.known:
            n, value = self.A.shape[0], self.floats[k]
            size = max(abs(value), abs(self.floats[-1]) * 1e-6, 1e-30)
            shifted = self.A - Matrix.identity(n) * (Num(value) + Num(size) * Num("1.3e-9"))
            x = Vector([Num(1) / (i + 1) for i in range(n)])
            for _ in range(3):                             # each step makes what is wrong about 1e-8 times smaller
                x = solve(shifted, x)
                x = x / sqrt(sum((c * c for c in x), Num(0)))
            self.known[k] = sum((a * b for a, b in zip(x, self.A @ x)), Num(0)), x
        return self.known[k]


class RadialPotential:
    """A particle in a potential that only depends on the distance from the middle, in any number of dimensions.

    Parameters
    ----------
    potential : function
        The potential energy V(r). Near 0 it may grow like 1/r.
    dimension : int, optional
        2 or more.
    mass, hbar : number, optional
        The mass and the reduced Planck constant.
    core : number, optional
        The radius of a hard ball in the middle that nothing gets into.
    breaks : list, optional
        The distances where V jumps.

    Raises
    ------
    ValueError
        If the dimension is below 2.

    See Also
    --------
    HydrogenAtom : The potential -Z/r, with formulas.
    energy_levels : Potentials that depend on the direction too.
    SchrodingerOperator : On a line.

    Notes
    -----
    The wave function is R(r) times a spherical harmonic of degree l. For scattering, and for levels with a core or breaks, V must go to 0
    faster than any power, like ``exp(-r)``, or be 0 from some distance on.

    Examples
    --------
    The levels of a particle on a spring with l = 0 and l = 1:

    >>> spring = RadialPotential(lambda r: r**2/2)
    >>> spring.levels(0, 2), spring.levels(1, 2)
    ([1.5, 3.5], [2.5, 4.5])

    Yukawa's potential holds a particle only if it's strong enough. A particle that flies past is scattered:

    >>> [round(E, 10) for E in RadialPotential(lambda r: -2*exp(-r)/r).levels(0, 1)]
    [-0.5924680876]
    >>> RadialPotential(lambda r: -exp(-r)/(2*r)).levels(0, 1)
    []
    >>> round(RadialPotential(lambda r: -exp(-r**2)).scattering(1).cross_section(), 10)
    2.504240004

    A hard ball looks four times as large as it is to slow particles:

    >>> round(RadialPotential(lambda r: 0, core=1).scattering("1e-8").cross_section() / pi(), 6)
    4
    """

    def __init__(self, potential, dimension=3, mass=1, hbar=1, core=0, breaks=()):
        self.potential = potential if callable(potential) else (lambda r, c=Num(potential): c)
        self.dimension = _count_of(dimension, "the dimension", 2)
        self.mass, self.hbar = _positive_number(mass, "mass"), _positive_number(hbar, "hbar")
        self.core = _positive_number(core, "the core", True)
        self.breaks = sorted(r for r in map(_real, breaks) if r > self.core)
        self._far, self._bases = None, {}

    def __repr__(self):
        return f"<potential by the distance in {self.dimension} dimensions>"

    def _V(self, r):
        return _real(self.potential(r), "the potential")

    def _power(self, l):
        return _count_of(l, "l") + Num(self.dimension - 1) / 2

    @property
    def _factor(self):
        return 2 * self.mass / self.hbar ** 2

    # ----- levels -----

    def levels(self, l=0, count=5):
        """The lowest energies with this l, as many as there are, but not more than count.

        With a V that goes to 0, those are the energies below 0. A level very close to 0 can be missed.
        """
        count = _count_of(count, "count", 1)
        return self._shot(l, count) if self.core or self.breaks else self._smooth(l, count)

    def _top(self):
        """The energy that lets the particle go away: 0, or inf."""
        near, far = self._V(Num(10) ** 3), self._V(Num(10) ** 6)
        if far > 100 and far > 2 * abs(near):
            return inf
        if abs(far) > Num("1e-2"):
            raise ValueError("far out the potential must go to 0 or grow without end")
        return Num(0)

    def _solved(self, l, n, size):
        """The levels with n functions r^k*exp(-y/2)*L_i(y) for y = size*r, as a _Lowest."""
        if (l, n, size) not in self._bases:
            a = 2 * self._power(l)                         # the weight is y^a*exp(-y)
            points, weights = gauss_rule("laguerre", n + 1, a)
            S = []
            for y in points:
                P, slopes = _laguerres(n, a, y)
                S.append([d - p / 2 for p, d in zip(P, slopes)])
            T = Matrix(S).T @ Matrix([[w * c for c in row] for w, row in zip(weights, S)]) * (size ** 2 / self._factor)
            points, weights = gauss_rule("laguerre", n + 12, a - 1)
            U = [_laguerres(n, a, y)[0] for y in points]
            A = T + Matrix(U).T @ Matrix([[w * y * self._V(y / size) * c for c in row] for w, y, row in zip(weights, points, U)])
            self._bases[l, n, size] = _Lowest((A + A.T) * (Num(1) / 2))
        return self._bases[l, n, size]

    def _best_size(self, l, count):
        known = self._bases.get(("size", l, count))
        if known is None:
            small = min(count, 4)

            def energy(k):
                return sum(self._solved(l, 10 + 2 * small, Num(2) ** (Num(k) / 2)).floats[:small])
            k = min(range(-12, 21, 4), key=energy)
            k = min((k - 2, k, k + 2), key=energy)
            known = self._bases["size", l, count] = Num(2) ** (Num(min((k - 1, k, k + 1), key=energy)) / 2)
        return known

    def _smooth(self, l, count):
        top = self._top()
        if top is not inf:                                 # most of the levels asked for may not be there
            few = min(count, 4)
            first = self._solved(l, 20 + 2 * count, self._best_size(l, few)).floats[:count]
            count = sum(1 for v in first if v < -1e-10)
            if not count:
                return []
        size = self._best_size(l, count)

        def work(n):
            found = [self._solved(l, n, size).pair(k)[0] for k in range(count)]
            return found if top is inf else [v for v in found if v < -Num("1e-12")]
        start = 14 + 3 * count
        return _settled(work, 13, [start, start * 4 // 3, start * 5 // 3, start * 2, start * 5 // 2])

    def radial(self, k=0, l=0):
        """The radial function R(r) of the level number k = 0, 1, 2, ... with this l. The integral of ``R^2*r^(D - 1)`` is 1.

        >>> R = RadialPotential(lambda r: -1/r).radial(0)
        >>> round(R(1) - 2*exp(-1), 12)
        0
        """
        if self.core or self.breaks:
            raise ValueError("this is only for potentials without a core and breaks")
        k = _count_of(k, "k")
        if len(self.levels(l, k + 1)) <= k:
            raise ValueError("there aren't so many levels")
        size, n = self._best_size(l, k + 1), 2 * (14 + 3 * (k + 1))
        numbers, a = self._solved(l, n, size).pair(k)[1], 2 * self._power(l)
        near = sum((c * p for c, p in zip(numbers, _laguerres(n, a, Num("1e-3"))[0])), Num(0))
        sign = 1 if near > 0 else -1
        # u = r^k*..., R = u/r^((D - 1)/2) = r^l*...
        front = sign * size ** ((a + 1) / 2)

        def R(r):
            r = Num(r)
            y = size * r
            return _rounded(front * r ** l * exp(-y / 2) * sum((c * p for c, p in zip(numbers, _laguerres(n, a, y)[0])), Num(0)), 13, 1)
        return R

    # ----- outward solutions -----

    def _reach(self):
        """From where on V is 0, for all that matters."""
        if self._far is None:
            edge = max([self.core] + self.breaks)

            def strong(r):
                return abs(self._V(r)) * self._factor * r * r > Num("1e-18")
            r = max(edge, Num("1e-3"))
            last = r
            for _ in range(100):
                r = r * Num("1.25")
                if strong(r):
                    last = r
                if r > 40 * last and r > 10:
                    break
            if last > 2000 * max(edge, 1) or r <= 40 * last:
                raise ValueError("the potential goes to 0 too slowly for this. It must fall faster than any power of 1/r")
            if last * Num("1.3") > edge and strong(max(edge, Num("1e-3")) * Num("1.0001")):
                last = last * Num("1.25")
            else:
                last = edge
            self._far = last if last > self.core else self.core * Num("1.5") or Num(1)
        return self._far

    def _outward(self, l, energy, n):
        """[(values, points)] of the pieces, and (u, u') where V has ended."""
        power, end = self._power(l), self._reach()
        W = _Strength(self._V, self._factor, power, energy)
        fast = sqrt(self._factor * max(abs(energy), *(abs(self._V(end * Num(k) / 7) - energy) for k in (2, 3, 4, 5, 6))))
        places = [self.core] + [b for b in self.breaks if b < end] + [end]
        out, start = [], (Num(0), Num(1)) if self.core else None
        for low, high in zip(places, places[1:]):
            count = max(3, int((high - low) * fast / 5) + 1)
            if count > MOST_PANELS:
                raise ValueError("the energy is too high for this potential")
            # The first pieces are small, as V changes most near the middle.
            cuts = [low + (high - low) * (Num(k) / count) ** (2 if low == self.core and count < 30 else 1) for k in range(count + 1)]
            cuts[-1] = high
            inside = (high - low) * Num("1e-25")                                        # a jump belongs to neither side
            cuts[0], cuts[-1] = cuts[0] + inside if start is not None else cuts[0], high - inside
            for a, b in zip(cuts, cuts[1:]):
                values, points, u, slope = _panel(W, a, b, start, n)
                if start is None:                                                       # from g to u = r^k*g
                    front = b ** power
                    u, slope = front * u, front * (slope + power * u / b)
                size = max(abs(u), abs(slope))
                out.append((values, points))
                start = u / size, slope / size
        return out, start

    def _log_slope(self, l, energy):
        """(u, u') at the end, sure to 15 digits."""
        old = None
        for n in (18, 26, 36, 48):
            _, (u, slope) = self._outward(l, energy, n)
            size = sqrt(u * u + slope * slope)
            new = u / size, slope / size
            if old is not None and abs(new[0] * old[1] - new[1] * old[0]) < Num("1e-16"):
                return new
            old = new
        raise ArithmeticError("the solution doesn't settle down. If the potential jumps, give the places as breaks")

    def _closing(self, l, energy):
        """Below 0: what is 0 if u goes on as a wave that dies away."""
        from ..special import besselk
        r, k = self._reach(), sqrt(-energy * self._factor)
        u, slope = self._log_slope(l, energy)
        v, x = self._power(l) - Num(1) / 2, k * r
        # w = sqrt(r)*K_v(k*r), and K_v' = -K_(v - 1) - v/x*K_v
        K, lower = besselk(v, x), besselk(abs(v - 1), x)
        ratio = 1 / (2 * r) + k * (-lower / K - v / x)
        return slope - u * ratio, u

    def _shot(self, l, count):
        end, power = self._reach(), self._power(l)
        edge = Num("1e-9") / (self._factor * max(end, 1) ** 2)
        spots = [self.core + (end - self.core) * Num(2 * k + 1) / 400 for k in range(200)]
        low = min([self._V(r) + (power * (power - 1) / (r * r)) / self._factor for r in spots] + [Num(0)])
        low = low * Num("1.01") - 1 / self._factor

        def below(energy):
            """How many levels are below this energy: the places where u is 0."""
            pieces, _ = self._outward(l, energy, 18)
            zeros = 0
            for number, (values, _) in enumerate(pieces):
                # Pieces don't have the same sign, but each goes on where the last one ended.
                values = [v for v in values[1 if number or self.core else 0:] if v]
                zeros += sum(1 for a, b in zip(values, values[1:]) if (a > 0) != (b > 0))
            gap, u = self._closing(l, energy)
            return zeros + (1 if (gap > 0) != (u > 0) else 0)
        total, out = min(below(-edge), count), []
        for k in range(total):
            a, b = low, -edge
            while below((a + b) / 2) != k + 1 or below(a) != k or b - a > abs(b + a) / 8:
                middle = (a + b) / 2
                if below(middle) > k:
                    b = middle
                else:
                    a = middle
                if b - a < Num("1e-13") * abs(a + b):
                    break
            fa, fb = self._closing(l, a)[0], self._closing(l, b)[0]
            if (fa > 0) != (fb > 0):
                out.append(_rounded(zero_between(lambda E: self._closing(l, E)[0], a, b), 13))
            else:
                for _ in range(45):
                    middle = (a + b) / 2
                    a, b = (a, middle) if below(middle) > k else (middle, b)
                out.append(_rounded((a + b) / 2, 11))
        return out

    # ----- scattering -----

    def phase_shift(self, l, energy):
        """How far the potential moves a wave with this l and energy, as an angle from -pi/2 to pi/2. Whole turns of pi aren't known.

        >>> ball = RadialPotential(lambda r: 0, core=1)
        >>> ball.phase_shift(0, 0.5)                     # -k*core, with k = 1
        -1
        """
        from ..special import besselj, bessely
        energy = _positive_number(energy, "the energy")
        r, k = self._reach(), sqrt(energy * self._factor)
        u, slope = self._log_slope(l, energy)
        v, x = self._power(l) - Num(1) / 2, k * r
        J, Y = besselj(v, x), bessely(v, x)
        # (sqrt(r)*J_v(k*r))' = sqrt(r)*(J/(2*r) + k*(v/x*J - J_(v + 1)))
        dJ = J * (1 / (2 * r) + v / r) - k * besselj(v + 1, x)
        dY = Y * (1 / (2 * r) + v / r) - k * bessely(v + 1, x)
        top, bottom = slope * J - u * dJ, slope * Y - u * dY
        if not bottom:
            return pi() / 2
        return _rounded(atan(top / bottom), 14, 1)

    def scattering(self, energy):
        """What a beam with this energy does, as a ScatteredWave. Only in three dimensions.

        >>> RadialPotential(lambda r: -exp(-r**2)).scattering(1)
        <scattered wave with 12 phase shifts>
        """
        if self.dimension != 3:
            raise ValueError("this is only for three dimensions. phase_shift works in all")
        energy = _positive_number(energy, "the energy")
        k, shifts = sqrt(energy * self._factor), []
        enough = k * max([self.core] + self.breaks)
        while len(shifts) < 400:
            shifts.append(self.phase_shift(len(shifts), energy))
            if len(shifts) > enough + 1 and all(abs(s) < Num("1e-10") for s in shifts[-2:]):
                break
        return ScatteredWave(k, shifts)

    def scattering_length(self):
        """The size that slow particles see: the cross section at the energy 0 is 4*pi times its square. In three dimensions.

        It's below 0 for a weak pull, and above 0 for a push or if the pull holds one particle.

        >>> RadialPotential(lambda r: 0, core=2).scattering_length()
        2
        """
        if self.dimension != 3:
            raise ValueError("this is only for three dimensions")
        u, slope = self._log_slope(0, Num(0))
        if abs(slope) < Num("1e-15") * abs(u):
            return inf
        return _rounded(self._reach() - u / slope, 13, 1)

    def born_amplitude(self, energy, angle):
        """The amplitude of scattering by Born's approximation, for a weak potential or a high energy. In three dimensions.

        >>> round(RadialPotential(lambda r: -exp(-r)/r).born_amplitude(0.5, pi()), 12)        # 2/(1 + q^2) with q = 2
        0.4
        """
        if self.dimension != 3 or self.core:
            raise ValueError("this is only for three dimensions, without a core")
        q = 2 * sqrt(_positive_number(energy, "the energy") * self._factor) * sin(_real(angle, "the angle") / 2)

        def f(r):
            return r * r * self._V(r) * (sin(q * r) / (q * r) if q * r else 1)
        return _rounded(-self._factor * _integrate(f, _as_set((0, self._reach())), breaks=self.breaks), 13)


def _laguerres(n, a, y):
    """The first n Laguerre polynomials L_i^a(y), normalized for the weight y^a*exp(-y), and their slopes."""
    from ..special import gamma
    P, D = [Num(1), 1 + a - y], [Num(0), Num(-1)]
    for k in range(1, n):
        P.append(((2 * k + 1 + a - y) * P[k] - (k + a) * P[k - 1]) / (k + 1))
        D.append(((2 * k + 1 + a - y) * D[k] - P[k] - (k + a) * D[k - 1]) / (k + 1))
    square, out, slopes = _gamma_of(gamma, a + 1), [], []
    for k in range(n):
        size = 1 / sqrt(square)
        out.append(P[k] * size)
        slopes.append(D[k] * size)
        square = square * (k + 1 + a) / (k + 1)
    return out, slopes


_gammas = {}


def _gamma_of(gamma, x):
    key = x, Num.precision
    if key not in _gammas:
        _gammas[key] = gamma(x)
    return _gammas[key]


class ScatteredWave:
    """What a potential does to a beam of particles, from its phase shifts. RadialPotential.scattering gives it.

    Parameters
    ----------
    wave_number : number
        The wave number k of the beam.
    phase_shifts : list of number
        The phase shifts for l = 0, 1, 2, ...

    See Also
    --------
    RadialPotential : The potential.

    Notes
    -----
    Far away the wave is ``exp(i*k*z) + f(theta)*exp(i*k*r)/r``, and the amplitude f is the sum of
    ``(2*l + 1)*exp(i*delta)*sin(delta)*P_l(cos(theta))/k``.

    Examples
    --------
    The total cross section follows from the amplitude straight ahead (the optical theorem):

    >>> wave = ScatteredWave(2, [0.5, 0.1])
    >>> round(wave.cross_section() - 4*pi()/2*wave.amplitude(0).imag, 30)
    0
    """

    def __init__(self, wave_number, phase_shifts):
        self.wave_number, self.phase_shifts = _positive_number(wave_number, "the wave number"), [_real(d) for d in phase_shifts]

    def __repr__(self):
        return f"<scattered wave with {len(self.phase_shifts)} phase shifts>"

    def amplitude(self, angle):
        """The amplitude f for this angle from the beam."""
        x = cos(_real(angle, "the angle"))
        last, now, total = Num(0), Num(1), Num(0)
        for l, d in enumerate(self.phase_shifts):
            total += (2 * l + 1) * exp(I * d) * sin(d) * now
            last, now = now, ((2 * l + 1) * x * now - l * last) / (l + 1)
        return total / self.wave_number

    def cross_section(self, angle=None):
        """The area of the beam that is scattered, in all directions or for each unit of solid angle at this angle."""
        if angle is not None:
            return abs(self.amplitude(angle)) ** 2
        return 4 * pi() / self.wave_number ** 2 * sum(((2 * l + 1) * sin(d) ** 2 for l, d in enumerate(self.phase_shifts)), Num(0))

    def s_matrix(self, l):
        """The factor exp(2*i*delta) that the outgoing wave with this l gets."""
        return exp(2 * I * self.phase_shifts[_count_of(l, "l")])


# ----- any potential -----

def energy_levels(potential, dimension=None, count=5, mass=1, hbar=1, scale=None):
    """The lowest energy levels of a particle in any smooth potential that holds it, in 1, 2, 3 or more dimensions.

    Parameters
    ----------
    potential : function
        The potential energy, a function of all coordinates. It must grow in all directions, or the levels asked for must be well below its edge.
    dimension : int, optional
        How many coordinates it has, if potential doesn't say so itself.
    count : int, optional
        How many levels. One that several states have comes as often.
    mass, hbar : number, optional
        The mass and the reduced Planck constant.
    scale : number, optional
        About how wide the lowest state is. Found by trying if you leave it out.

    Returns
    -------
    list of Num
        The energies, the lowest first, with the digits that are sure, at most 10.

    Raises
    ------
    ArithmeticError
        If not even 4 digits are sure.

    See Also
    --------
    SchrodingerOperator : On a line, with more digits and the wave functions.
    RadialPotential : If only the distance counts.
    FiniteElements : In a plane region with walls.

    Notes
    -----
    It writes the energy as a matrix for the states of an oscillator, with more and more of them. These are around 0, so the
    valley should be there too. In four dimensions or more the number of states grows fast, and fewer digits come out.

    Examples
    --------
    Two springs that are coupled. The exact levels are 1/2 + sqrt(3)/2 and so on:

    >>> E = energy_levels(lambda x, y: (x**2 + y**2)/2 + (x - y)**2/2, count=3)
    >>> [round(e, 8) for e in E]
    [1.3660254, 2.3660254, 3.09807621]
    """
    from ..core.expressions import _arity
    d = _count_of(_arity(potential) if dimension is None else dimension, "the dimension", 1)
    count = _count_of(count, "count", 1)
    kinetic = float(_positive_number(hbar, "hbar") ** 2 / (2 * _positive_number(mass, "mass")))
    sizes = {1: (20, 30, 40, 50, 60), 2: (8, 11, 14, 17, 20, 23), 3: (5, 7, 9, 11, 13)}.get(d, (3, 4, 5, 6, 7, 8))
    while _states(d, sizes[0]) < 2 * count + 2:
        sizes = tuple(n + 1 for n in sizes)
    sizes = [n for n in sizes if _states(d, n) <= (600 if _native else 260) or n == sizes[0]] or [sizes[0]]

    def V(x):
        return float(_real(potential(*x), "the potential"))
    if scale is None:
        few, best = max(2, 6 - d), None
        low = [(_lowest(V, d, few, 2.0 ** (k / 2), kinetic, 1)[0], k) for k in range(-8, 9, 2)]
        k = min(low)[1]
        best = min((_lowest(V, d, few, 2.0 ** (j / 2), kinetic, 1)[0], j) for j in (k - 1, k, k + 1))[1]
        scale = 2.0 ** (best / 2)
    else:
        scale = float(_positive_number(scale, "scale"))
    if len(sizes) == 1:
        sizes = [sizes[0] - 1, sizes[0]]
    return _settled(lambda n: [Num(e) for e in _lowest(V, d, n, scale, kinetic, count)], 10, sizes)


def _states(d, n):
    """How many products of d oscillator states have quantum numbers with a sum up to n."""
    return floats.comb(n + d, d)


@lru_cache(maxsize=64)
def _table(n, q):
    """The points of Gauss and Hermite, and the first n + 1 oscillator states there times the roots of the weights, as floats."""
    points, weights = gauss_rule("hermite", q)
    rows = []
    for x, w in zip(points, weights):
        now, last = sqrt(w / sqrt(pi())), Num(0)
        row = []
        for k in range(n + 1):
            row.append(float(now))
            now, last = (x * sqrt(Num(2)) * now - sqrt(Num(k)) * last) / sqrt(Num(k + 1)), now
        rows.append(row)
    return points, rows


def _lowest(V, d, n, scale, kinetic, count):
    """The lowest eigenvalues for all states with a sum of quantum numbers up to n."""
    q = n + (8 if d < 3 else 4)
    points, table = _table(n, q)
    points = [scale * x for x in points]
    states = [s for s in product(range(n + 1), repeat=d) if sum(s) <= n]
    place = {s: k for k, s in enumerate(states)}
    half = []                                                       # each state at each point
    values = []
    for spot in product(range(q), repeat=d):
        values.append(V([points[i] for i in spot]))
        parts = [table[i] for i in spot]
        row = []
        for s in states:
            v = 1.0
            for part, k in zip(parts, s):
                v *= part[k]
            row.append(v)
        half.append(row)
    left = Matrix(half, fast=True)
    right = Matrix([[v * c for c in row] for v, row in zip(values, half)], fast=True)
    H = _rows(left.T @ right)
    size = kinetic / scale ** 2
    for s, k in place.items():                                      # the kinetic energy of an oscillator state
        for axis, m in enumerate(s):
            H[k][k] += size * (m + 0.5)
            up = s[:axis] + (m + 2,) + s[axis + 1:]
            if up in place:
                v = -size * floats.sqrt((m + 1) * (m + 2)) / 2
                H[k][place[up]] += v
                H[place[up]][k] += v
    return _float_eigenvalues(H)[:count]


def _rows(A):
    return [[float(c) for c in row] for row in A._as_floats().rows()]


def _float_eigenvalues(H):
    """The eigenvalues of a symmetric matrix of floats, the smallest first."""
    from ..linear_algebra.eigen import eigenvalues
    n = len(H)
    H = [[(H[i][j] + H[j][i]) / 2 for j in range(n)] for i in range(n)]
    if _native:
        return sorted(float(v.real) for v in eigenvalues(Matrix(H, fast=True)))
    return sorted(_tridiagonal_values(*_to_tridiagonal(H)))


def _to_tridiagonal(A):
    """The diagonal and the numbers next to it, by mirrors (Householder)."""
    n, off = len(A), []
    for k in range(n - 2):
        x = [A[i][k] for i in range(k + 1, n)]
        size = floats.sqrt(sum(c * c for c in x))
        if size == 0.0:
            off.append(0.0)
            continue
        alpha = -size if x[0] > 0 else size
        x[0] -= alpha
        norm = sum(c * c for c in x)
        off.append(alpha)
        rest = [A[i][k + 1:] for i in range(k + 1, n)]
        p = [2 / norm * sum(a * b for a, b in zip(row, x)) for row in rest]
        half = sum(a * b for a, b in zip(p, x)) / norm
        w = [a - half * b for a, b in zip(p, x)]
        for i, row in enumerate(rest):
            a, b = x[i], w[i]
            A[k + 1 + i][k + 1:] = [c - a * f - b * e for c, e, f in zip(row, x, w)]
    if n > 1:
        off.append(A[n - 1][n - 2])
    return [A[i][i] for i in range(n)], off


def _tridiagonal_values(d, e):
    """Its eigenvalues, by the QL method with shifts."""
    n, e = len(d), e + [0.0]
    for l in range(n):
        for _ in range(60):
            m = l
            while m < n - 1 and abs(e[m]) > 1e-16 * (abs(d[m]) + abs(d[m + 1])):
                m += 1
            if m == l:
                break
            g = (d[l + 1] - d[l]) / (2 * e[l])
            r = floats.sqrt(g * g + 1)
            g = d[m] - d[l] + e[l] / (g + (r if g >= 0 else -r))
            s = c = 1.0
            p = 0.0
            for i in range(m - 1, l - 1, -1):
                f, b = s * e[i], c * e[i]
                r = floats.sqrt(f * f + g * g)
                e[i + 1] = r
                if r == 0.0:
                    d[i + 1] -= p
                    e[m] = 0.0
                    break
                s, c = f / r, g / r
                g = d[i + 1] - p
                r = (d[i] - g) * s + 2 * c * b
                p = s * r
                d[i + 1] = g + p
                g = c * r - b
            else:
                d[l] -= p
                e[l] = g
                e[m] = 0.0
    return d
