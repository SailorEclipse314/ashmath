"""Systems whose levels and states are known: boxes, oscillators and hydrogen, in any number of dimensions."""

from functools import lru_cache
from heapq import heappop, heappush

from ..calculus.series import inf
from ..core.functions import cos, exp, floor, pi, sin, sinh, sqrt
from ..core.num import I, Num
from ..core.vector import Vector
from ..measure_theory.integrating import _real, _rounded
from ..representation_theory.angular_momentum import clebsch_gordan
from ..stochastic_processes.chances import _count_of, _positive_number
from .waves import _Axis, _settle, WaveFunction

__all__ = ["QuantumBox", "QuantumOscillator", "HydrogenAtom"]


class _Product:
    """A system with one quantum number for each coordinate."""

    _first = 0                                      # the lowest quantum number

    def _start(self, mass, hbar):
        self.mass, self.hbar = _positive_number(mass, "mass"), _positive_number(hbar, "hbar")

    @property
    def dimension(self):
        """How many coordinates there are."""
        return len(self._sizes)

    def _numbers(self, n):
        if len(n) == 1 and isinstance(n[0], (tuple, list)):
            n = tuple(n[0])
        if len(n) != self.dimension:
            raise TypeError(f"this needs {self.dimension} quantum {'number' if self.dimension == 1 else 'numbers'}, not {len(n)}")
        return [_count_of(k, "a quantum number", self._first) for k in n]

    def energy(self, *n):
        """The energy of the state with these quantum numbers, one for each coordinate."""
        return sum((self._part(k, c) for k, c in enumerate(self._numbers(n))), Num(0))

    def levels(self, count=5):
        """The lowest energy levels: a list of pairs (energy, the quantum numbers of its states), the lowest first."""
        out = []
        for energy, n in self._states():
            if out and abs(out[-1][0] - energy) <= Num(10) ** (10 - Num.precision) * abs(energy):
                out[-1][1].append(n)
            elif len(out) == _count_of(count, "count", 1):
                return [(e, sorted(ns)) for e, ns in out]
            else:
                out.append((energy, [n]))

    def _states(self):
        """All (energy, quantum numbers), the lowest energy first."""
        start = (self._first,) * self.dimension
        waiting, seen = [(self.energy(*start), start)], {start}
        while True:
            energy, n = heappop(waiting)
            yield energy, n
            for k in range(self.dimension):
                more = n[:k] + (n[k] + 1,) + n[k + 1:]
                if more not in seen:
                    seen.add(more)
                    heappush(waiting, (self.energy(*more), more))

    def ground_energy(self, particles, kind="fermions", spin="1/2"):
        """The lowest energy of several equal particles that don't feel each other.

        Of fermions, 2*spin + 1 fit into each state. Bosons all go into the lowest one.

        >>> QuantumOscillator(1).ground_energy(4)                # two each with 1/2 and 3/2
        4
        >>> QuantumOscillator(1).ground_energy(4, "bosons")
        2
        """
        particles = _count_of(particles, "particles")
        room = _room(kind, spin)
        total = Num(0)
        for energy, _ in self._states():
            if particles <= 0:
                return total
            here = particles if room is None else min(room, particles)
            total += here * energy
            particles -= here


def _room(kind, spin):
    from ..representation_theory.angular_momentum import _spins
    if kind not in ("fermions", "bosons"):
        raise ValueError('kind must be "fermions" or "bosons"')
    twice, = _spins(spin)
    return twice + 1 if kind == "fermions" else None


def _sine(n, L):
    return lambda x: sqrt(2 / L) * sin(n * pi() * x / L)


class QuantumBox(_Product):
    """A particle between hard walls, in any number of dimensions.

    Parameters
    ----------
    *lengths : number
        The length of each side. The box goes from 0 to there.
    mass, hbar : number, optional
        The mass and the reduced Planck constant.

    Raises
    ------
    ValueError
        If a length isn't above 0, or there is none.

    See Also
    --------
    QuantumOscillator : With a spring instead of walls.
    PiecewisePotential : Walls that aren't infinitely high.

    Notes
    -----
    The quantum numbers start at 1, and the energy is the sum of ``(n*pi*hbar/L)^2/(2*mass)``.

    Examples
    --------
    >>> box = QuantumBox(pi())
    >>> [energy for energy, states in box.levels(4)]
    [0.5, 2, 4.5, 8]
    >>> box.state(2).probability((0, pi()/4))
    0.25

    A square has states with the same energy:

    >>> QuantumBox(pi(), pi()).levels(3)
    [(1, [(1, 1)]), (2.5, [(1, 2), (2, 1)]), (4, [(2, 2)])]
    """

    _first = 1

    def __init__(self, *lengths, mass=1, hbar=1):
        if not lengths:
            raise ValueError("a box needs at least one length")
        self._sizes = [_positive_number(L, "each length") for L in lengths]
        self._start(mass, hbar)

    def __repr__(self):
        return f"<box with the sides {', '.join(f'{float(L):.6g}' for L in self._sizes)}>"

    @property
    def lengths(self):
        """The sides."""
        return list(self._sizes)

    def _part(self, k, n):
        return n * n * (pi() * self.hbar / self._sizes[k]) ** 2 / (2 * self.mass)

    def state(self, *n):
        """The wave function with these quantum numbers, from 1 on.

        >>> QuantumBox(2).state(1)(1)                     # in the middle
        1
        """
        return WaveFunction._made([(_sine(k, L), _Axis(Num(0), L, [L * i / k for i in range(1, k)]), None)
                                   for k, L in zip(self._numbers(n), self._sizes)])


@lru_cache(maxsize=256)
def _hermite_numbers(n, precision):
    """The coefficients of the normalized Hermite function H_n(y)/sqrt(2^n n! sqrt(pi)), the highest power first."""
    a, b = [1], [2, 0]
    for k in range(1, n):
        a, b = b, [2 * c - 2 * k * d for c, d in zip(b + [0], [0, 0] + a)]
    size = Num(1)
    for k in range(1, n + 1):
        size *= 2 * k
    size = 1 / sqrt(size * sqrt(pi()))
    return [size * c for c in (b if n else a)]


def _swing(n, c):
    """The state n of an oscillator, for c = mass*omega/hbar, and its slope."""
    def value(k, x):
        y, total = sqrt(c) * x, Num(0)
        for v in _hermite_numbers(k, Num.precision):
            total = total * y + v
        return c ** Num("0.25") * total * exp(-y * y / 2)

    def slope(x):                                  # from the ladder operators
        down = sqrt(Num(n) / 2) * value(n - 1, x) if n else Num(0)
        return sqrt(c) * (down - sqrt(Num(n + 1) / 2) * value(n + 1, x))
    return (lambda x: value(n, x)), slope


class QuantumOscillator(_Product):
    """A particle on a spring: the harmonic oscillator, in any number of dimensions.

    Parameters
    ----------
    *frequencies : number
        The angular frequency omega for each coordinate. The potential is the sum of ``mass*omega^2*x^2/2``.
    mass, hbar : number, optional
        The mass and the reduced Planck constant.

    Raises
    ------
    ValueError
        If a frequency isn't above 0, or there is none.

    See Also
    --------
    coherent_state : Its swinging states as a list of amplitudes.
    annihilation_operator : The ladder between its levels.
    SchrodingerOperator : For any potential on a line.

    Notes
    -----
    The quantum numbers start at 0, and the energy is the sum of ``(n + 1/2)*hbar*omega``.

    Examples
    --------
    >>> spring = QuantumOscillator(1)
    >>> spring.energy(3), spring.state(3).mean(lambda x: x**2)
    (3.5, 3.5)

    In three dimensions the levels have 1, 3, 6, 10, ... states:

    >>> [(energy, len(states)) for energy, states in QuantumOscillator(1, 1, 1).levels(4)]
    [(1.5, 1), (2.5, 3), (3.5, 6), (4.5, 10)]
    """

    def __init__(self, *frequencies, mass=1, hbar=1):
        if not frequencies:
            raise ValueError("an oscillator needs at least one frequency")
        self._sizes = [_positive_number(w, "each frequency") for w in frequencies]
        self._start(mass, hbar)

    def __repr__(self):
        return f"<oscillator with the frequencies {', '.join(f'{float(w):.6g}' for w in self._sizes)}>"

    @property
    def frequencies(self):
        """The angular frequency for each coordinate."""
        return list(self._sizes)

    def _part(self, k, n):
        return (n + Num(1) / 2) * self.hbar * self._sizes[k]

    def potential(self, *x):
        """The potential energy at a place."""
        return sum((self.mass * w * w * Num(c) ** 2 / 2 for w, c in zip(self._sizes, x)), Num(0))

    def state(self, *n):
        """The wave function with these quantum numbers, from 0 on."""
        out = []
        for k, w in zip(self._numbers(n), self._sizes):
            c = self.mass * w / self.hbar
            f, slope = _swing(k, c)
            out.append((f, _Axis(-inf, inf, (), None, Num(0), sqrt((k + Num(1) / 2) / c)), slope))
        return WaveFunction._made(out)

    def coherent_state(self, *places, momenta=None, time=0):
        """A packet with the width of the lowest state, which swings without changing its shape.

        Parameters
        ----------
        *places : number
            Where its middle is at the time 0, for each coordinate.
        momenta : list, optional
            Its momentum then, for each coordinate. 0 if you leave it out.
        time : number, optional
            When to look.

        Returns
        -------
        WaveFunction
            The state at that time.

        Examples
        --------
        >>> QuantumOscillator(1).coherent_state(2, time=pi()).mean_position()
        -2
        """
        momenta = [0] * self.dimension if momenta is None else momenta
        if len(places) != self.dimension or len(momenta) != self.dimension:
            raise TypeError(f"this needs {self.dimension} places and momenta")
        t, out = _real(time, "the time"), []
        for w, x0, p0 in zip(self._sizes, places, momenta):
            c, x0, p0 = self.mass * w / self.hbar, _real(x0), _real(p0) / self.hbar
            x, p = x0 * cos(w * t) + p0 / c * sin(w * t), p0 * cos(w * t) - x0 * c * sin(w * t)
            out.append((_swung(c, x, p, (p * x - p0 * x0) / 2 + w * t / 2), _Axis(-inf, inf, (), None, x, 1 / sqrt(2 * c)), None))
        return WaveFunction._made(out)

    def propagator(self, x, y, time):
        """The amplitude to go from y to x in some time, by Mehler's formula. A place is a number, or a list in more dimensions.

        The time ``-I*t`` gives the kernel for a temperature, which PathIntegral finds by numbers.

        >>> G = QuantumOscillator(1).propagator(0, 0, -2*I)
        >>> G == 1/sqrt(2*pi()*sinh(2))
        True
        """
        x, y = (list(v) if isinstance(v, (list, tuple, Vector)) else [v] for v in (x, y))
        if len(x) != self.dimension or len(y) != self.dimension:
            raise TypeError(f"each place needs {self.dimension} coordinates")
        t, out = Num(time), Num(1)
        for w, a, b in zip(self._sizes, x, y):
            a, b, c = Num(a), Num(b), self.mass * w / self.hbar
            if t.is_real():                        # each focus that it has passed turns it by a quarter
                s, turns = sin(w * t), int(floor(abs(w * t) / pi()))
                if not s:
                    raise ValueError("at this time all paths meet in one place, and the propagator is infinite there")
                sign = 1 if t > 0 else -1
                front = sqrt(c / (2 * pi() * abs(s))) * exp(-I * sign * pi() * (Num(1) / 4 + Num(turns) / 2))
                out *= front * exp(I * c / (2 * s) * ((a * a + b * b) * cos(w * t) - 2 * a * b))
            elif not t.real and t.imag < 0:
                s, co = sinh(-w * t.imag), cos(w * t).real
                out *= sqrt(c / (2 * pi() * s)) * exp(-c / (2 * s) * ((a * a + b * b) * co - 2 * a * b))
            else:
                raise ValueError("the time must be real, or -I times something above 0")
        return out


def _swung(c, x0, p, phase):
    return lambda x: (c / pi()) ** Num("0.25") * exp(-c * (x - x0) ** 2 / 2 + I * (p * (x - x0) + p * x0 - phase))


# ----- hydrogen -----

def _laguerre_numbers(n, a):
    """The coefficients of the Laguerre polynomial L_n^a, the highest power first."""
    out, c = [], Num(1)
    for k in range(n, 0, -1):                      # L_n^a(0) is the product of (a + k)/k
        c *= (a + k) / Num(k)
    for k in range(n + 1):
        out.append(c)
        c = -c * (n - k) / ((a + k + 1) * (k + 1))
    return out[::-1]


def _falling(n, l, D, size):
    """The radial function of hydrogen without its normalization, and its slope. size is 2*Z/(a*(n + (D - 3)/2))."""
    numbers = _laguerre_numbers(n - l - 1, Num(2 * l + D - 2))

    def polynomial(y):
        value, slope = Num(0), Num(0)
        for c in numbers:
            slope = slope * y + value
            value = value * y + c
        return value, slope

    def f(r):
        y = size * r
        return y ** l * exp(-y / 2) * polynomial(y)[0]

    def slope(r):
        y = size * r
        p, dp = polynomial(y)
        return size * exp(-y / 2) * ((l * y ** (l - 1) if l else 0) * p + y ** l * (dp - p / 2))
    return f, slope


def _tilted(l, m):
    """The part of a spherical harmonic that depends on theta, and its slope."""
    k = abs(m)
    # sin(theta)^k times a polynomial in cos(theta): the k-th derivative of the Legendre polynomial
    numbers = [Num(0)] * (l + 1)
    c = Num(1)
    for i in range(1, l + 1):
        c *= Num(2 * i - 1) / i                    # the coefficient of x^l
    i = l
    while i >= 0:
        numbers[l - i] = c
        c = -c * i * (i - 1) / (2 * (2 * l - 1 - (l - i)) * ((l - i) // 2 + 1)) if i > 1 else Num(0)
        i -= 2
    for _ in range(k):
        numbers = [v * (len(numbers) - 1 - i) for i, v in enumerate(numbers[:-1])] or [Num(0)]
    size = Num(2 * l + 1) / 2
    for i in range(l - k + 1, l + k + 1):
        size /= i
    size = sqrt(size) * (-1 if m > 0 and m % 2 else 1)

    def polynomial(x):
        value, slope = Num(0), Num(0)
        for c in numbers:
            slope = slope * x + value
            value = value * x + c
        return value, slope

    def f(t):
        return size * sin(t) ** k * polynomial(cos(t))[0]

    def slope(t):
        p, dp = polynomial(cos(t))
        return size * ((k * sin(t) ** (k - 1) * cos(t) * p if k else 0) - sin(t) ** (k + 1) * dp)
    return f, slope


def _around(m, real):
    """The part that depends on the angle around the axis, and its slope."""
    if not m:
        return (lambda a: 1 / sqrt(2 * pi())), (lambda a: Num(0))
    if not real:
        return (lambda a: exp(I * m * a) / sqrt(2 * pi())), (lambda a: I * m * exp(I * m * a) / sqrt(2 * pi()))
    k = abs(m)
    if m > 0:
        return (lambda a: cos(k * a) / sqrt(pi())), (lambda a: -k * sin(k * a) / sqrt(pi()))
    return (lambda a: sin(k * a) / sqrt(pi())), (lambda a: k * cos(k * a) / sqrt(pi()))


class HydrogenAtom:
    """An electron around a nucleus, without spin and relativity. Also in other numbers of dimensions.

    Parameters
    ----------
    charge : number, optional
        The charge Z of the nucleus: 1 for hydrogen, 2 for an ion of helium.
    dimension : int, optional
        2 or more. The potential is ``-Z/r`` in all of them.
    mass : number, optional
        The reduced mass in units of the electron's. ``"hydrogen"`` is that with a proton.

    Raises
    ------
    ValueError
        If the charge isn't above 0 or the dimension isn't 2 or more.

    See Also
    --------
    RadialPotential : Any potential that only depends on the distance.
    physics_equation : The formulas of Bohr and Rydberg, with units.

    Notes
    -----
    Everything is in atomic units: lengths in Bohr radii, and energies in hartrees of 27.2 eV. The energy is ``-Z^2/(2*n^2)``, and n becomes
    ``n + (D - 3)/2`` in D dimensions. ``energy_in``, ``wavelength`` and ``decay_rate`` have units.

    Examples
    --------
    >>> atom = HydrogenAtom()
    >>> atom.energy(1), atom.energy(2)
    (-0.5, -0.125)
    >>> ground = atom.state(1)
    >>> ground.mean(lambda r: r, 0), ground.mean(lambda r: 1/r, 0)
    (1.5, 1)
    >>> ground.probability((0, 1), None, None) == ground.probability((0, 1), (0, pi()), None)       # nearer than a Bohr radius
    True
    >>> round(atom.wavelength(3, 2).to("nm").value, 2)                       # the red line, for a nucleus that can't move
    656.11
    """

    def __init__(self, charge=1, dimension=3, mass=1):
        from ..constants import proton_electron_ratio
        self.charge = _positive_number(charge, "the charge")
        self.dimension = _count_of(dimension, "the dimension", 2)
        ratio = Num(proton_electron_ratio.value)
        self.mass = ratio / (ratio + 1) if mass == "hydrogen" else _positive_number(mass, "mass")

    def __repr__(self):
        where = "" if self.dimension == 3 else f" in {self.dimension} dimensions"
        return f"<atom with one electron and the charge {self.charge}{where}>"

    def energy(self, n):
        """The energy of the shell n = 1, 2, 3, ... in hartrees."""
        return -self.mass * self.charge ** 2 / (2 * self._level(n) ** 2)

    def _level(self, n):
        return _count_of(n, "n", 1) + Num(self.dimension - 3) / 2

    def energy_in(self, n, unit="eV"):
        """The energy of the shell with a unit.

        >>> round(HydrogenAtom(mass="hydrogen").energy_in(1).value, 4)
        -13.5983
        """
        from ..constants import hartree_energy
        from ..physics.quantities import Quantity
        return (Quantity(hartree_energy) * self.energy(n)).to(unit)

    def wavelength(self, n1, n2):
        """The wavelength of the light between two shells in vacuum, with a unit."""
        from ..constants import hartree_energy, planck_constant, speed_of_light
        from ..physics.quantities import Quantity
        gap = abs(self.energy(n1) - self.energy(n2))
        if not gap:
            raise ValueError("these shells have the same energy")
        return (Quantity(planck_constant) * Quantity(speed_of_light) / (Quantity(hartree_energy) * gap)).to("nm")

    def degeneracy(self, n):
        """How many states the shell n has, without spin: n**2 in three dimensions.

        >>> HydrogenAtom().degeneracy(3), HydrogenAtom(dimension=2).degeneracy(3)
        (9, 5)
        """
        from ..number_theory.combinatorics import binomial
        n, D = _count_of(n, "n", 1), self.dimension
        return sum((2 * l + D - 2) * int(binomial(l + D - 3, l)) // (D - 2) if D > 2 else 2 if l else 1 for l in range(n))

    def _size(self, n):
        return 2 * self.charge * self.mass / self._level(n)

    def radial(self, n, l=0):
        """The radial function R(r) as a function of one number. The integral of ``R^2*r^(D - 1)`` is 1.

        >>> R = HydrogenAtom().radial(1)
        >>> R(0), R(1) == 2*exp(-1)
        (2, True)
        """
        f, _ = self._radial(n, l)
        return lambda r: f(Num(r))

    def _radial(self, n, l):
        n, l, D = _count_of(n, "n", 1), _count_of(l, "l"), self.dimension
        if l >= n:
            raise ValueError("l must be below n")
        from ..special import gamma
        f, slope = _falling(n, l, D, self._size(n))
        size = sqrt(self._size(n) ** D * gamma(Num(n - l)) / ((2 * n + D - 3) * gamma(Num(n + l + D - 2))))
        return (lambda r: size * f(r)), (lambda r: size * slope(r))

    def _reach(self, n, l):
        """About where the electron is, and how wide the shell is."""
        k = self._level(n)
        return Num("1.5") * k * k / (self.charge * self.mass)

    def state(self, n, l=0, m=0, real=False):
        """The wave function with the quantum numbers n, l and m, in spherical coordinates (r, theta, phi), or (r, phi) in the plane.

        With ``real=True`` it has cos(m*phi) for m above 0 and ``sin(|m|*phi)`` below, like the orbitals of chemists.

        >>> psi = HydrogenAtom().state(2, 1, 0)
        >>> psi.mean(lambda r, theta, phi: (r*cos(theta))**2)
        18
        """
        f, slope = self._radial(n, l)
        if self.dimension > 3:
            raise ValueError("wave functions are only for 2 and 3 dimensions. radial works in all")
        if isinstance(m, bool) or not isinstance(m, int) or abs(m) > l:
            raise ValueError("m must be a whole number from -l to l")
        if self.dimension == 2 and abs(m) != l:
            raise ValueError("in the plane m must be l or -l")
        turn = (*_around(m, real),)
        radius = (f, _Axis(Num(0), inf, (), (lambda r: r * r) if self.dimension == 3 else (lambda r: r), Num(0), self._reach(n, l)), slope)
        around = (turn[0], _Axis(Num(0), 2 * pi()), turn[1])
        if self.dimension == 2:
            return WaveFunction._made([radius, around], "polar")
        g, tilt = _tilted(l, m)
        return WaveFunction._made([radius, (g, _Axis(Num(0), pi(), (), sin), tilt), around], "spherical")

    def mean_power(self, n, l, k):
        """The mean of r**k, for whole numbers k. It's inf if k is too far below 0.

        >>> atom = HydrogenAtom()
        >>> [atom.mean_power(2, 1, k) for k in (-2, -1, 1, 2)]
        [0.083333333333333, 0.25, 5, 30]
        """
        if isinstance(k, bool) or not isinstance(k, int):
            raise ValueError("k must be a whole number")
        f, _ = self._radial(n, l)
        if 2 * l + self.dimension + k <= 0:
            return inf
        return self._radial_integral(lambda r: f(r) ** 2 * r ** (k + self.dimension - 1), self._reach(n, l))

    def _radial_integral(self, f, size):
        return _settle(f, [_Axis(Num(0), inf, (), None, Num(0), size)])

    def dipole(self, start, end):
        """The integral of conj(start)*(x, y, z)*end for two states (n, l, m), which says how strongly light goes from one to the other.

        It's 0 unless l changes by 1, and m by 1 or 0.

        >>> HydrogenAtom().dipole((1, 0, 0), (2, 1, 0)) == Vector(0, 0, HydrogenAtom().radial_dipole((1, 0), (2, 1))/sqrt(3))
        True
        """
        (n1, l1, m1), (n2, l2, m2) = start, end
        if self.dimension != 3:
            raise ValueError("this is only for three dimensions")
        for l, m in ((l1, m1), (l2, m2)):
            if abs(m) > l:
                raise ValueError("m must be from -l to l")
        zero = Vector(Num(0), Num(0), Num(0))
        if abs(l1 - l2) != 1 or abs(m1 - m2) > 1:
            return zero
        size = self.radial_dipole((n1, l1), (n2, l2)) * sqrt(Num(2 * l1 + 1) / (2 * l2 + 1)) * clebsch_gordan(l1, 1, l2, 0, 0, 0)
        # The parts of r that turn: r_0 = z and r_(+1) = -(x + i*y)/sqrt(2), r_(-1) = (x - i*y)/sqrt(2)
        q = m2 - m1
        part = size * clebsch_gordan(l1, 1, l2, m1, q, m2)
        if q == 0:
            return Vector(Num(0), Num(0), part)
        # x = (r_(-1) - r_(+1))/sqrt(2) and y = i*(r_(-1) + r_(+1))/sqrt(2), conjugated as the start is on the left
        return Vector(-q * part / sqrt(Num(2)), -I * part / sqrt(Num(2)), Num(0))

    def radial_dipole(self, start, end):
        """The integral of R1*R2*r**D for two states (n, l)."""
        (n1, l1), (n2, l2) = start, end
        f, g = self._radial(n1, l1)[0], self._radial(n2, l2)[0]
        return self._radial_integral(lambda r: f(r) * g(r) * r ** self.dimension, max(self._reach(n1, l1), self._reach(n2, l2)) / 2)

    def decay_rate(self, start, end=None):
        """How often an atom goes from the state (n, l) to a lower one (n, l) and sends out light, by Einstein. Without ``end``, to any.

        >>> HydrogenAtom().decay_rate((2, 1), (1, 0))
        Quantity('626830000 1/s')
        """
        from ..constants import fine_structure_constant, hartree_energy, reduced_planck_constant
        from ..physics.quantities import Quantity
        n1, l1 = start
        if self.dimension != 3:
            raise ValueError("this is only for three dimensions")
        ends = [(n, l) for n in range(1, n1) for l in range(n) if abs(l - l1) == 1] if end is None else [tuple(end)]
        total = Num(0)
        for n2, l2 in ends:
            gap = self.energy(n1) - self.energy(n2)
            if gap <= 0:
                raise ValueError("the second state must have less energy")
            if abs(l1 - l2) == 1:
                total += gap ** 3 * max(l1, l2) / (2 * l1 + 1) * self.radial_dipole(start, (n2, l2)) ** 2
        rate = Num(4) / 3 * Num(fine_structure_constant.value) ** 3 * total
        return Quantity(_rounded(rate * Num(hartree_energy.value) / Num(reduced_planck_constant.value), 5), "1/s")
