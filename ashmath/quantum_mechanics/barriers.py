"""Walls, steps, wells and barriers on a line: what gets through, and what stays inside."""

from ..core.functions import atan2, cos, cosh, exp, floor, pi, sin, sinh, sqrt
from ..core.num import I, Num
from ..measure_theory.integrating import _all_with_more_digits, _real, _rounded
from ..stochastic_processes.chances import _count_of, _positive_number
from .potentials import _panel, zero_between
from .waves import WaveFunction

__all__ = ["PiecewisePotential", "transmission"]


class PiecewisePotential:
    """A particle on a line whose potential is constant between some places where it jumps. All digits are right.

    Parameters
    ----------
    edges : list of number
        The places where the potential jumps, from left to right.
    heights : list of number
        The potential to the left of the first edge, between the edges, and to the right of the last one: one more than edges.
    deltas : dict, optional
        Infinitely thin walls or wells, as {place: strength}. They add strength*delta(x - place) to the potential.
    mass, hbar : number, optional
        The mass and the reduced Planck constant.

    Raises
    ------
    ValueError
        If the numbers don't fit together.

    See Also
    --------
    transmission : For smooth potentials.
    QuantumBox : With walls that are infinitely high.
    tunneling_probability : An approximation for smooth barriers.
    QuantumSimulation : Watch a wave at a wall.

    Notes
    -----
    Particles come from the left. Above a well some are thrown back although they have enough energy, and below the top of a
    wall some get through.

    Examples
    --------
    A wall with the height 2 and the width 1:

    >>> wall = PiecewisePotential([0, 1], [0, 2, 0])
    >>> round(wall.transmission(1) - 1/(1 + sinh(sqrt(2))**2), 45)
    0

    A well holds a few states, and with a certain energy everything gets through:

    >>> well = PiecewisePotential([0, 1], [0, -10, 0])
    >>> [round(E, 10) for E in well.bound_states()]
    [-7.7050092507, -1.8628522388]
    >>> round(well.transmission(2*pi()**2 - 10), 20)
    1

    A single thin well always holds one:

    >>> PiecewisePotential([], [0], deltas={0: -3}).bound_states()
    [-4.5]
    """

    def __init__(self, edges, heights, deltas=None, mass=1, hbar=1):
        self.edges = [_real(x, "an edge") for x in edges]
        self.heights = [_real(v, "a height") for v in heights]
        self.deltas = {_real(x, "a place"): _real(v, "a strength") for x, v in (deltas or {}).items()}
        self.mass, self.hbar = _positive_number(mass, "mass"), _positive_number(hbar, "hbar")
        if len(self.heights) != len(self.edges) + 1:
            raise ValueError(f"{len(self.edges)} edges need {len(self.edges) + 1} heights, not {len(self.heights)}")
        if any(a >= b for a, b in zip(self.edges, self.edges[1:])):
            raise ValueError("the edges must go from left to right")
        if not self.edges and not self.deltas:
            raise ValueError("there is nothing here: give an edge or a delta")
        places = sorted(self.edges + [x for x in self.deltas if x not in self.edges])
        self._places = [(x, self.deltas.get(x, Num(0)) * self._factor()) for x in places]
        self._levels = [self._height((a + b) / 2) for a, b in zip([places[0] - 2] + places, places + [places[-1] + 2])]

    def _factor(self):
        return 2 * self.mass / self.hbar ** 2

    def _height(self, x):
        return self.heights[sum(1 for e in self.edges if e < x)]

    def __repr__(self):
        return f"<potential with {len(self._places)} jumps>"

    def __call__(self, x):
        """The potential at a place, without the deltas."""
        return self._height(_real(x))

    def _wave(self, v, energy):
        return sqrt((energy - v) * self._factor())

    def amplitudes(self, energy):
        """The amplitudes (r, t) of the wave that comes back and the one that gets through, if the incoming one is exp(i*k*x).

        >>> r, t = PiecewisePotential([0], [0, 3]).amplitudes(4)
        >>> round(r, 20), round(t, 20)                                # the speed falls to half
        (0.33333333333333333333, 1.33333333333333333333)
        """
        return self._solve(energy)[:2]

    def _solve(self, energy):
        energy = _real(energy, "the energy")
        if energy <= self._levels[0]:
            raise ValueError("the energy must be above the potential on the left")
        # From the right, where there is only the wave that goes on or dies away, back to the left.
        k, out = self._wave(self._levels[0], energy), self._wave(self._levels[-1], energy)
        last = self._places[-1][0]
        u, du, pieces = Num(1), I * out, []
        for j in range(len(self._places) - 1, -1, -1):
            x, kick = self._places[j]
            du = du - kick * u
            pieces.append((x, u, du))                  # just left of x
            if j:
                u, du = _step(u, du, (energy - self._levels[j]) * self._factor(), self._places[j - 1][0] - x)
        first = self._places[0][0]
        come, back = (u + du / (I * k)) / 2, (u - du / (I * k)) / 2
        r, t = back / come * exp(2 * I * k * first), exp(I * (k * first - out * last)) / come
        return r, t, k, out, [(x, a / come * exp(I * k * first), b / come * exp(I * k * first)) for x, a, b in pieces[::-1]]

    def transmission(self, energy):
        """The part of the particles with this energy that get through."""
        _, t, k, out, _ = self._solve(energy)
        return (abs(t) ** 2 * out.real / k).real

    def reflection(self, energy):
        """The part of the particles with this energy that come back.

        >>> PiecewisePotential([0], [0, 5]).reflection(4)
        1
        """
        return abs(self._solve(energy)[0]) ** 2

    def wave(self, energy):
        """The wave of a beam with this energy, as a function of x. The incoming part is exp(i*k*x).

        >>> psi = PiecewisePotential([0, 1], [0, 2, 0]).wave(1)
        >>> round(abs(psi(0.999999999) - psi(1.000000001)), 8)             # it has no jump
        0
        """
        r, t, k, out, pieces = self._solve(energy)
        energy, levels, factor = _real(energy), self._levels, self._factor()

        def psi(x):
            x = _real(x)
            if x <= pieces[0][0]:
                return exp(I * k * x) + r * exp(-I * k * x)
            if x >= pieces[-1][0]:
                return t * exp(I * out * x)
            j = next(j for j, p in enumerate(pieces) if x <= p[0])
            place, u, du = pieces[j]
            return _step(u, du, (energy - levels[j]) * factor, x - place)[0]
        return psi

    # ----- what stays inside -----

    def _inside(self, energy):
        """(how many levels are below, what is 0 at a level, the pieces [(place, u, u')] just right of each place)"""
        factor = self._factor()
        u, du = Num(1), sqrt((self._levels[0] - energy) * factor)
        count, pieces = 0, []
        for j, (x, kick) in enumerate(self._places):
            if j:
                square, width = (energy - self._levels[j]) * factor, x - self._places[j - 1][0]
                before = u
                if square > 0:
                    q = sqrt(square)
                    turn = atan2(du / q, u) + pi() / 2
                    count += int(floor((q * width - turn) / pi())) - int(floor(-turn / pi()))
                u, du = _step(u, du, square, width)
                if square <= 0 and (u > 0) != (before > 0):
                    count += 1
            du = du + kick * u
            pieces.append((x, u, du))
            size = max(abs(u), abs(du))
            if size > Num("1e50"):                                     # so that nothing gets too large
                u, du = u / size, du / size
                pieces = [(p, a / size, b / size) for p, a, b in pieces]
        gap = du + sqrt((self._levels[-1] - energy) * factor) * u
        return count + (1 if (gap > 0) != (u > 0) else 0), gap, pieces

    def _find(self, count=None):
        top = min(self._levels[0], self._levels[-1])
        pull = sum((-v for v in self.deltas.values() if v < 0), Num(0))
        low = min(self._levels) - self._factor() * pull ** 2 / 4
        size = top - low
        if not size > 0:
            return []
        low, high = low - size * Num("1e-3"), top - size * Num(10) ** (20 - Num.precision)
        total = self._inside(high)[0]
        out = []
        for k in range(total if count is None else min(count, total)):
            a, b = low, high
            while True:
                middle = (a + b) / 2
                n = self._inside(middle)[0]
                if n > k:
                    b = middle
                else:
                    a = middle
                if b - a < size * Num("1e-3") and self._inside(a)[0] == k and self._inside(b)[0] == k + 1:
                    break
                if b - a < size * Num(10) ** (10 - Num.precision):
                    break
            fa, fb = self._inside(a)[1], self._inside(b)[1]
            out.append(zero_between(lambda E: self._inside(E)[1], a, b, Num(10) ** (12 - Num.precision)) if (fa > 0) != (fb > 0) else (a + b) / 2)
        return out

    def bound_states(self, count=None):
        """The energies of all states that stay inside, or of the lowest ones."""
        return self._find(None if count is None else _count_of(count, "count", 1))

    def state(self, k=0):
        """The wave function of the bound state number k = 0, 1, 2, ...

        >>> well = PiecewisePotential([-1, 1], [5, 0, 5])
        >>> round(well.state(0).probability((-1, 1)), 8)
        0.96420526
        """
        found = self._find(_count_of(k, "k") + 1)
        if len(found) <= k:
            raise ValueError(f"only {len(found)} states stay inside")
        energy, factor, levels = found[k], self._factor(), self._levels
        pieces = self._inside(energy)[2]
        left, right = (sqrt((v - energy) * factor) for v in (levels[0], levels[-1]))
        first, last = pieces[0], pieces[-1]

        def psi(x):
            x = Num(x)
            if x <= first[0]:
                return first[1] * exp(left * (x - first[0]))
            if x >= last[0]:
                return last[1] * exp(-right * (x - last[0]))
            j = max(j for j, p in enumerate(pieces) if p[0] <= x)
            place, u, du = pieces[j]
            return _step(u, du, (energy - levels[j + 1]) * factor, x - place)[0]

        def slope(x):
            x = Num(x)
            if x <= first[0]:
                return left * psi(x)
            if x >= last[0]:
                return -right * psi(x)
            j = max(j for j, p in enumerate(pieces) if p[0] <= x)
            place, u, du = pieces[j]
            return _step(u, du, (energy - levels[j + 1]) * factor, x - place)[1]
        width = (last[0] - first[0]) / 2 + 1 / min(left, right)
        made = WaveFunction(psi, breaks=[p[0] for p in pieces], at=(first[0] + last[0]) / 2, width=width)
        made._factors[0]._slope = slope
        return made


_all_with_more_digits(PiecewisePotential)


def _step(u, du, square, x):
    """(u, u') at a distance x, for u'' = -square*u."""
    if not square:
        return u + du * x, du
    if square > 0:
        q = sqrt(square)
        c, s = cos(q * x), sin(q * x)
        return u * c + du * s / q, du * c - u * q * s
    q = sqrt(-square)
    c, s = cosh(q * x), sinh(q * x)
    return u * c + du * s / q, du * c + u * q * s


def transmission(potential, energy, between, mass=1, hbar=1, breaks=()):
    """The part of the particles with some energy that gets through any barrier on a line, by solving Schrodinger's equation.

    Parameters
    ----------
    potential : function
        The potential energy V(x).
    energy : number
        The energy of the particles, which come from the left.
    between : (number, number)
        The places between which V changes. Outside it must be constant, or so close to it that it doesn't matter.
    mass, hbar : number, optional
        The mass and the reduced Planck constant.
    breaks : list, optional
        Places where V jumps or has a corner.

    Returns
    -------
    Num
        The probability, from 0 to 1, with 13 digits.

    Raises
    ------
    ValueError
        If the energy isn't above the potential on the left.
    ArithmeticError
        If V isn't smooth between the breaks.

    See Also
    --------
    PiecewisePotential : Barriers made of steps, with all digits and the waves.
    tunneling_probability : An approximation that says what counts.

    Examples
    --------
    The barrier 1/cosh(x)^2 has a formula, as few have:

    >>> T = transmission(lambda x: 1/cosh(x)**2, 0.5, (-22, 22))
    >>> a, b = sinh(pi())**2, cosh(pi()*sqrt(7)/2)**2
    >>> round(T - a/(a + b), 12)
    0
    """
    energy, factor = _real(energy, "the energy"), 2 * _positive_number(mass, "mass") / _positive_number(hbar, "hbar") ** 2
    a, b = (_real(c, "each place") for c in between)
    if a >= b:
        raise ValueError("the first place must be to the left of the second one")

    def V(x):
        return _real(potential(x), "the potential")
    left, right = energy - V(a), energy - V(b)
    if left <= 0:
        raise ValueError("the energy must be above the potential on the left")
    if right <= 0:
        return Num(0)
    k, out = sqrt(left * factor), sqrt(right * factor)
    places = [Num(0)] + sorted(b - x for x in map(_real, breaks) if a < x < b) + [b - a]
    fast = sqrt(factor * max(abs(energy - V(a + (b - a) * Num(j) / 50)) for j in range(51)))

    def W(s):
        return factor * (V(b - s) - energy)

    def solved(n):
        u, du = Num(1), -I * out                         # as a function of s = b - x
        for low, high in zip(places, places[1:]):
            count = max(4, int((high - low) * fast / 5) + 1, int((high - low) / 2) + 1)
            if count > 2000:
                raise ValueError("the energy is too high or the barrier too wide for this")
            h, inside = (high - low) / count, (high - low) * Num("1e-25")
            for j in range(count):
                start = low + h * j + (inside if not j else 0)
                _, _, u, du = _panel(W, start, low + h * (j + 1) - (inside if j == count - 1 else 0), (u, du), n)
        come = (u - du / (I * k)) / 2
        return out / k / abs(come) ** 2
    old = None
    for n in (16, 22, 30, 42, 60):
        new = solved(n)
        if old is not None and abs(new - old) <= Num("1e-15") * new:
            return _rounded(new, 13)
        old = new
    raise ArithmeticError("the solution doesn't settle down. If the potential jumps, give the places as breaks")
