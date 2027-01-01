"""Feynman's path integrals: a sum over all ways to get from one place to another, in imaginary time."""

from ..calculus.derivatives import derivative
from ..calculus.integrals import integral
from ..core import float_functions as floats
from ..core.matrix import Matrix
from ..core.num import Num
from ..measure_theory.integrating import _real, _rounded
from ..stochastic_processes.chances import _count_of, _positive_number, _randomness

__all__ = ["PathIntegral"]


class PathIntegral:
    """A particle on a line, as a sum over all paths that it could take.

    Parameters
    ----------
    potential : function
        The potential energy V(x), which must grow on both sides and have no jumps.
    mass, hbar : number, optional
        The mass and the reduced Planck constant.

    Raises
    ------
    ValueError
        If the potential doesn't hold the particle.

    See Also
    --------
    free_propagator, QuantumOscillator.propagator : Formulas, also in real time.
    SchrodingerOperator : The energy levels with more digits.
    BrownianPath : Paths without a potential.

    Notes
    -----
    Each path counts with exp(i*S/hbar), where S is its action. Such a sum is hard to do by numbers, as almost everything cancels. But in
    imaginary time, t = -i*tau, a path counts with exp(-(energy added up along the path)/hbar), which is above 0. This is also how a particle
    behaves that is as warm as 1/beta = hbar/tau.

    The time is cut into slices, and the integrals over the places between them are products of matrices. What the slices do wrong is
    removed by taking more and more of them. About 9 digits are right.

    Examples
    --------
    >>> paths = PathIntegral(lambda x: x**2/2)
    >>> round(paths.kernel(0, 1, 2) - QuantumOscillator(1).propagator(0, 1, -2*I), 8)
    0
    >>> round(paths.partition_function(2) - 1/(2*sinh(1)), 8)
    0
    >>> round(paths.ground_energy(), 8)
    0.5
    """

    def __init__(self, potential, mass=1, hbar=1):
        self.potential = potential
        self.mass, self.hbar = _positive_number(mass, "mass"), _positive_number(hbar, "hbar")
        self._m, self._h = float(self.mass), float(self.hbar)
        self._ends = None

    def __repr__(self):
        return f"<sum over the paths of a particle with the mass {self.mass}>"

    def _V(self, x):
        return float(_real(self.potential(Num(x)), "the potential"))

    def _region(self):
        """(left, right, the lowest V): far enough out that no path with a chance goes there."""
        if self._ends is None:
            looks = [s * 2.0 ** (k / 2) for k in range(-16, 21) for s in (1, -1)] + [0.0]
            bottom = min(looks, key=self._V)
            low = self._V(bottom)
            ends = []
            for side in (-1, 1):
                gone, x, step = 0.0, 0.0, 2.0 ** -6
                while gone < 19 or x < 8 * step:
                    above = max(self._V(bottom + side * (x + step / 2)) - low, 0.0)
                    gone += step * floats.sqrt(2 * self._m * above) / self._h
                    x += step
                    if gone < 0.02:
                        step *= 1.3
                    if x > 1e6:
                        raise ValueError("the potential must grow on both sides, or the particle flies away")
                ends.append(bottom + side * x)
            self._ends = ends[0], ends[1], low
        return self._ends

    def _slice(self, eps, extra=()):
        """(points, the matrix of one slice as rows, its links to the extra places)"""
        low, high, lowest = self._region()
        for x in extra:
            low, high = min(low, x), max(high, x)
        width = floats.sqrt(self._h * eps / self._m)
        n = max(24, int((high - low) / (0.5 * width)) + 2)
        if n > 700:
            raise ArithmeticError("this needs too many points")
        step = (high - low) / (n - 1)
        points = [low + step * k for k in range(n)]
        half = [floats.exp(-eps * (self._V(x) - lowest) / (2 * self._h)) for x in points]
        front, rate = step / (width * floats.sqrt(2 * floats.pi)), 1 / (2 * width * width)
        bell = [front * floats.exp(-min(rate * (step * k) ** 2, 700.0)) for k in range(n)]
        rows = [[half[i] * bell[abs(i - j)] * half[j] for j in range(n)] for i in range(n)]
        links = []
        for x in extra:
            h = floats.exp(-eps * (self._V(x) - lowest) / (2 * self._h)) * front
            links.append([h * floats.exp(-min(rate * (x - y) ** 2, 700.0)) * v for y, v in zip(points, half)])
        return points, rows, links, step, lowest

    def _settled(self, work, time, digits=9):
        """work(slices) for 4, 8, 16, ... slices, without the errors that go with 1/slices^2, 1/slices^4, ..."""
        table, n = [], 4
        low, high, lowest = self._region()
        while time / n > 0.5 * self._m * (high - low) ** 2 / (60 * self._h):       # long slices say nothing yet
            n *= 2
        for _ in range(8):
            try:
                row = [work(n)]
            except ArithmeticError:
                break
            for k, old in enumerate(table[-1] if table else []):
                row.append([a + (a - b) / (4 ** (k + 1) - 1) for a, b in zip(row[k], old)])
            if table:
                gap = max(abs(a - b) / max(abs(a), 1e-300) for a, b in zip(row[-1], table[-1][-1]))
                if gap < 10.0 ** -(digits + 1):
                    return [_rounded(Num(a), digits) for a in row[-1]]
            table.append(row)
            n *= 2
        if len(table) < 2 or gap > 1e-4:
            raise ArithmeticError("the sum over the paths doesn't settle down")
        return [_rounded(Num(a), int(-floats.log(gap) / floats.log(10))) for a in table[-1][-1]]

    def kernel(self, x, y, time):
        """The sum over all paths from y to x in the imaginary time ``time``: the kernel of exp(-time*H/hbar)."""
        x, y, time = float(_real(x)), float(_real(y)), float(_positive_number(time, "the time"))

        def work(n):
            _, rows, (start, end), step, lowest = self._slice(time / n, (y, x))
            A = Matrix(rows, fast=True)
            for _ in range(n - 2):
                start = _times(A, rows, start)
            return [sum(a * b for a, b in zip(start, end)) / step * floats.exp(-time * lowest / self._h)]
        return self._settled(work, time)[0]

    def _closed(self, n, beta):
        """(points, the chance of each to be on a closed path, times the partition function without the lowest V)"""
        points, rows, _, _, lowest = self._slice(beta * self._h / n)
        A = Matrix(rows, fast=True)
        while n > 2:
            A, n = A @ A, n // 2
        rows = A._floats.rows()
        return points, [sum(a * a for a in row) for row in rows], lowest

    def partition_function(self, beta):
        """The sum over all closed paths with the imaginary time hbar*beta: the sum of exp(-beta*energy) over all levels."""
        beta = float(_positive_number(beta, "beta"))

        def work(n):
            _, chances, lowest = self._closed(n, beta)
            return [sum(chances) * floats.exp(-beta * lowest)]
        return self._settled(work, beta * self._h)[0]

    def mean(self, f, beta):
        """The mean of a function of the place, at the temperature 1/beta.

        >>> round(PathIntegral(lambda x: x**2/2).mean(lambda x: x**2, 2) - 1/(2*tanh(1)), 8)
        0
        """
        beta = float(_positive_number(beta, "beta"))

        def work(n):
            points, chances, _ = self._closed(n, beta)
            values = [float(_real(f(Num(x)))) for x in points]
            size = sum(chances)
            return [1 + sum(c * v for c, v in zip(chances, values)) / size]          # 1 + ..., as the mean can be 0
        return self._settled(work, beta * self._h)[0] - 1

    def ground_energy(self):
        """The lowest energy level. After a long imaginary time only its state is left."""
        low, high, lowest = self._region()
        time = self._m * (high - low) ** 2 / (100 * self._h)

        def work(n):
            _, rows, _, _, _ = self._slice(time / n)
            A, times, size = Matrix(rows, fast=True), 1, 0.0
            old = None
            for _ in range(40):
                B = A._floats.rows()
                v = [sum(row) for row in B]                        # it does to all places what the matrix does
                w = [sum(a * b for a, b in zip(row, v)) for row in B]
                top = sum(a * b for a, b in zip(v, w)) / sum(a * a for a in v)
                value = (floats.log(top) + size) / times
                if old is not None and abs(value - old) < 1e-15:
                    break
                old = value
                A = A @ A
                scale = max(max(row) for row in A._floats.rows())
                A, size, times = A * (1 / Num(scale)), 2 * size + floats.log(scale), 2 * times
            return [1 - value * n]                          # 1 + energy*time/hbar, as the energy can be 0
        return _rounded((self._settled(work, time)[0] - 1) / Num(time) * self.hbar + Num(lowest), 9)

    def sample(self, beta, count=1, slices=64, seed=None):
        """Random closed paths at the temperature 1/beta, each a list of slices + 1 places. They fluctuate as much as the particle does.
        The places are on a fine grid.

        >>> path, = PathIntegral(lambda x: x**2/2).sample(2, slices=16, seed=1)
        >>> len(path), path[0] == path[-1]
        (17, True)
        """
        beta, slices, rng = float(_positive_number(beta, "beta")), _count_of(slices, "slices", 2), _randomness(seed)
        points, rows, _, _, _ = self._slice(beta * self._h / slices)
        power, k, A = None, slices, Matrix(rows, fast=True)
        while k:
            if k & 1:
                power = A if power is None else power @ A
            A, k = (A @ A if k > 1 else A), k >> 1
        diagonal = [row[i] for i, row in enumerate(power._floats.rows())]
        A, out = Matrix(rows, fast=True), []
        for _ in range(_count_of(count, "count", 1)):
            start = _chosen(diagonal, rng.random())
            back = [[1.0 if i == start else 0.0 for i in range(len(points))]]      # how likely each place gets back in k slices
            for _ in range(slices - 1):
                v = _times(A, rows, back[-1])
                top = max(v)
                back.append([c / top for c in v])
            here, path = start, [start]
            for k in range(slices - 1, 0, -1):
                here = _chosen([a * b for a, b in zip(rows[here], back[k])], rng.random())
                path.append(here)
            out.append([points[i] for i in path] + [points[start]])
        return out

    def action(self, path, time):
        """The action of a path x(t) from the time 0 on: the integral of ``mass*x'^2/2 - V(x)``.

        >>> PathIntegral(lambda x: x**2/2).action(sin, pi()/2)               # a real swing
        0
        """
        speed = derivative(path)
        value = integral(0, _real(time, "the time"), lambda t: self.mass * speed(t) ** 2 / 2 - self.potential(path(t)), precision=15)
        return _rounded(value, 14, 1)


def _times(A, rows, v):
    """A matrix times a list of floats."""
    return [sum([a * b for a, b in zip(row, v)]) for row in rows]


def _chosen(weights, u):
    u *= sum(weights)
    for k, w in enumerate(weights):
        u -= w
        if u <= 0 and w:
            return k
    return max(range(len(weights)), key=weights.__getitem__)
