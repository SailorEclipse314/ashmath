"""Finite difference schemes: are they stable, and which equation do they really solve?"""

from collections import namedtuple

from ..core.float_functions import pi as PI
from ..core.functions import exp, ln
from ..core.num import I, Num
from ..core.vector import Vector
from ..numerical_algebra.sparse import SparseMatrix
from .numbers import _count, _real

__all__ = ["DifferenceScheme", "grid_convergence"]

GridConvergence = namedtuple("GridConvergence", "order limit error")


class DifferenceScheme:
    """A rule for a step in time on an even grid, such as new[j] = r*old[j-1] + (1 - 2r)*old[j] + r*old[j+1].

    Parameters
    ----------
    old : dict
        The factors on the old values: {-1: r, 0: 1 - 2*r, 1: r} for the rule above.
    new : dict, optional
        The factors on the new values, if the rule has several of them. Such a scheme is implicit. Without it, there is only new[j].

    Raises
    ------
    ValueError
        If the places aren't whole numbers, or there is nothing.

    See Also
    --------
    DifferenceScheme.heat, DifferenceScheme.advection : The usual ones.
    difference_weights : Factors for derivatives.
    solve_pde, FiniteElements : Solve equations without choosing a scheme.

    Notes
    -----
    A wave exp(i*a*j) gets multiplied by a number in each step, its `growth`. The scheme is stable if that is never larger than 1 (von Neumann). If not, small errors grow without end.

    `effective` tells which equation the scheme really solves.

    Examples
    --------
    Heat with r = (time step)*(conductivity)/(cell size)**2 is stable up to r = 1/2:

    >>> [DifferenceScheme.heat(r).is_stable() for r in (0.5, 0.51)]
    [True, False]
    >>> DifferenceScheme.stable_up_to(DifferenceScheme.heat)
    0.5
    >>> DifferenceScheme.heat(10, "implicit").is_stable()
    True
    """

    def __init__(self, old, new=None):
        self.old, self.new = self._read(old, "old"), self._read({0: 1} if new is None else new, "new")

    @staticmethod
    def _read(factors, what):
        if not isinstance(factors, dict) or any(isinstance(k, bool) or not isinstance(k, int) for k in factors):
            raise ValueError(f"{what} must be a dict {{place: factor}}, with whole numbers as places")
        out = {k: Num(v) for k, v in sorted(factors.items()) if Num(v) != 0}
        if not out:
            raise ValueError(f"{what} has no factors")
        return out

    @classmethod
    def heat(cls, r, kind="explicit"):
        """The heat equation u_t = a*u_xx, where r = a*(time step)/(cell size)**2. kind is "explicit", "implicit" or "crank-nicolson", the average of both.

        >>> DifferenceScheme.heat("0.25")
        <scheme new[j] = 0.25*old[j-1] + 0.5*old[j] + 0.25*old[j+1]>
        """
        r = Num(r)
        share = {"explicit": Num(0), "implicit": Num(1), "crank-nicolson": Num(1) / 2}.get(kind)
        if share is None:
            raise ValueError('kind must be "explicit", "implicit" or "crank-nicolson"')
        a, b = r * (1 - share), r * share
        return cls({-1: a, 0: 1 - 2 * a, 1: a}, {-1: -b, 0: 1 + 2 * b, 1: -b})

    @classmethod
    def advection(cls, c, kind="upwind"):
        """The equation u_t = -v*u_x, where c = v*(time step)/(cell size). kind is "upwind", "central", "lax-friedrichs", "lax-wendroff" or "implicit".

        >>> [DifferenceScheme.advection("0.8", kind).is_stable() for kind in ("upwind", "central", "lax-friedrichs", "lax-wendroff", "implicit")]
        [True, False, True, True, True]
        """
        c = Num(c)
        if kind == "upwind":
            return cls({-1: c, 0: 1 - c} if c >= 0 else {0: 1 + c, 1: -c})
        if kind == "central":
            return cls({-1: c / 2, 0: 1, 1: -c / 2})
        if kind == "lax-friedrichs":
            return cls({-1: (1 + c) / 2, 1: (1 - c) / 2})
        if kind == "lax-wendroff":
            return cls({-1: c * (1 + c) / 2, 0: 1 - c * c, 1: -c * (1 - c) / 2})
        if kind == "implicit":
            return cls({0: 1}, {-1: -c / 2, 0: 1, 1: c / 2})
        raise ValueError('kind must be "upwind", "central", "lax-friedrichs", "lax-wendroff" or "implicit"')

    @staticmethod
    def _text(factors, name):
        out = ""
        for k, v in factors.items():
            place = f"{name}[j{k:+d}]" if k else f"{name}[j]"
            size, minus = (abs(v), v < 0) if v.is_real() else (v, False)
            text = place if size == 1 else f"{size:.6}*{place}" if size.is_real() else f"({size:.6})*{place}"
            out += (" - " if minus else " + ") + text if out else ("-" if minus else "") + text
        return out

    def __repr__(self):
        return f"<scheme {self._text(self.new, 'new')} = {self._text(self.old, 'old')}>"

    def growth(self, angle):
        """What a wave exp(i*angle*j) gets multiplied by in one step. The angle is 2*pi*(cell size)/(wavelength), so pi is the shortest wave that the grid can hold.

        >>> DifferenceScheme.heat(1).growth(pi())
        -3
        """
        angle = Num(angle)
        top, bottom = [sum((v * exp(I * angle * k) for k, v in f.items()), Num(0)) for f in (self.old, self.new)]
        if abs(bottom) < Num(10) ** (5 - Num.precision):
            raise ZeroDivisionError("the new values aren't determined for this wave")
        out = top / bottom
        return out.real if abs(out.imag) < abs(out) * Num(10) ** (5 - Num.precision) else out

    def largest_growth(self):
        """(growth, angle): the largest size of the growth, from many angles, with 12 digits.

        >>> g, angle = DifferenceScheme.advection(0.5, "central").largest_growth()
        >>> round(g, 6), round(angle/pi(), 4)              # sqrt(1 + 0.5**2)
        (1.118034, 0.5)
        """
        from ..core.float_functions import complex_exp as turn
        old, new = [[(k, complex(v)) for k, v in f.items()] for f in (self.old, self.new)]

        def size(a):
            bottom = abs(sum(v * turn(1j * a * k) for k, v in new))
            return abs(sum(v * turn(1j * a * k) for k, v in old)) / bottom if bottom > 1e-14 else float("inf")
        real = all(v.is_real() for f in (self.old, self.new) for v in f.values())
        n = 1024
        angles = [PI * k / n for k in range(0 if real else -n, n + 1)]
        best = max(angles, key=size)
        low, high = max(best - PI / n, angles[0]), min(best + PI / n, PI)
        for _ in range(60):
            p, q = low + (high - low) * 0.382, low + (high - low) * 0.618
            low, high = (p, high) if size(p) < size(q) else (low, q)
        best = max((best, (low + high) / 2), key=lambda a: (round(size(a), 13), -abs(a)))
        if size(best) == float("inf"):
            raise ZeroDivisionError("the new values aren't determined for some waves")
        return Num(f"{size(best):.12g}"), Num(f"{best:.8g}")

    def is_stable(self):
        """Is the growth of every wave at most 1? This is von Neumann's condition. A growth above 1 by less than 1e-10 isn't seen."""
        return self.largest_growth()[0] <= 1 + Num("1e-10")

    @staticmethod
    def stable_up_to(make, most=10):
        """The largest number r up to `most` for which make(r) is stable, if smaller ones are stable too. It has 9 digits, and is 0 if already most/10000 isn't stable.

        >>> DifferenceScheme.stable_up_to(lambda c: DifferenceScheme.advection(c, "lax-wendroff"))
        1
        """
        most = _real(most, "most")
        good, bad = 0.0, most
        stable = lambda r: make(Num(f"{r:.17g}")).is_stable()
        if stable(most):
            return Num(most)
        if not stable(most * 1e-4):
            return Num(0)
        # the first of some places where it isn't stable
        for k in range(1, 65):
            if not stable(most * k / 64):
                good, bad = most * (k - 1) / 64, most * k / 64
                break
        for _ in range(45):
            middle = (good + bad) / 2
            good, bad = (middle, bad) if stable(middle) else (good, middle)
        return Num(f"{good:.9g}")

    def effective(self, count=4):
        """The equation that the scheme really solves: numbers [c0, c1, c2, ...] so that a step does the same as u_t = c0*u + c1*u_x + c2*u_xx + ... during a time of 1, on a grid with
        cells of size 1.

        For a grid with cells of size h and steps of k, the factor of the n-th derivative is c_n*h**n/k. What isn't in your equation is the error.

        >>> DifferenceScheme.advection("0.5").effective(3)       # upwind: it moves by 0.5, and smears like heat
        [0, -0.5, 0.125, 0]
        """
        count = _count(count, "count", 0)
        old = Num.precision
        Num.precision = old + 10
        try:
            top, bottom = [self._series(f, count) for f in (self.old, self.new)]
            if abs(bottom[0]) < Num(10) ** -old or abs(top[0]) < Num(10) ** -old:
                raise ValueError("this scheme has no effective equation, since even waves get multiplied by 0 or aren't determined")
            out = [a - b for a, b in zip(self._log(top), self._log(bottom))]
            tiny = Num(10) ** -(old + 3)
        finally:
            Num.precision = old
        return [Num(0) if abs(v) < tiny else v + 0 for v in out]

    @staticmethod
    def _series(factors, count):
        """The sum of v*exp(k*z) as a power series in z, which stands for d/dx."""
        out, down = [], Num(1)
        for n in range(count + 1):
            down = down * n if n else down
            out.append(sum((v * Num(k) ** n for k, v in factors.items()), Num(0)) / down)
        return out

    @staticmethod
    def _log(a):
        """The logarithm of a power series."""
        out = [ln(a[0]) if a[0] != 1 else Num(0)]
        for n in range(1, len(a)):
            out.append((a[n] - sum((k * out[k] * a[n - k] for k in range(1, n)), Num(0)) / n) / a[0])
        return out

    def run(self, values, steps=1, ends="periodic"):
        """The values after some steps, with floats. ends is "periodic", or a number: the value of everything beyond both ends.

        >>> DifferenceScheme.heat("0.25").run([0, 0, 1, 0, 0], ends=0)
        Vector(0, 0.25, 0.5, 0.25, 0)
        """
        steps, n = _count(steps, "steps", 0), len(values)
        x = [_real(v, "a value") for v in values]
        around = isinstance(ends, str)
        if around and ends != "periodic":
            raise ValueError('ends must be "periodic" or a number')
        beyond = 0.0 if around else _real(ends, "ends")
        if any(not v.is_real() for f in (self.old, self.new) for v in f.values()):
            raise ValueError("run needs real factors")
        old, new = [[(k, float(v)) for k, v in f.items()] for f in (self.old, self.new)]

        def at(j):
            return x[j % n] if around else x[j] if 0 <= j < n else beyond
        plain, solve = len(new) == 1, None
        shift, factor = new[0]
        if not plain or shift:
            rows, more = [(i, (i + k) % n, v) for i in range(n) for k, v in new if around or 0 <= i + k < n], \
                [beyond * sum(v for k, v in new if not around and not 0 <= i + k < n) for i in range(n)]
            solve = SparseMatrix(rows, n, fast=True).lu()._solve
        for _ in range(steps):
            b = [sum([v * at(i + k) for k, v in old]) for i in range(n)]
            x = [v / factor for v in b] if solve is None else solve([p - q for p, q in zip(b, more)])
        return Vector([Num(f"{v:.15g}") for v in x])


def grid_convergence(values, ratio=2):
    """How fast results get better on finer grids, and where they are going.

    Parameters
    ----------
    values : list
        The same quantity from at least 3 grids, the roughest first.
    ratio : number, optional
        How many times smaller the cells are from one grid to the next.

    Returns
    -------
    GridConvergence
        A named tuple. order is p if the error falls like (cell size)**p, limit is the value for infinitely small cells (Richardson), and error is about how far the last value is from it.

    Raises
    ------
    ValueError
        If there are fewer than 3 values, or they don't come closer to anything.

    See Also
    --------
    FiniteElements.solve : Estimates its own error.
    DifferenceScheme.effective : The error of a scheme as a formula.

    Notes
    -----
    It uses the last 3 values. If the order isn't about what the method should have, the grids are still too rough, or something is wrong.

    Examples
    --------
    Sums that come closer to the integral of exp from 0 to 1:

    >>> sums = [sum(exp((k + Num(1)/2)/n) for k in range(n))/n for n in (10, 20, 40)]
    >>> c = grid_convergence(sums)
    >>> round(c.order, 3), round(c.limit, 7), round(exp(1) - 1, 7)
    (2, 1.7182818, 1.7182818)
    """
    values, ratio = [Num(v) for v in values], Num(ratio)
    if len(values) < 3:
        raise ValueError("this needs the values from at least 3 grids")
    if not (ratio.is_real() and ratio > 1):
        raise ValueError("ratio must be above 1")
    a, b, c = values[-3:]
    first, second = b - a, c - b
    if second == 0:
        raise ValueError("the last two values are the same, so nothing can be seen")
    quotient = first / second
    if not quotient.is_real() or quotient <= 1:
        raise ValueError("these values don't come closer to a limit in an even way")
    limit = c + second / (quotient - 1)
    return GridConvergence(ln(quotient) / ln(ratio), limit, abs(limit - c))
