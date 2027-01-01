"""Berry's phase: what a state remembers of the way that its energy was changed."""

from ..core.functions import arg, pi
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.vector import Vector
from ..measure_theory.integrating import _more_digits, _real, _rounded
from ..operator_theory.finite_operators import _hermitian_eigen
from ..stochastic_processes.chances import _count_of
from .states import _hermitian, _inner

__all__ = ["berry_phase", "berry_curvature"]


def _level(H, place, level):
    """(the eigenvalues, the eigenvectors) at a place, the lowest first. The level must be alone."""
    pairs = _hermitian_eigen(_hermitian(H(*place), "the energy"))[::-1]
    if level >= len(pairs):
        raise ValueError(f"there are only {len(pairs)} levels")
    size = max(abs(pairs[0][0]), abs(pairs[-1][0]))
    for k in (level - 1, level + 1):
        if 0 <= k < len(pairs) and abs(pairs[k][0] - pairs[level][0]) <= Num("1e-25") * size:
            raise ValueError("another level has the same energy there, so there is no Berry phase for it alone")
    return pairs


def berry_phase(H, path, level=0):
    """The phase that a state gets, besides that of its energy, when the energy is changed slowly around a closed path.

    Parameters
    ----------
    H : function
        Takes the parameters and gives the energy, a Hermitian matrix.
    path : function
        Takes a number from 0 to 1 and gives the parameters as a tuple, list or Vector (or one number). H must be the same at 0 and 1.
    level : int, optional
        Which state, with 0 for the one with the lowest energy.

    Returns
    -------
    Num
        The phase, above -pi and up to pi, with up to 12 digits. Whole turns of 2*pi have no meaning.

    Raises
    ------
    ValueError
        If the path isn't closed, or another level has the same energy somewhere on it.
    ArithmeticError
        If the phase doesn't settle down.

    See Also
    --------
    berry_curvature : The same for each small piece of area.
    QuantumState.evolve : The motion for any speed.

    Notes
    -----
    It is the integral of ``i*<n|dn>`` around the path. For a spin in a magnetic field it's m times the solid angle that the field goes
    around, with a minus sign, whatever the speed. If the path has corners, fewer digits come out.

    Examples
    --------
    A field that goes around a circle at 60 degrees from the axis encloses the solid angle pi:

    >>> x, y, z = pauli_matrices()
    >>> H = lambda a, b, c: a*x + b*y + c*z
    >>> circle = lambda t: (sin(pi()/3)*cos(2*pi()*t), sin(pi()/3)*sin(2*pi()*t), cos(pi()/3))
    >>> round(berry_phase(H, circle) / pi(), 11), round(berry_phase(H, circle, level=1) / pi(), 11)
    (0.5, -0.5)
    """
    level = _count_of(level, "level")

    def at(t):
        place = path(t)
        return _level(H, list(place) if isinstance(place, (tuple, list, Vector)) else [place], level)
    states = {}

    def state(k, n):                                       # at k/n
        while k % 2 == 0 and n > 1:
            k, n = k // 2, n // 2
        if (k, n) not in states:
            states[k, n] = at(Num(k) / n)[level][1]
        return states[k, n]
    first, last = (_hermitian(H(*(p if isinstance(p, (tuple, list, Vector)) else [p])), "the energy") for p in (path(Num(0)), path(Num(1))))
    if max(abs(c) for r in (first - last).entries for c in r) > Num("1e-25") * max(abs(c) for r in first.entries for c in r):
        raise ValueError("the path isn't closed: the energy at its end isn't that at its start")
    table, n = [], 8
    while n <= 1024:
        around = [state(k, n) if k else state(0, 1) for k in range(n)]
        total = Num(0)
        for k in range(n):
            step = _inner(around[k], around[(k + 1) % n])
            if abs(step) < Num("0.5"):                     # the steps are too long
                total = None
                break
            total -= arg(step)
        if total is not None:
            if table:                                      # the same turn as before
                total += 2 * pi() * round((table[-1][0] - total) / (2 * pi()))
            row = [total]
            for k, old in enumerate(table[-1] if table else []):
                row.append(row[k] + (row[k] - old) / (4 ** (k + 1) - 1))
            if table and abs(row[-1] - table[-1][-1]) < Num("1e-13"):
                return _turned(row[-1], 12)
            table.append(row)
        n *= 2
    gap = abs(table[-1][-1] - table[-2][-1]) if len(table) > 1 else Num(1)
    if gap > Num("1e-4"):
        raise ArithmeticError("the phase doesn't settle down. Does the path jump, or come too close to where two levels meet?")
    return _turned(table[-1][-1], len(str(int(1 / gap))) - 1)


def _turned(x, digits):
    x = x - 2 * pi() * round(x / (2 * pi()))
    x = _rounded(x, digits, 1)
    return x + _rounded(2 * pi(), digits, 1) if x <= -pi() + Num(10) ** (1 - digits) else x


@_more_digits
def berry_curvature(H, place, level=0, plane=(0, 1)):
    """Berry's curvature: the phase around a small loop, for each unit of its area.

    Parameters
    ----------
    H : function
        Takes the parameters and gives the energy, a Hermitian matrix.
    place : number list
        The parameters where to look, two or more.
    level : int, optional
        Which state, with 0 for the lowest energy.
    plane : (int, int), optional
        The two parameters that change around the loop, from the first to the second.

    Returns
    -------
    Num
        The curvature, with about 30 digits if H has all of them.

    Raises
    ------
    ValueError
        If another level has the same energy there.

    See Also
    --------
    berry_phase : Its integral over the area inside of a path.

    Examples
    --------
    Where two levels meet there is a monopole, whose field falls with the square of the distance:

    >>> x, y, z = pauli_matrices()
    >>> round(berry_curvature(lambda a, b, c: a*x + b*y + c*z, (0, 0, 2)), 25)
    0.125
    """
    place, level = [_real(c, "a parameter") for c in place], _count_of(level, "level")
    i, j = plane
    if i == j or not all(0 <= k < len(place) for k in (i, j)):
        raise ValueError("plane must be the numbers of two different parameters")
    pairs, h = _level(H, place, level), Num(10) ** -(Num.precision // 7)

    def slope(k):
        """The change of H along a parameter, with an error of h^6."""
        total = None
        for step, c in ((1, Num(3) / 4), (2, -Num(3) / 20), (3, Num(1) / 60)):
            up, down = (Matrix(H(*[x + s * step * h if n == k else x for n, x in enumerate(place)])) for s in (1, -1))
            part = (up - down) * (c / h)
            total = part if total is None else total + part
        return total
    A, B = slope(i), slope(j)
    energy, x = pairs[level]
    a, b, total = A @ x, B @ x, Num(0)
    for k, (e, y) in enumerate(pairs):
        if k != level:
            total += (_inner(a, y) * _inner(y, b)).imag / (energy - e) ** 2
    return _rounded(-2 * total, 30)
