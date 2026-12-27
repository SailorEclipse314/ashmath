"""How angular momenta add in quantum mechanics: Clebsch-Gordan coefficients, Wigner's symbols, and rotations of any spin.

A spin is stored as two times itself, so that it is a whole number. All sums are exact, and only the last step takes a root.
"""

from functools import lru_cache

from ..core.functions import cos, exp, sin, sqrt
from ..core.matrix import Matrix
from ..core.num import I, Num
from ..core.polynomial import _Q
from ..linear_algebra.row_reduction import _guarded
from ..number_theory.combinatorics import factorial

__all__ = ["clebsch_gordan", "wigner_3j", "wigner_6j", "wigner_9j", "wigner_d_matrix", "spin_matrices"]


def _twice(*spins):
    out = []
    for j in spins:
        if isinstance(j, str) and "/" in j:
            top, bottom = j.split("/")
            j = Num(top) / Num(bottom)
        j = Num(j) * 2
        if not j.is_integer():
            raise ValueError(f"{j / 2} isn't a whole number or half of one")
        out.append(int(j))
    return out


def _spins(*spins):
    out = _twice(*spins)
    if any(j < 0 for j in out):
        raise ValueError("a spin can't be negative")
    return out


def _fits(a, b, c):
    """Can the spins a/2 and b/2 make c/2?"""
    return abs(a - b) <= c <= a + b and (a + b + c) % 2 == 0


def _root(sign, square):
    """sign * the square root of a fraction."""
    top, bottom = Num(square.p), Num(square.q)
    old = Num.precision
    Num.precision = old + 10
    try:
        x = sqrt(top / bottom) if square.q != 1 else sqrt(top)
    finally:
        Num.precision = old
    return sign * x + 0


@lru_cache(maxsize=4096)
def _coupling(a, b, c, x, y):
    """(sign, square) of the Clebsch-Gordan coefficient, by Racah's formula."""
    z = x + y
    if not _fits(a, b, c) or abs(x) > a or abs(y) > b or abs(z) > c or (a - x) % 2 or (b - y) % 2:
        return 0, _Q(0)
    f = factorial
    total = _Q(0)
    first = max(0, (b - c - x) // 2, (a - c + y) // 2)
    last = min((a + b - c) // 2, (a - x) // 2, (b + y) // 2)
    for k in range(first, last + 1):
        bottom = f(k) * f((a + b - c) // 2 - k) * f((a - x) // 2 - k) * f((b + y) // 2 - k) * f((c - b + x) // 2 + k) * f((c - a - y) // 2 + k)
        total = total + _Q((-1) ** k, bottom)
    square = _Q((c + 1) * f((c + a - b) // 2) * f((c - a + b) // 2) * f((a + b - c) // 2), f((a + b + c) // 2 + 1)) * (
        f((c + z) // 2) * f((c - z) // 2) * f((a - x) // 2) * f((a + x) // 2) * f((b - y) // 2) * f((b + y) // 2))
    square = _Q.of(square * total * total)
    return (total.p > 0) - (total.p < 0), square


def clebsch_gordan(j1, j2, j, m1, m2, m):
    """A Clebsch-Gordan coefficient: how much of the state j, m of two particles together is the state where they have m1 and m2.

    Parameters
    ----------
    j1, j2 : number or str
        The spins of the two particles: 0, 1/2, 1, ..., where 1/2 can be written 0.5 or "1/2".
    j : number or str
        Their spin together, from ``|j1 - j2|`` to j1 + j2.
    m1, m2, m : number or str
        The parts of these spins along z.

    Returns
    -------
    Num
        The coefficient, a real number. It is 0 if m isn't m1 + m2 or if one of the numbers is too large.

    Raises
    ------
    ValueError
        If a number isn't a whole number or half of one, or a spin is negative.

    See Also
    --------
    wigner_3j : The same with more symmetry.
    GroupRepresentation.parts : The same for finite groups.
    LieRepresentation.parts : For other Lie algebras.

    Notes
    -----
    The signs are those of Condon and Shortley, as in most books and tables.

    Examples
    --------
    Two spins of 1/2 have the spin 1 or 0 together, and for m = 0 those are (up down + down up) and (up down - down up), both divided by the root of 2:

    >>> half = "1/2"
    >>> clebsch_gordan(half, half, 1, half, "-1/2", 0), clebsch_gordan(half, half, 0, "-1/2", half, 0)
    (Num('0.70710678118654752440084436210484903928483593768847'), Num('-0.70710678118654752440084436210484903928483593768847'))
    >>> clebsch_gordan(2, 1, 3, 2, 1, 3)
    Num('1')
    """
    a, b, c = _spins(j1, j2, j)
    x, y, z = _twice(m1, m2, m)
    return Num(0) if x + y != z else _root(*_coupling(a, b, c, x, y))


def wigner_3j(j1, j2, j3, m1, m2, m3):
    """Wigner's 3j symbol, a Clebsch-Gordan coefficient with the same rules for all three spins.

    Parameters
    ----------
    j1, j2, j3 : number or str
        Three spins: 0, 1/2, 1, ...
    m1, m2, m3 : number or str
        Their parts along z.

    Returns
    -------
    Num
        The symbol. It is 0 if m1 + m2 + m3 isn't 0, or if the spins can't make a triangle.

    Raises
    ------
    ValueError
        If a number isn't a whole number or half of one, or a spin is negative.

    See Also
    --------
    clebsch_gordan : How they belong together: it is (-1)^(j1 - j2 + m) sqrt(2 j + 1) times the symbol for -m.
    spherharm : The integral of three of these is made of two 3j symbols.

    Examples
    --------
    >>> wigner_3j(2, 2, 0, 1, -1, 0)**2
    Num('0.2')
    >>> wigner_3j(1, 1, 1, 0, 0, 0)
    Num('0')
    """
    a, b, c = _spins(j1, j2, j3)
    x, y, z = _twice(m1, m2, m3)
    if x + y + z:
        return Num(0)
    sign, square = _coupling(a, b, c, x, y)
    if not sign:
        return Num(0)
    return _root(sign * (-1) ** ((a - b - z) // 2), square / _Q(c + 1))


def _triangle(a, b, c):
    f = factorial
    return _Q(f((a + b - c) // 2) * f((a - b + c) // 2) * f((b + c - a) // 2), f((a + b + c) // 2 + 1))


@lru_cache(maxsize=4096)
def _recoupling(a, b, c, d, e, g):
    """(sum, product of the triangles) for the 6j symbol, which is sum * sqrt(product)."""
    sides = [(a, b, c), (a, e, g), (d, b, g), (d, e, c)]
    if not all(_fits(*s) for s in sides):
        return _Q(0), _Q(0)
    f, total = factorial, _Q(0)
    low = [sum(s) // 2 for s in sides]
    high = [(a + b + d + e) // 2, (b + c + e + g) // 2, (c + a + g + d) // 2]
    for k in range(max(low), min(high) + 1):
        bottom = 1
        for s in low:
            bottom *= f(k - s)
        for s in high:
            bottom *= f(s - k)
        total = total + _Q((-1) ** k * f(k + 1), bottom)
    square = _Q(1)
    for s in sides:
        square = square * _triangle(*s)
    return total, square


def wigner_6j(j1, j2, j3, j4, j5, j6):
    """Wigner's 6j symbol, for the two orders in which you can add three spins.

    Parameters
    ----------
    j1, j2, j3 : number or str
        The first row of spins: 0, 1/2, 1, ...
    j4, j5, j6 : number or str
        The second row.

    Returns
    -------
    Num
        The symbol. It is 0 if the spins don't fit.

    Raises
    ------
    ValueError
        If a number isn't a whole number or half of one, or is negative.

    See Also
    --------
    wigner_9j : The same for four spins.
    clebsch_gordan : Two spins.

    Notes
    -----
    You can swap columns, or swap up and down in two columns, without changing it.

    Examples
    --------
    >>> wigner_6j(1, 1, 1, 1, 1, 1)**2 * 36
    Num('1')
    >>> wigner_6j(1, 2, 3, 2, 1, 2) == wigner_6j(2, 1, 3, 1, 2, 2)
    True
    """
    total, square = _recoupling(*_spins(j1, j2, j3, j4, j5, j6))
    return _root((total.p > 0) - (total.p < 0), _Q.of(square * total * total))


def wigner_9j(j1, j2, j3, j4, j5, j6, j7, j8, j9):
    """Wigner's 9j symbol, for the two ways to add four spins in pairs, like LS and jj coupling in atoms.

    Parameters
    ----------
    j1, j2, j3, j4, j5, j6, j7, j8, j9 : number or str
        The three rows of spins: 0, 1/2, 1, ...

    Returns
    -------
    Num
        The symbol. It is 0 if the spins in a row or column don't fit.

    Raises
    ------
    ValueError
        If a number isn't a whole number or half of one, or is negative.

    See Also
    --------
    wigner_6j : What it is made of.

    Examples
    --------
    >>> half = "1/2"
    >>> wigner_9j(half, half, 1, half, half, 1, 1, 1, 2)
    Num('0.11111111111111111111111111111111111111111111111111')
    """
    a, b, c, d, e, f, g, h, i = _spins(j1, j2, j3, j4, j5, j6, j7, j8, j9)
    if not all(_fits(*s) for s in ((a, b, c), (d, e, f), (g, h, i), (a, d, g), (b, e, h), (c, f, i))):
        return Num(0)
    # each product of three 6j symbols has the same six triangles, and those with k twice. So only the sum isn't under the root
    total = _Q(0)
    for k in range(max(abs(a - i), abs(d - h), abs(b - f)), min(a + i, d + h, b + f) + 1):
        parts = [_recoupling(a, b, c, f, i, k), _recoupling(d, e, f, b, k, h), _recoupling(g, h, i, k, a, d)]
        if all(s.p for _, s in parts):
            term = _Q((-1) ** k * (k + 1))
            for s, _ in parts:
                term = term * s
            for s in ((a, i, k), (d, h, k), (b, f, k)):
                term = term * _triangle(*s)
            total = total + term
    square = _Q(1)
    for s in ((a, b, c), (d, e, f), (g, h, i), (a, d, g), (b, e, h), (c, f, i)):
        square = square * _triangle(*s)
    total = _Q.of(total)
    return _root((total.p > 0) - (total.p < 0), _Q.of(square * total * total))


def wigner_d_matrix(j, alpha, beta=None, gamma=0):
    """The matrix of a rotation for a spin j.

    Parameters
    ----------
    j : number or str
        The spin: 0, 1/2, 1, ...
    alpha, beta, gamma : number
        The rotation, as angles around z, then y, then z: exp(-i alpha Jz) exp(-i beta Jy) exp(-i gamma Jz). With only one angle it is beta, a turn
        around y.

    Returns
    -------
    Matrix
        A unitary matrix with 2 j + 1 rows, for m = j, j - 1, ..., -j. With only beta it is real, Wigner's small d.

    Raises
    ------
    ValueError
        If j isn't a whole number or half of one, or is negative.

    See Also
    --------
    spin_matrices : The matrices of Jx, Jy and Jz.
    rotation_from_su2 : For j = 1/2, the rotation in space.
    spherharm : The entries in the middle column, up to a factor.

    Examples
    --------
    For j = 1 the entry in the middle is the cosine of the angle:

    >>> wigner_d_matrix(1, 1)[1, 1] == cos(1)
    True
    >>> wigner_d_matrix("1/2", 2*pi()) == -Matrix.identity(2)
    True
    """
    n, = _spins(j)
    small = beta is None

    @_guarded()
    def work():
        a, b, c = (Num(0), Num(alpha), Num(0)) if small else (Num(alpha), Num(beta), Num(gamma))
        up, down = cos(b / 2), sin(b / 2)
        rows = []
        for r in range(n + 1):                               # m = (n - 2 r)/2
            row = []
            for s in range(n + 1):
                total = Num(0)
                for k in range(max(0, r - s), min(n - s, r) + 1):
                    bottom = factorial(n - s - k) * factorial(k) * factorial(s - r + k) * factorial(r - k)
                    total += (-1) ** ((s - r + k) % 2) * up ** (n - s + r - 2 * k) * down ** (s - r + 2 * k) / bottom
                size = sqrt(Num(factorial(r) * factorial(n - r) * factorial(s) * factorial(n - s)))
                row.append(total * size)
            rows.append(row)
        if small:
            return Matrix(rows)
        half = [Num(n - 2 * r) / 2 for r in range(n + 1)]
        return Matrix([[exp(-I * half[r] * a) * x * exp(-I * half[s] * c) for s, x in enumerate(row)] for r, row in enumerate(rows)])
    return work()


def spin_matrices(j):
    """The matrices of the three parts of an angular momentum.

    Parameters
    ----------
    j : number or str
        The spin: 0, 1/2, 1, ...

    Returns
    -------
    list of Matrix
        Jx, Jy and Jz with 2 j + 1 rows, for m = j, j - 1, ..., -j, in units of the reduced Planck constant.

    Raises
    ------
    ValueError
        If j isn't a whole number or half of one, or is negative.

    See Also
    --------
    pauli_matrices : Two times these, for j = 1/2.
    wigner_d_matrix : The rotations they make.
    highest_weight_representation : Representations of all simple Lie algebras.

    Examples
    --------
    >>> x, y, z = spin_matrices("3/2")
    >>> z
    Matrix([[1.5,   0,    0,    0],
            [  0, 0.5,    0,    0],
            [  0,   0, -0.5,    0],
            [  0,   0,    0, -1.5]])
    >>> (x @ x + y @ y + z @ z)[0, 0]                     # j (j + 1)
    Num('3.75')
    """
    n, = _spins(j)

    @_guarded()
    def work():
        size = n + 1
        up = [[sqrt(Num((r + 1) * (n - r))) if s == r + 1 else Num(0) for s in range(size)] for r in range(size)]
        x = Matrix([[(up[r][s] + up[s][r]) / 2 for s in range(size)] for r in range(size)])
        y = Matrix([[(up[r][s] - up[s][r]) * -I / 2 for s in range(size)] for r in range(size)])
        return [x, y, Matrix.diagonal([Num(n - 2 * r) / 2 for r in range(size)])]
    return work()
