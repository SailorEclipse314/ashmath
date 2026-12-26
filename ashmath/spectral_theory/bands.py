"""Spectra with bands and gaps, and numbers that belong to a whole spectrum: heat traces and determinants."""

from ..core.functions import exp, pi
from ..core.matrix import Matrix
from ..core.num import I, Num
from ..core.vector import Vector
from ..differential_equations.ode import solve_ode
from ..functional_analysis.spaces import _value
from ..linear_algebra.schur import _schur_rows
from ..measure_theory.integrating import _as_set, _ends, _real, _rounded
from ..operator_theory.differential_operators import SturmLiouvilleOperator

__all__ = ["band_spectrum", "hill_discriminant", "hill_bands", "heat_trace", "functional_determinant"]


def _floquet(a, b, angle):
    """The matrix of one period, if a step of one period multiplies with exp(i*angle)."""
    n = len(b)
    rows = [[Num(0)] * n for _ in range(n)]
    for k in range(n):
        rows[k][k] += b[k]
        turn = exp(I * angle) if k == n - 1 else Num(1)
        rows[k][(k + 1) % n] += a[k] * turn
        rows[(k + 1) % n][k] += a[k] * turn.conjugate()
    return Matrix(rows)


def _ordered(A):
    T = _schur_rows([list(r) for r in A.entries])[1]
    return sorted(T[k][k].real for k in range(len(T)))


def band_spectrum(b, a=1):
    """The spectrum of a periodic chain: (J u)_n = a_n*u_(n+1) + b_n*u_n + a_(n-1)*u_(n-1) for all whole numbers n.

    Parameters
    ----------
    b : list
        The numbers b_n of one period.
    a : number or list, optional
        The numbers a_n of one period, or one number for all.

    Returns
    -------
    list of (Num, Num)
        The start and end of each band, from low to high. There are as many as numbers in a period, and there can be gaps between them.

    See Also
    --------
    hill_bands : The same for a differential operator.
    RotationAlgebra.bands : Hofstadter's butterfly.
    laurent_operator : Period 1.

    Notes
    -----
    The spectrum is where the discriminant, the trace of the transfer matrix of one period, is from -2 to 2 (Floquet's theorem). The
    ends of the bands are the eigenvalues of one period with u the same, or the opposite, after it.

    Examples
    --------
    >>> band_spectrum([0])
    [(Num('-2'), Num('2'))]
    >>> band_spectrum([1.5, -1.5])                         # a gap from -1.5 to 1.5
    [(Num('-2.5'), Num('-1.5')), (Num('1.5'), Num('2.5'))]
    """
    b = [_real(x, "a number of b") for x in b]
    a = [_real(x, "a number of a") for x in a] if isinstance(a, (list, tuple)) else [_real(a, "a")] * len(b)
    if not b or len(a) != len(b):
        raise ValueError("a and b must have the same period")
    old = Num.precision
    Num.precision = old + 10
    try:
        first, second = _ordered(_floquet(a, b, Num(0))), _ordered(_floquet(a, b, pi()))
    finally:
        Num.precision = old
    size = max(abs(x) for x in first + second)
    return [tuple(sorted((_rounded(x, old - 5, size), _rounded(y, old - 5, size)))) for x, y in zip(first, second)]


def hill_discriminant(q, period, energy):
    """Hill's discriminant of -u'' + q*u for a periodic q.

    Parameters
    ----------
    q : function
        The potential, with q(x + period) = q(x).
    period : number
        The period.
    energy : number
        The value to look at.

    Returns
    -------
    Num
        The trace of the matrix that takes (u, u') over one period, for solutions of -u'' + q*u = energy*u. The energy is in the
        spectrum on the whole line exactly if this is from -2 to 2.

    See Also
    --------
    hill_bands : Where that is.
    band_spectrum : For chains.

    Examples
    --------
    >>> hill_discriminant(lambda x: 0, pi(), 4)            # 2*cos(pi*sqrt(energy))
    Num('2')
    """
    period, energy = _real(period, "the period"), Num(energy)
    one, two = (solve_ode(lambda x, u, v: Vector(v, (_value(q, x) - energy) * u), 0, start) for start in ([1, 0], [0, 1]))
    return _rounded(one(period)[0] + two(period)[1], 13, 1)


def hill_bands(q, period, count=3):
    """The first bands of the spectrum of -u'' + q*u on the line, for a periodic q: Bloch's bands.

    Parameters
    ----------
    q : function
        The potential, smooth, with q(x + period) = q(x).
    period : number
        The period.
    count : int, optional
        How many bands.

    Returns
    -------
    list of (Num, Num)
        The start and end of each band.

    See Also
    --------
    band_spectrum : For chains.
    hill_discriminant : Between -2 and 2 in the bands.

    Examples
    --------
    Mathieu's equation, with gaps that get small very fast:

    >>> hill_bands(lambda x: 2*cos(2*x), pi(), 2)
    [(Num('-0.455138604107414'), Num('-0.110248816992095')), (Num('1.85910807251436'), Num('3.91702477299847'))]
    """
    period = _real(period, "the period")
    ends = []
    for kind in (True, "anti"):
        L = SturmLiouvilleOperator(q=q, on=(Num(0), period), periodic=kind)
        ends.append(L.eigenvalues(count))
    return [tuple(sorted(pair)) for pair in zip(*ends)]


def heat_trace(operator, t):
    """The trace of exp(-t*A): the sum of exp(-t*eigenvalue).

    Parameters
    ----------
    operator : SturmLiouvilleOperator, SchrodingerOperator, Matrix or list
        Something with eigenvalues(count) that go up, a Hermitian matrix, or the eigenvalues themselves.
    t : number
        The time, above 0. For differential operators it can't be very small, as that takes many eigenvalues.

    Returns
    -------
    Num
        The trace. In physics it's the partition function at temperature 1/t. For small t it says how many eigenvalues
        there are, by Weyl's law.

    See Also
    --------
    SturmLiouvilleOperator.weyl_count : Counts eigenvalues roughly.
    jtheta : The trace for a circle.

    Examples
    --------
    >>> heat_trace(SturmLiouvilleOperator(on=(0, pi())), 1)      # exp(-1) + exp(-4) + exp(-9) + ...
    Num('0.3863186024133')
    """
    t = _real(t, "t")
    if t <= 0:
        raise ValueError("t must be above 0")
    if isinstance(operator, Matrix):
        return sum((exp(-t * v) for v in _ordered(operator)), Num(0))
    if isinstance(operator, (list, tuple)):
        return sum((exp(-t * Num(v)) for v in operator), Num(0))
    count = 6
    while True:
        values = operator.eigenvalues(count)
        if len(values) < count:
            raise ValueError("this operator doesn't only have eigenvalues, so the trace is infinite")
        if t * (values[-1] - values[0]) > 34:
            return _rounded(sum((exp(-t * v) for v in values), Num(0)), 13)
        if count > 40:
            raise ArithmeticError("this t is too small: too many eigenvalues count")
        count += 6


def functional_determinant(q, on="[0, 1]"):
    """The determinant of -d^2/dx^2 + q divided by that of -d^2/dx^2, for functions that are 0 at both ends.

    Parameters
    ----------
    q : function or number
        The potential.
    on : str or pair, optional
        The interval.

    Returns
    -------
    Num
        The ratio, which is the product of all eigenvalues of the first divided by those of the second. By the theorem of Gelfand
        and Yaglom it's u(b)/(b - a), where u'' = q*u with u(a) = 0 and u'(a) = 1.

    See Also
    --------
    IntegralOperator.determinant : Fredholm's determinant.

    Examples
    --------
    >>> functional_determinant(4), sinh(2)/2
    (Num('1.8134302039235'), Num('1.8134302039235093838341069914006308524431710061606'))
    """
    a, b = list(_ends(_as_set(on)))[0]
    u = solve_ode(lambda x, y, dy: _value(q, x) * y, a, [0, 1])
    return _rounded(u(b) / (b - a), 14)
