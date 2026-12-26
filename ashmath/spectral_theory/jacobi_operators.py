"""Jacobi operators, their spectral measures, and the orthogonal polynomials that belong to a measure."""

from ..core.functions import ln, pi, sqrt
from ..core.matrix import Matrix
from ..core.num import I, Num
from ..functional_analysis.spaces import _clean, _tidy
from ..linear_algebra.schur import _schur_rows
from ..measure_theory.integrating import _real, _rounded
from ..measure_theory.measures import Measure
from ..operator_theory.sequence_operators import SequenceOperator

__all__ = ["JacobiOperator", "orthogonal_polynomials", "stieltjes_inversion"]


def _sequence(a, what):
    """A sequence as a function: a list goes on with its last number."""
    if callable(a):
        return a
    if isinstance(a, (list, tuple)):
        a = [_real(c, what) for c in a]
        if not a:
            raise ValueError(f"{what} must not be an empty list")
        return lambda n: a[min(int(n), len(a) - 1)]
    a = _real(a, what)
    return lambda n: a


class JacobiOperator(SequenceOperator):
    """A self-adjoint operator on l^2 with three diagonals: (J u)_n = a_n*u_(n+1) + b_n*u_n + a_(n-1)*u_(n-1).

    Parameters
    ----------
    a : function, list or number
        The numbers next to the diagonal, for n = 0, 1, 2 and so on, all above 0. A list goes on with its last number.
    b : function, list or number, optional
        The numbers on the diagonal.

    See Also
    --------
    orthogonal_polynomials : The polynomials of a measure.
    SchrodingerOperator : The same with a derivative.
    lanczos : Turns a matrix into such a one.

    Notes
    -----
    Each measure on the line has one of these (Favard's theorem): in the basis of its orthonormal polynomials, multiplying with x is
    J. The measure is the spectral measure of e_0.

    Examples
    --------
    With all a_n = 1 the spectrum goes from -2 to 2, and the spectral measure is Wigner's semicircle:

    >>> J = JacobiOperator(1)
    >>> J.density(0) == 1/pi()
    True
    >>> J.moments(6)                                       # 1, 1, 2 are the Catalan numbers
    [Num('1'), Num('0'), Num('1'), Num('0'), Num('2'), Num('0'), Num('5')]

    One other number on the diagonal gives an eigenvalue outside:

    >>> JacobiOperator(1, [2, 0]).bound_states()
    [Num('2.5')]
    """

    def __init__(self, a, b=0):
        a, b = _sequence(a, "a"), _sequence(b, "b")
        super().__init__({1: a, 0: b, -1: lambda n: a(Num(int(n) - 1)) if n >= 1 else Num(0)})
        self._a, self._b = (lambda n: Num(a(Num(n)))), (lambda n: Num(b(Num(n))))

    def __repr__(self):
        return "<Jacobi operator>"

    @classmethod
    def from_measure(cls, measure, n):
        """The operator of a measure. Only its first n numbers on the diagonal are known, and after them it raises an error."""
        a, b, _ = _recurrence(measure, n)

        def known(numbers):
            def f(k):
                if k >= len(numbers):
                    raise ValueError("only the first numbers of this operator are known. Make it again with a larger n")
                return numbers[int(k)]
            return f
        return cls(known(a), known(b))

    def moments(self, count):
        """inner(e_0, J**k e_0) for k from 0 to ``count``: the moments of the spectral measure."""
        u, out = [Num(1)], [Num(1)]
        for _ in range(count):
            u = self(u)
            out.append(u[0])
        return out

    def polynomial(self, n, x):
        """The orthonormal polynomial of degree n at x. As a sequence of n they solve J p = x p."""
        x, old, new = Num(x), Num(0), Num(1)
        for k in range(n):
            old, new = new, ((x - self._b(k)) * new - (self._a(k - 1) * old if k else 0)) / self._a(k)
        return new

    def gauss_rule(self, n):
        """The points and weights of the Gauss rule with n points: the eigenvalues of the first n rows and columns."""
        rows = [[self._b(i) if i == j else self._a(min(i, j)) if abs(i - j) == 1 else Num(0) for j in range(n)] for i in range(n)]
        old = Num.precision
        Num.precision = old + 10
        try:
            Q, T = _schur_rows(rows)
            pairs = sorted((T[k][k].real, abs(Q[0][k]) ** 2) for k in range(n))
        finally:
            Num.precision = old
        return [x + 0 for x, _ in pairs], [w + 0 for _, w in pairs]

    def measure(self, n=20):
        """The spectral measure of e_0, as far as the first n rows show it: a Measure with n points."""
        return Measure(atoms=dict(zip(*self.gauss_rule(n))))

    def _limits(self):
        """(a, b) far out, if the numbers have limits."""
        out = []
        for f in (self._a, self._b):
            near, far = f(10 ** 6), f(10 ** 9)
            if abs(near - far) > Num("1e-5") * max(abs(near), Num(1)):
                raise ValueError("this needs numbers a_n and b_n that have limits")
            out.append(_rounded(far, 8) if abs(far) > Num("1e-8") else Num(0))
        if out[0] <= 0:
            raise ValueError("this needs numbers a_n with a limit above 0")
        return out

    def _fraction(self, z, n, end):
        """The continued fraction 1/(b_0 - z - a_0**2/(b_1 - z - ...)) with this value for what comes after n terms."""
        for k in range(n - 1, -1, -1):
            end = 1 / (self._b(k) - z - self._a(k) ** 2 * end)
        return end

    def m_function(self, z):
        """Weyl's m-function inner(e_0, (J - z)**-1 e_0), for z that isn't real. It's the Stieltjes transform of the spectral measure."""
        z = Num(z)
        if not z.imag:
            raise ValueError("z must not be real. For real numbers there is density(x)")
        old, n = None, 32
        while n < 40000:
            new = self._fraction(z, n, Num(0))
            if old is not None and abs(new - old) <= Num("1e-18") * abs(new):
                return _rounded(new, 16)
            old, n = new, 2 * n
        raise ArithmeticError("this z is too close to the spectrum")

    def essential_spectrum(self):
        """(low, high), where the numbers have limits a and b: from b - 2*a to b + 2*a, by Weyl's theorem."""
        a, b = self._limits()
        return b - 2 * a, b + 2 * a

    def density(self, x):
        """The density of the spectral measure of e_0 at x. It needs numbers a_n and b_n that have limits, and is 0 outside of the
        essential spectrum. If they get there slowly, there are fewer digits."""
        x = _real(x, "x")
        a, b = self._limits()
        if abs(x - b) >= 2 * a:
            return Num(0)
        inside = sqrt(4 * a * a - (x - b) ** 2)
        end = ((b - x) + I * inside) / (2 * a * a)        # the same function for numbers that don't change
        old = None
        for n in (50, 100, 200, 400, 800, 1600, 3200):
            new = self._fraction(x, n, end).imag / pi()
            if old is not None and abs(new - old) <= Num(10) ** (5 - Num.precision) * new:
                return new
            before, old = old, new
        gap = max(abs(old - before) / old, Num(10) ** -Num.precision)
        return _rounded(old, max(3, len(str(int(1 / gap))) - 1))

    def bound_states(self, n=100):
        """The eigenvalues outside of the essential spectrum, as far as the first n rows show them."""
        low, high = self.essential_spectrum()
        width = high - low
        edges = low - width * Num("1e-6"), high + width * Num("1e-6")
        reach = max(abs(self._b(k)) + 2 * abs(self._a(k)) + 2 * abs(self._a(max(0, k - 1))) for k in range(n))

        def number(k, size):                              # number k of the first rows, by halving
            start, end = -reach, reach
            for _ in range(70):
                middle = (start + end) / 2
                start, end = (start, middle) if self._below(middle, size) > k else (middle, end)
            return (start + end) / 2
        found = []
        for k in list(range(self._below(edges[0], n))) + list(range(self._below(edges[1], n) - n, 0)):
            first, second = number(k % n, n), number(k % (2 * n), 2 * n)
            gap = abs(first - second)
            if gap < Num("1e-4") * width:
                found.append(_rounded(second, 15 if gap < Num("1e-9") * width else 6, width))
        return found

    def _below(self, x, n):
        """How many eigenvalues of the first n rows are below x, by Sturm's rule of counting signs."""
        count, d = 0, Num(1)
        for k in range(n):
            d = self._b(k) - x - (self._a(k - 1) ** 2 / d if k else 0)
            if not d:
                d = Num(10) ** -Num.precision
            count += d < 0
        return count

    def integrated_density(self, x, n=200):
        """The part of the eigenvalues of the first n rows that are below x."""
        return Num(self._below(_real(x, "x"), n)) / n

    def lyapunov_exponent(self, x, n=2000):
        """How fast solutions of J u = x u grow: the mean of log(size) per step over the first n steps. For x in the spectrum of a
        periodic operator it goes to 0. If it's above 0 for random numbers, all eigenfunctions die away fast (Anderson localization)."""
        x, total, one, two = Num(x), Num(0), Num(0), Num(1)
        for k in range(n):
            one, two = two, ((x - self._b(k)) * two - (self._a(k - 1) * one if k else 0)) / self._a(k)
            size = max(abs(one), abs(two))
            total += ln(size)
            one, two = one / size, two / size
        return _rounded(total / n, 10)


def _recurrence(measure, n):
    """(a, b, values of the monic polynomials) for the first n polynomials, by Stieltjes' procedure."""
    a, b, sizes = [], [], []

    def monic(k, x):
        old, new = Num(0), Num(1)
        for j in range(k):
            old, new = new, (x - b[j]) * new - (a[j - 1] ** 2 * old if j else 0)
        return new
    for k in range(n):
        size = measure.integral(lambda x: monic(k, x) ** 2)
        if size <= Num("1e-13") * (sizes[-1] if sizes else 0):
            raise ValueError(f"this measure has only {k} points, so there are no more polynomials")
        if k:
            a.append(sqrt(size / sizes[-1]))
        b.append(_clean(measure.integral(lambda x: x * monic(k, x) ** 2) / size))
        sizes.append(size)
    return a, b, monic


def orthogonal_polynomials(measure, n):
    """The orthogonal polynomials of a measure.

    Parameters
    ----------
    measure : Measure
        The measure. All its moments must be finite.
    n : int
        How many, from degree 0 on.

    Returns
    -------
    list of functions
        The polynomials, with 1 in front of the highest power. The integral of two different ones, multiplied, is 0.

    Raises
    ------
    ValueError
        If the measure has fewer than n points.

    See Also
    --------
    legendre, hermite, laguerre : The famous ones.
    JacobiOperator.from_measure : Their recurrence.
    InnerProductSpace.gram_schmidt : Works for all functions.

    Examples
    --------
    >>> orthogonal_polynomials(gaussian_measure(), 4)      # Hermite polynomials
    [lambda x: 1, lambda x: x, lambda x: x**2 - 1, lambda x: x**3 - 3*x]
    >>> orthogonal_polynomials(lebesgue_measure("[0, 1]"), 2)
    [lambda x: 1, lambda x: x - Num(1)/2]
    """
    a, b, _ = _recurrence(measure, n)
    old, new, out = [], [Num(1)], []
    for k in range(n):
        out.append(_tidy(_from_coefficients([_clean(c, 12) for c in new])))
        if k < n - 1:                                     # (x - b)*new - a**2*old
            bigger = [Num(0)] + new
            for i, c in enumerate(new):
                bigger[i] -= b[k] * c
            for i, c in enumerate(old):
                bigger[i] -= a[k - 1] ** 2 * c
            old, new = new, bigger
    return out


def _from_coefficients(c):
    def f(x):
        total = None
        for k in range(len(c) - 1, -1, -1):
            if c[k]:
                term = c[k] * x ** k if k else c[k]
                total = term if total is None else total + term
        return total
    return f


def stieltjes_inversion(transform, x):
    """Find the density of a measure from its Stieltjes transform.

    Parameters
    ----------
    transform : function
        F(z), the integral of 1/(t - z) over the measure, for z with a positive imaginary part.
    x : number
        The place.

    Returns
    -------
    Num
        The density at x: the limit of Im F(x + i*e)/pi for e to 0. The measure must be smooth near x.

    Raises
    ------
    ArithmeticError
        If there is no limit, for example where the measure has a point with a weight.

    See Also
    --------
    Measure.stieltjes_transform : The way there.
    JacobiOperator.m_function : A Stieltjes transform.

    Examples
    --------
    The transform of the semicircle:

    >>> F = lambda z: (sqrt(z - 2)*sqrt(z + 2) - z)/2
    >>> round(stieltjes_inversion(F, 1), 12), round(sqrt(3)/(2*pi()), 12)
    (Num('0.275664447711'), Num('0.275664447711'))
    """
    x = _real(x, "x")
    rows, step = [], Num("0.02")
    for k in range(12):                                   # Richardson: the errors are a power series in e
        row = [Num(transform(x + I * step / 2 ** k)).imag / pi()]
        for j in range(1, k + 1):
            row.append(row[j - 1] + (row[j - 1] - rows[-1][j - 1]) / (2 ** j - 1))
        rows.append(row)
    guesses = [(abs(rows[k][k] - rows[k - 1][k - 1]), rows[k][k]) for k in range(3, 12)]
    gap, value = min(guesses, key=lambda p: p[0])
    if gap > Num("1e-4") * max(abs(value), Num(1)):
        raise ArithmeticError("there is no limit at this place")
    return _rounded(value, min(15, len(str(int(1 / max(gap, Num("1e-16")))))), 1)
