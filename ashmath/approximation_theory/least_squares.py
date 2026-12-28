"""Approximations whose error is smallest on average."""

from ..calculus.integrals import integral
from ..calculus.quadrature import gauss_rule
from ..core.functions import cos, sin, sqrt
from ..core.matrix import det, Matrix, solve
from ..core.num import Num
from ..core.polynomial import _Q, Polynomial
from ..core.precision import _round_to, _whole_number
from ..core.vector import _is_function
from .chebyshev_series import _ends

__all__ = ["least_squares_approximation", "LeastSquaresApproximation"]


class LeastSquaresApproximation:
    """The sum c1 g1 + c2 g2 + ... that is closest to a function on average. Call it like a function.

    Parameters
    ----------
    functions : list of function
        The g1, g2, ...
    coefficients : list of Num
        The c1, c2, ...
    error : Num
        The square root of the integral of the squared error, times the weight if there is one.
    lower, upper : Num
        The interval.
    polynomial : Polynomial or None
        The same as a Polynomial, if it is one.

    See Also
    --------
    least_squares_approximation : Gives it.

    Examples
    --------
    >>> close = least_squares_approximation(exp, [cos, sin], 0, 1)
    >>> [f"{c:.5}" for c in close.coefficients]
    ['0.73741', '2.3774']
    >>> close
    <least squares approximation with 2 functions on [0, 1], error 0.128498>
    """

    def __init__(self, functions, coefficients, error, lower, upper, polynomial=None):
        self.functions, self.coefficients, self.error = functions, coefficients, error
        self.lower, self.upper, self.polynomial = lower, upper, polynomial

    def __call__(self, x):
        if self.polynomial is not None:
            return self.polynomial(x)
        return sum(c * g(x) for c, g in zip(self.coefficients, self.functions))

    def __repr__(self):
        what = f"of degree {len(self.coefficients) - 1}" if self.polynomial is not None else f"with {len(self.functions)} functions"
        return f"<least squares approximation {what} on [{self.lower:.6}, {self.upper:.6}], error {self.error:.6}>"


def least_squares_approximation(f, basis, lower=-1, upper=1, weight=None):
    """The polynomial, or sum of given functions, for which the integral of the squared error is as small as possible.

    Parameters
    ----------
    f : function
        A function of one variable.
    basis : int or list of function
        The degree of the polynomial, or the functions to add up with factors in front.
    lower, upper : number, optional
        The ends of the interval, -1 and 1 if you leave them out.
    weight : function, optional
        The squared error is multiplied by this. It must not be below 0.

    Returns
    -------
    LeastSquaresApproximation
        You can call it. It has .coefficients, the .error, and .polynomial for a degree.

    Raises
    ------
    ValueError
        If the interval is empty, or one of the functions is a sum of the others.

    See Also
    --------
    best_polynomial : Makes the largest error small instead.
    polyfit : For given points instead of a function.
    fourier_series : With waves.

    Notes
    -----
    If f has a corner, or the weight is infinite at an end, 12 or more digits are right. Otherwise nearly all of them are.

    The .coefficients of a polynomial are those of 1, x, x^2, ... It uses Legendre polynomials inside, so high degrees are no problem.

    Examples
    --------
    >>> least_squares_approximation(lambda x: x**3, 1, 0, 1).polynomial
    (9*x - 2)/10
    >>> close = least_squares_approximation(exp, 3)
    >>> f"{close.error:.4}", f"{close(0):.6}"
    ('0.004721', '0.996294')
    """
    if not _is_function(f):
        raise TypeError("f must be a function")
    if weight is not None and not _is_function(weight):
        raise TypeError("weight must be a function")
    a, b = _ends(lower, upper)
    old = Num.precision
    whole = isinstance(basis, int) and not isinstance(basis, bool)
    if whole:
        n = _whole_number(basis, "degree")
        if n < 0:
            raise ValueError("degree can't be negative")
    else:
        functions = list(basis)
        n = len(functions) - 1
        if n < 0 or not all(map(_is_function, functions)):
            raise ValueError("basis must be a degree or a list of functions")
    try:
        Num.precision = old + 10 + (n if whole else 5)
        if whole:                                      # Legendre polynomials in t = (2x - a - b)/(b - a)
            qa, qb = _Q.of(a), _Q.of(b)
            line = Polynomial([-(qa + qb) / (qb - qa), _Q(2) / (qb - qa)])
            legendre = [Polynomial([1]), line]
            for k in range(1, n):
                legendre.append((line * legendre[-1] * (2 * k + 1) - legendre[-2] * k) / (k + 1))
            legendre = legendre[:n + 1]
            functions = [_fast_legendre(k, a, b) for k in range(n + 1)]

        def product(u, v):
            """The integral of u v, times the weight."""
            h = (lambda x: u(x) * v(x)) if weight is None else (lambda x: u(x) * v(x) * weight(x))
            before = apart = None                      # x = middle + half sin(t) takes away roots at the ends
            for count in (40, 80, 160):
                now = Num(0)
                for t, w in zip(*gauss_rule("legendre", count)):
                    angle = t * Num.pi() / 2
                    now += h((a + b) / 2 + (b - a) / 2 * sin(angle)) * cos(angle) * w
                now = now * Num.pi() * (b - a) / 4
                if before is not None:
                    apart = abs(now - before)
                    if apart <= abs(now) * Num(10) ** -(old + 3) or count == 160 and apart <= abs(now) * Num("1e-20"):
                        return now
                before = now
            try:                                       # it has corners or narrow peaks
                return Num(integral(a, b, h, precision=old))
            except ArithmeticError:
                return Num(integral(a, b, h, precision=12))
        right = [product(f, g) for g in functions]
        if whole and weight is None:
            c = [r * (2 * k + 1) / (b - a) for k, r in enumerate(right)]
        else:
            table = [[None] * (n + 1) for _ in range(n + 1)]
            for i in range(n + 1):
                for j in range(i, n + 1):
                    table[i][j] = table[j][i] = product(functions[i], functions[j])
            sizes = [sqrt(table[i][i]) if table[i][i] > 0 else Num(0) for i in range(n + 1)]
            if not all(sizes):
                raise ValueError("one of the functions is 0 on the whole interval, or the weight is negative")
            scaled = [[v / s / r for v, r in zip(row, sizes)] for row, s in zip(table, sizes)]
            try:
                M = Matrix(scaled)
                if abs(det(M)) < Num(10) ** -(old // 2 + 5):
                    raise ZeroDivisionError
                c = [v / s for v, s in zip(solve(M, [r / s for r, s in zip(right, sizes)]), sizes)]
            except ZeroDivisionError:
                raise ValueError("one of the functions is a sum of the others, or almost") from None

        def close(x):
            return sum(v * g(x) for v, g in zip(c, functions))
        values = [(Num(f(x)), Num(close(x))) for x in [a + (b - a) * Num(2 * k + 1) / 82 for k in range(41)]]
        if max(abs(u - v) for u, v in values) <= max(abs(u) for u, _ in values) * Num(10) ** -(old - 5):
            error = Num(0)                             # f is such a sum itself
        else:
            error = sqrt(product(lambda x: f(x) - close(x), lambda x: f(x) - close(x)))
        polynomial = None
        if whole:
            polynomial = Polynomial([0])
            top = max(map(abs, c)) or Num(1)
            for v, p in zip(c, legendre):
                polynomial = polynomial + p * _Q.of(_round_to(v, top, old + 2))
            from ..calculus.taylor_series import _fraction
            parts = [_fraction(v, old) for v in polynomial.coefficients]
            if all(part is not None for part in parts):
                polynomial = Polynomial(parts)
    finally:
        Num.precision = old
    if whole:
        c = polynomial.coefficients
        c = c + [Num(0)] * (n + 1 - len(c))
        functions = [lambda x, k=k: x**k for k in range(n + 1)]
    return LeastSquaresApproximation(functions, [v + 0 for v in c], error + 0, a, b, polynomial)


def _fast_legendre(k, a, b):
    def value(x):
        t = (2 * x - a - b) / (b - a)
        before, now = 1, t
        if k == 0:
            return 1 + 0 * x
        for i in range(1, k):
            before, now = now, ((2 * i + 1) * t * now - i * before) / (i + 1)
        return now
    return value
