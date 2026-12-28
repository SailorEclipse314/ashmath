"""Functions as sums of Chebyshev polynomials."""

from ..calculus.optimization import Extremum
from ..core.compiled import _compiled
from ..core.dual import _primal
from ..core.expressions import Expr
from ..core.functions import cos
from ..core.matrix import Matrix
from ..core.num import Num
from ..core.polynomial import _Q, Polynomial
from ..core.precision import _round_to, _whole_number
from ..core.vector import _is_function
from ..linear_algebra.eigen import eigenvalues

__all__ = ["ChebyshevSeries"]


def _ends(lower, upper):
    a, b = Num(lower), Num(upper)
    if not (a.is_real() and b.is_real() and a < b):
        raise ValueError("lower must be below upper")
    return a, b


def _clenshaw(c, t):
    """The sum of c[k] T_k(t)."""
    one = two = 0
    for a in reversed(c[1:]):
        one, two = a + 2 * t * one - two, one
    return c[0] + t * one - two


def _coefficients_from(values, table):
    """The c with sum of c[k] T_k = values at cos(pi j/n), j = 0 .. n. table[i] is cos(pi i/n) for i = 0 .. 2n - 1."""
    n = len(values) - 1
    if n == 0:
        return list(values)
    halves = [values[0] / 2] + values[1:-1] + [values[-1] / 2]
    if n >= 64:                                        # even values around a circle, by halving again and again
        def transform(v, step):
            """The sums of v[j] cos(pi j k step/n) for k = 0 .. len(v) - 1, for the length n/step + 1."""
            m = len(v) - 1
            if m % 2 or m < 32:
                return [sum([a * table[j * k * step % (2 * n)] for j, a in enumerate(v)], Num(0)) for k in range(m + 1)]
            even = transform(v[::2], 2 * step)         # those with even j, which repeat after m/2
            odd = v[1::2]                              # cos((2i+1) x) = (cos(2i x) + cos((2i+2) x)) / (2 cos x)
            pairs = [odd[0]] + [a + b for a, b in zip(odd, odd[1:])] + [odd[-1]]
            half = transform(pairs, 2 * step)
            out = [Num(0)] * (m + 1)
            for k in range(m // 2 + 1):
                if 2 * k == m:                         # cos x is 0 there
                    out[k] = even[k]
                    continue
                side = half[k] / (2 * table[k * step])
                out[k], out[m - k] = even[k] + side, even[k] - side
            return out
        sums = transform(halves, 1)
    else:
        sums = [sum([a * table[j * k % (2 * n)] for j, a in enumerate(halves)], Num(0)) for k in range(n + 1)]
    c = [2 * s / n for s in sums]
    c[0], c[-1] = c[0] / 2, c[-1] / 2
    return c


def _balanced(rows):
    """The matrix with rows and columns scaled by powers of 2, so that they are about equally large. Its eigenvalues stay the same."""
    n = len(rows)
    for _ in range(50):
        done = True
        for i in range(n):
            across = sum(abs(v) for j, v in enumerate(rows[i]) if j != i)
            down = sum(abs(rows[j][i]) for j in range(n) if j != i)
            f = 1.0
            while down and across and down * f * f * 2 < across / 2:
                f *= 2
            while down and across and down * f * f / 2 > across * 2:
                f /= 2
            if f != 1.0:
                done = False
                rows[i] = [v / f for v in rows[i]]
                for j in range(n):
                    rows[j][i] *= f
        if done:
            break
    return rows


class ChebyshevSeries:
    """A function on an interval as a sum of Chebyshev polynomials, to calculate with it.

    Parameters
    ----------
    f : function
        The function. It must be smooth from lower to upper.
    lower, upper : number, optional
        The ends of the interval, -1 and 1 if you leave them out.
    precision : int, optional
        How many digits after the first one of the largest value should be right, Num.precision if left out.
    degree : int, optional
        Use exactly this degree, for functions that aren't smooth. If you leave it out, it takes as many terms as needed, up to 2048.

    Raises
    ------
    ArithmeticError
        If the terms don't become small enough. Then the function isn't smooth, or has very fast waves.
    ValueError
        If the interval is empty or the function isn't real there.

    See Also
    --------
    best_polynomial : The polynomial with the smallest error. A series of the same degree is almost as good.
    taylor : A series that is good near one point.
    chebyt : The Chebyshev polynomials.

    Notes
    -----
    Call it like a function. ``+ - *`` with numbers and other series on the same interval give a series again. It has .coefficients, .derivative(),
    .antiderivative(), .integral(), .roots(), .maximum() and .minimum(), which are quick once the series is known.

    For a smooth function the terms shrink very fast. After a cut, the error is at most the sum of the sizes of what is left out, which is .tail(degree).

    Examples
    --------
    >>> s = ChebyshevSeries(exp)
    >>> s
    <Chebyshev series of degree 35 on [-1, 1]>
    >>> abs(s("0.3") - exp("0.3")) < Num("1e-48")
    True
    >>> [f"{c:.4}" for c in s.coefficients[:4]]
    ['1.266', '1.13', '0.2715', '0.04434']
    >>> wave = ChebyshevSeries(lambda x: sin(x**2), 1, 4, precision=20)
    >>> [f"{x:.8}" for x in wave.roots()]
    ['1.7724539', '2.5066283', '3.0699801', '3.5449077', '3.9633273']
    """

    def __init__(self, f, lower=-1, upper=1, precision=None, degree=None):
        a, b = _ends(lower, upper)
        if not _is_function(f):
            raise TypeError("f must be a function")
        p, old = Num.precision if precision is None else _whole_number(precision, "precision"), Num.precision
        try:
            Num.precision = p + 12
            g, known = _compiled(f, 1), {}

            def value(t):
                try:
                    v = Num(g((a + b) / 2 + (b - a) / 2 * t))
                except (ArithmeticError, ValueError) as problem:
                    raise ValueError(f"the function has no value at {_round_to((a + b) / 2 + (b - a) / 2 * t, b - a, 10)}: {problem}") from None
                if not v.is_real():
                    raise ValueError("the function must have real values")
                return v
            n = 16 if degree is None else max(_whole_number(degree, "degree"), 1)
            if n < 0:
                raise ValueError("degree can't be negative")
            while True:
                pi = Num.pi()
                quarter = [cos(pi * i / n) for i in range(n // 2 + 1)]
                half = [quarter[i] if i <= n // 2 else -quarter[n - i] for i in range(n + 1)]
                if n % 2 == 0:
                    half[n // 2] = Num(0)
                table = half + [half[2 * n - i] for i in range(n + 1, 2 * n)]
                values = []
                for j in range(n + 1):
                    key = _Q(j, n)
                    if key not in known:
                        known[key] = value(half[j])
                    values.append(known[key])
                c = _coefficients_from(values, table)
                top = max(map(abs, c))
                if degree is not None:
                    c = c[:degree + 1]
                    break
                if max(map(abs, c[-max(3, n // 10):])) <= top * Num(10) ** -(p + 2):
                    while len(c) > 1 and abs(c[-1]) <= top * Num(10) ** -(p + 2):
                        c.pop()
                    break
                if n >= 2048:
                    raise ArithmeticError("the terms don't become small enough. The function isn't smooth there, or has too many waves. Try fewer digits "
                                          "with precision=, a smaller interval, or a fixed degree=")
                n *= 2
        finally:
            Num.precision = old
        self._set(c, a, b, p)

    def _set(self, c, a, b, p):
        top = max(map(abs, c)) or Num(1)
        self._c = [_round_to(v, top, p + 3) for v in c]
        self.lower, self.upper, self._p = a, b, p
        return self

    @classmethod
    def from_coefficients(cls, coefficients, lower=-1, upper=1):
        """The series with these factors in front of the Chebyshev polynomials, the one of degree 0 first."""
        c = [Num(v) for v in coefficients]
        if not c or not all(v.is_real() for v in c):
            raise ValueError("this needs at least one coefficient, and all must be real")
        return cls.__new__(cls)._set(c, *_ends(lower, upper), Num.precision)

    def _like(self, c):
        return ChebyshevSeries.__new__(ChebyshevSeries)._set(c, self.lower, self.upper, self._p)

    @property
    def coefficients(self):
        """The factors in front of the Chebyshev polynomials, the one of degree 0 first."""
        return [v + 0 for v in self._c]

    @property
    def degree(self):
        """The highest degree."""
        return len(self._c) - 1

    def __call__(self, x):
        if not isinstance(x, Expr) and isinstance(_primal(x), (int, float, str, Num)):
            x = Num(x) if isinstance(x, (int, float, str)) else x
            y = _primal(x)
            if isinstance(y, Num) and y.is_real() and not self.lower <= y <= self.upper:
                raise ValueError(f"this series is only for x from {self.lower} to {self.upper}")
        return _clenshaw(self._c, (2 * x - self.lower - self.upper) / (self.upper - self.lower))

    # ----- arithmetic -----

    def _other(self, other):
        if isinstance(other, ChebyshevSeries):
            if (other.lower, other.upper) != (self.lower, self.upper):
                raise ValueError("the series are on different intervals")
            return other._c, min(self._p, other._p)
        return ([Num(other)], self._p) if isinstance(other, (int, float, Num)) else (None, None)

    def _made(self, c, p):
        return ChebyshevSeries.__new__(ChebyshevSeries)._set(c, self.lower, self.upper, p)

    def __add__(self, other):
        c, p = self._other(other)
        if c is None:
            return NotImplemented
        n = max(len(c), len(self._c))
        return self._made([a + b for a, b in zip(self._c + [Num(0)] * (n - len(self._c)), c + [Num(0)] * (n - len(c)))], p)
    __radd__ = __add__

    def __neg__(self):
        return self._like([-v for v in self._c])

    def __sub__(self, other):
        return self + (-other) if isinstance(other, (int, float, Num, ChebyshevSeries)) else NotImplemented

    def __rsub__(self, other):
        return -self + other

    def __mul__(self, other):
        c, p = self._other(other)
        if c is None:
            return NotImplemented
        out = [Num(0)] * (len(self._c) + len(c) - 1)
        for i, a in enumerate(self._c):                # T_i T_j = (T_(i+j) + T_|i-j|)/2
            for j, b in enumerate(c):
                v = a * b / 2
                out[i + j] += v
                out[abs(i - j)] += v
        top = max(map(abs, out))
        while len(out) > 1 and abs(out[-1]) <= top * Num(10) ** -(p + 2):
            out.pop()
        return self._made(out, p)
    __rmul__ = __mul__

    # ----- calculus -----

    def derivative(self):
        """The derivative, as a series."""
        n, c = len(self._c), self._c
        out = [Num(0)] * (n + 1)
        for k in range(n - 1, 0, -1):
            out[k - 1] = out[k + 1] + 2 * k * c[k]
        out[0] = out[0] / 2
        scale = 2 / (self.upper - self.lower)
        return self._like([scale * v for v in out[:max(n - 1, 1)]])

    def antiderivative(self):
        """The antiderivative that is 0 at the lower end, as a series."""
        c = self._c + [Num(0)] * 2
        scale = (self.upper - self.lower) / 2
        out = [Num(0)] + [scale * ((2 if k == 1 else 1) * c[k - 1] - c[k + 1]) / (2 * k) for k in range(1, len(self._c) + 1)]
        out[0] = -sum((-v if k % 2 else v for k, v in enumerate(out)), Num(0))
        return self._like(out)

    def integral(self):
        """The integral from the lower to the upper end."""
        total = sum((2 * v / (1 - k * k) for k, v in enumerate(self._c) if k % 2 == 0), Num(0))
        return total * (self.upper - self.lower) / 2

    def _zeros(self):
        """Where it is 0, as numbers t from -1 to 1."""
        top = max(map(abs, self._c))
        c = list(self._c)
        while len(c) > 1 and abs(c[-1]) <= top * Num("1e-16"):
            c.pop()                                    # floats find about where they are
        n = len(c) - 1
        if n < 1:
            return []
        c = [float(v / c[-1]) for v in c]
        rows = [[0.0] * n for _ in range(n)]
        for i in range(n):                             # x T_i = (T_(i-1) + T_(i+1))/2, as a matrix
            if i + 1 < n:
                rows[i][i + 1] = 0.5 if i else 1.0
            if i:
                rows[i][i - 1] = 0.5
        for j in range(n):
            rows[n - 1][j] -= c[j] / 2 if n > 1 else c[j]
        guesses = eigenvalues(Matrix(_balanced(rows), fast=True)) if n > 1 else [Num(rows[0][0])]
        slope = self._like(self._c).derivative()._c
        scale, small = (self.upper - self.lower) / 2, Num(10) ** -(self._p + 2)
        steep, out = max(map(abs, slope)) * scale, []
        for z in guesses:
            if abs(z.imag) > Num("1e-4") or abs(z.real) > 1 + Num("1e-4"):
                continue
            t, fine = z.real, False
            for _ in range(60):
                v, d = _clenshaw(self._c, t), _clenshaw(slope, t) * scale
                if abs(v) <= small * top:
                    fine = True
                if not d:
                    break
                step = v / d
                if abs(step) <= small or abs(step) > Num("1e-2") or fine and abs(d) < Num("1e-6") * steep:
                    t = t - step if abs(step) <= small else t
                    break
                t = t - step
            end = min(max(t, Num(-1)), Num(1))
            if abs(_clenshaw(self._c, t)) > Num(10) ** -min(self._p - 1, 13) * top or \
                    t != end and abs(_clenshaw(self._c, end)) > small * 10**5 * top:
                continue
            out.append(end)
        out.sort()
        apart = Num("1e-7") if len(out) > 1 else 0
        return [t for k, t in enumerate(out) if not k or t - out[k - 1] > apart * Num("1e-3")]

    def roots(self):
        """All places in the interval where it is 0, in order. Where it only touches 0, about half of the digits are right."""
        a, b = self.lower, self.upper
        return [_round_to((a + b) / 2 + (b - a) / 2 * t, max(abs(a), abs(b)), self._p) for t in self._zeros()]

    def _extremum(self, sign):
        places = [self.lower, self.upper] + self.derivative().roots()
        x = max(places, key=lambda x: sign * self(x))
        return Extremum(x, _round_to(self(x), max(map(abs, self._c)), self._p))

    def maximum(self):
        """The highest point of all: x and value."""
        return self._extremum(1)

    def minimum(self):
        """The lowest point of all: x and value."""
        return self._extremum(-1)

    # ----- cutting it -----

    def truncated(self, degree):
        """The series without the terms above this degree."""
        degree = _whole_number(degree, "degree")
        if degree < 0:
            raise ValueError("degree can't be negative")
        return self._like(self._c[:degree + 1])

    def tail(self, degree):
        """The sum of the sizes of all terms above this degree: the most that the series is off without them."""
        return sum(map(abs, self._c[_whole_number(degree, "degree") + 1:]), Num(0))

    def polynomial(self):
        """The same as a Polynomial in x."""
        return _as_polynomial(self._c, self.lower, self.upper)

    def __repr__(self):
        return f"<Chebyshev series of degree {self.degree} on [{self.lower:.6}, {self.upper:.6}]>"


def _as_polynomial(c, a, b, digits=None):
    """The sum of c[k] T_k((2x - a - b)/(b - a)) as a Polynomial."""
    a, b = _Q.of(a), _Q.of(b)
    line = Polynomial([-(a + b) / (b - a), _Q(2) / (b - a)])
    before, now = Polynomial([1]), line
    total = Polynomial([_Q.of(c[0])])
    for v in c[1:]:
        total = total + now * Polynomial([_Q.of(v)])
        before, now = now, 2 * line * now - before
    if digits is None:
        return total
    parts = total.coefficients
    return Polynomial([_round_to(v, abs(v), digits) for v in parts])
