"""Integral operators: eigenvalues, singular values, Fredholm determinants and integral equations."""

from ..calculus.quadrature import gauss_rule
from ..core.functions import exp, sqrt
from ..core.matrix import det, Matrix, solve
from ..core.num import Num
from ..core.vector import Vector
from ..differential_equations.chebyshev import _barycentric
from ..functional_analysis.finite_dimensions import _p_norm
from ..functional_analysis.spaces import _exponent, _value
from ..measure_theory.integrating import _as_set, _ends, _infinite, _integrate, _of_numbers, _rounded
from .finite_operators import _steady_schur

__all__ = ["IntegralOperator"]

_SIZES = (16, 24, 36, 54)


def _settled(work, digits=15, sizes=_SIZES):
    """The numbers that work(n) gives, for larger and larger n until they don't change any more. Only sure digits are kept."""
    old = None
    for n in sizes:
        new = work(n)
        if old is not None:
            size = max((abs(v) for v in new), default=Num(0)) or Num(1)
            gaps = [abs(a - b) for a, b in zip(old, new)]
            if len(old) == len(new) and all(g <= size * Num(10) ** (-digits - 1) for g in gaps):
                return [_rounded(v, digits, size) for v in new]
        old, last = new, old
    if last is None or len(last) != len(old):
        raise ArithmeticError("this doesn't settle down")
    out = []
    for a, b in zip(last, old):                           # not all digits: keep those that didn't change
        gap = max(abs(a - b) / size, Num(10) ** -digits)
        sure = len(str(int(1 / gap))) - 1
        if sure < 4:
            raise ArithmeticError("this doesn't settle down. Is the kernel smooth, except on the line where s = t?")
        out.append(_rounded(b, min(digits, sure), size))
    return out


def _eigen(A, hermitian):
    """[(eigenvalue, unit eigenvector)] of a matrix, the largest size first."""
    n = A.shape[0]
    if hermitian:
        A = (A + A.H) * (Num(1) / 2)
    Q, T = _steady_schur(A)
    order = sorted(range(n), key=lambda k: -abs(T[k, k]))
    if hermitian:
        return [(T[k, k].real, (lambda k=k: Q.column(k))) for k in order]

    def vector(k):
        y = [Num(0)] * n
        y[k] = Num(1)
        for i in range(k - 1, -1, -1):
            y[i] = -sum((T[i, j] * y[j] for j in range(i + 1, k + 1)), Num(0)) / (T[i, i] - T[k, k])
        v = Q @ Vector(y)
        return v / sqrt(sum((abs(c) ** 2 for c in v), Num(0)))
    return [(T[k, k], (lambda k=k: vector(k))) for k in order]


class IntegralOperator:
    """The operator that takes f to the function s -> integral of k(s, t)*f(t) over t.

    Parameters
    ----------
    kernel : function of two variables
        k(s, t). It must be smooth, but it can have a corner or a jump where s = t.
    on : str or pair, optional
        The interval. It must be finite, except for calling the operator.
    volterra : bool, optional
        True if t only goes from the start of the interval to s.

    See Also
    --------
    FunctionOperator : Operators without a kernel.
    SturmLiouvilleOperator : Its inverse is an integral operator, with Green's function as the kernel.
    ReproducingKernelSpace : Positive kernels.

    Notes
    -----
    Its kernel becomes a matrix at the points of a Gauss rule (Nystrom's method), larger and larger until 15 digits stay the same. If
    fewer do, you get only those.

    Examples
    --------
    The kernel min(s, t) belongs to Brownian motion:

    >>> K = IntegralOperator(lambda s, t: min(s, t))
    >>> K.eigenvalues(2)                                # 4/pi**2 and 4/(9*pi**2)
    [Num('0.405284734569351'), Num('0.0450316371743723')]
    >>> K.trace(), K.determinant(-1)                    # cosh(1)
    (Num('0.5'), Num('1.5430806348'))

    An equation: f(s) = 1 + the integral of f from 0 to s has the solution exp(s).

    >>> V = IntegralOperator(lambda s, t: 1, volterra=True)
    >>> f = V.solve(lambda s: 1)
    >>> round(f(1) - exp(1), 14)
    Num('0')
    """

    def __init__(self, kernel, on="[0, 1]", volterra=False):
        ends = list(_ends(_as_set(on)))
        if len(ends) != 1:
            raise ValueError("this needs one interval")
        self.a, self.b = ends[0]
        self.kernel, self.is_volterra, self._on = kernel, bool(volterra), on
        self._known = {}

    def __repr__(self):
        return f"<integral operator on [{self.a}, {self.b}]>"

    def __call__(self, f):
        def g(s):
            s = Num(s)
            S = _as_set((self.a, s)) if self.is_volterra else _as_set(self._on)
            if self.is_volterra and s == self.a:
                return Num(0)
            return _integrate(lambda t: Num(self.kernel(s, t)) * _value(f, t), S, [s])
        return _of_numbers(g)

    @property
    def H(self):
        """The adjoint, with the kernel conjugate(k(t, s))."""
        def kernel(s, t):
            if self.is_volterra and s > t:
                return Num(0)
            return Num(self.kernel(t, s)).conjugate()
        return IntegralOperator(kernel, self._on)

    def _finite(self):
        if _infinite(self.a) or _infinite(self.b):
            raise ValueError("this needs a finite interval")

    def _has_corner(self):
        """Does the kernel have a corner or a jump at s = t?"""
        if self.is_volterra:
            return True
        if "corner" not in self._known:
            h, corner = Num(10) ** -12 * (self.b - self.a), False
            for part in ("0.23", "0.52", "0.81"):
                s = self.a + Num(part) * (self.b - self.a)
                try:
                    left, middle, right = (Num(self.kernel(s, s + k * h)) for k in (-1, 0, 1))
                except (ArithmeticError, ValueError):
                    raise ValueError("the kernel must be finite where s = t") from None
                size = max(abs(left), abs(middle), abs(right), Num(1))
                corner = corner or abs(left + right - 2 * middle) > Num("1e-6") * h * size
            self._known["corner"] = corner
        return self._known["corner"]

    def _is_hermitian(self):
        if self.is_volterra:
            return False
        if "hermitian" not in self._known:
            places = [self.a + Num(p) * (self.b - self.a) for p in ("0.11", "0.37", "0.52", "0.83")]
            self._known["hermitian"] = all(
                abs(Num(self.kernel(s, t)) - Num(self.kernel(t, s)).conjugate())
                <= Num("1e-20") * max(abs(Num(self.kernel(s, t))), Num("1e-20")) for s in places for t in places if s <= t)
        return self._known["hermitian"]

    def _pieces(self, s):
        """The intervals to integrate over t."""
        if self.is_volterra:
            return [(self.a, s)]
        return [(self.a, s), (s, self.b)] if self._has_corner() else [(self.a, self.b)]

    def _rule(self, n):
        x, w = gauss_rule("legendre", n)
        half, middle = (self.b - self.a) / 2, (self.a + self.b) / 2
        return [middle + half * c for c in x], [half * c for c in w]

    def _section(self, n):
        """(points, weights, matrix) with the matrix in the orthonormal basis that belongs to the points."""
        self._finite()
        if n in self._known:
            return self._known[n]
        x, w = self._rule(n)
        roots = [sqrt(c) for c in w]
        if not self._has_corner():
            rows = [[roots[i] * Num(self.kernel(x[i], x[j])) * roots[j] for j in range(n)] for i in range(n)]
        else:
            base, more = gauss_rule("legendre", n)
            # barycentric weights of the Gauss points
            u = [(-1) ** j * sqrt((1 - base[j] ** 2) * more[j]) for j in range(n)]
            rows = []
            for i in range(n):
                row = [Num(0)] * n
                for low, high in self._pieces(x[i]):
                    half, middle = (high - low) / 2, (high + low) / 2
                    for c, v in zip(base, more):
                        t = middle + half * c
                        parts = [u[j] / (t - x[j]) if t != x[j] else None for j in range(n)]
                        value = half * v * Num(self.kernel(x[i], t))
                        if None in parts:
                            row[parts.index(None)] += value
                            continue
                        value = value / sum(parts)
                        for j in range(n):
                            row[j] += value * parts[j]
                rows.append([roots[i] * row[j] / roots[j] for j in range(n)])
        self._known[n] = x, w, Matrix(rows)
        return self._known[n]

    def _function(self, x, w, v):
        """The function whose numbers in that basis are v."""
        base, more = gauss_rule("legendre", len(x))
        u = [(-1) ** j * sqrt((1 - base[j] ** 2) * more[j]) for j in range(len(x))]
        values = [c / sqrt(d) for c, d in zip(v, w)]
        return lambda s: _barycentric(x, u, values, Num(s))

    def eigenvalues(self, count=5):
        """The eigenvalues with the largest sizes. A Volterra operator has none, so there it's an empty list."""
        if self.is_volterra:
            return []
        return _settled(lambda n: [v for v, _ in _eigen(self._section(n)[2], self._is_hermitian())[:count]])

    def eigenfunctions(self, count=5):
        """[(eigenvalue, function)] for the eigenvalues with the largest sizes. The functions have norm 1 in L^2."""
        values = self.eigenvalues(count)
        x, w, A = self._section(36)
        out = []
        for value, (_, vector) in zip(values, _eigen(A, self._is_hermitian())):
            if not value:
                break
            f = self._function(x, w, vector())
            top = max((f(s) for s in x[len(x) // 2:]), key=abs)      # make its largest value there positive
            f = self._function(x, w, vector() * (abs(top) / top))
            out.append((value, lambda s, f=f: _rounded(f(s), 15, 1)))
        return out

    def singular_values(self, count=5):
        """The largest singular values."""
        def work(n):
            A = self._section(n)[2]
            if self._is_hermitian():
                return [abs(v) for v, _ in _eigen(A, True)[:count]]
            return [sqrt(max(v, Num(0))) for v, _ in _eigen(A.H @ A, True)[:count]]
        return _settled(work)

    def norm(self):
        """The norm on L^2, which is the largest singular value."""
        return self.singular_values(1)[0]

    def schatten_norm(self, p=1, count=30):
        """The l^p norm of the first ``count`` singular values. For p = 1 that's the trace norm, if they go down fast."""
        p = _exponent(p)
        values = [abs(v) for v in self.singular_values(count)]
        return _rounded(_p_norm(values, p), 14)

    def _double(self, f):
        """The integral of f(s, t) over s and t."""
        def work(n):
            x, w = self._rule(n)
            base, more = gauss_rule("legendre", n)
            total = Num(0)
            for s, c in zip(x, w):
                for low, high in self._pieces(s):
                    half, middle = (high - low) / 2, (high + low) / 2
                    total += c * half * sum((v * f(s, middle + half * b) for b, v in zip(base, more)), Num(0))
            return [total]
        self._finite()
        return _settled(work, 20)[0]

    def hilbert_schmidt_norm(self):
        """The square root of the double integral of ``|k(s, t)|**2``: the l^2 norm of all singular values."""
        return _rounded(sqrt(self._double(lambda s, t: abs(Num(self.kernel(s, t))) ** 2)), 15)

    def trace(self):
        """The integral of k(s, s), which is the sum of the eigenvalues if the kernel is continuous (Mercer, Lidskii)."""
        if self.is_volterra:
            raise ValueError("the kernel of a Volterra operator jumps where s = t")
        self._finite()

        def work(n):
            return [sum((c * Num(self.kernel(s, s)) for s, c in zip(*self._rule(n))), Num(0))]
        return _settled(work)[0]

    def determinant(self, z=1):
        """The Fredholm determinant of 1 - z*K, the product of 1 - z*eigenvalue. It's 0 exactly if 1/z is an eigenvalue."""
        z = Num(z)
        if self.is_volterra:
            return Num(1)
        corner = self._has_corner()
        if corner:
            first = self.trace()
            second = self._double(lambda s, t: Num(self.kernel(s, t)) * Num(self.kernel(t, s)))

        def work(n):
            A = self._section(n)[2]
            value = det(Matrix.identity(n) - A * z)
            if corner:                                    # what the finite matrix misses of the traces
                a = sum((A[k, k] for k in range(n)), Num(0))
                b = sum((A[i, j] * A[j, i] for i in range(n) for j in range(n)), Num(0))
                value *= exp(-z * (first - a) - z * z / 2 * (second - b))
            return [value]
        return _settled(work, 12 if corner else 15)[0]

    def solve(self, g, z=1):
        """Solve f(s) = g(s) + z * (integral of k(s, t)*f(t)), an equation of the second kind.

        Parameters
        ----------
        g : function
            The part without the integral.
        z : number, optional
            What the integral is multiplied with. 1/z must not be an eigenvalue (the Fredholm alternative).

        Returns
        -------
        function
            The solution f, with about 15 digits.
        """
        self._finite()
        z = Num(z)

        def solution(n):
            x, w, A = self._section(n)
            right = [_value(g, s) for s in x]
            v = solve(Matrix.identity(n) - A * z, Vector([sqrt(c) * r for c, r in zip(w, right)]))
            rest = self._function(x, w, [c - sqrt(d) * r for c, d, r in zip(v, w, right)])
            return lambda s: _value(g, Num(s)) + rest(s)
        looks = [self.a + (self.b - self.a) * Num(p) for p in ("0.05", "0.33", "0.71", "0.98")]
        old = None
        for n in _SIZES:
            f = solution(n)
            new = [f(s) for s in looks]
            size = max(abs(v) for v in new)
            if size > Num("1e15") * max(max(abs(_value(g, s)) for s in looks), Num("1e-30")):
                raise ZeroDivisionError("1/z is an eigenvalue, so there is no solution, or more than one")
            if old and all(abs(a - b) <= Num("1e-16") * size for a, b in zip(old, new)):
                break
            old = new
        return lambda s: _rounded(f(s), 15, size)

    def mercer(self, count=10):
        """The function of s and t that is the sum of eigenvalue * f(s) * conjugate(f(t)) over the first eigenvalues. For a positive
        continuous kernel it goes to the kernel (Mercer's theorem)."""
        if not self._is_hermitian():
            raise ValueError("this needs k(t, s) = conjugate(k(s, t))")
        parts = self.eigenfunctions(count)
        return lambda s, t: sum((v * f(s) * f(t).conjugate() for v, f in parts), Num(0))

    def to_function_operator(self):
        """The same as a FunctionOperator, to add and multiply it with others."""
        from .function_operators import FunctionOperator
        return FunctionOperator(self.__call__, "K", lambda: self.H.to_function_operator())
