"""Fourier series."""

from ..core.num import I, Num
from ..core.functions import cos, sin
from ..core.dual import _Dual
from ..core.expressions import (
    Expr, _as_expr, _call, _Formula, _K, _s_add, _s_div, _s_mul, _s_pow, _simplify)
from ..core.precision import _fraction_near, _nice, _round_to, _whole_number
from .half_line import _careful, _checked_breaks, _digits_wanted, _pieces, _working

__all__ = ["fourier_series", "FourierSeries"]


class FourierSeries:
    """A Fourier series. This is what fourier_series returns.

    See Also
    --------
    fourier_series : How to get one.

    Notes
    -----
    Print it to see it. ``S(x)`` is its value with the number of waves you chose, and ``S(x,
    terms=20)`` with another number. S.a(n), S.b(n) and S.c(n) are the coefficients. S.smoothed()
    doesn't overshoot at jumps, and S.energy() adds up the squares.

    Examples
    --------
    >>> S = fourier_series(lambda x: x**2, -1, 1, terms=2)
    >>> S
    <Fourier series up to n = 2: lambda x: Num(1)/3 - 4*cos(pi()*x)/pi()**2 + cos(2*pi()*x)/pi()**2>
    >>> S.a(0)
    0.666666666666667
    >>> S(0.5, terms=10)
    0.24836426293994

    The energy goes up to the average of ``x**4``, which is 1/5:

    >>> S.energy(terms=20)
    0.199996826111145
    >>> S.smoothed()
    <Fourier series up to n = 2: lambda x: (1 - 8*cos(pi()*x)/pi()**2 + cos(2*pi()*x)/pi()**2)/3>
    """

    def __init__(self, f, lower, upper, terms, breaks, precision):
        self.f, self.lower, self.upper = f, lower, upper
        self.period = upper - lower
        self.terms, self.precision = terms, precision
        self._breaks = breaks
        self._found = {}
        self._formulas = {}

    def _coefficient(self, wave, n):
        """2/period times the integral of f(x) * wave(2*pi*n*x/period)."""
        key = wave.__name__, n
        if key in self._found:
            return self._found[key]
        f, lower, upper = self.f, self.lower, self.upper
        places = [lower] + sorted({b for b in self._breaks + [Num(0)] if lower < b < upper}) + [upper]

        def work(digits):
            w = 2 * Num.pi() * n / (upper - lower)
            total, size = Num(0), Num(0)
            for a, b in zip(places, places[1:]):
                v, s = _pieces(lambda x: f(x) * wave(w * x), a, b, digits, w)
                total, size = total + v, size + s
            scale = 2 / (upper - lower)
            return total * scale, size * scale
        self._found[key] = _careful(work, self.precision + 3)
        return self._found[key]

    def _rounded(self, v):
        return _round_to(v, abs(v), self.precision)

    def a(self, n):
        """The coefficient of cos(2*pi*n*x/period). a(0) is twice the average of f."""
        return self._rounded(self._coefficient(cos, abs(_whole_number(n, "a(n)"))))

    def b(self, n):
        """The coefficient of sin(2*pi*n*x/period)."""
        n = _whole_number(n, "b(n)")
        if not n:
            return Num(0)
        v = self._rounded(self._coefficient(sin, abs(n)))
        return v if n > 0 else -v

    def c(self, n):
        """The coefficient of e**(2*pi*i*n*x/period), for n of any sign."""
        n = _whole_number(n, "c(n)")
        a = self._coefficient(cos, abs(n))
        b = self._coefficient(sin, abs(n)) if n else Num(0)
        v = (a - I * b if n > 0 else a + I * b) / 2
        return self._rounded(v)

    def __call__(self, x, terms=None):
        """The sum of the series at x, up to `terms` waves."""
        terms = self.terms if terms is None else _terms_wanted(terms)
        if isinstance(x, (Expr, _Dual)):       # derivative() is asking
            f = self.formula(terms)
            return f.tree if isinstance(x, Expr) and x.key == Expr("x", 0).key else f(x)
        x, w = Num(x), 2 * Num.pi() / self.period
        total = self._coefficient(cos, 0) / 2
        for n in range(1, terms + 1):
            total += self._coefficient(cos, n) * cos(n * w * x)
            total += self._coefficient(sin, n) * sin(n * w * x)
        return self._rounded(total)

    def formula(self, terms=None):
        """The series up to `terms` waves, as a function that prints as a formula."""
        terms = self.terms if terms is None else _terms_wanted(terms)
        if terms in self._formulas:
            return self._formulas[terms]
        x, digits = Expr("x", 0), self.precision
        with _working(digits):
            ratio = _fraction_near(2 * Num.pi() / self.period, digits + 3)
            if ratio is not None:
                w = _s_div(_K(ratio[0]), _K(ratio[1]))
            else:                              # 2/period times pi
                w = _s_mul(_nice(2 / self.period, digits + 3), Expr("pi"))
            tree = _written(self._coefficient(cos, 0) / 2, digits)
            for n in range(1, terms + 1):
                inside = _s_mul(_s_mul(_K(n), w), x)
                for wave in (cos, sin):
                    value = self._coefficient(wave, n)
                    if value:
                        tree = _s_add(tree, _s_mul(_written(value, digits),
                                                   _call(wave.__name__, inside)))
        self._formulas[terms] = _Formula(_simplify(tree), ["x"])
        return self._formulas[terms]

    def energy(self, terms=None):
        """The sum of abs(c(n))**2 for n from -terms to terms. With more terms it goes up to the
        average of abs(f(x))**2 over a period, by Parseval's theorem."""
        terms = self.terms if terms is None else _terms_wanted(terms)
        total = abs(self._coefficient(cos, 0)) ** 2 / 2
        for n in range(1, terms + 1):
            total += abs(self._coefficient(cos, n)) ** 2 + abs(self._coefficient(sin, n)) ** 2
        return self._rounded(total / 2)

    def smoothed(self, method="fejer", terms=None, r=None):
        """A new series whose waves get smaller toward the last one, so that it doesn't swing past f
        next to a jump.

            S.smoothed()                  # Fejer: the average of the first sums, never past f
            S.smoothed("lanczos")         # follows f more closely
            S.smoothed("riesz")           # in between
            S.smoothed("vallee poussin")  # keeps the first half of the waves as they are
            S.smoothed("abel", r=0.9)     # wave n times r**n, as heat or a potential smooths it

        With t = n/(terms + 1), wave n is multiplied by 1 - t, sin(pi*t)/(pi*t), 1 - t**2, or
        min(1, 2 - 2*t)."""
        if method not in _SMOOTHER and method != "abel":
            raise ValueError(f"method must be one of {', '.join(_SMOOTHER)}, abel")
        if (r is None) != (method != "abel"):
            raise ValueError("abel needs r, and only abel")
        terms = self.terms if terms is None else _terms_wanted(terms)
        if method == "abel":
            r = Num(r)
            if not (r.is_real() and 0 <= r < 1):
                raise ValueError("r must be from 0 to below 1")
        found = {}
        for n in range(terms + 1):
            a, b = self._coefficient(cos, n), self._coefficient(sin, n) if n else Num(0)
            with _working(self.precision + 5):
                factor = 1 if not n else r ** n if method == "abel" else _SMOOTHER[method](Num(n) / (terms + 1))
                found["cos", n], found["sin", n] = a * factor, b * factor
        with _working(self.precision + 5):
            return _GivenSeries(found, self.lower, self.upper, terms, self.precision)

    def __repr__(self):
        return f"<Fourier series up to n = {self.terms}: {self.formula()}>"

    __str__ = __repr__


_SMOOTHER = {"fejer": lambda t: 1 - t,
             "lanczos": lambda t: sin(Num.pi() * t) / (Num.pi() * t),
             "riesz": lambda t: 1 - t * t,
             "vallee poussin": lambda t: min(Num(1), 2 - 2 * t)}


class _GivenSeries(FourierSeries):
    """A Fourier series whose coefficients are known: {("cos", n): a(n), ("sin", n): b(n)}. The rest are 0."""

    def __init__(self, found, lower, upper, terms, precision):
        super().__init__(None, lower, upper, terms, [], precision)
        self._found = found
        self.f = self.formula()

    def _coefficient(self, wave, n):
        return self._found.get((wave.__name__, n), Num(0))


def _terms_wanted(terms):
    terms = _whole_number(terms, "terms")
    if terms < 0:
        raise ValueError("terms must be 0 or more")
    return terms


def _written(v, digits, show=None):
    """v as part of a formula: 2/3, pi/2 or -4/pi**2 if that's what it is to that many digits, and else the number with show digits."""
    if v.is_real():
        for power in (0, -1, 1, -2, 2):
            f = _fraction_near(v / Num.pi() ** power, digits + 3)
            # with more digits than this, it's likely to be a coincidence
            if f is not None and abs(f[0]) * f[1] < 10 ** (digits // 2):
                return _s_mul(_s_div(_K(f[0]), _K(f[1])), _s_pow(Expr("pi"), _K(power)))
    return _as_expr(_round_to(v, abs(v), show or digits))


def fourier_series(f, lower=None, upper=None, terms=10, breaks=(), precision=None):
    """The Fourier series of a function that repeats.

    Parameters
    ----------
    f : function
        The function. Only its values between lower and upper matter.
    lower, upper : number, optional
        One period. It is -pi to pi if you leave them out.
    terms : int, optional
        How many waves to show and add up.
    breaks : list of number, optional
        Places where f jumps or has a corner. You don't need to list 0.
    precision : int, optional
        How many significant digits you want. 15 if left out.

    Returns
    -------
    FourierSeries
        The series. It prints as a formula, and you can call it.

    Raises
    ------
    ValueError
        If the limits, terms or breaks can't be used.
    TypeError
        If f isn't a function.

    See Also
    --------
    fourier_transform : For functions that don't repeat.
    fft : For a list of numbers.

    Notes
    -----
    With ``w = 2 pi / (upper - lower)``, the series is a(0)/2 plus the sum of a(n) cos(w n x) + b(n)
    sin(w n x) for n = 1, 2, 3, ...

    Examples
    --------
    >>> S = fourier_series(lambda x: x, terms=3)
    >>> S
    <Fourier series up to n = 3: lambda x: 2*sin(x) - sin(2*x) + 2*sin(3*x)/3>
    >>> S(1)
    0.867724548163356
    >>> S.b(5)
    0.4

    A square wave:

    >>> fourier_series(lambda x: 1 if x > 0 else -1, terms=5)
    <Fourier series up to n = 5: lambda x: 4*(sin(x) + sin(3*x)/3 + sin(5*x)/5)/pi()>
    """
    if not callable(f) or isinstance(f, Num):
        raise TypeError("f must be a function, like lambda x: x**2")
    precision, terms = _digits_wanted(precision), _terms_wanted(terms)
    with _working(precision + 5):              # enough digits of pi
        lower = -Num.pi() if lower is None else Num(lower)
        upper = Num.pi() if upper is None else Num(upper)
    if not (lower.is_real() and upper.is_real() and lower < upper):
        raise ValueError("lower and upper must be real, and lower below upper")
    breaks = sorted(set(_checked_breaks(breaks)))
    if any(not lower <= b <= upper for b in breaks):
        raise ValueError("breaks must be between lower and upper")
    return FourierSeries(f, lower, upper, terms, breaks, precision)
