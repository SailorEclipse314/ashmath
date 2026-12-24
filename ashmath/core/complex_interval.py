"""ComplexInterval: a rectangle in the complex plane that the true answer is sure to be in."""

from functools import wraps

from .arithmetic import _round, _top, _whole
from .num import Num
from .interval import DOWN, UP, Interval

__all__ = ["ComplexInterval"]


# ---------------------------------------------------------------------------
# For most functions, the real and the imaginary part each go only up or only
# down when x or y moves in one direction. So their largest and smallest values
# are at corners of the rectangle, or at places next to 0 that are easy to
# find. Those are worked out with real intervals, so rounding can't spoil them.
# ---------------------------------------------------------------------------

def _outwards(x, p):
    """x with its ends rounded outwards to p digits. Whole numbers stay exact."""
    low, high = x._ends
    return Interval._make((low if _whole(low) else _round(low, p, DOWN),
                           high if _whole(high) else _round(high, p, UP)))


def _with_digits(extra):
    """Work with this many extra digits, then round outwards."""
    def decorate(f):
        @wraps(f)
        def inner(self, *args):
            p = Num._p()
            Num.precision = p + (extra(self, p) if callable(extra) else extra)
            try:
                result = f(self, *args)
            finally:
                Num.precision = p
            if isinstance(result, ComplexInterval):
                return _box(_outwards(result.real, p), _outwards(result.imag, p))
            return result if result is NotImplemented else _outwards(result, p)
        return inner
    return decorate


def _digits_for_inverse(self, p):
    """Extra digits for ln, asin and the like. Close to 1, -1, i, -i or an axis they
    need twice as many as there are zeros in the distance."""
    distances = [end + n for part in (self.real, self.imag)
                 for end in (part.lower, part.upper) for n in (-1, 0, 1)]
    zeros = max([-_top(d._re) for d in distances if d] + [0])
    return p + 20 + 2 * min(zeros, 1000)


def _nearest(x):
    """The size of the number closest to 0 in x, and of the one furthest away."""
    size = abs(x)
    return size.lower, size.upper


def _hull(parts):
    parts = list(parts)
    result = parts[0]
    for part in parts[1:]:
        result = result | part
    return result


def _box(re, im):
    new = object.__new__(ComplexInterval)
    new._re, new._im = re, im
    return new


def _half_pi():
    return Interval.pi() / 2


def _angle(x, y):
    """The angle of the point (x, y), for two Nums."""
    if x == 0 and y == 0:
        return Interval(0)
    if y == 0:
        return Interval(0) if x > 0 else Interval.pi()
    if x > 0 and abs(y) <= x:
        return (Interval(y) / x).atan()
    side = _half_pi() if y > 0 else -_half_pi()
    return side - (Interval(x) / y).atan()


def _length(x, y):
    return (Interval(x) ** 2 + Interval(y) ** 2).sqrt()


def _root_part(x, y):
    """The real part of sqrt(x + iy), for two Nums."""
    if y == 0:
        return Interval(x).sqrt() if x > 0 else Interval(0)
    if x >= 0:
        return ((_length(x, y) + x) / 2).sqrt()
    return Interval(abs(y)) / (2 * (_length(x, y) - x)).sqrt()


def _reciprocal_part(c, d):
    """The range of c / (c**2 + d**2) for two Intervals that aren't both 0."""
    values = []
    for v in _nearest(d):
        for u in [c.lower, c.upper] + [s for s in (v, -v) if s in c]:
            values.append(Interval(u) / (Interval(u) ** 2 + Interval(v) ** 2))
    return _hull(values)


def _signed(size, y):
    """The range of a part that is a size for y >= 0, and minus that size for y < 0.
    size(near, far) gives the range of the size when |y| goes from near to far."""
    if y.lower >= 0:
        return size(y.lower, y.upper)
    if y.upper < 0:
        return -size(-y.upper, -y.lower)
    return -size(Num(0), -y.lower) | size(Num(0), y.upper)


class ComplexInterval:
    """All the complex numbers x + i*y with x in one Interval and y in another.

    They make a rectangle in the complex plane. Whatever numbers you take from the rectangles you
    start with, the answer is sure to be in the one you get.

    Parameters
    ----------
    real : number, str, Interval or ComplexInterval
        The real parts. Without imag it can also be complex: ``ComplexInterval("3+4i")`` is the one
        number 3 + 4i.
    imag : number, str or Interval, optional
        The imaginary parts.

    Raises
    ------
    ValueError
        If you give both and real isn't real.

    See Also
    --------
    Interval : The same for real numbers.
    proven_zeros : All the zeros of a complex function in a region, with proof.

    Notes
    -----
    It works with ``+ - * / **`` and abs, with sqrt, exp, ln, sin and the other functions Interval
    works with, and also with real, imag, arg and conjugate. You can mix it with numbers and
    Intervals.

    Functions such as ln and sqrt jump where a branch cut is, for example at the negative numbers.
    A rectangle across a cut gives one that holds the values on both sides.

    A rectangle can only be wider than the true shape of the answers, which may be round or turned.
    That adds up, so small rectangles give better answers.

    z == w asks if both are the same rectangle. w in z asks if z holds all of w.

    Examples
    --------
    >>> z = ComplexInterval(Interval(1, 2), Interval(0, 1))
    >>> z + I
    ComplexInterval(Interval('1', '2'), Interval('1', '2'))
    >>> abs(z)
    Interval('1', '2.2360679774997896964091736687312762354406183596116')
    >>> 1.5 + 0.5*I in z
    True
    >>> -1 in exp(ComplexInterval(0, Interval.pi()))
    True
    """

    __slots__ = ("_re", "_im")

    def __init__(self, real, imag=0):
        re, im = self._read(real)
        if not (isinstance(imag, int) and imag == 0):
            if im != 0:
                raise ValueError("with two arguments, both must be real")
            im = Interval(imag)
        self._re, self._im = re, im

    @staticmethod
    def _read(value):
        if isinstance(value, ComplexInterval):
            return value._re, value._im
        if isinstance(value, Interval):
            return value, Interval(0)
        value = Num(value)
        return Interval(value.real), Interval(value.imag)

    @staticmethod
    def _other(value):
        """Turn the other side of an operator into a ComplexInterval, or None if it can't."""
        if isinstance(value, ComplexInterval):
            return value
        if not isinstance(value, Interval):
            value = Num._other(value)
        return None if value is None else ComplexInterval(value)

    # ---- parts ----

    @property
    def real(self):
        """The real parts, an Interval."""
        return self._re

    @property
    def imag(self):
        """The imaginary parts, an Interval."""
        return self._im

    @property
    def midpoint(self):
        """The number in the middle, a Num."""
        return Num(self._re.midpoint, self._im.midpoint)

    @property
    def width(self):
        """The longer side."""
        return max(self._re.width, self._im.width)

    def is_real(self):
        """Is the imaginary part just 0?"""
        return self._im == 0

    def _has_zero(self):
        return 0 in self._re and 0 in self._im

    def conjugate(self):
        """The rectangle mirrored in the real axis."""
        return _box(self._re, -self._im)

    def _times_i(self):
        return _box(-self._im, self._re)

    def _over_i(self):
        return _box(self._im, -self._re)

    @_with_digits(10)
    def __abs__(self):
        """The distances from 0, an Interval."""
        (a, b), (c, d) = _nearest(self._re), _nearest(self._im)
        return _length(a, c) | _length(b, d)

    @_with_digits(10)
    def arg(self):
        """Angles in radians, from -pi to pi, an Interval."""
        x, y = self._re, self._im
        if self._across_cut():
            return -Interval.pi() | Interval.pi()
        return _hull(_angle(a, b) for a in (x.lower, x.upper) for b in (y.lower, y.upper))

    # ---- arithmetic ----

    def __pos__(self):
        return self

    def __neg__(self):
        return _box(-self._re, -self._im)

    def __add__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        return _box(self._re + other._re, self._im + other._im)

    __radd__ = __add__

    def __sub__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else self + -other

    def __rsub__(self, other):
        return -self + other

    @_with_digits(10)
    def __mul__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        (a, b), (c, d) = (self._re, self._im), (other._re, other._im)
        return _box(a * c - b * d, a * d + b * c)

    __rmul__ = __mul__

    @_with_digits(10)
    def _reciprocal(self):
        if self._has_zero():
            raise ZeroDivisionError("division by zero" if self.width == 0
                                    else "division by an interval that contains 0")
        return _box(_reciprocal_part(self._re, self._im), -_reciprocal_part(self._im, self._re))

    @_with_digits(10)
    def __truediv__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        c, d = other._re, other._im
        if other.is_real():
            return _box(self._re / c, self._im / c)
        result = self * other._reciprocal()
        size = c ** 2 + d ** 2                             # not 0, or it would have raised
        if 0 in size:
            return result
        top = self * other.conjugate()
        return result & _box(top._re / size, top._im / size)

    def __rtruediv__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other / self

    def __pow__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        if other.is_real():
            n = other._re
            if n.lower == n.upper and n.lower.is_integer():
                n = int(n.lower)
                if n < 0:
                    if self._has_zero():
                        raise ZeroDivisionError("zero can't be raised to a negative power")
                    return self._reciprocal()._whole_power(-n)
                return self._whole_power(n)
            if n == Interval("0.5"):
                return self.sqrt()
        if self._has_zero():
            raise ZeroDivisionError("an interval that contains 0 can only be raised to a whole "
                                    "number or to 0.5")
        return self._general_power(other)

    def __rpow__(self, other):
        other = self._other(other)
        return NotImplemented if other is None else other ** self

    @_with_digits(20)
    def _general_power(self, other):
        """e**(other * ln(self)), with enough digits for the size of that."""
        size = abs(other * self.ln()).upper
        Num.precision += min(max(0, _top(size._re) + 1), 1000)
        result = (other * self.ln()).exp()
        if self.width and not self._across_cut():
            result = self._closer(result, lambda z: (other * z.ln()).exp(), other * result / self)
        return result

    @_with_digits(15)
    def _whole_power(self, n):
        if n == 0:
            return _box(Interval(1), Interval(0))
        if n == 1:
            return self
        if self.is_real():
            return _box(self._re ** n, Interval(0))
        Num.precision += len(str(n))
        result = self._multiplied(n)
        if self.width and n > 2:
            result = self._closer(result, lambda z: z._multiplied(n), n * self._multiplied(n - 1))
        return result

    def _closer(self, result, f, slope):
        """The part of result, which holds f(z) for all z here, that the mean value
        theorem allows: f(z) is in f(m) + f'(Z)*(Z - m). slope holds f'(Z), and
        there may be no branch cut in between."""
        m = ComplexInterval(self.midpoint)
        return result & (f(m) + slope * (self - m))

    def _across_cut(self):
        """Does this hold negative numbers and also numbers just below them?"""
        return self._re.lower < 0 and self._im.lower < 0 <= self._im.upper

    def _multiplied(self, n):
        """self ** n for n >= 1, by repeated squaring."""
        result, square = None, self
        while n:
            if n % 2:
                result = square if result is None else result * square
            n //= 2
            if n:
                x, y = square._re, square._im
                square = _box(x ** 2 - y ** 2, 2 * x * y)
        return result

    # ---- functions ----

    @_with_digits(10)
    def sqrt(self):
        """The principal square root."""
        x, y = self._re, self._im
        near, far = _nearest(y)
        re = _root_part(x.lower, near) | _root_part(x.upper, far)

        def size(near, far):      # the imaginary part of sqrt(x+iy) is the real one of sqrt(-x+iy)
            return _root_part(-x.upper, near) | _root_part(-x.lower, far)
        return _box(re, _signed(size, y))

    @_with_digits(20)
    def root(self, n):
        """The principal n-th root."""
        if not isinstance(n, int) or n < 1:
            raise ValueError("n must be a whole number, 1 or more")
        if n == 1:
            return self
        if self.is_real() and self._re.lower >= 0:
            return _box(self._re.root(n), Interval(0))
        if self._has_zero():
            size = abs(self).root(n).upper
            return _box(Interval(-size, size), Interval(-size, size))
        result = (self.ln() / n).exp()
        if self.width and not self._across_cut():
            result = self._closer(result, lambda z: (z.ln() / n).exp(), result / (n * self))
        return result

    @_with_digits(10)
    def exp(self):
        """e to these powers."""
        size = self._re.exp()
        return _box(size * self._im.cos(), size * self._im.sin())

    @_with_digits(_digits_for_inverse)
    def ln(self):
        """The natural log."""
        if self._has_zero():
            raise ValueError("log needs an interval that doesn't contain 0")
        (a, b), (c, d) = _nearest(self._re), _nearest(self._im)
        size = (Interval(a) ** 2 + Interval(c) ** 2) | (Interval(b) ** 2 + Interval(d) ** 2)
        return _box(size.ln() / 2, self.arg())

    @_with_digits(10)
    def log(self, base=10):
        """The log in any base, 10 if left out."""
        base = self._other(base)
        if base is None:
            raise TypeError("base must be a number")
        return self.ln() / base.ln()

    @_with_digits(10)
    def sin(self):
        """The sine, in radians."""
        x, y = self._re, self._im
        return _box(x.sin() * y.cosh(), x.cos() * y.sinh())

    @_with_digits(10)
    def cos(self):
        """The cosine, in radians."""
        x, y = self._re, self._im
        return _box(x.cos() * y.cosh(), -(x.sin() * y.sinh()))

    def sinh(self):
        """The hyperbolic sine."""
        return self._times_i().sin()._over_i()

    def cosh(self):
        """The hyperbolic cosine."""
        return self._times_i().cos()

    def _quotient(self, top, bottom, other_way, name):
        """top / bottom, or other_way() if that's better."""
        results = []
        for way in (lambda: getattr(self, top)() / getattr(self, bottom)(), other_way):
            try:
                results.append(way())
            except ZeroDivisionError:
                pass
        if not results:
            raise ZeroDivisionError(f"{name} may be infinite somewhere in this interval")
        return results[0] & results[-1]

    @_with_digits(20)
    def tan(self):
        """The tangent, in radians."""
        def by_exp():                                      # -i + 2i / (e**(2iz) + 1)
            return (2 / ((2 * self._times_i()).exp() + 1) - 1)._times_i()
        result = self._quotient("sin", "cos", by_exp, "tan")
        return self._closer(result, lambda z: z.tan(), 1 + result ** 2) if self.width else result

    @_with_digits(20)
    def cot(self):
        """The cotangent, cos/sin, in radians."""
        def by_exp():                                      # i + 2i / (e**(2iz) - 1)
            return (2 / ((2 * self._times_i()).exp() - 1) + 1)._times_i()
        result = self._quotient("cos", "sin", by_exp, "cot")
        return self._closer(result, lambda z: z.cot(), -1 - result ** 2) if self.width else result

    def tanh(self):
        """The hyperbolic tangent."""
        return self._times_i().tan()._over_i()

    @_with_digits(10)
    def sec(self):
        """The secant, 1/cos, in radians."""
        return 1 / self.cos()

    @_with_digits(10)
    def csc(self):
        """The cosecant, 1/sin, in radians."""
        return 1 / self.sin()

    # With a = (|z+1| + |z-1|)/2 and b = x/a, the real part of asin(z) is asin(b)
    # and the imaginary part is acosh(a), or minus that below the real axis.
    # a goes up with |x| and |y|. b goes up with x, and towards 0 with |y|.

    @staticmethod
    def _a(x, y):
        a = (_length(x + 1, y) + _length(x - 1, y)) / 2
        return a if a.lower >= 1 else Interval(1, max(a.upper, Num(1)))

    def _b(self, near, far):
        """The range of b when |y| goes from near to far."""
        x = self._re
        low = Interval(x.lower) / self._a(x.lower, far if x.lower >= 0 else near)
        high = Interval(x.upper) / self._a(x.upper, near if x.upper >= 0 else far)
        return (low | high) & Interval(-1, 1)

    def _acosh_a(self, near, far):
        """The range of acosh(a) when |y| goes from near to far."""
        left, right = _nearest(self._re)
        return self._a(left, near).acosh() | self._a(right, far).acosh()


    @_with_digits(_digits_for_inverse)
    def asin(self):
        """The inverse sine."""
        return _box(self._b(*_nearest(self._im)).asin(), _signed(self._acosh_a, self._im))

    @_with_digits(_digits_for_inverse)
    def acos(self):
        """The inverse cosine."""
        return _box(self._b(*_nearest(self._im)).acos(), -_signed(self._acosh_a, self._im))

    def asinh(self):
        """The inverse hyperbolic sine."""
        return self._times_i().asin()._over_i()

    @_with_digits(_digits_for_inverse)
    def acosh(self):
        """The inverse hyperbolic cosine."""
        return _box(self._acosh_a(*_nearest(self._im)),
                    _signed(lambda near, far: self._b(near, far).acos(), self._im))

    @_with_digits(_digits_for_inverse)
    def atan(self):
        """The inverse tangent."""
        x, y = self._re, self._im
        if 0 in x and (1 in y or -1 in y):
            raise ValueError("atan is infinite at i and -i")
        if x.upper <= 0 and y.lower < -1:                  # beside or on the lower cut
            return -(-self).atan()
        # The real part is half the angle of 1-y + ix plus that of 1+y + ix. It
        # turns around only where x**2 = y**2 - 1.
        if x.lower < 0 <= x.upper and y.upper > 1 or x.lower <= 0 <= x.upper and y.lower < -1:
            re = -_half_pi() | _half_pi()                  # across a cut
        else:
            values = []
            for v in map(Interval, _nearest(y)):
                places = [Interval(x.lower), Interval(x.upper)]
                if v.lower > 1:
                    turn = (v ** 2 - 1).sqrt()
                    places += _common(x, turn) + _common(x, -turn)
                values += [(_box(1 - v, u).arg() + _box(1 + v, u).arg()) / 2 for u in places]
            re = _hull(values)
        # The imaginary part is ln(|z+i| / |z-i|) / 2. It gets closer to 0 with |x|,
        # and turns around only where y**2 = 1 + x**2.
        values = []
        for u in map(Interval, _nearest(x)):
            turn = (1 + u ** 2).sqrt()
            for v in [Interval(y.lower), Interval(y.upper)] + _common(y, turn) + _common(y, -turn):
                values.append(((u ** 2 + (1 + v) ** 2) / (u ** 2 + (1 - v) ** 2)).ln() / 4)
        return _box(re, _hull(values))

    def atanh(self):
        """The inverse hyperbolic tangent."""
        x, y = self._re, self._im
        if 0 in y and (1 in x or -1 in x):
            raise ValueError("atanh is infinite at 1 and -1")
        # On its cuts, atanh has the values from above. For x > 1, those of atan
        # are from the other side.
        if x.upper > 1 and y.lower >= 0:
            return self.conjugate()._times_i().atan()._over_i().conjugate()
        result = self._times_i().atan()._over_i()
        return result | result.conjugate() if x.upper > 1 and y.upper == 0 else result

    # ---- comparing ----

    def __eq__(self, other):
        other = self._other(other)
        if other is None:
            return NotImplemented
        return self._re == other._re and self._im == other._im

    def __hash__(self):
        if self.width == 0:
            return hash(self.midpoint)
        return hash(self._re) if self.is_real() else hash((self._re, self._im))

    def _no_order(self, other):
        raise TypeError("complex numbers have no order; compare abs() instead")

    __lt__ = __le__ = __gt__ = __ge__ = _no_order

    def __bool__(self):
        if self._has_zero() and self.width:
            raise ValueError("can't tell if this is zero, because the interval contains 0")
        return not self._has_zero()

    # ---- as a set of numbers ----

    def __contains__(self, other):
        """Is this number, or all of this rectangle, in here?"""
        re, im = self._read(other)
        return re in self._re and im in self._im

    def __and__(self, other):
        """The part that both have. A ValueError if there is none."""
        other = self._other(other)
        if other is None:
            return NotImplemented
        return _box(self._re & other._re, self._im & other._im)

    def __or__(self, other):
        """The smallest rectangle that holds both."""
        other = self._other(other)
        if other is None:
            return NotImplemented
        return _box(self._re | other._re, self._im | other._im)

    __rand__, __ror__ = __and__, __or__

    # ---- display ----

    def __str__(self):
        return f"{self._re} + {self._im}i"

    def __repr__(self):
        return f"ComplexInterval({self._re!r}, {self._im!r})"

    def __format__(self, spec):
        """f'{z:.10f}' and f'{z:.10}' round the ends outwards, as for Interval."""
        if spec.startswith("."):
            return f"{self._re:{spec}} + {self._im:{spec}}i"
        return format(str(self), spec)

    def __reduce__(self):      # for pickle and copy
        return ComplexInterval, (self._re, self._im)


def _common(x, y):
    """[the numbers in both], or [] if there are none."""
    try:
        return [x & y]
    except ValueError:
        return []
