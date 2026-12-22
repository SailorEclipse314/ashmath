"""Working with extra digits, then rounding the answer back."""

from .arithmetic import ZERO, _round, _to_int, _top
from .num import Num
from .expressions import Expr, _as_expr, _K, _s_div, _s_neg
from .slopes import _slopes_too

__all__ = []


def _round_to(value, size, digits):
    """value to `digits` significant digits, dropping anything below
    size * 10**-digits (that part is just rounding noise)."""
    if not size:
        return Num(0)
    floor = _top(size._re) - digits                 # smallest digit that counts
    parts = []
    for x in value._z:
        if not x[0] or _top(x) < floor:
            parts.append(ZERO)
        else:
            parts.append(_round(x, min(digits, _top(x) - floor + 1)))
    return Num._make(tuple(parts))


def _fraction_near(x, digits):
    """p/q close to x (to `digits` digits) with a small q, or None."""
    if not x:
        return 0, 1
    tolerance = abs(x) * Num(10) ** -(digits - 2)
    h0, h1, k0, k1 = 0, 1, 1, 0
    rest = x
    for _ in range(40):
        a = int(rest) if rest >= 0 else -int(-rest) - (1 if rest != int(rest) else 0)
        h0, h1 = h1, a * h1 + h0
        k0, k1 = k1, a * k1 + k0
        if k1 > 10 ** 6:
            return None
        if abs(x - Num(h1) / k1) <= tolerance:
            return h1, k1
        gap = rest - a
        if not gap:
            return None
        rest = 1 / gap
    return None


def _nice(x, digits, show=None):
    """A real number as a formula: 1/3 or sqrt(2) when that's what it is
    (to `digits` digits); otherwise the number, rounded to `show` digits."""
    x = Num(x)
    if not x:
        return _K(0)
    f = _fraction_near(x, digits)
    if f is not None:
        return _s_div(_K(f[0]), _K(f[1]))
    f = _fraction_near(x * x, digits)              # a square root of a fraction?
    if f is not None and f[0] > 0:
        root_part = Expr("f", "sqrt", _s_div(_K(f[0]), _K(f[1])))
        return root_part if x > 0 else _s_neg(root_part)
    return _as_expr(_round_to(x, abs(x), show or digits))


def _whole_number(n, what):
    """n as a Python int, or a clear error."""
    if isinstance(n, bool):
        raise TypeError(f"{what} needs a whole number")
    if isinstance(n, int):
        return n
    if isinstance(n, Num) and n.is_integer():
        return int(n)
    if isinstance(n, float) and n == int(n):
        return int(n)
    raise ValueError(f"{what} needs a whole number, not {n}")


def _special(fn):
    """Work with extra digits, round the answer back."""
    def inner(*args, **kwargs):
        old = Num.precision
        Num.precision = old + 20
        try:
            result = fn(*args, **kwargs)
        finally:
            Num.precision = old
        return result + 0 if isinstance(result, Num) else result
    inner.__name__, inner.__doc__ = fn.__name__, fn.__doc__
    return _slopes_too(inner)


def _is_pole(z):
    """Is z 0, -1, -2, ...?"""
    return z.is_real() and z.is_integer() and z <= 0


def _special_guard(fn):
    def inner(*args, **kwargs):
        old = Num.precision
        Num.precision = old + 15
        try:
            result = fn(*args, **kwargs)
        finally:
            Num.precision = old
        return result + 0 if isinstance(result, Num) else result
    inner.__name__, inner.__doc__ = fn.__name__, fn.__doc__
    return _slopes_too(inner)


def _whole_order(nu):
    return nu.is_real() and nu.is_integer()


def _limit_in_order(nu, f, target=None):
    """f at nu, or (for whole orders, where the formula is 0/0) the limit,
    by nudging the order at extra precision and checking. target is the
    number of digits needed (the working precision may include more, for
    cancellation)."""
    if not _whole_order(nu):
        # close to a whole order, the formula loses as many digits as the gap is small
        return _with_digits(-_log10_size(nu - round(nu.real)), f, nu)
    old = Num.precision
    target = old if target is None else target
    try:
        for more in (0, target, 3 * target):     # more digits if the value is nearly 0
            Num.precision = old + target + 40 + 2 * more
            nudge = Num(10) ** -(target + 20 + more)
            a, b = f(nu + nudge), f(nu - nudge)
            if abs(a - b) <= (abs(b) + Num(10) ** -(target + 10 + more)) * Num(10) ** -(target + 2):
                return (a + b) / 2
        raise ArithmeticError("couldn't settle the value at a whole order")
    finally:
        Num.precision = old


def _big_cutoff():
    """|z| past which the large-z expansions of E1 (and |z|**2 for erfc)
    reach the working precision."""
    return Num(Num.precision + 5) * Num("2.31") + 10


def _asym_series(ratio, limit=None):
    """1 + t1 + t2 + ... with t_k = t_{k-1} * ratio(k), summed while the
    terms shrink; None if they start growing before reaching the precision."""
    tiny = Num(10) ** -(Num.precision + 3)
    total, term = Num(1), Num(1)
    previous = None
    k = 1
    while True:
        term = term * ratio(k)
        size = abs(term)
        if size <= tiny * abs(total):
            return total + term
        if previous is not None and size > previous:
            return None
        total += term
        previous = size
        k += 1
        if limit and k > limit:
            return None


def _with_digits(extra, fn, *args):
    """fn(*args) worked out with extra digits."""
    old = Num.precision
    Num.precision = old + max(0, _to_int(Num(extra)._re) + 1)
    try:
        args = [a + 0 if isinstance(a, Num) else a for a in args]
        return fn(*args)
    finally:
        Num.precision = old


def _real_part_if(flag, value):
    return value.real if flag else value


def _log10_size(x):
    """Roughly log10 |x| (0 for x = 0)."""
    x = abs(Num(x))
    return _top(x._re) if x else 0


def _accurate_sum(terms):
    """The sum of terms(), redone with extra digits if the terms cancel."""
    old = Num.precision
    added = 0
    try:
        for _ in range(4):
            parts = terms()
            total = sum(parts, Num(0))
            biggest = max((abs(p) for p in parts), default=Num(0))
            if not total or not biggest:
                return total
            lost = _log10_size(biggest) - _log10_size(total)
            if lost <= added + 2:
                return total
            added = lost + 5
            Num.precision = old + added
        return total
    finally:
        Num.precision = old
