"""use_floats: the functions give ordinary 16-digit floats instead of Nums, and are a lot faster.

The rest of ashmath never notices. Only the functions that you get with ``from ashmath import *`` look at the switch: each
of them is a thin layer over the real one (`_layers`). If floats are on, and it gets ordinary numbers, the layer either uses float
code of its own (`_DIRECT`), or runs the real function with Nums and turns what comes out into floats. While the real one runs, the
switch is off, so that functions you give it, and the code inside it, see Nums as always.
"""

from functools import wraps
from inspect import signature
from types import FunctionType

from ..calculus.series import _Infinity
from ..core import float_functions as floats
from ..core.num import Num
from ..core.state import _floats, _proving, _proving_complex, _tracing
from .devices import _Setting

__all__ = ["use_floats"]

_DIGITS = 17          # of Nums on the way to a float, so that rounding them twice costs nothing
_LARGEST = 1.7976931348623157e308


def use_floats(on=True):
    """Trade digits for speed: functions give ordinary floats with 16 digits instead of Nums.

    Parameters
    ----------
    on : bool, optional
        True to turn it on, False to turn it off again.

    Returns
    -------
    setting
        You can ignore it, or use it in a with statement, after which everything is as it was before.

    Raises
    ------
    TypeError
        If on isn't True or False.

    See Also
    --------
    FloatArray : Long lists of floats, also on a graphics card.
    use_device : A graphics card for arrays and fast matrices.
    use_cores : How many cores of the processor to use.
    parallel_map : Your own function on all cores.

    Notes
    -----
    It is off at the start, and then everything has Num.precision digits. While it is on:

    - Functions such as `sin`, `gamma`, `mean`, `integral` and `find_root` give floats and complexes if you give them ordinary numbers.
      `sin`, `exp`, `gamma`, `erf` and the like are 40 to 200 times as fast. `integral` and `find_root` work with floats too if the function is a
      smooth one, 10 to 90 times as fast. Others, such as `besselj`, still work with Nums inside. Those gain little or nothing.
    - What you give as a Num stays one, so ``sin(Num(2))`` is a Num.
    - Matrices that you make are fast ones, as with ``fast=True``, if all of their numbers are numbers.
    - Num.precision is 17 and everything else, such as the methods of classes, uses Nums with that many digits. The old precision comes back when you turn it off.
    - A number that is too large for a float, such as exp(1000), is still a Num.

    Floats round after every step. In long calculations, or when nearly equal numbers are subtracted, fewer than 16 digits
    are right, and nothing warns you. Leave it off when the digits matter.

    Examples
    --------
    >>> with use_floats():
    ...     print(type(sin(3)).__name__, sin(3))
    float 0.1411200080598672
    >>> sin(3)
    0.14112000805986722210074480280811027984693326425227

    For a whole program, turn it on at the top:

    >>> setting = use_floats()
    >>> sqrt(-2), integral(0, 1, lambda x: exp(-x*x))
    (1.414213562373095j, 0.746824132812427)
    >>> setting = use_floats(False)
    """
    if not isinstance(on, bool):
        raise TypeError("use_floats takes True or False")
    before = _floats[0], Num.precision, _kept[0]
    if on and not _floats[0]:
        _kept[0], Num.precision = Num.precision, _DIGITS
    elif not on and _floats[0]:
        Num.precision = _kept[0]
    _floats[0] = int(on)

    def undo():
        _floats[0], Num.precision, _kept[0] = before
    return _Setting("<16-digit floats>" if on else f"<Nums with {Num.precision} digits>", undo)


_kept = [50]          # Num.precision from before


# ---------------------------------------------------------------------------
# From Nums to floats
# ---------------------------------------------------------------------------

def _as_float(x):
    """A result with floats in place of its Nums, also inside lists, tuples and dicts."""
    kind = type(x)
    if kind is Num:
        try:
            y = float(x)
        except (TypeError, ValueError, OverflowError):      # complex, or too large
            return x if abs(x) > _LARGEST else complex(x)
        return y if -_LARGEST <= y <= _LARGEST else x
    if kind in (list, tuple):
        return kind(_as_float(v) for v in x)
    if kind is dict:
        return {k: _as_float(v) for k, v in x.items()}
    return x


def _slowly(f, args, more):
    """The real function, with the switch off while it runs."""
    _floats[0] = 0
    try:
        result = f(*args, **more)
    finally:
        _floats[0] = 1
    for x in args:
        if isinstance(x, Num):              # the user asked for Nums by giving one. inf isn't a Num
            return result
    return _as_float(result)


# ---------------------------------------------------------------------------
# The layers
# ---------------------------------------------------------------------------

def _finished(layer, f):
    layer = wraps(f)(layer)
    layer.__module__ = "ashmath"            # where pickle finds it
    return layer


def _of_one(f, direct, complexes):
    """The layer for a function of one number, such as sin."""
    def layer(z):
        if _floats[0] and not _tracing[0] and not _proving[0]:
            kind = type(z)
            try:
                if kind is float or kind is int:
                    return direct(z)
                if kind is complex and complexes:
                    return complexes(z)
            except (ValueError, OverflowError, ZeroDivisionError):
                pass                        # sqrt(-2) is complex, exp(1000) is too large, and so on
            return _slowly(f, (z,), {})
        return f(z)
    return _finished(layer, f)


def _of_none(f):
    """The layer for a constant, such as pi."""
    found = []

    def layer():
        if _floats[0] and not _tracing[0] and not _proving[0]:
            if not found:
                found.append(_slowly(f, (), {}))
            return found[0]
        return f()
    return _finished(layer, f)


def _of_any(f, direct=None):
    """The layer for any other function. direct gives None if it can't do it."""
    def layer(*args, **more):
        if _floats[0] and not _tracing[0] and not _proving[0] and not _proving_complex[0]:
            if direct:
                try:
                    result = direct(*args, **more)
                except (ValueError, TypeError, ArithmeticError, AttributeError, IndexError):
                    result = None
                if result is not None:
                    return result
            return _slowly(f, args, more)
        return f(*args, **more)
    return _finished(layer, f)


# ---------------------------------------------------------------------------
# Float code for the most common functions
# ---------------------------------------------------------------------------

def _plain(*numbers):
    """Are these all ordinary finite numbers?"""
    for x in numbers:
        if type(x) is not float and type(x) is not int or not -_LARGEST <= x <= _LARGEST:
            return False
    return True


def _turned(f):
    """f(1/x), for asec and so on."""
    return lambda x: f(1 / x)


def _below(f):
    """1/f(x), for sec and so on."""
    return lambda x: 1 / f(x)


def _sign(x):
    return (x > 0) - (x < 0)


def _loggamma(x):
    if x <= 0:
        raise ValueError
    return floats.lgamma(x)


_ONE = {
    "sqrt": (floats.sqrt, floats.complex_sqrt), "exp": (floats.exp, floats.complex_exp), "ln": (floats.log, floats.complex_log),
    "sin": (floats.sin, floats.complex_sin), "cos": (floats.cos, floats.complex_cos), "tan": (floats.tan, floats.complex_tan),
    "sec": (_below(floats.cos), _below(floats.complex_cos)), "csc": (_below(floats.sin), _below(floats.complex_sin)),
    "cot": (_below(floats.tan), _below(floats.complex_tan)),
    "asin": (floats.asin, None), "acos": (floats.acos, None), "atan": (floats.atan, None),
    "asec": (_turned(floats.acos), None), "acsc": (_turned(floats.asin), None), "acot": (_turned(floats.atan), None),
    "sinh": (floats.sinh, floats.complex_sinh), "cosh": (floats.cosh, floats.complex_cosh), "tanh": (floats.tanh, floats.complex_tanh),
    "sech": (_below(floats.cosh), _below(floats.complex_cosh)), "csch": (_below(floats.sinh), _below(floats.complex_sinh)),
    "coth": (_below(floats.tanh), _below(floats.complex_tanh)),
    "asinh": (floats.asinh, None), "acosh": (floats.acosh, None), "atanh": (floats.atanh, None),
    "floor": (floats.floor, None), "ceil": (floats.ceil, None), "sign": (_sign, None),
    "real": (float, lambda z: z.real), "imag": (lambda x: 0.0, lambda z: z.imag),
    "conjugate": (float, complex.conjugate), "arg": (None, floats.phase),
    "gamma": (floats.gamma, None), "loggamma": (_loggamma, None), "erf": (floats.erf, None), "erfc": (floats.erfc, None),
}


def _atan2(y, x):
    return floats.atan2(y, x) if _plain(y, x) and (x or y) else None


def _log(z, base=10):
    if not _plain(z, base):
        return None
    return floats.log10(z) if base == 10 else floats.log2(z) if base == 2 else floats.log(z) / floats.log(base)


def _root(z, n):
    if type(n) is not int or n < 1 or not _plain(z) or z <= 0:
        return None
    if n < 4:
        return float(z) if n == 1 else floats.sqrt(z) if n == 2 else floats.cbrt(z)
    r = floats.pow(z, 1 / n)
    return r - r * ((floats.pow(r, n) - z) / (n * z))


_ROOT_2_PI = 2.5066282746310007


def _normal_pdf(x, mean=0, sd=1):
    if not _plain(x, mean, sd) or sd <= 0:
        return None
    z = (x - mean) / sd
    return floats.exp(-z * z / 2) / (sd * _ROOT_2_PI)


def _normal_cdf(x, mean=0, sd=1, upper=False):
    if not _plain(x, mean, sd) or sd <= 0 or type(upper) is not bool:
        return None
    z = (x - mean) / (sd * 1.4142135623730951)
    return floats.erfc(z if upper else -z) / 2


def _mean(data):
    if type(data) not in (list, tuple) or not data or not _plain(*data):
        return None
    return floats.fsum(data) / len(data)


def _variance(data, population=False):
    middle = _mean(data)
    n = len(data) - (not population)
    if middle is None or n < 1 or type(population) is not bool:
        return None
    apart = [x - middle for x in data]
    return (floats.fsum([d * d for d in apart]) - floats.fsum(apart) ** 2 / len(data)) / n


def _standard_deviation(data, population=False):
    found = _variance(data, population)
    return None if found is None else floats.sqrt(found)


def _median(data):
    if type(data) not in (list, tuple) or not data or not _plain(*data):
        return None
    data, n = sorted(data), len(data)
    return float(data[n // 2]) if n % 2 else data[n // 2 - 1] / 2 + data[n // 2] / 2


def _covariance(xs, ys, population=False):
    a, b = _mean(xs), _mean(ys)
    n = len(xs) - (not population)
    if a is None or b is None or len(xs) != len(ys) or n < 1 or type(population) is not bool:
        return None
    return floats.fsum([(x - a) * (y - b) for x, y in zip(xs, ys)]) / n


# The Gauss-Kronrod rule with 21 points: places, their weights, and the weights of the 10 that are also places of Gauss's rule.
_PLACES = (0.9956571630258081, 0.9739065285171717, 0.9301574913557082, 0.8650633666889845, 0.7808177265864169, 0.6794095682990244,
           0.5627571346686047, 0.4333953941292472, 0.2943928627014602, 0.14887433898163122)
_WEIGHTS = (0.011694638867371874, 0.032558162307964725, 0.054755896574351995, 0.07503967481091996, 0.0931254545836976, 0.10938715880229764,
            0.12349197626206584, 0.13470921731147334, 0.14277593857706009, 0.1477391049013385)
_MIDDLE = 0.1494455540029169
_GAUSS = (0.06667134430868814, 0.1494513491505806, 0.21908636251598204, 0.26926671930999635, 0.29552422471475287)
_RULE = tuple((x, w, _GAUSS[i // 2] if i % 2 else 0.0) for i, (x, w) in enumerate(zip(_PLACES, _WEIGHTS)))


def _piece(f, a, b):
    """(how unsure, a, b, the integral of f from a to b, the integral of \\|f\\|)."""
    middle, half = (a + b) / 2, (b - a) / 2
    value = f(middle)
    if type(value) is not float and type(value) is not int:
        raise TypeError
    total, size, rough, seen = _MIDDLE * value, _MIDDLE * abs(value), 0.0, [(_MIDDLE, value)]
    for x, w, g in _RULE:
        u, v = f(middle - half * x), f(middle + half * x)
        both = u + v
        total += w * both
        rough += g * both
        size += w * (abs(u) + abs(v))
        seen.append((w, u))
        seen.append((w, v))
    level = total / 2
    spread = sum([w * abs(v - level) for w, v in seen])
    gap = abs(total - rough)
    if spread and gap:
        gap = min(gap, spread * (200 * gap / spread) ** 1.5)
    return gap * half, a, b, total * half, size * half


def _integral(lower, upper=None, f=None, n=1, precision=15):
    if n != 1 or type(precision) is not int or not 1 <= precision <= 15 or not callable(f):
        return None
    if isinstance(lower, Num) or isinstance(upper, Num):
        return None
    low, high = [floats.copysign(floats.inf, x.sign) if type(x) is _Infinity and not x.imaginary and x.shift is None else float(x)
                 for x in (lower, upper)]
    if low != low or high != high or low == high:
        return None
    sign = 1.0
    if low > high:
        low, high, sign = high, low, -1.0
    if low == -floats.inf and high == floats.inf:
        def g(t):
            s = 1 - t * t
            return f(t / s) * (1 + t * t) / (s * s)
        a, b = -1.0, 1.0
    elif high == floats.inf:
        def g(t):
            s = 1 - t
            return f(low + t / s) / (s * s)
        a, b = 0.0, 1.0
    elif low == -floats.inf:
        def g(t):
            s = 1 - t
            return f(high - t / s) / (s * s)
        a, b = 0.0, 1.0
    else:
        g, a, b = f, low, high
    # Uneven pieces at the start, so that a narrow peak or a wave can't hide between the places so easily.
    ends = [a, a + 0.29 * (b - a), a + 0.63 * (b - a), b]
    pieces = [_piece(g, u, v) for u, v in zip(ends, ends[1:])]
    for _ in range(60):
        size = sum([p[4] for p in pieces])
        if sum([p[0] for p in pieces]) <= 1e-15 * size:
            break
        worst = max(pieces)
        pieces.remove(worst)
        middle = (worst[1] + worst[2]) / 2
        pieces += [_piece(g, worst[1], middle), _piece(g, middle, worst[2])]
    else:
        return None
    total = floats.fsum([p[3] for p in pieces])
    if not size or not size < floats.inf or abs(total) < 0.01 * size or min(p[4] for p in pieces[:3]) == 0:
        return None                         # parts cancel, so that digits are lost, or f may have a peak between the places
    return sign * total


def _find_root(f, start, precision=None):
    if precision is not None and precision > 16 or not callable(f):
        return None
    if type(start) in (list, tuple):
        if len(start) != 2 or not _plain(*start):
            return None
        a, b = float(min(start)), float(max(start))
        u, v = f(a), f(b)
        if not _plain(u, v) or u * v >= 0:
            return None
        x, y = (a, u) if abs(u) < abs(v) else (b, v)
        reach = None
    elif _plain(start):
        x = float(start)
        y = f(x)
        if not _plain(y) or not y:
            return None
        a = b = None
        reach = 1 + abs(x)
    else:
        return None
    first, most = x, abs(y)
    step = 1e-4 * max(abs(x), 1e-2) * (-1 if a is not None and x == b else 1)
    last, before = x + step, f(x + step)
    for _ in range(40):
        slope = (y - before) / (x - last)
        if not slope:
            return None
        new = x - y / slope
        if a is not None:
            if u * y < 0:
                b = x
            else:
                a = x
            if not a < new < b:
                new = (a + b) / 2
        elif abs(new - first) > reach:
            return None                     # far away: Nums decide which root it is
        last, before, x = x, y, new
        y = f(x)
        most = max(most, abs(y))
        if not y or abs(x - last) <= 4e-16 * abs(x):
            break
    else:
        return None
    near = 1e-15 * abs(x)
    left, right = f(x - near), f(x + near)
    if not left * right < 0 or abs(slope * x) < 0.01 * most:
        return None                         # not where f crosses 0, or it does so too slowly for 16 digits
    return x


_DIRECT = {
    "atan2": _atan2, "log": _log, "root": _root, "normal_pdf": _normal_pdf, "normal_cdf": _normal_cdf, "mean": _mean,
    "variance": _variance, "standard_deviation": _standard_deviation, "median": _median, "covariance": _covariance, "integral": _integral,
    "find_root": _find_root,
}

_AS_THEY_ARE = {"is_real", "is_integer", "set_seed"}


def _layers(folders, names):
    """Put a layer over the functions of these folders that are in names, and give {name: layer}."""
    made = {}
    for folder in folders:
        for name in folder.__all__:
            f = names[name]
            if type(f) is not FunctionType or name in _AS_THEY_ARE or f is not getattr(folder, name):
                continue
            if name in _ONE and _ONE[name][0]:
                made[name] = _of_one(f, *_ONE[name])
            elif not signature(f).parameters:
                made[name] = _of_none(f)
            else:
                made[name] = _of_any(f, _DIRECT.get(name))
    names.update(made)
    return made
