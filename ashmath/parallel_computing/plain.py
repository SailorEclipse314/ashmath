"""What cpp/python_arrays.cpp does, in Python, for when the C++ core isn't built."""

from array import array

from ..core import float_functions as floats

__all__ = []


def _divide(x, y):
    if y:
        return x / y
    return floats.nan if x == 0 or x != x else floats.copysign(floats.inf, x) * floats.copysign(1.0, y)


def _whole_power(x, n):
    return _divide(1.0, x ** -n) if n < 0 else x ** n


def _power(x, y):
    out = x ** y
    return out if isinstance(out, float) else floats.nan


def _sign(x):
    return x if x != x else float((x > 0) - (x < 0))


# The same as FloatFormula::some in cpp/plot.cpp. An error means that there is no value.
_ONE = {"neg": lambda x: -x, "real": lambda x: x, "conjugate": lambda x: x, "imag": lambda x: 0.0 * x, "abs": abs,
        "arg": lambda x: floats.pi if x < 0 else 0.0 * abs(x), "gamma": floats.gamma, "loggamma": lambda x: floats.lgamma(x) if x > 0 else floats.nan,
        "erf": floats.erf, "erfc": floats.erfc, "floor": lambda x: float(floats.floor(x)) if floats.isfinite(x) else x,
        "ceil": lambda x: float(floats.ceil(x)) if floats.isfinite(x) else x, "sign": _sign,
        "sqrt": floats.sqrt, "ln": lambda x: floats.log(x) if x else -floats.inf,
        "sec": lambda x: 1 / floats.cos(x), "csc": lambda x: _divide(1.0, floats.sin(x)), "cot": lambda x: _divide(1.0, floats.tan(x)),
        **{name: getattr(floats, name) for name in ("exp", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh")}}
_TWO = {"add": lambda x, y: x + y, "sub": lambda x, y: x - y, "mul": lambda x, y: x * y, "div": _divide, "power": _power,
        "atan2": lambda y, x: floats.atan2(y + 0.0, x + 0.0)}


def apply_steps(steps, end, inputs):
    """A formula at every place of some arrays, which are bytes of floats."""
    done, same = [], []                      # same: is it one number everywhere? Then it is worked out only once
    columns = [array("d", data) for data in inputs]
    count = len(columns[0])
    for kind, a, b, extra in steps:
        if kind == "var":
            done.append(columns[a])
            same.append(False)
            continue
        if kind == "c":
            if extra.imag:
                raise ValueError("this formula has complex numbers")
            done.append([extra.real] * count)
            same.append(True)
            continue
        if kind == "power" and steps[b][0] == "c" and steps[b][3].real == int(steps[b][3].real) and abs(steps[b][3].real) <= 64:
            n = int(steps[b][3].real)
            work, places = (lambda x: _whole_power(x, n)), [a]
        elif kind == "root":
            work, places = (lambda x: x ** (1 / extra) if x >= 0 else floats.nan), [a]
        elif kind in _ONE:
            work, places = _ONE[kind], [a]
        elif kind in _TWO:
            work, places = _TWO[kind], [a, b]
        else:
            raise ValueError(f"{kind.split('_')[0]}(x) needs ashmath's C++ core for an array")
        same.append(all([same[k] for k in places]))
        if same[-1]:
            done.append(_everywhere(kind, work, [done[k][:1] for k in places]) * count)
        else:
            done.append(_everywhere(kind, work, [done[k] for k in places]))
    return array("d", [x if floats.isfinite(x) else floats.nan for x in done[end]]).tobytes()


def _everywhere(kind, work, lists):
    """The list of work(x) or work(x, y)."""
    if kind == "add":                        # these three have no errors, and keep nan
        return [x + y for x, y in zip(*lists)]
    if kind == "sub":
        return [x - y for x, y in zip(*lists)]
    if kind == "mul":
        return [x * y for x, y in zip(*lists)]
    try:
        if len(lists) == 1:
            return [work(x) if x == x else x for x in lists[0]]
        return [work(x, y) if x == x and y == y else floats.nan for x, y in zip(*lists)]
    except (ArithmeticError, ValueError):    # some place has no value, so look at each
        return [_value(work, x) for x in zip(*lists)]


def _value(work, x):
    try:
        return floats.nan if any(v != v for v in x) else work(*x)
    except OverflowError:                    # too large, as for exp(1000), is infinite until the end, as in C++
        return floats.copysign(floats.inf, x[0]) if work is floats.sinh else floats.inf
    except (ArithmeticError, ValueError):
        return floats.nan


_ALL = (1 << 64) - 1


def random_floats(start, count):
    """Random floats between 0 and 1, as bytes (SplitMix64)."""
    out = array("d")
    for i in range(1, count + 1):
        z = start + i * 0x9E3779B97F4A7C15 & _ALL
        z = (z ^ z >> 30) * 0xBF58476D1CE4E5B9 & _ALL
        z = (z ^ z >> 27) * 0x94D049BB133111EB & _ALL
        z ^= z >> 31
        out.append(((z >> 12) + 0.5) * 2.0 ** -52)
    return out.tobytes()
