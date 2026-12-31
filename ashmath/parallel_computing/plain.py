"""What cpp/python_arrays.cpp does, in Python, for when the C++ core isn't built."""

import math
from array import array

__all__ = []


def _divide(x, y):
    if y:
        return x / y
    return math.nan if x == 0 or x != x else math.copysign(math.inf, x) * math.copysign(1.0, y)


def _whole_power(x, n):
    return _divide(1.0, x ** -n) if n < 0 else x ** n


def _power(x, y):
    out = x ** y
    return out if isinstance(out, float) else math.nan


def _sign(x):
    return x if x != x else float((x > 0) - (x < 0))


# The same as FloatFormula::some in cpp/plot.cpp. An error means that there is no value.
_ONE = {"neg": lambda x: -x, "real": lambda x: x, "conjugate": lambda x: x, "imag": lambda x: 0.0 * x, "abs": abs,
        "arg": lambda x: math.pi if x < 0 else 0.0 * abs(x), "gamma": math.gamma, "loggamma": lambda x: math.lgamma(x) if x > 0 else math.nan,
        "erf": math.erf, "erfc": math.erfc, "floor": lambda x: float(math.floor(x)) if math.isfinite(x) else x,
        "ceil": lambda x: float(math.ceil(x)) if math.isfinite(x) else x, "sign": _sign,
        "sqrt": math.sqrt, "ln": lambda x: math.log(x) if x else -math.inf,
        "sec": lambda x: 1 / math.cos(x), "csc": lambda x: _divide(1.0, math.sin(x)), "cot": lambda x: _divide(1.0, math.tan(x)),
        **{name: getattr(math, name) for name in ("exp", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh")}}
_TWO = {"add": lambda x, y: x + y, "sub": lambda x, y: x - y, "mul": lambda x, y: x * y, "div": _divide, "power": _power,
        "atan2": lambda y, x: math.atan2(y + 0.0, x + 0.0)}


def apply_steps(steps, end, inputs):
    """A formula at every place of some arrays, which are bytes of floats."""
    done = []
    columns = [array("d", data) for data in inputs]
    count = len(columns[0])
    for kind, a, b, extra in steps:
        if kind == "var":
            done.append(columns[a])
            continue
        if kind == "c":
            if extra.imag:
                raise ValueError("this formula has complex numbers")
            done.append([extra.real] * count)
            continue
        if kind == "power" and steps[b][0] == "c" and steps[b][3].real == int(steps[b][3].real) and abs(steps[b][3].real) <= 64:
            n = int(steps[b][3].real)
            work, inputs = (lambda x: _whole_power(x, n)), [done[a]]
        elif kind == "root":
            work, inputs = (lambda x: x ** (1 / extra) if x >= 0 else math.nan), [done[a]]
        elif kind in _ONE:
            work, inputs = _ONE[kind], [done[a]]
        elif kind in _TWO:
            work, inputs = _TWO[kind], [done[a], done[b]]
        else:
            raise ValueError(f"{kind.split('_')[0]}(x) needs ashmath's C++ core for an array")
        done.append([_value(work, x) for x in zip(*inputs)])
    return array("d", [x if math.isfinite(x) else math.nan for x in done[end]]).tobytes()


def _value(work, x):
    try:
        return math.nan if any(v != v for v in x) else work(*x)
    except OverflowError:                    # too large, as for exp(1000), is infinite until the end, as in C++
        return math.copysign(math.inf, x[0]) if work is math.sinh else math.inf
    except (ArithmeticError, ValueError):
        return math.nan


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
