"""Checks for ashmath/core/interval.py: the true answer must always be inside,
and the ends must be as close to it as the precision allows.

Run: python tests/test_interval.py [--python] [names of tests]
"""

import copy
import math
import pickle
import random
from fractions import Fraction

from checks import raises, run

from ashmath import (
    Interval, Num, acos, acosh, asin, asinh, atan, atanh, cos, cosh, cot, csc, exp, lambertw, ln,
    log, pi, root, sec, sin, sinh, sqrt, tan, tanh)
from ashmath.core.arithmetic import _top

PRECISIONS = (1, 2, 5, 15, 19, 38, 50, 80)


def at_precision(p, f, *args):
    Num.precision, old = p, Num.precision
    try:
        return f(*args)
    finally:
        Num.precision = old


def fraction(x):
    m, e = x._re
    return m * Fraction(10) ** e


def number(rng, digits=30):
    """A random Num: often short, near a whole number, or of an unusual size."""
    m = rng.randrange(10 ** rng.randint(1, digits))
    style = rng.random()
    if style < 0.3:
        m = rng.randint(0, 12)
    elif style < 0.5:
        m = 10 ** rng.randint(1, digits) + rng.randint(-1, 1)
    e = -len(str(m)) + rng.choice((0, 1, 1, 1, rng.randint(-20, 20)))
    return Num(f"{rng.choice(('', '-'))}{m}e{e}")


def interval(rng):
    a, b = number(rng), number(rng)
    style = rng.random()
    if style < 0.2:
        b = a
    elif style < 0.5:                        # a narrow one
        b = at_precision(200, lambda: a + Num(10) ** -rng.randint(1, 60))
    return Interval(min(a, b), max(a, b))


def inside(rng, x):
    """Some numbers in x: the ends and a few between them."""
    def between(k):
        return x.lower + (x.upper - x.lower) * k / 10**6
    return [x.lower, x.upper] + [at_precision(200, between, rng.randrange(10**6 + 1))
                                 for _ in range(3)]


def unit(x, p):
    """The size of the last of p digits of x."""
    return Fraction(10) ** (_top(x._re) + 1 - p)


def holds(ours, value, digits):
    """Is the true answer in ours, if value is that answer rounded to this many digits?"""
    v, error = fraction(value), 2 * unit(value, digits) if value else 0
    return fraction(ours.lower) <= v + error and v - error <= fraction(ours.upper)


def test_examples():
    assert Interval(1, 2) + Interval(3, 5) == Interval(4, 7)
    assert Interval(1, 2) - Interval(3, 5) == Interval(-4, -1)
    assert Interval(1, 2) * Interval(-3, 5) == Interval(-6, 10)
    assert Interval(1, 2) / Interval(4, 8) == Interval("0.125", "0.5")
    assert Interval(-1, 2) ** 2 == Interval(0, 4)
    assert Interval(-2, 3) ** 3 == Interval(-8, 27)
    assert Interval(2, 4) ** -1 == Interval("0.25", "0.5")
    assert abs(Interval(-3, 2)) == Interval(0, 3)
    assert -Interval(-3, 2) == Interval(-2, 3)
    assert Interval(1, 2) - Interval(1, 2) == Interval(-1, 1)
    assert 10 - Interval(1, 2) == Interval(8, 9) and 1 / Interval(2, 4) == Interval("0.25", "0.5")
    assert Num(2) * Interval(1, 2) == Interval(2, 4) and 0.1 + Interval(1) == Interval("1.1")
    assert 2 ** Interval(1, 2) in Interval("1.999", "4.001")
    assert Interval(10**70) + 1 == 10**70 + 1            # whole numbers stay exact
    third = Interval(1) / 3
    assert str(third) == f"[0.{'3' * 50}, 0.{'3' * 49}4]"
    assert str(sqrt(Interval(2))) == ("[1.4142135623730950488016887242096980785696718753769, "
                                      "1.414213562373095048801688724209698078569671875377]")


def test_exact_answers():
    for f, x, y in ((exp, 0, 1), (ln, 1, 0), (sin, 0, 0), (cos, 0, 1), (tan, 0, 0), (asin, 0, 0),
                    (acos, 1, 0), (atan, 0, 0), (sinh, 0, 0), (cosh, 0, 1), (tanh, 0, 0),
                    (asinh, 0, 0), (acosh, 1, 0), (atanh, 0, 0), (sqrt, "6.25", "2.5")):
        assert f(Interval(x)) == Interval(y), f.__name__
    assert root(Interval(27, 1000), 3) == Interval(3, 10)
    assert root(Interval("0.0001"), 4) == Interval("0.1")
    assert root(Interval(1), 10**9) == 1 and root(Interval(0), 5) == 0
    assert Interval(0, 4) ** 0.5 == Interval(0, 2)
    assert Interval(-5, 5) ** 0 == 1


def test_arithmetic():
    """Against exact fractions: each end is the closest p-digit number on its side."""
    rng = random.Random(1)
    for _ in range(4000):
        p = rng.choice(PRECISIONS)
        x, y = interval(rng), interval(rng)
        xs, ys = ([fraction(e) for e in (i.lower, i.upper)] for i in (x, y))
        Num.precision = p
        cases = [(x + y, [a + b for a in xs for b in ys]),
                 (x - y, [a - b for a in xs for b in ys]),
                 (x * y, [a * b for a in xs for b in ys]),
                 (x**2, [a * a for a in xs] + [0] * (xs[0] <= 0 <= xs[1]))]
        if ys[0] <= 0 <= ys[1]:
            raises(ZeroDivisionError, lambda: x / y)
        else:
            cases.append((x / y, [a / b for a in xs for b in ys]))
        Num.precision = 50
        for ours, corners in cases:
            low, high = fraction(ours.lower), fraction(ours.upper)
            assert low <= min(corners) and max(corners) <= high, f"{x}, {y} at {p}: {ours}"
            # Ends are exact, or less than one step of the last digit away.
            assert low == min(corners) or min(corners) - low < unit(ours.lower, p), f"{x}, {y}"
            assert high == max(corners) or high - max(corners) < unit(ours.upper, p), f"{x}, {y}"


FUNCTIONS = {                                # and the interval where they are defined
    exp: (-300, 300), ln: (0, None), sqrt: (0, None), sin: (None, None), cos: (None, None),
    tan: (None, None), cot: (None, None), sec: (None, None), csc: (None, None), asin: (-1, 1),
    acos: (-1, 1), atan: (None, None), sinh: (-300, 300), cosh: (-300, 300), tanh: (-300, 300),
    asinh: (None, None), acosh: (1, None), atanh: (-1, 1)}
FALLING = (acos, cot)
WITH_POLES = (tan, cot, sec, csc)


def test_functions():
    """Against Num with 40 more digits, at the ends and at points between them."""
    rng = random.Random(2)
    seen = dict.fromkeys(FUNCTIONS, 0)
    for _ in range(12000):
        f = rng.choice(list(FUNCTIONS))
        low, high = FUNCTIONS[f]
        x, p = interval(rng), rng.choice(PRECISIONS)
        if f in (atanh, ln) and (x.lower == low or x.upper == high):
            continue
        if low is not None and x.lower < low or high is not None and x.upper > high:
            continue
        try:
            ours = at_precision(p, f, x)
        except ZeroDivisionError:
            assert f in WITH_POLES
            continue
        seen[f] += 1
        values = [at_precision(p + 40, f, a) for a in inside(rng, x)]
        for v in values:
            assert holds(ours, v, p + 40), f"{f.__name__}({x}) at {p} digits: {v} is not in {ours}"
        if x.lower == x.upper or f not in (sin, cos, cosh) + WITH_POLES:   # the ends are sharp
            ends = values[1::-1] if f in FALLING else values[:2]
            for end, v in zip((ours.lower, ours.upper), ends):
                assert abs(fraction(end) - fraction(v)) <= 3 * unit(end, p) or end == v, (
                    f"{f.__name__}({x}) at {p} digits: {end} is far from {v}")
    assert min(seen.values()) > 50, seen


def test_waves():
    """sin and cos reach 1 and -1 exactly when a peak or dip is inside."""
    rng = random.Random(3)
    for _ in range(3000):
        a = rng.uniform(-30, 30)
        b = a + rng.uniform(0, 8)
        for f, offset in ((sin, 0.25), (cos, 0.0)):
            ours = f(Interval(a, b))
            for sign, shift in ((1, offset), (-1, offset + 0.5)):
                first, last = (math.floor(end / (2 * math.pi) - shift) for end in (a, b))
                end = ours.upper if sign > 0 else ours.lower
                assert (end == sign) == (last > first), f"{f.__name__} of {a}, {b}: {ours}"
        for f, shift in ((tan, 0.5), (cot, 0.0)):
            pole = math.floor(b / math.pi - shift) > math.floor(a / math.pi - shift)
            if pole:
                raises(ZeroDivisionError, f, Interval(a, b))
            else:
                f(Interval(a, b))
    # A border just inside or just outside: pi/2 to 60 digits, rounded down and up.
    below = Num("1.57079632679489661923132169163975144209858469968755291048747")
    above = at_precision(90, lambda: below + Num("1e-59"))
    assert sin(Interval(1, above)).upper == 1
    assert sin(Interval(1, below)).upper == 1           # 1 - 1e-118, rounded up
    assert at_precision(150, sin, Interval(1, below)).upper < 1
    assert at_precision(150, sin, Interval(1, above)).upper == 1
    tan(Interval(1, below))
    raises(ZeroDivisionError, tan, Interval(1, above))
    assert sin(Interval(-10**9, 10**9)) == Interval(-1, 1)
    assert sin(Interval(Num("-1e200000"), 1)) == Interval(-1, 1)
    assert cos(Interval(0, 1)).upper == 1 and cos(Interval(-1, 0)).upper == 1


def test_powers():
    rng = random.Random(4)
    for _ in range(3000):
        x, p = interval(rng), rng.choice(PRECISIONS)
        n = rng.choice((0, 1, 2, 3, 7, 40, -1, -2, -5, 1000))
        if n < 0 and 0 in x:
            raises(ZeroDivisionError, lambda: x**n)
        else:
            ours = at_precision(p, lambda: x**n)
            for a in inside(rng, x):
                value = at_precision(p + 40, lambda: a**n)
                assert holds(ours, value, p + 40), (
                    f"{x} ** {n} at {p} digits: {value} is not in {ours}")
        x, y = abs(x), interval(rng)
        if max(abs(y).upper, x.upper) > 1000 or (x.lower == 0 and y.lower <= 0):
            continue
        ours = at_precision(p, lambda: x**y)
        for a, b in zip(inside(rng, x), inside(rng, y)):
            value = at_precision(p + 40, lambda: a**b)
            assert holds(ours, value, p + 40), f"{x} ** {y} at {p} digits: {value} is not in {ours}"
        n = rng.randint(1, 9)
        ours = at_precision(p, root, x, n)
        for a in inside(rng, x):
            value = at_precision(p + 40, root, a, n)
            assert holds(ours, value, p + 40), (
                f"root({x}, {n}) at {p} digits: {value} is not in {ours}")
        if x.lower > 0 and 1 not in y and y.lower > 0:
            ours = at_precision(p, log, x, y)
            for a, b in zip(inside(rng, x), inside(rng, y)):
                assert holds(ours, at_precision(p + 40, log, a, b), p + 40)
    raises(ZeroDivisionError, lambda: Interval(0, 1) ** Interval(-1, 1))
    raises(ValueError, lambda: Interval(-1, 1) ** Num("0.3"))


def test_unusual_sizes():
    huge, tiny = Num(f"1e{10**30}"), Num(f"-3e-{10**30}")
    for x in (Interval(huge), Interval(tiny), Interval(tiny, huge)):
        assert x.lower in x + 1 - 1 and x.upper in x * 3 / 3 and x.lower in (x**3)**1 / x.lower**2
    assert Interval(1) + Interval(tiny) != 1 and 1 in Interval(1) + Interval(tiny, 0)
    assert (1 + Interval(-tiny)).upper > 1               # never rounded to 1
    assert exp(Interval(-tiny)).upper > 1
    r = root(Interval(huge), 7)
    assert huge in r**7 and r.width / r.lower < Num("1e-48")


def test_constants():
    for p in PRECISIONS + (300,):
        true_pi, true_e = at_precision(p + 40, pi), at_precision(p + 40, exp, 1)
        for x, value in ((at_precision(p, Interval.pi), true_pi),
                         (at_precision(p, Interval.e), true_e)):
            assert x.lower < value < x.upper and fraction(x.width) <= 2 * unit(x.lower, p)
    assert pi() not in sin(Interval(0)) and 0 in sin(Interval.pi())


def test_comparing():
    a, b, c = Interval(1, 2), Interval(2, 3), Interval(3, 4)
    assert a < c and c > a and a <= b and b >= a and not c < a and not c <= a
    assert a < 3 and 3 > a and Num(0) < a and not a < 1 and not a > 2
    assert not a > b and not b < a                      # they share 2, but a is never above b
    for unknown in (lambda: a < b, lambda: b <= a, lambda: a < a, lambda: a <= a,
                    lambda: a < 2, lambda: max(a, Interval(0, 5)), lambda: bool(Interval(-1, 1))):
        raises(ValueError, unknown)
    assert a == Interval("1.0", 2) and a != b and a != 1 and Interval(2) == 2 == Interval(2)
    assert a != "a" and a != None                        # noqa: E711
    assert len({a, Interval(1, 2), 2, Interval(2), Num(2)}) == 2
    assert bool(a) and not Interval(0)
    raises(TypeError, lambda: a < "3")


def test_as_a_set():
    x = Interval(1, 3)
    assert 1 in x and 3 in x and "2.5" in x and Interval(1, 2) in x and x in x
    assert 0 not in x and Interval(2, 4) not in x
    assert x & Interval(2, 5) == Interval(2, 3) and x | 7 == Interval(1, 7)
    assert 2 & x == 2 and 0 | x == Interval(0, 3)
    raises(ValueError, lambda: x & 4)
    assert x.midpoint == 2 and x.width == 2 and x.lower == 1 and x.upper == 3
    narrow = Interval(Num("1." + "0" * 60 + "1"), Num("1." + "0" * 60 + "2"))
    assert narrow.midpoint in narrow and narrow.width == Num("1e-61")


def test_making():
    assert Interval(0, Interval(3, 4)) == Interval(0, 4)
    assert Interval(Interval(1, 2)) == Interval(1, 2)
    assert Interval("0.1") == Interval(0.1) and Interval("0.1").width == 0
    raises(TypeError, Interval)
    raises(ValueError, Interval, 2, 1)
    raises(ValueError, Interval, "x")
    raises(ValueError, Interval, float("inf"))
    for bad in (None, [1], 1j, Num(1, 2)):
        raises(TypeError, Interval, bad)
    for bad in (None, "1", [1], 1j, Num(1, 2), float("nan")):
        raises(TypeError, lambda: Interval(1) + bad)
        raises(TypeError, lambda: bad * Interval(1))


def test_errors():
    for f, x in ((sqrt, (-1, 1)), (ln, (0, 1)), (log, (-2, -1)), (asin, (0, 2)), (acos, (-2, 0)),
                 (acosh, (0, 2)), (atanh, (0, 1))):
        raises(ValueError, f, Interval(*x))
    raises(ValueError, root, Interval(-8), 3)
    raises(ValueError, root, Interval(8), 0)
    raises(ZeroDivisionError, log, 5, Interval("0.5", 2))
    raises(ZeroDivisionError, lambda: 1 / Interval(0))
    raises(OverflowError, exp, Interval(Num("1e200000")))
    raises(TypeError, lambertw, Interval(2))             # not one of the functions for intervals
    raises(TypeError, float, Interval(2))


def test_showing():
    x = Interval("-1.23456", "7.891")
    assert str(x) == "[-1.23456, 7.891]" and repr(x) == "Interval('-1.23456', '7.891')"
    assert repr(Interval(2)) == "Interval('2')"
    assert f"{x:.2f}" == "[-1.24, 7.90]" and f"{x:.1}" == "[-2, 8]" and f"{x:.0f}" == "[-2, 8]"
    assert f"{Interval('0.001', '0.002'):.1f}" == "[0.0, 0.1]"
    assert f"{Interval('-0.001', '-0.001'):.2f}" == "[-0.01, 0.00]"
    assert f"{Interval(1, 2):>10}" == "    [1, 2]"
    for y in (copy.copy(x), copy.deepcopy(x), pickle.loads(pickle.dumps(x)), eval(repr(x))):
        assert y == x and type(y) is Interval


if __name__ == "__main__":
    run(globals())
