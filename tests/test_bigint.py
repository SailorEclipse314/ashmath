"""Checks the C++ BigInt against Python's own integers.

Run: python tests/test_bigint.py [number of random cases]
"""

import copy
import math
import operator
import os
import pickle
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

try:
    from ashmath._native import BigInt, _multiply_with
except ImportError:
    BigInt = None

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)

BASE = 10**19
SCHOOLBOOK, KARATSUBA, NTT = 1, 2, 3
CASES = 20_000


def number(rng, limbs):
    """A random int whose limbs are often 0, 10**19 - 1 or near one half."""
    style = rng.random()
    if style < 0.4:
        n = rng.randrange(BASE ** rng.randint(0, limbs))
    elif style < 0.5:
        n = 2 ** rng.randrange(63 * limbs + 1) + rng.randint(-1, 1)
    else:
        special = (0, 0, 1, BASE - 1, BASE - 1, BASE // 2, BASE // 2 - 1, 2**63, 2**63 - 1)
        n = 0
        for _ in range(rng.randint(0, limbs)):
            n = n * BASE + (rng.choice(special) if rng.random() < 0.8 else rng.randrange(BASE))
    return -n if rng.random() < 0.5 else n


def same(ours, right):
    """Compare through both ways out: int() and str()."""
    assert type(ours) is BigInt
    assert int(ours) == right, f"int gives {int(ours)}, not {right}"
    assert str(ours) == str(right), f"str gives {ours}, not {right}"


def check_pair(a, b):
    x, y = BigInt(a), BigInt(b)
    same(x + y, a + b)
    same(x - y, a - b)
    same(x * y, a * b)
    for op in (operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge):
        assert op(x, y) is op(a, b)
    if b:
        q, r = divmod(x, y)
        same(q, a // b)
        same(r, a % b)


def test_small_sizes(cases=CASES):
    rng = random.Random(1)
    for _ in range(cases):
        a, b = number(rng, 8), number(rng, 8)
        check_pair(a, b)
        check_pair(a * b, b)          # exact division
        check_pair(a * b - 1, b)
        x = BigInt(a)
        same(BigInt(str(a)), a)
        assert hash(x) == hash(a)
        assert bool(x) is bool(a)
        same(-x, -a)
        same(abs(x), abs(a))
        same(BigInt(abs(a)).isqrt(), math.isqrt(abs(a)))


def test_medium_sizes(cases=CASES):
    rng = random.Random(2)
    for _ in range(cases // 100):
        a, b = number(rng, rng.choice((50, 200, 600))), number(rng, rng.choice((50, 200, 600)))
        check_pair(a, b)
        check_pair(a * b + number(rng, 3), b)
        same(BigInt(abs(a)).isqrt(), math.isqrt(abs(a)))
        same(BigInt(a * a).isqrt(), abs(a))
        if a:
            same(BigInt(a * a - 1).isqrt(), abs(a) - 1)


def test_every_multiplication_method(cases=CASES):
    rng = random.Random(3)
    for _ in range(cases // 50):
        a = number(rng, rng.choice((3, 40, 150)))
        b = a if rng.random() < 0.3 else number(rng, rng.choice((3, 40, 150)))
        x = BigInt(a)
        y = x if b is a else BigInt(b)
        for method in (SCHOOLBOOK, KARATSUBA, NTT):
            same(_multiply_with(x, y, method), a * b)


def test_huge_sizes():
    rng = random.Random(4)
    for limbs in (1500, 5000, 12000):
        for a in (BASE**limbs - 1, rng.randrange(BASE**limbs)):
            b = rng.randrange(BASE ** (limbs // 3))
            x, y = BigInt(a), BigInt(b)
            assert int(x) == a
            assert int(x * x) == a * a
            assert int(x * y) == a * b
            q, r = divmod(x, y)
            assert 0 <= r < y and q * y + r == x
            s = x.isqrt()
            assert s * s <= x < (s + 1) * (s + 1)


def test_powers():
    rng = random.Random(5)
    for _ in range(300):
        a, n = number(rng, 3), rng.randrange(40)
        same(BigInt(a) ** n, a**n)
    for a in (0, 1, -1):
        for n in (0, 1, 2, 3, 10**30, 10**30 + 1):
            same(BigInt(a) ** n, a if a >= 0 and n else 1 if n % 2 == 0 else -1)


def test_mixing_with_int():
    x = BigInt(7)
    same(x + 1, 8)
    same(1 - x, -6)
    same(2**100 * x, 7 * 2**100)
    same(100 // x, 14)
    same(-100 % x, 5)
    assert x == 7 and x < 8 and x != "7" and {7: "seven"}[x] == "seven"
    assert [10, 20, 30][BigInt(1)] == 20
    assert x.digits() == 1 and BigInt(0).digits() == 1 and BigInt(-(10**40)).digits() == 41
    assert copy.deepcopy(x) == x and pickle.loads(pickle.dumps(BigInt(-(10**50)))) == -(10**50)


def test_reading_text():
    same(BigInt(" -1_000 "), -1000)
    same(BigInt("+0000000000000000000000000000000"), 0)
    same(BigInt("-0"), 0)
    same(BigInt(), 0)
    for bad in ("", "-", "+-1", "1.5", "1e5", "_1", "1_", "1__0", "abc", "1 2", "1\0", "\u0661"):
        raises(ValueError, BigInt, bad)


def raises(error, f, *args):
    try:
        f(*args)
    except error:
        return
    raise AssertionError(f"no {error.__name__} from {args}")


def test_errors():
    x = BigInt(5)
    raises(ZeroDivisionError, operator.floordiv, x, 0)
    raises(ZeroDivisionError, operator.mod, x, 0)
    raises(ZeroDivisionError, divmod, x, BigInt(0))
    raises(ValueError, operator.pow, x, -1)
    raises(ValueError, BigInt(-1).isqrt)
    raises(OverflowError, operator.pow, x, 10**20)
    raises(TypeError, BigInt, 1.5)
    raises(TypeError, operator.add, x, 1.5)
    raises(TypeError, operator.add, x, "1")


if __name__ == "__main__":
    if BigInt is None:
        sys.exit("The C++ core is not built. Run: pip install -e .")
    if len(sys.argv) > 1:
        CASES = int(sys.argv[1])
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test(CASES) if test.__defaults__ else test()
            print("ok", name)
