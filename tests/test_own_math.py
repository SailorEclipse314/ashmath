"""The files that do what Python's math, cmath, random and fractions do. Here those check ours. Run: python tests/test_own_math.py"""

import ast
import cmath
import fractions
import math
import os
import pickle
import random
import sys

from checks import close, raises, run
import ashmath
from ashmath import *
from ashmath.core import float_functions as floats
from ashmath.core import integers
from ashmath.core.randomness import Random

NATIVE = "--python" not in sys.argv
PLACES = [0.0, 1e-300, 1e-20, 1e-8, 0.001, 0.1, 0.25, 0.4999999, 0.5, 0.7, 1 - 1e-12, 1.0, 1 + 1e-12, 1.5, 2.0, 2.5, 3.0, 5.5, 10.0, 22.0, 30.25, 100.0, 345.678, 1e5,
          1e15, 1e22, 1e100, 1e300]


def test_nothing_else_is_imported():
    """No file of ashmath imports a package for mathematics but ashmath's own."""
    root = os.path.dirname(os.path.abspath(ashmath.__file__))
    for folder, _, files in os.walk(root):
        for name in files:
            if name.endswith(".py"):
                with open(os.path.join(folder, name), encoding="utf-8") as file:
                    tree = ast.parse(file.read())
                for part in ast.walk(tree):
                    names = [a.name for a in part.names] if isinstance(part, ast.Import) else \
                        [part.module or ""] if isinstance(part, ast.ImportFrom) and not part.level else []
                    for found in names:
                        assert found.split(".")[0] not in ("math", "cmath", "random", "fractions", "decimal", "statistics", "numpy", "scipy",
                                                           "mpmath", "sympy"), f"{name} imports {found}"


def steps_apart(x, y):
    """How many floats there are from one to the other."""
    if x == y or x != x and y != y:
        return 0
    return abs(x - y) / math.ulp(max(abs(x), abs(y))) if sys.version_info >= (3, 9) else abs(x - y) / (abs(x) * 2.0**-53 or 5e-324)


def same(ours, right, x, most):
    try:
        expected = right(x)
    except (ValueError, OverflowError) as problem:
        raises(type(problem), ours, x)
        return
    found = ours(x)
    assert steps_apart(found, expected) <= most, (ours, x, found, expected)


def test_functions_of_one_float():
    places = PLACES + [-x for x in PLACES]
    source = random.Random(5)
    places += [source.uniform(-1, 1) for _ in range(200)] + [source.uniform(-30, 30) for _ in range(200)] + \
        [source.choice((-1, 1)) * 10**source.uniform(-30, 30) for _ in range(200)]
    for name in ("sqrt", "exp", "expm1", "log", "log2", "log10", "log1p", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh",
                 "asinh", "acosh", "atanh", "erf"):
        for x in places:
            same(getattr(floats, name), getattr(math, name), x, 2 if NATIVE else 4)
    for x in places:
        same(floats.erfc, math.erfc, x, 4 if NATIVE else 12)
        same(floats.gamma, math.gamma, x, 12)


def test_logarithm_of_the_gamma_function():
    for x in PLACES[1:] + [-0.5, -1.5, -7.25]:
        right = math.lgamma(x)
        assert abs(floats.lgamma(x) - right) <= 1e-15 * max(1, abs(right)) * 4, x
    raises(ValueError, floats.lgamma, -2.0)


def test_other_floats():
    for y, x in [(1.0, 2.0), (-1.0, 2.0), (1.0, -2.0), (-1.0, -2.0), (0.0, -1.0), (-0.0, -1.0), (1.0, 0.0), (0.0, 0.0)]:
        assert steps_apart(floats.atan2(y, x), math.atan2(y, x)) <= 1, (y, x)
    for x, y in [(2.0, 0.5), (2.0, 10), (1.1, 1000.0), (1.0000001, 1e7), (-2.0, 3), (5.0, -3.5), (0.0, 2.0), (1e-10, 20.5)]:
        assert steps_apart(floats.pow(x, y), math.pow(x, y)) <= 1, (x, y)
    raises(ValueError, floats.pow, -2.0, 0.5)
    raises(OverflowError, floats.pow, 10.0, 400)
    assert floats.hypot(3, 4) == 5 and steps_apart(floats.hypot(1e200, 1e200), math.hypot(1e200, 1e200)) <= 1
    numbers = [1e100, 1.0, -1e100, 1e-20] * 50 + [0.1] * 10
    assert floats.fsum(numbers) == math.fsum(numbers)
    assert abs(floats.cbrt(27.0) - 3) < 1e-15 and floats.cbrt(-8.0) == -2
    assert floats.floor(-2.5) == -3 and floats.ceil(-2.5) == -2 and floats.copysign(3, -0.0) == -3
    assert abs(floats.big_log2(3**5000) - 5000 * math.log2(3)) < 1e-11            # an int that is too large for a float
    assert floats.comb(50, 20) == math.comb(50, 20) and floats.factorial(30) == math.factorial(30)
    assert floats.gcd(12, 18, 27) == 3 and floats.lcm(4, 6, 10) == 60 and floats.isqrt(10**41) == math.isqrt(10**41)


def test_complex_floats():
    for z in (0.3 + 0.4j, -2 + 1j, 1.5 - 3j, -0.1 - 0.2j, 2j, 4 + 0j, 12 + 7j):
        for name in ("exp", "log", "sqrt", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh", "asinh", "acosh", "atanh"):
            if z in (2j, 4 + 0j) and name in ("asin", "acos", "atan", "asinh", "acosh", "atanh"):
                continue                     # on a cut, where both sides are right
            found, right = getattr(floats, "complex_" + name)(z), getattr(cmath, name)(z)
            assert abs(found - right) <= 2e-15 * abs(right) + 1e-16, (name, z, found, right)
        assert abs(floats.phase(z) - cmath.phase(z)) < 1e-15


def test_fractions():
    values = [(3, 4), (-5, 6), (0, 1), (7, 1), (10**30 + 1, 3**20)]
    for a in values:
        for b in values:
            x, y, u, v = Fraction(*a), Fraction(*b), fractions.Fraction(*a), fractions.Fraction(*b)
            for f in (lambda p, q: p + q, lambda p, q: p - q, lambda p, q: p * q, lambda p, q: p / q, lambda p, q: p // q, lambda p, q: p % q):
                try:
                    right = f(u, v)
                except ZeroDivisionError:
                    raises(ZeroDivisionError, f, x, y)
                    continue
                found = f(x, y)
                assert found == right and (found.numerator, found.denominator) == (right.numerator, right.denominator)
            assert (x < y, x <= y, x == y) == (u < v, u <= v, u == v)
            assert hash(x) == hash(u) and str(x) == str(u) and float(x) == float(u) and math.floor(x) == math.floor(u)
            assert math.ceil(x) == math.ceil(u) and round(x) == round(u) and math.trunc(x) == math.trunc(u) and abs(x) == abs(u)
    assert Fraction("0.25") == Fraction(" 1/4 ") == Fraction(0.25) == Fraction(1, 4) and Fraction("1e-3") == Fraction(1, 1000)
    assert Fraction(2, 3) ** -2 == Fraction(9, 4) and Fraction(4) ** Fraction(1, 2) == 2.0 and Fraction(1, 2) + 0.5 == 1.0
    assert Fraction(math.pi).limit_denominator(1000) == fractions.Fraction(math.pi).limit_denominator(1000)
    assert pickle.loads(pickle.dumps(Fraction(1, 3))) == Fraction(1, 3) and isinstance(Fraction(1, 3), fractions.Fraction) is False
    assert Num(Fraction(1, 4)) == Num("0.25") and Fraction(1, 2) + fractions.Fraction(1, 3) == Fraction(5, 6)
    assert Num(1) / Fraction(2, 3) == Num("1.5") and Fraction(1, 4) * Num(2) == Num("0.5") and Num(3) == Fraction(6, 2) and Num(1) < Fraction(3, 2)
    assert integral(0, 1, lambda x: Fraction(1, 2) * x) == Num("0.25") and str(derivative(lambda x: x**2 * Fraction(1, 2))) == "lambda x: x"
    raises(ZeroDivisionError, Fraction, 1, 0)
    raises(ValueError, Fraction, "a half")
    raises(ValueError, Fraction, float("nan"))


def test_random_numbers():
    """The same as those of Python for the same seed."""
    for seed in (0, 1, 12345678901234567890, "text", -7):
        ours, right = Random(seed), random.Random(seed)
        for _ in range(3):
            assert [ours.random() for _ in range(700)] == [right.random() for _ in range(700)]
            assert ours.getrandbits(100) == right.getrandbits(100) and ours.randrange(10**20) == right.randrange(10**20)
            assert ours.randint(-3, 9) == right.randint(-3, 9) and ours.choice("abcdef") == right.choice("abcdef")
            assert abs(ours.gauss(1, 2) - right.gauss(1, 2)) < 1e-14 and ours.uniform(2, 5) == right.uniform(2, 5)
            a, b = list(range(20)), list(range(20))
            ours.shuffle(a)
            right.shuffle(b)
            assert a == b and ours.sample(a, 5) == right.sample(b, 5)
            assert ours.choices(a, k=5) == right.choices(b, k=5)
            assert abs(ours.expovariate(2) - right.expovariate(2)) < 1e-14
    copy = pickle.loads(pickle.dumps(ours))
    assert copy.random() == ours.random()


def test_same_digits_at_any_precision():
    """The faster ways of the functions must agree with a much higher precision."""
    functions = [(sqrt, "2.3"), (exp, "1.7"), (ln, "2.3"), (sin, "1.7"), (cos, "20.3"), (tan, "0.7"), (atan, "3.3"), (gamma, "3.7"), (gamma, "-2.3"),
                 (loggamma, "12.3"), (digamma, "2.7"), (erf, "0.7"), (erfc, "2.7"), (erfinv, "0.3"), (zeta, "3.3"), (ellipk, "0.3"), (ellipe, "0.3"),
                 (airyai, "1.3"), (airyai, "-4.3"), (airybi, "1.3"), (lambertw, "2.3"), (ei, "1.3"), (dawson, "1.3"), (normal_cdf, "-3.3")]
    more = [(lambda x: besselj(1, x), "2.7"), (lambda x: bessely(0, x), "2.7"), (lambda x: besselk(Num("0.3"), x), "1.7"), (lambda x: besseli(2, x), "2.7"),
            (lambda x: beta(x, 3), "2.7"), (lambda x: polygamma(2, x), "2.7"), (lambda x: polylog(3, x), "0.7"), (lambda x: agm(1, x), "2.7"),
            (lambda x: hyp1f1(1, 2, x), "1.7"), (lambda x: hyp2f1(1, Num("0.5"), 3, x), "0.7"), (lambda x: upper_gamma(2, x), "1.7"),
            (lambda x: t_quantile(x, 5), "0.9"), (lambda x: chi_square_cdf(x, 4), "3.3")]
    for f, x in functions + more:
        found = {}
        for digits in (15, 50, 90) + ((200,) if NATIVE else ()):
            Num.precision = digits
            found[digits] = f(Num(x))
        Num.precision = 220
        best = found.pop(max(found))
        for digits, value in found.items():
            assert abs(value - best) <= abs(best) * Num(10) ** (1 - digits), (f, x, digits, value)
        Num.precision = 50


if __name__ == "__main__":
    run(globals())
