"""Checks relations between numbers, long sums and proven digits: python tests/test_high_precision.py"""

import random
import sys
from fractions import Fraction
from itertools import product

from checks import close, raises, run
import ashmath
from ashmath import *

CORE = "--python" not in sys.argv                             # special functions with intervals need the C++ core
NAMES = {name: getattr(ashmath, name) for name in ashmath.__all__}


def with_digits(p, f):
    Num.precision = p
    try:
        return f()
    finally:
        Num.precision = 50


def test_constants():
    """The new series against the old ways to work them out."""
    for p in (5, 15, 50, 77, 300):
        three, two, gamma_ = with_digits(p + 10, lambda: (hurwitz_zeta(3, 1), dirichlet_l(2, [0, 1, 0, -1]), -digamma(1)))
        ours = with_digits(p, lambda: (zeta(3), dirichlet_beta(2), euler_gamma(), apery_constant(), catalan_constant()))
        for a, b in zip(ours, (three, two, gamma_, three, two)):
            assert a == with_digits(p, lambda: b + 0), f"{a} is not {b} with {p} digits"
    a = with_digits(3000, lambda: (zeta(3), catalan_constant(), euler_gamma()))
    b = with_digits(2000, lambda: (zeta(3), catalan_constant(), euler_gamma()))
    assert with_digits(2000, lambda: all(x + 0 == y for x, y in zip(a, b)))
    assert str(euler_gamma()) == "0.57721566490153286060651209008240243104215933593992"


def test_constants_in_proofs():
    assert proven_value(omega_constant) == omega_constant() and proven_value(dottie_number, 100) == with_digits(100, dottie_number)
    if not CORE:
        return
    for f in (zeta, dirichlet_beta):
        assert f(3) in f(Interval(3)) and f(2) in f(Interval(2))
    for constant in (euler_gamma, plastic_ratio, omega_constant, dottie_number, soldner_constant, laplace_limit, golden_ratio, sierpinski_constant):
        assert proven_value(constant) == constant() and proven_value(constant, 100) == with_digits(100, constant)
    raises(TypeError, proven_value, khinchin_constant)


def test_intervals_in_more_functions():
    if not CORE:                                             # erf and proofs with agm need it
        return
    for f, low, high in ((lambertw, "-0.3", 3), (lambertw, 0, 1), (erfinv, "-0.9", "0.99"), (erfinv, 0, "1e-30"), (nome, "0.01", "0.9"),
                         (lambda x: agm(x, 2), "0.1", 7), (lambda x: agm(3, x), "0.1", 7), (agm, "0.5", 1)):
        x = Interval(low, high)
        y = f(x)
        for k in range(11):
            at = x.lower + (x.upper - x.lower) * k / 10
            assert f(at) in y and f(at) in Interval(f(Interval(at)).lower - Num("1e-48"), f(Interval(at)).upper + Num("1e-48"))
            assert f(Interval(at)).width < Num("1e-44")
        assert y.width < 1000 * (f(x.upper) - f(x.lower)) + 1
    for x in ("0.1", "0.5", 5):                              # f(inverse(x)) must hold x
        w = lambertw(Interval(x))
        assert Num(x) in w * exp(w)
    raises(ValueError, lambertw, Interval(-1, 0))
    raises(ValueError, erfinv, Interval(0, 1))
    raises(TypeError, lambertw, Interval(1, 2), 1)
    root = proven_roots(lambda x: agm(x, 1) - Num("1.5"), 1, 3).proven
    assert len(root) == 1 and abs(agm(root[0].midpoint, 1) - Num("1.5")) < Num("1e-14")


def test_lattices():
    chance = random.Random(5)
    for n in range(1, 7):
        for _ in range(6):
            A = [[chance.randrange(-50, 51) for _ in range(n)] for _ in range(n)]
            d = det(Matrix(A))
            if not d:
                raises(ValueError, lattice_reduction, A)
                continue
            B = lattice_reduction(A)
            assert hermite_normal_form(B) == hermite_normal_form(A) and abs(det(B)) == abs(d)
            first = sum(x * x for x in B.entries[0])
            assert first ** n <= (Num(4) / Num("2.96")) ** (n * (n - 1) / 2) * d ** 2 * Num("1.0001")
            if n <= 3:                                       # the shortest one, by trying many
                shortest = min(sum(sum(c * v for c, v in zip(some, column)) ** 2 for column in zip(*B.entries))
                               for some in product(range(-4, 5), repeat=n) if any(some))
                assert first <= (Num(4) / Num("2.96")) ** (n - 1) * shortest
    assert lattice_reduction([[3, 0, 1], [1, 1, 1]]).shape == (2, 3)
    raises(ValueError, lattice_reduction, [[1, 2], [2, 4]])
    raises(ValueError, lattice_reduction, [[1, 2], [2]])


def test_relations():
    chance = random.Random(3)
    for n, size, digits in ((2, 10**9, 50), (3, 10**6, 50), (5, 1000, 50), (8, 10**6, 100), (10, 10**8, 150)):
        for complex_ones in (False, True):
            def case():
                x = [exp(sqrt(Num(chance.randrange(2, 10**6))) / 1000) * (exp(I * k) if complex_ones else 1) for k in range(n - 1)]
                a = [chance.randrange(-size, size + 1) for _ in x] + [chance.randrange(1, size)]
                x.append(-sum((c * v for c, v in zip(a, x)), Num(0)) / a[-1])
                found = integer_relation(x)
                g = gcd(*a) if n > 1 else 1
                sign = 1 if next(v for v in a if v) > 0 else -1
                assert found == [int(v * sign // g) for v in a], f"{found} is not {a}"
            with_digits(digits, case)
    assert integer_relation([1, 1]) == [1, -1] and integer_relation([3, 5, 7]) is not None
    assert integer_relation([2, 0, 3]) == [0, 1, 0]
    assert integer_relation([Num(1) / 3, 1]) == [3, -1] and integer_relation([Num("1e30") * pi(), pi() * Num("1e30") * 7]) == [7, -1]


def test_no_relations():
    """If it finds nothing up to a size, trying all shows nothing either."""
    x = [pi(), e(), ln(2)]
    assert integer_relation(x) is None and integer_relation(x, 10) is None
    assert integer_relation([1, pi() * I, e() * I]) is None
    a, b, c = 17, -5, 11
    y = [pi(), e(), -(a * pi() + b * e()) / c]
    assert integer_relation(y, 17) == [17, -5, 11] and integer_relation(y, 16) is None
    raises(ValueError, integer_relation, [1])
    raises(ValueError, integer_relation, x, 10**20)
    raises(ValueError, integer_relation, [sqrt(k) for k in range(2, 60)])
    # sin(1) and so on aren't found by chance
    for k in range(1, 30):
        assert integer_relation([sin(k), exp(Num(1) / k), cos(k), 1]) is None


def test_polynomials():
    for x, right in ((Num(3) / 7, [-3, 7]), (sqrt(2), [-2, 0, 1]), (golden_ratio(), [-1, -1, 1]), (I, [1, 0, 1]), (plastic_ratio(), [-1, -1, 0, 1]),
                     (0, [0, 1]), ((1 + I * sqrt(7)) / 2, [2, -1, 1])):
        assert find_polynomial(x) == Polynomial(right), f"{x}: {find_polynomial(x)}"
    p = with_digits(200, lambda: find_polynomial(Num(3).root(3) - sqrt(2) + sqrt(5), 12))
    assert p.degree == 12 and with_digits(200, lambda: abs(p(Num(3).root(3) - sqrt(2) + sqrt(5)))) < Num("1e-190")
    p = with_digits(150, lambda: find_polynomial(exp(2 * pi() * I / 11), 10))
    assert p == Polynomial([1] * 11)
    assert find_polynomial(e(), 5) is None
    raises(ValueError, find_polynomial, 2, 0)


def test_identify():
    third = Num(1) / 3
    for x in (Num(5), -Num(3) / 7, sqrt(2), 1 - sqrt(8) / 3, (3 - sqrt(17)) / 2, 2 / pi(), 1 / (3 * sqrt(pi())), Num(2)**third, e()**2 * pi()**(2 * third) * 6 / 5,
              -pi() * sqrt(3), pi() / 4 + ln(2) / 3, euler_gamma() - 1, 2 / pi() + 1, 7 * zeta(3) / 8 - pi()**2 / 12, 3 * catalan_constant(), Num("123456.75"), Num(0),
              gamma(third) * gamma(2 * third), polygamma(1, Num(1) / 4), nsum(lambda n: 1/(n*(2*n - 1)), 1, inf)):
        text = identify(x)
        assert text is not None and abs(eval(text, dict(NAMES)) - x) < Num("1e-45"), f"{x}: {text}"
    assert identify(sin(1)) is None and identify(exp(sqrt(2))) is None
    assert identify(3 * sin(1) - 1, {"sin(1)": sin(1)}) == "-1 + 3*sin(1)" and identify(pi(), {"e()": e()}) is None
    raises(ValueError, identify, I)
    raises(ValueError, identify, sin(1), ["nothing_like_this"])
    raises(ValueError, lambda: with_digits(20, lambda: identify(pi())))


def test_split_sums():
    for p in (10, 50, 500):
        def case():
            close([split_sum(1, 2), split_sum(1, lambda k: k), split_sum(-1, lambda k: 2*k*(2*k - 1)), split_sum(1, 3, lambda k: k**2), split_sum(1, 2, lambda k: k - 1)],
                  [2, e(), cos(1), Num(3) / 2, 0], p - 1)
            close(split_sum(lambda k: k, lambda k: 2*(2*k + 1)), 2 * pi() / sqrt(27), p - 1)
        with_digits(p, case)
    f = lambda k: 0 if k == 5 else k                         # it ends there
    assert split_sum(f, 1) == 1 + 1 + 2 + 6 + 24
    small = split_sum(-10**3, lambda k: k)                   # exp(-1000): the terms get very large first
    assert abs(small / exp(-1000) - 1) < Num("1e-48")
    for q in (1, -1):
        raises(ArithmeticError, split_sum, 1, q)
    raises(ArithmeticError, split_sum, lambda k: k, 1)
    raises(ArithmeticError, split_sum, lambda k: k, lambda k: k + 1)
    raises(ValueError, split_sum, Num("0.5"), 1)
    raises(ZeroDivisionError, split_sum, 1, lambda k: k - 3)


def test_far_digits():
    def digits(x, start, count):
        return format(int((x * 16 ** start % 1) * 16 ** count), "x").zfill(count)
    def case():
        for name, x in (("pi", pi()), ("ln2", ln(2)), ("pi**2", pi() ** 2)):
            for start, count in ((0, 1), (0, 30), (1, 5), (57, 12), (800, 40)):
                assert bbp_digits(start, count, name) == digits(x, start, count), f"{name} from {start}"
    with_digits(1100, case)
    raises(ValueError, bbp_digits, -1)
    raises(ValueError, bbp_digits, 1, 1, "e")


def test_proven_digits():
    more = (lambda: zeta(5) / Interval(3), lambda: gamma(Interval("0.2"))) if CORE else ()
    for f in (lambda: sqrt(2), lambda: exp(pi()), lambda: agm(1, 2), lambda: lambertw(2), lambda: Interval(1) / 4, lambda: 7) + more:
        for p in (1, 10, 50):
            exact, ours = with_digits(p + 30, lambda: Interval(f()).midpoint), proven_value(f, p)
            assert f"{ours:.{p}}" == f"{exact:.{p}}", f"{ours} is not {exact} with {p} digits"
    assert proven_value(lambda: 1 / (exp(pi() * sqrt(163)) - 262537412640768744), 5) == Num("-1.3335e12")
    raises(ArithmeticError, proven_value, lambda: sin(pi()), 10)
    raises(TypeError, proven_value, 3)
    raises(TypeError, proven_value, lambda: "x")
    raises(ValueError, proven_value, pi, 0)
    assert digits_lost(lambda x: x + 1, 1) == 0 and digits_lost(lambda x: (x + 0.5) - x - 0.5, Num("1e60"), precision=20) == 20
    assert 24 <= digits_lost(lambda x: sqrt(x + 1) - sqrt(x), Num("1e25")) <= 26
    assert digits_lost(sin, 1) <= 1
    raises(TypeError, digits_lost, 5)


if __name__ == "__main__":
    run(globals())
