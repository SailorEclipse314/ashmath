"""Checks the polynomials behind the tensors in C++ against the Python versions.

Run: python tests/test_polynomials.py [names of tests]
"""

import random
import sys

from test_number import BUILT, compiled, in_python, python

OURS, RIGHT = compiled.tensors.polynomials, python.tensors.polynomials
VARIABLES = 5


def random_terms(rng, most=6, degree=3, size=9, variables=range(VARIABLES)):
    """{powers: coefficient}, never empty."""
    out = {}
    for _ in range(rng.randint(1, most)):
        m = [0] * VARIABLES
        for v in variables:
            m[v] = rng.randint(0, degree)
        out[tuple(m)] = rng.choice([-1, 1]) * rng.randint(1, size)
    return out


def plain(x):
    """An answer as something the two versions can be compared by."""
    if isinstance(x, (tuple, list)):
        return [plain(c) for c in x]
    if type(x) is OURS._native.Polynomial:
        return OURS._p_terms(x)
    return x


def outcome(module, name, *args):
    """What this function gives, with polynomials given as {powers: coefficient}."""
    def make(x):
        if isinstance(x, dict):
            return module._p_make(x, VARIABLES)
        return [tuple(make(c) for c in rule) for rule in x] if isinstance(x, list) else x
    try:
        return plain(getattr(module, name)(*[make(x) for x in args]))
    except (ArithmeticError, ValueError) as error:
        return type(error).__name__


def both(name, *args):
    ours, right = outcome(OURS, name, *args), outcome(RIGHT, name, *args)
    assert ours == right, f"{name}{args}: C++ gives {ours}, Python gives {right}"
    return right


def test_arithmetic():
    rng = random.Random(1)
    for i in range(400):
        size = 10 ** rng.choice([1, 1, 18, 19, 40, 200])
        a, b = random_terms(rng, 12, 4, size), random_terms(rng, 12, 4, size)
        n = rng.randint(-size, size) or 1
        v = rng.randrange(VARIABLES)
        both("_p_add", a, b)
        both("_p_add", a, b, -1)
        assert both("_p_add", a, a, -1) == {}
        ab = both("_p_mul", a, b)
        both("_p_pow", a, rng.randint(0, 3))
        assert both("_p_times", both("_p_times", a, n), 1, n) == a
        both("_p_shift", a, tuple(rng.randint(0, 5) for _ in range(VARIABLES)))
        both("_p_degree", a, v)
        both("_p_slope", a, v)
        both("_p_leading", a)
        both("_p_constant", {(0,) * VARIABLES: n})
        both("_p_constant", a)
        both("_p_positive", a)
        both("_p_strip", ab)
        assert both("_p_divide", ab, b) == a
        both("_p_divide", ab, a if i % 2 else random_terms(rng, 3, 1))
        both("_p_divide", {**ab, (9,) * VARIABLES: 1}, b)
        same = OURS._p_key(OURS._p_make(a, VARIABLES)) == OURS._p_key(OURS._p_make(b, VARIABLES))
        assert same == (a == b)
    assert both("_p_mul", {}, random_terms(rng)) == {}


def test_gcd():
    rng = random.Random(2)
    for i in range(300):
        size = 10 ** rng.choice([1, 1, 1, 3, 25, 60])          # needs many primes
        used = rng.sample(range(VARIABLES), rng.randint(1, 3))
        a, b, g = [random_terms(rng, 4, 2, size, used) for _ in range(3)]
        a, b = both("_p_mul", a, g), both("_p_mul", b, g)
        found = both("_p_gcd", a, b)
        assert both("_p_divide", found, both("_p_strip", g)[2]) is not None
        both("_p_gcd", a, {})
    one = (0,) * VARIABLES
    x, y = (1, 0, 0, 0, 0), (0, 1, 0, 0, 0)
    prime = 2 ** 61 - 1                                      # the first prime it tries
    for a, b in [({x: prime, one: 1}, {x: prime, y: 1, one: 1}), ({x: 1, one: prime}, {x: 1}),
                 ({x: prime, y: 1}, {x: 2 * prime, y: 2})]:
        g = {x: 1, y: prime, one: 3}
        both("_p_gcd", both("_p_mul", a, g), both("_p_mul", b, g))


def test_repeated_factors():
    rng = random.Random(3)
    for _ in range(100):
        used = rng.sample(range(VARIABLES), 2)
        a, b = random_terms(rng, 3, 2, 5, used), random_terms(rng, 3, 1, 5, used)
        p = both("_p_mul", both("_p_pow", a, rng.randint(1, 3)), both("_p_pow", b, rng.randint(1, 2)))
        p = both("_p_positive", both("_p_strip", p)[2])
        total = {(0,) * VARIABLES: 1}
        for f, power in both("_p_repeats", p):
            total = both("_p_mul", total, both("_p_pow", f, power))
        assert total == p


def test_lowest_terms():
    rng = random.Random(4)
    one, s2, x = (0,) * VARIABLES, (0, 0, 2, 0, 0), (1, 0, 0, 0, 0)
    circle = (3, 2, {one: 1, s2: -1}, {one: 1})                   # cos**2 is 1 - sin**2
    root = (4, 2, {x: 1, one: 1}, {x: 1})                         # a square root of (x + 1)/x
    third = (4, 3, {x: 2}, {one: 1})
    for i in range(300):
        rules = [[circle], [circle, root], [circle, third], []][i % 4]
        top, bottom = random_terms(rng, 4, 2), random_terms(rng, 3, 2)
        both("_p_reduce", both("_p_mul", top, bottom), rules)
        most = rng.choice([1, 12])
        ours = both("_p_lowest", top, bottom, rules, most)
        assert not ours[0] or both("_p_gcd", *ours) == {one: 1}
    unknown = [(3, 2, None, None)]
    assert both("_p_lowest", {(0, 0, 0, 2, 0): 1}, {one: 1}, unknown, 12) == 3
    both("_p_lowest", {one: 1}, {}, [circle], 12)
    both("_p_lowest", {}, {one: 1}, [circle], 12)


def test_large_powers():
    big = OURS._p_make({(32767, 0, 0, 0, 0): 1}, VARIABLES)
    for f in (lambda: OURS._p_mul(big, big), lambda: OURS._p_shift(big, (1, 0, 0, 0, 0)),
              lambda: OURS._p_make({(32768, 0, 0, 0, 0): 1}, VARIABLES)):
        try:
            f()
        except OverflowError:
            continue
        raise AssertionError("no OverflowError")


def test_whole_formulas():
    def answers(a):
        sin, cos, exp, sqrt = a.sin, a.cos, a.exp, a.sqrt
        out = []
        for g in (a.Metric(lambda t, r, theta, phi, M: [-(1 - 2*M/r), 1/(1 - 2*M/r), r**2, r**2*sin(theta)**2]),
                  a.Metric(lambda x, y: [[2 + sin(x)*cos(y), x], [x, 3 + cos(y)**2]]),
                  a.Metric(lambda x, y: [[1 + exp(-2*x), y/3], [y/3, 1 + sqrt(x)]]),
                  a.Metric(lambda x, y, z: [[3 + x**2, x*y, 0], [x*y, 2 + sin(z), z], [0, z, 5]]),
                  a.Metric.from_map(lambda u, v, R, r: [(R + r*cos(v))*cos(u), (R + r*cos(v))*sin(u), r*sin(v)], 2)):
            out += [str(x) for x in (g, g.christoffel(), g.riemann(), g.ricci(), g.scalar_curvature(),
                                     g.volume_element())]
        return out
    ours, right = answers(compiled), in_python(answers, python)
    for a, b in zip(ours, right):
        assert a == b, f"C++ gives {a}, Python gives {b}"


if __name__ == "__main__":
    if not BUILT or not OURS._native:
        sys.exit("The C++ core isn't built (or is older than these tests): run pip install -e .")
    wanted = sys.argv[1:]
    for name, test in list(globals().items()):
        if name.startswith("test_") and (not wanted or name in wanted):
            test()
            print("ok", name, flush=True)
