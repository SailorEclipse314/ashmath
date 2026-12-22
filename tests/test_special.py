"""Checks the special functions against the Python versions of their C++ parts.

Run: python tests/test_special.py [number of random cases] [names of tests]
"""

import random
import sys

from checks import raises
from test_number import BUILT, compiled, in_python, python, set_precision

CASES = 25

ONE = ["gamma", "digamma", "erf", "erfc", "dawson", "ei", "e1", "si", "ci", "zeta", "xi",
       "dirichlet_eta", "dirichlet_beta", "airyai", "airybi", "lambertw", "barnes_g", "k_function"]
TWO = ["beta", "lower_gamma", "upper_gamma", "besselj", "bessely", "besseli", "besselk",
       "hurwitz_zeta", "polylog", "hyp0f1", "hermite", "legendre"]


def answer(ashmath, name, args):
    def convert(x):
        return [convert(y) for y in x] if isinstance(x, list) else ashmath.Num(x)
    try:
        return getattr(ashmath, name)(*[convert(x) for x in args])
    except (ArithmeticError, ValueError) as error:
        return type(error)


def both(name, *args):
    """Both versions must agree, up to 1 in the last digit."""
    ours = answer(compiled, name, args)
    right = in_python(answer, python, name, args)
    if isinstance(ours, type) or isinstance(right, type):
        assert ours == right, f"{name}{args}: C++ gives {ours}, Python gives {right}"
        return
    right = compiled.Num._make(right._z)
    unit = compiled.Num(10) ** (1 - compiled.Num.precision)
    assert abs(ours - right) <= abs(right) * unit, (
        f"{name}{args} to {compiled.Num.precision} digits: C++ gives {ours}, Python gives {right}")


def value(rng, low=-4, high=5):
    """A number as text: whole, a half, or any; sometimes complex."""
    style = rng.random()
    if style < 0.2:
        return str(rng.randint(int(low), int(high)))
    if style < 0.3:
        return str(rng.randint(int(low), int(high) - 1) + 0.5)
    x = f"{rng.uniform(low, high):.{rng.randint(1, 6)}f}"
    return x if style < 0.75 else f"{x}{rng.uniform(-4, 4):+.3f}i"


def test_one_argument(cases=CASES):
    rng = random.Random(1)
    for name in ONE:
        for _ in range(cases):
            set_precision(rng.choice((5, 15, 30, 50)))
            both(name, value(rng))
    for name in ("gamma", "loggamma", "zeta"):
        for _ in range(cases):
            both(name, value(rng, 0, 40))
    set_precision(50)


def test_two_arguments(cases=CASES):
    rng = random.Random(2)
    for name in TWO:
        for _ in range(cases // 2):
            set_precision(rng.choice((5, 15, 30)))
            x = value(rng)
            if name in ("upper_gamma", "lower_gamma", "besselk", "bessely"):
                both(name, x, str(rng.uniform(0.1, 9)))
            else:
                both(name, x, value(rng, -2, 3))
    set_precision(50)


def test_hypergeometric(cases=CASES):
    rng = random.Random(3)
    for _ in range(cases):
        set_precision(rng.choice((10, 20, 40)))
        a, b, c = value(rng), value(rng), value(rng, 1)
        z = rng.choice(("0.3", "-0.7", "0.4+0.5i", "0.93", "0.97", "-3", "2+i", "1.02+0.05i"))
        both("hyp2f1", a, b, c, z)
        both("hyp1f1", a, c, value(rng))
        both("hyper", [a, b], [c, "1.3"], value(rng))
    set_precision(15)
    both("hyper", ["1", "2", "0.37"], ["4", "5"], "1")
    both("hyper", ["1", "1"], ["2"], "0.95")
    both("hyper", ["1", "2"], ["3"], "0.9")              # c = a + b
    both("hyper", ["1", "2"], ["2.5"], "0.93")
    both("meijerg", [[], []], [["0", "0"], []], "1.5")
    set_precision(50)


def test_other():
    rng = random.Random(4)
    for p in (10, 30):
        set_precision(p)
        for _ in range(8):
            both("incomplete_beta", str(rng.random()), str(rng.uniform(0.1, 9)),
                 str(rng.uniform(0.1, 9)))
            both("lerchphi", rng.choice(("0.5", "-0.8", "0.3+0.4i", "0.95")), value(rng),
                 str(rng.uniform(0.1, 5)))
            both("loggamma", f"{rng.uniform(0.01, 3)}{rng.uniform(-90, 90):+}i")
            both("zeta", f"0.5{rng.uniform(5, 60):+}i")
        both("siegelz", "14.134725141734693790457251983562")
        both("polylog", "0.37", "0.95")
        both("dirichlet_l", "2.5", ["0", "1", "-1", "1", "-1"])
        for x in ("1e-30", "1e-400", "1e-400+1e-400i", "1e25", "1e8+1e9i", "2999.5"):
            both("gamma", x if "e" not in x or "e-" in x else "123.25")
            both("loggamma", x)
    set_precision(50)


def test_many_digits():
    set_precision(400)
    for name, args in [("gamma", ("0.3",)), ("zeta", ("3",)), ("zeta", ("0.5+3i",)),
                       ("euler_gamma", ()), ("polylog", ("3", "0.5")), ("besselj", ("0.3", "2"))]:
        both(name, *args)
    set_precision(50)


def test_zeta_zeros():
    for p in (15, 50):
        set_precision(p)
        both("siegelz_rs", "40.5")
        both("siegelz_rs", "250.125")
        both("theta_prime", "6.25")
        both("theta_prime", "1234.5")
        both("gram_point", "3")
    set_precision(50)
    c = compiled
    # Riemann-Siegel where t is large, checked against mpmath 1.3 with 70 digits
    for t, value in [("54321.25", "1.35311336183152556418387373819030085583186973"),
                     ("1000000", "-2.80613387843069847868900402435190888246872061")]:
        assert abs(c.siegelz_rs(t) - c.Num(value)) < c.Num(10) ** -44
    assert abs(c.gram_point(10**6) - c.Num("600270.459834343689503774292343251800841753852")) < c.Num(10) ** -38
    assert c.siegelz_rs(t) and c._native.siegelz_used_rs()
    # N(T) for T = 10**4 and 10**5 is known: 10142 and 138069
    assert [c.Riemann_von_Mangoldt(10**k, exact=True) for k in (4, 5)] == [10142, 138069]
    # by Turing's method, from the zeros near T only; Rosser's rule fails near 14253737
    assert [c.Riemann_von_Mangoldt(T, exact=True) for T in (10**8, 10**10, 14253737)] == \
        [248008025, 32130158315, 30930930]
    raises(ValueError, c.find_zeta_zeros, 10**8)
    zeros = c.find_zeta_zeros(10**4)
    assert len(zeros) == 10142 and zeros[-1] == c.Num("9998.850397") and zeros[9999] == c.Num("9877.782654")
    assert all(a < b for a, b in zip(zeros, zeros[1:]))
    first = c.find_zeta_zeros(30, precision=45)[0]
    assert first == c.Num("14.1347251417346937904572519835624702707842571")
    # more digits than floats hold, where Riemann-Siegel takes over
    assert c.find_zeta_zeros(9878, precision=25)[-1] == c.Num("9877.782654005501142774099")


def test_bernoulli():
    for n in range(121):
        assert (compiled.number_theory.sequences._bernoulli_fraction(n) ==
                python.number_theory.sequences._bernoulli_fraction(n))
    assert compiled.bernfrac(12) == (-691, 2730) and compiled.bernfrac(1) == (-1, 2)
    total = sum(compiled.core.integers._binomial(61, k) * compiled.bernoulli(k) for k in range(61))
    assert abs(total) < compiled.Num(10) ** -10


def test_bad_arguments():
    native, one, half = compiled._native, compiled.Num(1), compiled.Num("0.5")
    for f in [lambda: native.gamma(one - 1), lambda: native.gamma(1), lambda: native.log_gamma(-one),
              lambda: native.hypergeometric([1], [], half, 5), lambda: native.zeta(one, one),
              lambda: native.hypergeometric([one], [], one, 50), lambda: native.zeta(one * 2, one * 0),
              lambda: native.lerch(one, one, one), lambda: native.lerch(half, half, -one),
              lambda: native.hypergeometric([one], [-one], half, 50),
              lambda: native.gram_point(-2), lambda: native.zeta_zeros(100.0, 0),
              lambda: native.siegelz_rs(compiled.Num(1, 1))]:
        try:
            f()
        except (TypeError, ValueError, ArithmeticError):
            continue
        raise AssertionError("bad arguments went through")


if __name__ == "__main__":
    if not BUILT:
        sys.exit("The C++ core is not built. Run: pip install -e .")
    wanted = [arg for arg in sys.argv[1:] if not arg.isdigit()]
    for arg in sys.argv[1:]:
        if arg.isdigit():
            CASES = int(arg)
    for name, test in list(globals().items()):
        if name.startswith("test_") and (not wanted or name in wanted):
            test(CASES) if test.__defaults__ else test()
            print("ok", name, flush=True)
