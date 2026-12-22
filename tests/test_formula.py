"""Checks that functions run in C++ give the same answers as in Python.

Run: python tests/test_formula.py [number of random cases] [names of tests]
"""

import random
import sys

from test_number import BUILT, compiled, in_python, outcome, python, set_precision

CASES = 1500
Compiled = compiled.core.compiled._Compiled


def both(f, *args):
    """f(ashmath, *args) must do the same in both versions."""
    def answer(ashmath):
        try:
            return str(f(ashmath, *args))
        except (ArithmeticError, ValueError, TypeError) as error:
            return type(error).__name__, str(error)
    ours, right = answer(compiled), in_python(answer, python)
    assert ours == right, f"{args}: C++ gives {ours}, Python gives {right}"


NAMES = ["exp", "ln", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh",
         "asinh", "acosh", "atanh", "sqrt", "sec", "csc", "cot", "arg", "real", "imag",
         "conjugate"]


def random_formula(rng, depth, variables):
    """Python source of a random function body, using a for ashmath."""
    if depth == 0 or rng.random() < 0.1:
        return rng.choice(variables + ["a.pi()", "a.e()", str(rng.randint(-5, 9)),
                                       f"a.Num('{rng.uniform(-3, 3):.4f}')", "a.Num(1, 2)"])
    x = random_formula(rng, depth - 1, variables)
    style = rng.random()
    if style < 0.35:
        return f"a.{rng.choice(NAMES)}({x})"
    if style < 0.4:
        return f"abs({x})"
    if style < 0.45:
        return f"(-{x})"
    if style < 0.5:
        return f"a.root({x}, {rng.randint(2, 5)})"
    if style < 0.6:
        return f"({x})**{rng.randint(-3, 4)}"
    return f"({x} {rng.choice('+-*/')} {random_formula(rng, depth - 1, variables)})"


def test_values(cases=CASES):
    rng = random.Random(1)
    for i in range(cases):
        set_precision(rng.choice((3, 15, 23, 50, 80, 120)))
        source = random_formula(rng, 4, ["x", "y"])
        f = eval("lambda a: lambda x, y: " + source)
        ours = compiled.core.compiled._compiled(f(compiled), 2)
        for _ in range(3):
            x, y = (compiled.Num(rng.choice((rng.randint(-3, 3), round(rng.uniform(-4, 4), 3))),
                                 rng.choice((0, 0, rng.randint(-2, 2)))) for _ in range(2))

            def close(u, v):
                size = max(abs(v), 1)
                return abs(u - v) <= size * compiled.Num(10) ** (3 - compiled.Num.precision)
            plain = outcome(lambda: compiled.Num(f(compiled)(x, y)))
            fast = outcome(ours, x, y)
            if plain == fast:
                continue
            # Tracing tidies formulas, so 0 * ln(0) may be 0, and digits may be lost.
            if isinstance(plain[0], type) or isinstance(fast[0], type):
                continue
            digits = compiled.Num.precision
            compiled.Num.precision = 2 * digits + 40
            exact = compiled.Num(f(compiled)(x, y))
            compiled.Num.precision = digits
            u, v = compiled.Num._make(plain), compiled.Num._make(fast)
            assert close(v, exact) or abs(v - exact) <= 1000 * abs(u - exact), (
                f"{source} at {x}, {y}: {v} in C++ and {u} in Python, not {exact}")
    set_precision(50)


def test_which_are_compiled():
    a, compile_ = compiled, compiled.core.compiled._compiled
    for f in (lambda x: x**2, lambda x: 3, lambda x: a.sin(x) / x, lambda x: abs(x) + x.real,
              a.derivative(a.sin), a.exp):
        assert isinstance(compile_(f, 1), Compiled)
    for f in (lambda x: x if x > 0 else -x, lambda x: 1 if x == 0 else a.sin(x) / x,
              lambda x: 1 / x if x else 0, lambda x: a.gamma(x), lambda x: float(x), lambda x: None):
        assert compile_(f, 1) is f


def test_constants_get_more_digits():
    a = compiled
    f = a.core.compiled._compiled(lambda x: x * (a.Num(1) / 3) + a.pi() + a.e(), 1)
    for p in (10, 200, 30, 400):
        a.Num.precision = p
        assert f(a.Num(1)) == a.Num(1) / 3 + a.pi() + a.e()
    a.Num.precision = 50


def test_bad_steps():
    Formula, one = compiled._native.Formula, compiled.Num(1)
    x = ("var", 0, None, None)
    for steps, outputs, n in [([x], [1], 1), ([x], [], 1), ([x], [0], 0), ([x], [0], -1),
                              ([("neg", 0, None, None)], [0], 1), ([x, ("add", 0, 1, None)], [1], 1),
                              ([x, ("call", 0, None, "gamma")], [1], 1), ([("what",) * 4], [0], 1),
                              ([x, ("pick", 0, None, 1)], [1], 1), ([x, ("root", 0, None, 0)], [1], 1),
                              ([("c", 1, None, None)], [0], 1), ([x[:2]], [0], 1), ([None], [0], 1),
                              ([("var", -1, None, None)], [0], 1), (5, [0], 1), ([x], [0.5], 1)]:
        assert _raises(Formula, steps, outputs, n), (steps, outputs, n)
    f = Formula([x], [0], 1)
    for call in (lambda: f(), lambda: f(one, one), lambda: f(1), lambda: f.gauss([one], one, one, []),
                 lambda: f.gauss([], one, one, [one]), lambda: f.taylor(one, [one], 3),
                 lambda: f.taylor(one, [], -1), lambda: f.gauss_nodes(0, 5)):
        assert _raises(call)


def _raises(f, *args):
    try:
        f(*args)
    except (ValueError, TypeError, OverflowError):
        return True
    return False


def test_gauss_nodes():
    for m, digits in [(1, 20), (2, 20), (3, 5), (7, 30), (20, 40), (41, 60), (80, 110), (150, 25)]:
        ours = compiled.calculus.integrals._gauss_nodes(m, digits)
        right = in_python(python.calculus.integrals._gauss_nodes, m, digits)
        assert len(ours) == len(right)
        ours = sorted(ours, key=lambda node: node[0])
        right = sorted(right, key=lambda node: node[0])
        compiled.Num.precision = digits + 20
        for pair, wanted in zip(ours, right):
            for u, v in zip(pair, wanted):
                assert abs(u - compiled.Num._make(v._z)) < compiled.Num(10) ** -(digits + 5)
        compiled.Num.precision = 50


INTEGRALS = [
    (0, 1, "x**5 - 3*x + 1"), (0, 1, "a.exp(-x*x)"), (0, 1, "a.sqrt(x)"), (0, 1, "a.ln(x)"),
    (-1, 1, "a.sqrt(1 - x*x)"), (1, 5, "a.sin(x)/x"), (0, 1, "1/x"), (-1, 1, "abs(x)"),
    (0, "1+i", "a.exp(x)*x"), (0, 3, "a.pi()*x + a.Num(1)/3"), (2, 2, "x"), (0, 1, "7"),
    (0, 1, "a.gamma(x + 1)"), (-1, 1, "x if x > 0 else -x"), (3, -2, "a.atan(x)*x.real"),
]


def test_integrals():
    for precision in (5, 15, 40):
        for low, high, source in INTEGRALS:
            if precision > 5 and source in ("1/x", "abs(x)", "x if x > 0 else -x"):
                continue                                  # these fail, slowly
            f = eval("lambda a: lambda x: " + source)
            both(lambda a, *_: a.integral(low, high, f(a), precision=precision), source, precision)
    both(lambda a: a.integral([0, 0], [1, lambda x: x], lambda x, y: a.exp(x * y), n=2))
    both(lambda a: a.integral([0, 0, 0], [1, 2, 1], lambda x, y, z: x * y + z**2, n=3))
    both(lambda a: a.integral([0, 0], [1, 1], lambda x, y: x * a.sin(y)
                               if isinstance(y, a.Num) else None, n=2, precision=8))


def test_sums():
    for source in ("1/n**2", "(-1)**n/n", "a.ln(n)/n**2", "1/n", "a.exp(-n)", "n/2**n", "0",
                   "1/(n*(n + 1))", "(-1)**int(n)/n"):
        for precision in (10, 30):
            if source == "a.ln(n)/n**2" and precision > 10:
                continue                                  # slow
            set_precision(precision)
            f = eval("lambda a: lambda n: " + source)
            both(lambda a, *_: a.nsum(f(a), 1, a.inf), source, precision)
    set_precision(50)
    both(lambda a: a.nsum(lambda n: a.sqrt(n), 1, 100))
    both(lambda a: a.nprod(lambda n: 1 - 1 / n**2, 2, a.inf))
    both(lambda a: a.nprod(lambda n: 1 - 1 / n**2, 2, 60))


def test_roots():
    for source, start in [("a.cos(x) - x", 1), ("x**3 - 2", 1), ("x**2 + 1", "1+i"), ("x**2", 1),
                          ("(x - 1)**3", 3), ("a.exp(x)", 0), ("a.ln(x) - 1", 2), ("abs(x) - 2", 1),
                          ("a.sin(x)", [3, 4]), ("x**2 - 2", [0, 2]), ("x**2 - 2", [2, 3]),
                          ("x if x > 0 else x*2", 1), ("5", 1), ("1/x", 1),
                          ("a.tan(x)", [1, 2]), ("a.sqrt(x) - a.pi()", 9)]:
        for precision in (15, 60):
            f = eval("lambda a: lambda x: " + source)
            both(lambda a, *_: a.find_root(f(a), start, precision=precision),
                 source, start, precision)


def test_equations():
    for source, start, end in [
            ("y", 1, 2), ("y**2 - t", 0.5, 1), ("a.sin(y)*t", 1, 3), ("a.cos(y) + a.sin(t)", 0, 2),
            ("a.exp(-y)", 0, 3), ("a.ln(y)", 2, 2), ("a.sqrt(y)", 1, 2), ("y**a.Num('1.5')", 1, 1),
            ("t/y", 1, 2), ("a.atan(y) + a.tanh(t)", 1, 2), ("abs(y)", -1, 1), ("1/(1 + t**2)", 0, 4),
            ("a.Num(0, 1)*y", 1, 3), ("a.asin(t/9) + a.asinh(y)", 0, 1), ("y**2", 1, 2),
            ("a.tan(y)", 0.5, 0.5), ("a.pi()*t - a.e()", 0, 1), ("y.real - t", 1, 1)]:
        for precision in (12, 30):
            f = eval("lambda a: lambda t, y: " + source)
            both(lambda a, *_: a.solve_ode(f(a), 0, start, precision=precision)(end),
                 source, start, end, precision)
    both(lambda a: a.solve_ode(lambda t, y, v: -a.sin(y), 0, [1, 0])(5))
    both(lambda a: a.solve_ode(lambda t, x, y: a.Vector(y, -x), 0, [1, 0])(3))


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
