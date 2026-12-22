"""Checks that Num gives the same answers in C++ and in Python.

Run: python tests/test_number.py [number of random cases] [names of tests]
"""

import copy
import importlib
import operator
import os
import pickle
import random
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

if hasattr(sys, "set_int_max_str_digits"):
    sys.set_int_max_str_digits(0)


def take_out():
    """Make Python forget the loaded ashmath. Returns its modules."""
    names = [name for name in sys.modules if name.split(".")[0] == "ashmath"]
    return {name: sys.modules.pop(name) for name in names}


def load(compiled):
    """A fresh copy of ashmath, with or without its C++ core."""
    take_out()
    if not compiled:
        sys.modules["ashmath._native"] = None      # makes importing it fail
    return importlib.import_module("ashmath")


def in_python(f, *args):
    """Run f with the Python copy as the loaded one, since some of ashmath's
    functions import others when they run."""
    current = take_out()
    sys.modules.update(PYTHON_MODULES)
    try:
        return f(*args)
    finally:
        PYTHON_MODULES.update(take_out())
        sys.modules.update(current)


python = load(compiled=False)
PYTHON_MODULES = take_out()
compiled = load(compiled=True)
BUILT = compiled.core.number.Number is not compiled.core.number.PythonNumber
CASES = 20_000

BINARY = [operator.add, operator.sub, operator.mul, operator.truediv, operator.floordiv,
          operator.mod, divmod, operator.eq, operator.ne, operator.lt, operator.le, operator.gt,
          operator.ge]
UNARY = [operator.neg, operator.pos, abs, bool, hash, str, repr, int, float, complex, round,
         lambda x: round(x, 3), lambda x: f"{x:.5f}", lambda x: f"{x:.7}", lambda x: x.real,
         lambda x: x.imag, lambda x: x.conjugate(), lambda x: x.sqrt(), lambda x: x._times_i(),
         lambda x: x._over_i(), lambda x: x.is_real(), lambda x: x.is_integer(), copy.copy]


def plain(result):
    """A result as something the two versions can be compared by."""
    if isinstance(result, tuple):
        return tuple(plain(x) for x in result)
    for name in ("_z", "_ends"):
        if hasattr(result, name):
            return getattr(result, name)
    return result


def outcome(f, *args):
    try:
        return plain(f(*args))
    except (ArithmeticError, ValueError, TypeError) as error:
        text = str(error)
        return type(error), "unsupported" if text.startswith("unsupported operand") else text


def same(make, f, *args):
    """f must do the same in both versions. make builds its arguments."""
    ours = outcome(f, *make(compiled.Num, *args))
    right = in_python(lambda: outcome(f, *make(python.Num, *args)))
    assert ours == right, f"{f} of {args}: C++ gives {ours}, Python gives {right}"


def nums(Num, *args):
    return [Num._make(x) if isinstance(x, tuple) else x for x in args]


def real(rng, digits):
    """A random (m, e), often with long runs of 0s, 9s or a 5 where it could be a tie."""
    n = rng.randint(1, digits)
    style = rng.random()
    if style < 0.1:
        return 0, 0
    if style < 0.4:
        m = rng.randrange(10 ** n)
    elif style < 0.6:
        m = 10 ** n + rng.randint(-1, 1)
    elif style < 0.8:
        m = int("".join(rng.choice(("0", "9", "5", "49", "50")) for _ in range(n))[:n])
    else:
        m = rng.randint(1, 9)
    e = rng.choice((0, 0, 0, rng.randint(-n, 5), rng.randint(-60, 60), rng.randint(-300, 300)))
    return python.core.arithmetic._norm(m if rng.random() < 0.5 else -m, e)


def number(rng, digits):
    return real(rng, digits), (real(rng, digits) if rng.random() < 0.4 else (0, 0))


def set_precision(p):
    python.Num.precision = compiled.Num.precision = p


def test_operators(cases=CASES):
    rng = random.Random(1)
    for i in range(cases):
        if i % 50 == 0:
            set_precision(rng.choice((1, 2, 5, 15, 18, 19, 20, 37, 38, 39, 50, 57, 100, 200)))
        a, b = number(rng, 80), number(rng, 80)
        if rng.random() < 0.2:             # close to a, for cancellation
            m, e = a[0]
            b = python.core.arithmetic._norm(m * 10**30 + rng.randint(-9, 9), e - 30), b[1]
        for f in BINARY:
            same(nums, f, a, b)
        for f in rng.sample(UNARY, 5):
            same(nums, f, a)
        same(nums, operator.pow, a, rng.randint(-12, 12))
    set_precision(50)


def test_long_numbers(cases=CASES):
    rng = random.Random(2)
    for _ in range(cases // 100):
        set_precision(rng.choice((50, 1000, 3000)))
        a, b = number(rng, 4000), number(rng, 4000)
        for f in BINARY:
            same(nums, f, a, b)
        for f in UNARY:
            if f not in (float, complex, hash):
                same(nums, f, a)
    set_precision(50)


def test_other_types():
    others = [0, 1, -7, 10**40, True, 0.1, -2.5e300, float("inf"), float("nan"), 1 + 2j, "3",
              None, [1]]
    for x in others:
        for z in (((5, -1), (0, 0)), ((3, 0), (4, 0)), ((0, 0), (0, 0))):
            for f in BINARY + [operator.pow]:
                same(nums, f, z, x)
                same(nums, f, x, z)


def test_making():
    def one(Num, *args):
        return [Num, *args]

    def call(Num, *args):
        return Num(*args)

    for args in [(), (0,), (-(10**60),), (True,), (2.5,), (1 - 2j,), ("3+4i",), (" -1.50e-7 ",),
                 ("1e1000000000000000000000000000000",), (3, 4), ("0.5", "1.5"), (1, 2j), (1j, 1),
                 ("x",), (None,), (float("inf"),), (1, 2, 3)]:
        if args == (1, 2, 3):
            for Num in (python.Num, compiled.Num):
                assert outcome(Num, *args)[0] is TypeError
        else:
            same(one, call, *args)
    assert plain(compiled.Num(imag=2)) == plain(python.Num(imag=2))


def test_gigantic_exponents():
    sizes = [2**57 * 19, 2**57 * 19 + 1, 2**62, 2**63, 2**64 + 7, 10**40]
    rng = random.Random(3)
    values = [(3, 0), (0, 0), (7, 5), (-1, -3)]
    values += [(rng.choice((1, -1)) * rng.randrange(1, 10**25) * 10 + 1, s * n + rng.randint(-9, 9))
               for n in sizes for s in (1, -1)]
    fine = [operator.mul, operator.truediv, operator.add, operator.sub] + BINARY[7:]
    for a in values:
        for f in (abs, str, lambda x: x.sqrt(), lambda x: x**3, lambda x: x**-3, bool,
                  operator.neg):
            same(nums, f, (a, (0, 0)))
        for b in values:
            for f in fine:
                same(nums, f, (a, (0, 0)), (b, (0, 0)))
            same(nums, operator.mul, (a, b), (b, a))
            same(nums, abs, (a, b))


def test_powers():
    rng = random.Random(4)
    for _ in range(500):
        same(nums, operator.pow, number(rng, 20), rng.choice((0, 1, 2, 3, 100, 12345, -40)))
    for a in (0, 1, -1, 2, 10, "0.5", "i", "1.0001", "2+i"):
        for n in (0, 1, -1, 10**6, 10**19, 10**30, "0.5", "0.25", "-1.5", "i"):
            if not (n in (10**6, 10**19, 10**30) and a == 2):
                same(lambda Num, x, y: [Num(x), Num(y)], operator.pow, a, n)
    same(lambda Num, x, y: [Num(x), Num(y)], operator.pow, 2, 10**6)


def test_limits_on_exact_results():
    for n in (99_998, 99_999, 100_000, 100_001):
        a, b = ((1, n), (0, 0)), ((3, 0), (0, 0))
        c = ((int("7" * n), 0), (0, 0))
        for f in (operator.add, operator.mul, operator.truediv, operator.mod):
            same(nums, f, a, b)
            same(nums, f, c, b)
        same(nums, hash, a)


def test_precision_setting():
    for bad in (0, -1, 2.5, "50", None, -(10**30)):
        set_precision(bad)
        same(nums, operator.truediv, ((1, 0), (0, 0)), ((3, 0), (0, 0)))
        same(nums, operator.add, ((1, 0), (0, 0)), ((3, 0), (0, 0)))
    set_precision(50)


FUNCTIONS = ["exp", "ln", "log", "sin", "cos", "tan", "sinh", "cosh", "tanh", "asin", "acos",
             "atan", "asinh", "acosh", "atanh", "arg", "sqrt", "sec", "csc", "cot"]


def tricky(rng, p):
    """A real number, often one that is hard for some function: near 0, 1, a
    multiple of pi/2 or a power of e or 10, or large."""
    style = rng.random()
    if style < 0.45:
        x = rng.uniform(-5, 5)
    elif style < 0.55:
        x = rng.uniform(-1, 1) * 10 ** rng.uniform(0, 4)
    elif style < 0.65:
        x = rng.randint(-20, 20)
    else:
        python.Num.precision = p + rng.randint(-3, 5) if p > 4 else p
        x = in_python(rng.choice((
            lambda: python.pi() * rng.randint(-9, 9) / 2, lambda: python.exp(rng.randint(-3, 3)),
            lambda: python.Num(rng.randint(-1, 1)), lambda: python.Num(10) ** rng.randint(-5, 5))))
        x += python.Num(rng.randint(-9, 9)) * python.Num(10) ** -rng.randint(1, 2 * p + 5)
        python.Num.precision = p
        return x._re
    return python.Num(x)._re


def same_function(f, *args):
    """Like same, but if the true answer is almost exactly halfway between two
    roundings, as ln(1 - 3e-49) is at 50 digits, either one will do."""
    ours, right = outcome(f, *nums(compiled.Num, *args)), outcome(f, *nums(python.Num, *args))
    if ours == right:
        return
    p = python.Num.precision
    python.Num.precision = 4 * p + 60
    true = outcome(f, *nums(python.Num, *args))
    for answer in (ours, right):
        for x, exact in zip(answer, true):
            unit = python.Num(10) ** (python.core.arithmetic._top(exact) + 1 - p)
            miss = abs(python.Num._make((x, (0, 0))) - python.Num._make((exact, (0, 0)))) / unit
            assert miss < python.Num("0.500001"), f"{f} of {args}: {ours}, {right}, not {true}"
    python.Num.precision = p


def test_functions(cases=CASES):
    rng = random.Random(6)
    for i in range(cases // 4):
        if i % 20 == 0:
            p = rng.choice((1, 3, 4, 10, 15, 23, 24, 42, 43, 50, 61, 62, 80, 150, 400))
            set_precision(p)
        z = tricky(rng, p), (tricky(rng, p) if rng.random() < 0.4 else (0, 0))
        w = tricky(rng, p), (tricky(rng, p) if rng.random() < 0.3 else (0, 0))
        for name in rng.sample(FUNCTIONS, 6):
            same_function(operator.methodcaller(name), z)
        same_function(operator.methodcaller("root", rng.randint(2, 9)), z)
        same_function(operator.pow, z, w)
        same_function(lambda x, y: x.log(y), z, w)
    set_precision(50)


def test_functions_at_extremes():
    zero = (0, 0)
    for p in (5, 50):
        set_precision(p)
        for x in [(1, 0), (-1, 0), (1, 100), (-7, 1500), (1, 100_001), (1, -400),
                  (-3, -(10**30)), (2, 10**30), zero]:
            for y in (zero, (1, 0), (-1, 0), (1, -300)):
                if y != zero and abs(x[1]) > 1000:      # would need too many digits
                    continue
                for name in FUNCTIONS:
                    same(nums, operator.methodcaller(name), (x, y))
    for p in (1000, 3000):
        set_precision(p)
        for x in ("1.5", "-0.3", "1234.5", "0.7+2i"):
            for name in FUNCTIONS:
                same(lambda Num, x: [Num(x)], operator.methodcaller(name), x)
        assert plain(compiled.pi()) == plain(python.pi())
    set_precision(50)
    for bad in (0, -1, 2.5, "2", None):
        same(nums, lambda x, n: x.root(n), ((2, 0), zero), bad)
    for base in ("2", None, [], 0, 1, -2, 2.5, 1j):
        same(nums, lambda x, b: x.log(b), ((3, 0), zero), base)


def test_functions_and_the_rest(cases=CASES):
    """The parts still in Python must not notice what is underneath."""
    rng = random.Random(5)
    names = ["exp", "ln", "sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh",
             "asinh", "acosh", "atanh", "arg", "sec", "gamma", "erf", "zeta"]
    for _ in range(cases // 100):
        x = str(round(rng.uniform(-4, 4), rng.randint(0, 6)))
        if rng.random() < 0.3:
            x += f"{rng.uniform(-3, 3):+.3f}i"
        for name in names:
            ours = outcome(getattr(compiled, name), x)
            right = in_python(outcome, getattr(python, name), x)
            assert ours == right, f"{name}({x}): C++ gives {ours}, Python gives {right}"

    def tour(a):
        return [str(f) for f in (
            a.derivative(lambda x: a.exp(x) / (1 + x**2)), a.derivative(a.tan, 2)(3),
            a.integral(0, 1, a.cos, precision=30), a.find_root(lambda x: x**3 - 2, 1),
            a.eigenvalues(a.Matrix([[2, 1], [1, 3]])), a.nsum(lambda n: 1 / n**2, 1, a.inf))]
    assert tour(compiled) == in_python(tour, python)


def test_intervals(cases=CASES):
    """Interval must have the same ends in both versions."""
    rng = random.Random(7)
    names = [name for name in FUNCTIONS if name != "arg"]
    binary = [operator.add, operator.sub, operator.mul, operator.truediv, operator.pow,
              operator.eq, operator.lt, operator.le, operator.gt, operator.ge,
              lambda x, y: x.log(y)]
    unary = [operator.neg, abs, bool, hash, str, repr, lambda x: f"{x:.5f}", lambda x: f"{x:.3}",
             lambda x: x.lower, lambda x: x.midpoint, lambda x: x.width]

    def make(ash, *args):
        return [ash.Interval._make(x) if isinstance(x, tuple) else x for x in args]

    def check(f, *args):
        ours = outcome(f, *make(compiled, *args))
        right = in_python(lambda: outcome(f, *make(python, *args)))
        assert ours == right, f"{f} of {args} at {p}: C++ gives {ours}, Python gives {right}"

    def interval():
        a, b = tricky(rng, p), tricky(rng, p)
        if rng.random() < 0.3:
            b = a
        return (a, b) if python.core.arithmetic._cmp(a, b) <= 0 else (b, a)

    for i in range(cases // 8):
        if i % 20 == 0:
            p = rng.choice((1, 3, 10, 15, 23, 42, 50, 62, 80, 150))
            set_precision(p)
        x, y = interval(), interval()
        for f in binary:
            check(f, x, y)
        for f in unary:
            check(f, x)
        for name in rng.sample(names, 6):
            check(operator.methodcaller(name), x)
        check(operator.pow, x, rng.randint(-12, 12))
        check(operator.methodcaller("root", rng.randint(1, 9)), x)
    for p in (1, 18, 19, 50, 400):
        set_precision(p)
        assert plain(compiled.Interval.pi()) == plain(python.Interval.pi())
        for x in ((1, 10**30), (-7, -(10**30)), (1, 100_001), (3, 1500), (1, -400), (0, 0)):
            for f in binary:
                check(f, (x, x), ((3, 0), (4, 0)))
                check(f, ((3, 0), (4, 0)), (x, x))
            for name in names:
                check(operator.methodcaller(name), (x, x))
    set_precision(50)


def test_copying():
    for text in ("0.1", "-3+4i", "1e-1000"):
        x = compiled.Num(text)
        for y in (copy.copy(x), copy.deepcopy(x), pickle.loads(pickle.dumps(x))):
            assert y == x and type(y) is compiled.Num


if __name__ == "__main__":
    if not BUILT:
        sys.exit("The C++ core is not built. Run: pip install -e .")
    wanted = [a for a in sys.argv[1:] if not a.isdigit()]
    for argument in sys.argv[1:]:
        if argument.isdigit():
            CASES = int(argument)
    for name, test in list(globals().items()):
        if name.startswith("test_") and (not wanted or name in wanted):
            test(CASES) if test.__defaults__ else test()
            print("ok", name, flush=True)
