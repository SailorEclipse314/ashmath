"""What the tests by folder share.

Each of them runs on its own: python tests/test_calculus.py [names of tests]
With --python they use the Python version of ashmath instead of the C++ core.
With --part=2/3 they do only the second of three parts, so that run_all.py can do the parts at the same time.
"""

import os
import sys
from contextlib import contextmanager

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

if "--python" in sys.argv:
    sys.modules["ashmath._native"] = None          # makes importing it fail

from ashmath import Matrix, Num, Vector

TINY = Num(10) ** -45
CORE = "--python" not in sys.argv                  # without it the slowest checks are smaller


@contextmanager
def digits(n):
    """Work with n digits inside a with block."""
    old, Num.precision = Num.precision, n
    try:
        yield
    finally:
        Num.precision = old


def my_part(items):
    """Those of the items that belong to the part of --part=2/3, or all without it."""
    for arg in sys.argv[1:]:
        if arg.startswith("--part="):
            k, n = map(int, arg[len("--part="):].split("/"))
            assert 1 <= k <= n, f"there is no part {k} of {n}"
            return list(items)[k - 1::n]
    return list(items)


def even_part(items, cost):
    """Like my_part, but the parts take about equally long. cost(item) says how long one takes."""
    for arg in sys.argv[1:]:
        if arg.startswith("--part="):
            k, n = map(int, arg[len("--part="):].split("/"))
            assert 1 <= k <= n, f"there is no part {k} of {n}"
            lists, work = [[] for _ in range(n)], [0] * n
            for item in sorted(items, key=cost, reverse=True):     # the next one goes where the least is so far
                least = work.index(min(work))
                lists[least].append(item)
                work[least] += cost(item)
            return lists[k - 1]
    return list(items)


def parts(x):
    """The numbers in a number, Vector, Matrix or list."""
    if isinstance(x, Matrix):
        return [Num(c) for row in x.entries for c in row]
    if isinstance(x, (Vector, list, tuple)):
        return [c for part in x for c in parts(part)]
    return [Num(x)]


def close(ours, right, digits=45):
    """Every number must be right to this many digits (after the point, below 1)."""
    if isinstance(right, Matrix):
        assert ours.shape == right.shape, f"{ours.shape} is not {right.shape}"
    ours, right = parts(ours), parts(right)
    assert len(ours) == len(right), f"{ours} is not {right}"
    for a, b in zip(ours, right):
        assert abs(a - b) <= Num(10) ** -digits * max(abs(b), Num(1)), f"{a} is not {b}"


def raises(error, f, *args, **options):
    """f must raise this error."""
    try:
        result = f(*args, **options)
    except error:
        return
    raise AssertionError(f"no {error.__name__}, but {result}")


def about(ours, right, digits=4):
    """ours, with or without a unit, must be right to a few digits, like those that a book gives."""
    from ashmath import Quantity
    right = Quantity(right) if isinstance(right, str) else right
    ratio = ours / right
    assert abs(ratio - 1) < Num(10) ** (1 - digits), f"{ours} is not {right}"


def method_examples(*classes):
    """Run the examples in the docstrings of all methods. test_docs.py runs those of the classes."""
    import doctest
    import inspect
    import ashmath
    names = {name: getattr(ashmath, name) for name in ashmath.__all__}
    for cls in classes:
        for method in dir(cls):
            text = "" if method.startswith("_") else inspect.getdoc(getattr(cls, method)) or ""
            if "--python" in sys.argv and "Without the C++ core" in text:
                continue
            test = doctest.DocTestParser().get_doctest(text, dict(names), method, None, 0)
            assert not doctest.DocTestRunner().run(test).failed, f"{cls.__name__}.{method}"


def run(tests, split=True):
    """Run every test_ function, or only those named on the command line.

    --part takes some of the functions. With split=False they all run, and use my_part themselves."""
    wanted = [arg for arg in sys.argv[1:] if not arg.startswith("-")]
    names = [name for name in tests if name.startswith("test_") and (not wanted or name in wanted)]
    for name in my_part(names) if split else names:
        tests[name]()
        assert Num.precision == 50, f"{name} left Num.precision at {Num.precision}"
        print("ok", name, flush=True)
