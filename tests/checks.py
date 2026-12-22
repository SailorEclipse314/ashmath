"""What the tests by folder share.

Each of them runs on its own: python tests/test_calculus.py [names of tests]
With --python they use the Python version of ashmath instead of the C++ core.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

if "--python" in sys.argv:
    sys.modules["ashmath._native"] = None          # makes importing it fail

from ashmath import Matrix, Num, Vector

TINY = Num(10) ** -45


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


def run(tests):
    """Run every test_ function, or only those named on the command line."""
    wanted = [arg for arg in sys.argv[1:] if not arg.startswith("-")]
    for name, test in list(tests.items()):
        if name.startswith("test_") and (not wanted or name in wanted):
            test()
            assert Num.precision == 50, f"{name} left Num.precision at {Num.precision}"
            print("ok", name, flush=True)
