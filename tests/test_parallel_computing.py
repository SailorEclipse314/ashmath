"""Several cores and graphics cards: python tests/test_parallel_computing.py [names of tests]

The tests of cards need an OpenCL driver, and are left out without one. A processor can stand in for a card:
on Ubuntu, apt install pocl-opencl-icd. GitHub does that."""

import copy
import math
import pickle
import sys
import time
import warnings

from checks import close, method_examples, raises, run

from ashmath import *
from ashmath.core.number import Number
from ashmath.parallel_computing import arrays, devices, kernels, many_cores, workers
from ashmath.parallel_computing.sending import packed

CORE = "native" in Number.__module__
OTHERS = compute_devices()[1:]
if not OTHERS:
    print("no OpenCL driver here, so graphics cards aren't tested")
offset = 5


def steps_to_one(n):
    count = 0
    while n != 1:
        n, count = n//2 if n % 2 == 0 else 3*n + 1, count + 1
    return count


def with_itself(n):
    return 1 if n < 2 else n*with_itself(n - 1) + offset


class at_once:
    """Other processes start right away, however short the work is."""

    def __enter__(self):
        self.old = many_cores._START_TIME, many_cores._PIECE_TIME, many_cores._WORTH_IT
        many_cores._START_TIME, many_cores._PIECE_TIME, many_cores._WORTH_IT = -1, 1e-9, -1
        self.cores = use_cores(2)

    def __exit__(self, *_):
        many_cores._START_TIME, many_cores._PIECE_TIME, many_cores._WORTH_IT = self.old
        self.cores.__exit__()


# ---- processes ----

def test_map_in_other_processes():
    import os
    with at_once():
        found = parallel_map(lambda n: (steps_to_one(n), os.getpid()), range(1, 2000))
        assert [n for n, _ in found] == [steps_to_one(n) for n in range(1, 2000)]
        assert len({p for _, p in found} - {os.getpid()}) >= 1, "no other process did anything"
        # names of the file, a function that calls itself, closures, defaults, two lists
        k = 3
        assert parallel_map(lambda n, m, d=2: with_itself(n)*k + m*d, range(300), range(300)) == \
            [with_itself(n)*3 + n*2 for n in range(300)]
        d = derivative(lambda x: x**3*zeta(x))
        x = [Num(j)/7 + 2 for j in range(40)]
        assert parallel_map(d, x) == [d(v) for v in x]
        assert parallel_map(zeta, x) == [zeta(v) for v in x]
        # what comes back can be anything of ashmath
        things = parallel_map(lambda n: (Vector(n, 2), Matrix([[n]]), Matrix([[n, 1]], fast=True), Interval(n), FloatArray([n])), range(1, 50))
        assert things[9][0] == Vector(10, 2) and things[9][2] == Matrix([[10, 1]]) and things[9][4].sum() == 10


def test_map_uses_the_precision():
    with at_once():
        Num.precision = 80
        try:
            found = parallel_map(lambda n: 1/Num(n) if n else 0, range(1, 200))
            assert found[2] == Num(1)/3 and len(str(found[2])) > 80
        finally:
            Num.precision = 50
        assert parallel_map(lambda n: 1/Num(n) if n else 0, range(1, 200))[2] == Num(1)/3


def test_errors_come_back():
    def bad(n):
        if n == 777:
            raise ValueError("not this one")
        return n

    def dies(n):
        import os
        if n == 777:
            os._exit(3)
        return n
    with at_once():
        raises(ValueError, parallel_map, bad, range(1500))
        assert parallel_map(steps_to_one, range(1, 900)) == [steps_to_one(n) for n in range(1, 900)]    # the same processes still work
        raises(RuntimeError, parallel_map, dies, range(1500))
        assert parallel_map(steps_to_one, range(1, 900)) == [steps_to_one(n) for n in range(1, 900)]
        raises(RuntimeError, parallel_map, lambda n: (x for x in range(n)), range(900))                 # an answer that can't be sent
    raises(TypeError, parallel_map, 3, [1])
    raises(TypeError, parallel_map, sin)


def test_what_cant_be_sent_is_done_here():
    lock = open(__file__, encoding="utf-8")
    try:
        with at_once(), warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            assert parallel_map(lambda n: n + lock.fileno()*0, range(500)) == list(range(500))
        assert seen and seen[0].category is RuntimeWarning and seen[0].filename == __file__, seen
    finally:
        lock.close()


def test_short_work_stays_here():
    before = many_cores._missed[0]
    many_cores._missed[0] = 0.0
    try:
        for worker in workers._hired(workers.ready()):
            worker.stop()
        assert parallel_map(abs, [-1, 2]) == [1, 2] and parallel_map(abs, []) == []
        assert workers.ready() == 0
    finally:
        many_cores._missed[0] = before


# ---- formulas with all digits ----

def test_formulas_at_many_points():
    x = [Num(k)/7 + 1 for k in range(500)]
    f = lambda x, y: exp(sin(x))*ln(x + 1)/sqrt(y) + pi()
    assert parallel_map(f, x, x[::-1]) == [f(a, b) for a, b in zip(x, x[::-1])]
    assert parallel_map(lambda x: sqrt(x), [Num(-4)]) == [2*I]
    raises(ZeroDivisionError, parallel_map, lambda x: 1/x, [Num(k) for k in range(-5, 5)])


def test_sums():
    close(parallel_sum(lambda k: 1/k**2, 1, 20000), nsum(lambda k: 1/k**2, 1, 20000), 49)
    assert parallel_sum(lambda k: k**3, -10, 3000) == exact_sum(lambda k: k**3)(3000) - exact_sum(lambda k: k**3)(10)
    assert parallel_sum(lambda k: k, 5, 4) == 0 and parallel_sum(lambda k: k, 5, 5) == 5
    assert parallel_sum(lambda k: 1 if k % 3 == 0 else 0, 1, 3000) == 1000
    assert parallel_sum(lambda k: Vector(k, 1), 1, 700) == Vector(700*701//2, 700)
    with at_once():
        odd = parallel_sum(lambda k: 1/k if k % 2 else 0, 1, 3000)
    close(odd, sum(1/Num(k) for k in range(1, 3001, 2)), 48)
    f = lambda k: sin(k)/k
    with use_cores(1):
        one = parallel_sum(f, 1, 3000)
    with use_cores(3):
        assert parallel_sum(f, 1, 3000) == one
    raises(ValueError, parallel_sum, f, 1, inf)
    raises(ValueError, parallel_sum, f, 1, 2.5)


def test_cores():
    everything = devices._cores_now()
    with use_cores(2) as setting:
        assert str(setting) == "<2 cores>" and compute_devices()[0].cores == 2
        with use_cores(1):
            assert compute_devices()[0].cores == 1
            assert factorint(1000003*1000033*2) == {2: 1, 1000003: 1, 1000033: 1}
        assert compute_devices()[0].cores == 2
    assert compute_devices()[0].cores == everything
    for wrong in (0, -1, 2.5, "2", True, 5000):
        raises(ValueError, use_cores, wrong)


# ---- arrays ----

def same(a, b, digits=13):
    """NaN in the same places, and the other numbers the same up to these digits."""
    a, b = a.floats(), b.floats()
    assert len(a) == len(b)
    for k, (x, y) in enumerate(zip(a, b)):
        assert (x != x and y != y) or abs(x - y) <= 10.0**-digits*max(abs(x), abs(y), 1e-3), f"at {k}: {x} is not {y}"


FORMULAS = [lambda x: x**2 + 3*x - 1, lambda x: x**3/7, lambda x: x**-2, lambda x: x**17, lambda x: x**0, lambda x: x**2.5, lambda x: abs(x)**x,
            lambda x: root(x, 3), lambda x: 1/x, lambda x: 1/(1/x), lambda x: exp(-1/x**2), lambda x: abs(x), lambda x: sign(x)*floor(x) + ceil(x/2),
            lambda x: arg(x), lambda x: atan2(x, 1 - x), lambda x: gamma(x + 0.5), lambda x: erf(x) + erfc(x/2),
            lambda x: real(x) + imag(x), lambda x: 3 + 0*x, lambda x: x, sqrt, exp, ln, sin, cos, tan, sec, csc, cot, asin, acos, atan, sinh, cosh,
            tanh, asinh, acosh, atanh]
PLACES = [-30.0, -3.0, -1.5, -1.0, -0.3, 0.0, 1e-9, 0.2, 0.5, 1.0, 1.7, 2.0, 10.0, 600.0, 1e5]


def usual(f, x):
    """f(x) for one place with ashmath's own numbers, or NaN."""
    try:
        y = Num(f(Num(x)))
        y = float(y) if y.is_real() else math.nan
        return y if math.isfinite(y) else math.nan
    except (ArithmeticError, ValueError):
        return math.nan


def test_array_formulas():
    places = [p for p in PLACES if p]                      # at 0, 1/x is infinite on the way, which can still give a number
    x = FloatArray(places)
    for f in FORMULAS:
        many = x.apply(f)
        for p, y in zip(places, many.floats()):
            right = usual(f, p)
            if right != right or abs(right) > 1e300:
                assert y != y or abs(right) > 1e300, (p, y, right)
            elif abs(p) < 1000:                            # sin(1e5) has fewer digits
                assert abs(y - right) <= 1e-11*max(abs(right), 1e-3), (p, y, right)


def test_array_basics():
    x = FloatArray([1, 2, Num("3.5")])
    assert (x + 1).floats() == [2, 3, 4.5] and (1 - x).floats() == [0, -1, -2.5] and (2/x).floats()[:2] == [2, 1]
    assert (2**x).floats()[:2] == [2, 4] and (x**x).floats()[:2] == [1, 4] and (-x).min() == Num("-3.5") and abs(-x) == x
    assert x.dot(x) == Num("17.25") and x.sum() == Num("6.5") and x.max() == Num("3.5") and len(x) == 3
    assert x[0] == 1 and x[-1] == Num("3.5") and x[1:].floats() == [2, 3.5] and x[::-1].floats() == [3.5, 2, 1] and list(x)[1] == 2
    assert x[2:1].floats() == [] and x[5:].floats() == [] and FloatArray([]).sum() == 0 and FloatArray([]).dot(FloatArray([])) == 0
    raises(IndexError, lambda: x[3])
    raises(IndexError, lambda: x[-4])
    raises(ValueError, FloatArray([]).mean)
    raises(ValueError, FloatArray([]).max)
    raises(ValueError, FloatArray, [1, I])
    raises(ValueError, FloatArray, [Num(10)**400])
    raises(ValueError, lambda: x + FloatArray([1]))
    raises(ValueError, x.apply, lambda x: x if x > 1 else 0)
    raises(ValueError, x.apply, lambda x: x + I)
    raises(ValueError, x.apply, lambda x, y: x + y)
    raises(TypeError, x.apply, lambda x, y: x + y, [1, 2, 3])
    raises(TypeError, x.apply, 3)
    nothing = ln(Num(1)) + FloatArray([-1, 1]).apply(ln)
    assert math.isnan(nothing[0]) and nothing[1] == 0 and "nan" in repr(nothing)
    for work in (nothing.sum, nothing.mean, nothing.min, nothing.max, lambda: nothing.dot(nothing)):
        raises(ArithmeticError, work)
    assert pickle.loads(pickle.dumps(x)) == x == copy.deepcopy(x)
    # sums where ordinary ones lose everything
    assert FloatArray([1, 1e100, 1, -1e100]*3000).sum() == 6000
    t = FloatArray.spread(-1, Num("0.7"), 100001)
    assert t[0] == -1 and t[-1] == Num("0.7") and abs(t.sum() + Num("0.15")*100001) < Num("1e-8")
    raises(ValueError, FloatArray.spread, 0, 1, 1)


def test_random():
    r = FloatArray.random(200000 if CORE else 20000, seed=3)
    n = len(r)
    assert abs(r.mean() - 0.5) < 3/sqrt(12*n) and abs((r*r).mean() - Num(1)/3) < 1/sqrt(n) and 0 < r.min() < r.max() < 1
    assert abs((r[1:]*r[:-1]).mean() - 0.25) < 1/sqrt(n)                # neighbors have nothing to do with each other
    assert FloatArray.random(50, seed=3).floats() == r[:50].floats() and FloatArray.random(50, seed=4) != r[:50]
    set_seed(1)
    a = FloatArray.random(5)
    assert a != FloatArray.random(5)
    set_seed(1)
    assert a == FloatArray.random(5)
    # the numbers must never change, and Python and C++ must agree
    assert [f"{v:.12f}" for v in FloatArray.random(2, seed=5).floats()] == ["0.271662247395", "0.032751046992"]


# ---- cards ----

def test_programs_have_every_step():
    """Every formula can be written for a card, also when there is none."""
    from ashmath.parallel_computing.arrays import _steps_of
    for f in FORMULAS + [loggamma]:
        steps, ends = _steps_of(f, 1)
        for single in (False, True):
            text, numbers = kernels.formula_program(steps, ends[0], 1, single)
            assert text.count("{") == text.count("}") and "None" not in text and ("double" in text) != single
    steps, ends = _steps_of(zeta, 1)
    raises(ValueError, kernels.formula_program, steps, ends[0], 1, False)


def test_arrays_on_a_card():
    for card in OTHERS:
        x, y = FloatArray(PLACES), FloatArray(PLACES, card, card.digits < 15)
        for f in FORMULAS:
            if card.digits == 15:
                same(x.apply(f), y.apply(f), 11)
        assert (y*y + 1).sum() == (x*x + 1).sum()
        raises(ValueError, y.apply, zeta)
        raises(ValueError, lambda: x + y)
        assert y.to("cpu") == x and FloatArray(x, card) == x and y[3] == -1 and y[2:5].floats() == PLACES[2:5] and y[::-2].floats() == PLACES[::-2]
        assert card.name in repr(y) and y.device == card
        assert pickle.loads(pickle.dumps(y)).device == compute_devices()[0]
        nothing = FloatArray([], card)
        assert nothing.sum() == 0 and len(nothing + 1) == 0 and len(FloatArray.random(0, device=card)) == 0
        # many numbers, more than places that add up
        a, b = [FloatArray.random(300001, seed=8, device=d) for d in ("cpu", card)]
        assert a == b
        assert a.sum() == b.sum() and a.min() == b.min() and a.max() == b.max()
        close(a.dot(a), b.dot(b), 14)
        raises(ArithmeticError, b.apply(lambda x: ln(-x)).max)
        same(FloatArray.spread(2, -3, 12345), FloatArray.spread(2, -3, 12345, device=card), 15)
        old = arrays._AT_ONCE
        try:
            arrays._AT_ONCE = 1000                         # several programs one after the other
            same(a.apply(lambda x: x*x), b.apply(lambda x: x*x), 15)
        finally:
            arrays._AT_ONCE = old
        # more numbers in a formula than a program takes as inputs
        many = lambda x: sum(Num(k)/7*x**(k % 5) for k in range(1, 60))
        same(x.apply(many), y.apply(many), 11)


def test_seven_digits_on_a_card():
    for card in OTHERS:
        x = FloatArray([1, 2, 3], card, single=True)
        assert x.digits == 7 and repr(x/3).startswith("FloatArray([0.3333333, 0.6666667, 1]")
        raises(ValueError, lambda: x + FloatArray([1, 2, 3], card, single=False))
        short, long = FloatArray.random(1000, seed=2, device=card, single=True), FloatArray.random(1000, seed=2)
        assert max(abs(a - b) for a, b in zip(short.floats(), long.floats())) <= 2.0**-23
        same(FloatArray.spread(0, 1, 1000, card, True).apply(lambda t: exp(sin(t))), FloatArray.spread(0, 1, 1000).apply(lambda t: exp(sin(t))), 6)
    raises(ValueError, FloatArray, [1], "cpu", True)


def test_choosing_devices():
    processor = compute_devices()[0]
    assert processor.kind == "cpu" and processor.memory is None and processor.runs_with == ("C++" if CORE else "Python")
    for card in OTHERS:
        assert card.runs_with == "OpenCL" and card.cores >= 1 and card.memory > 0
        with use_device(card):
            assert FloatArray([1]).device == card and FloatArray([1], "cpu").device == processor
            with use_device("cpu"):
                assert FloatArray([1]).device == processor
        assert FloatArray([1]).device == processor
    if not any(d.kind == "gpu" for d in OTHERS):
        raises(ValueError, use_device, "gpu")
    raises(ValueError, use_device, "tpu")
    raises(TypeError, use_device, 3)
    raises(ValueError, use_device, "cpu", True)


def test_a_card_with_seven_digits_must_be_allowed():
    class Weak:
        name, kind, cores, memory, has_doubles = "a weak card", "gpu", 1, 10**9, False
    weak = ComputeDevice(Weak())
    raises(ValueError, use_device, weak)
    from ashmath.core import floats
    with use_device(weak, single=True):
        assert floats.on_card[0] is None                   # fast matrices always have 15 digits
    assert devices._chosen[0] == compute_devices()[0]


def test_matrices_on_a_card():
    old = devices._WORTH_IT, devices._AT_ONCE
    A = Matrix([[(i*j % 7 - 3)/8 for j in range(37)] for i in range(41)], fast=True)
    B = Matrix([[(i*3 + j % 5)/3 for j in range(50)] for i in range(37)], fast=True)
    C = Matrix([[complex(i - j, i*j % 3) for j in range(37)] for i in range(37)], fast=True)
    try:
        for card in OTHERS:
            for at_once_ in (old[1], 40*50*16):            # in one piece, and in several
                devices._WORTH_IT, devices._AT_ONCE = 0, at_once_
                for left, right in ((A, B), (A, C), (C, B), (C, C)):
                    plain = left @ right
                    with use_device(card):
                        there = left @ right
                    assert there.is_fast and there.shape == plain.shape
                    close(there, plain, 12)
    finally:
        devices._WORTH_IT, devices._AT_ONCE = old


def test_a_card_really_multiplies():
    """use_device sends large products to the card, and small ones not."""
    from ashmath.core import floats
    for card in OTHERS[:1]:
        with use_device(card):
            n = 130
            A = Matrix([[float((i*j) % 5) for j in range(n)] for i in range(n)], fast=True)
            assert floats.on_card[0](A._floats, A._floats) is not None
            assert floats.on_card[0](Matrix([[1.0]], fast=True)._floats, Matrix([[1.0]], fast=True)._floats) is None


def test_examples_of_methods():
    method_examples(FloatArray, ComputeDevice)


def test_pickling():
    assert copy.deepcopy(Vector(1, 2)) == Vector(1, 2) == pickle.loads(pickle.dumps(Vector(1, 2)))
    for A in (Matrix([[1, 2], [3, 4]]), Matrix([[1, 2], [3, I]], fast=True)):
        B = pickle.loads(pickle.dumps(A))
        assert B == A and B.is_fast == A.is_fast
    # a function that uses itself, and a cell that is empty
    f = pickle.loads(packed(with_itself))
    assert f(6) == with_itself(6)


if __name__ == "__main__":
    run(globals())
