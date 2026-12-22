"""Checks for ashmath/core/complex_interval.py: the true answer must always be inside.

Run: python tests/test_complex_interval.py [--python] [names of tests]
"""

import copy
import pickle
import random

from checks import raises, run

import ashmath
from ashmath import (
    ComplexInterval, I, Interval, Num, acos, acosh, arg, asin, atan, atanh, conjugate, cos, exp,
    imag, ln, log, pi, proven_roots, real, root, sin, sqrt, tan)

FUNCTIONS = {name: getattr(ashmath, name) for name in (
    "sqrt exp ln sin cos tan sec csc cot asin acos atan sinh cosh tanh asinh acosh atanh "
    "arg").split()}
FUNCTIONS.update({
    "abs": abs, "1/z": lambda z: 1 / z, "z**2": lambda z: z**2, "z**7": lambda z: z**7,
    "z**-3": lambda z: z**-3, "root 3": lambda z: root(z, 3), "z**0.3": lambda z: z**0.3,
    "z**(1+i/2)": lambda z: z ** Num("1+0.5i"), "2**z": lambda z: 2**z,
    "log base z": lambda z: log(3, z)})
SHARP = ("sqrt exp ln sin cos asin acos atan sinh cosh asinh acosh atanh arg abs 1/z z**2").split()


def side(rng):
    """A range of x or y, often with an end on a branch cut or a special point."""
    a = Num(rng.randint(-3, 2)) if rng.random() < 0.5 else Num(round(rng.uniform(-3, 3), 3))
    width = rng.choice((0, 0, Num("1e-30"), Num("0.001"), Num("0.1"), 1))
    return Interval(a, a + width) if rng.random() < 0.5 else Interval(a - width, a)


def edge_points(z, n):
    """Points along the edges, where the parts of f are largest and smallest."""
    xs, ys = ([part.lower + part.width * k / n for k in range(n + 1)] if part.width
              else [part.lower] for part in (z.real, z.imag))
    return [Num(x, y) for x in xs for y in ys
            if x in (xs[0], xs[-1]) or y in (ys[0], ys[-1])]


def inside(value, box, name, z):
    """Is this value in the box? It was rounded to 90 digits."""
    slack = Interval("-1e-75", "1e-75") * max(abs(value), Num(1))
    assert value in box + ComplexInterval(slack, slack), f"{name} of {z}: {value} is not in {box}"


def test_functions():
    rng = random.Random(1)
    for name, f in FUNCTIONS.items():
        done = 0
        for _ in range(100):
            z = ComplexInterval(side(rng), side(rng))
            try:
                box = ComplexInterval(f(z))
            except (ValueError, ZeroDivisionError):       # it may be infinite there
                continue
            done += 1
            values = []
            Num.precision = 90
            for point in edge_points(z, 6):
                try:
                    values.append(f(point))
                except (ValueError, ZeroDivisionError):
                    continue
                inside(values[-1], box, name, z)
            Num.precision = 50
            if z.width == 0:
                assert box.width < Num("1e-46") * max(1, abs(values[0])), f"{name} of {z}: {box}"
            elif name in SHARP and z.width in (1, Num("0.1")):
                for part in (real, imag):
                    seen = [part(v) for v in values]
                    height = max(seen) - min(seen)
                    if height > Num("0.001"):
                        assert part(box).width < height * Num("1.5"), (
                            f"{name} of {z}: {box} is wide")
        assert done > 40, f"{name}: only {done}"


def test_arithmetic():
    rng = random.Random(2)
    operations = {"+": lambda z, w: z + w, "-": lambda z, w: z - w, "*": lambda z, w: z * w,
                  "/": lambda z, w: z / w, "**": lambda z, w: z**w}
    for _ in range(150):
        z, w = (ComplexInterval(side(rng), side(rng)) for _ in range(2))
        for name, f in operations.items():
            try:
                box = f(z, w)
            except ZeroDivisionError:
                assert 0 in (z if name == "**" else w)
                continue
            Num.precision = 90
            for _ in range(8):
                a, b = (rng.choice(edge_points(x, 3)) for x in (z, w))
                inside(f(a, b), box, name, (z, w))
            Num.precision = 50


def test_examples():
    z = ComplexInterval(Interval(1, 2), Interval(0, 1))
    assert z * ComplexInterval(3, 4) == ComplexInterval(Interval(-1, 6), Interval(4, 11))
    assert ComplexInterval("1+2i") ** 3 == Num(-11, -2) and abs(ComplexInterval(3, 4)) == 5
    assert ComplexInterval(1, 2) / ComplexInterval(3, 4) == Num("0.44+0.08i")
    assert sqrt(ComplexInterval(Interval(-1, 1))) == ComplexInterval(Interval(0, 1), Interval(0, 1))
    assert sqrt(ComplexInterval(-4)) == 2 * I
    assert -1 in exp(ComplexInterval(0, Interval.pi()))
    assert z + 1 == 1 + z == ComplexInterval(Interval(2, 3), Interval(0, 1))
    assert Interval(1, 2) + ComplexInterval(0, 1) == ComplexInterval(Interval(1, 2), 1)
    assert Interval(1, 2) * ComplexInterval(I) == ComplexInterval(0, Interval(1, 2))
    assert 2 - z == ComplexInterval(Interval(0, 1), Interval(-1, 0)) and z - I == z + -1j
    assert z**0 == 1 and z**1 == z and z**0.5 == sqrt(z)
    assert conjugate(z) == ComplexInterval(Interval(1, 2), Interval(-1, 0))
    assert real(z) == Interval(1, 2) and imag(z) == Interval(0, 1) and arg(z).lower == 0


def test_branch_cuts():
    """On a cut the values are the same as Num's; across it, both sides are inside."""
    for f, x in ((ln, -2), (sqrt, -2), (asin, 2), (asin, -2), (acos, 2), (acos, -2), (acosh, -2),
                 (acosh, 0), (atanh, 2), (atanh, -2), (atan, 2 * I), (atan, -2 * I), (arg, -1)):
        box = ComplexInterval(f(ComplexInterval(x)))
        assert box.width < Num("1e-48"), f"{f.__name__}({x}): {box}"
        inside(f(Num(x)), box + ComplexInterval(Interval("-1e-48", "1e-48"),
                                                Interval("-1e-48", "1e-48")), f.__name__, x)
    near = Interval("-1e-20", "1e-20")
    z = ln(ComplexInterval(-1, near))
    assert pi() in z.imag and -pi() in z.imag
    assert ln(ComplexInterval(-1, Interval(0, 1))).imag.lower > 2      # beside the cut
    assert I in sqrt(ComplexInterval(-1, near)) and -I in sqrt(ComplexInterval(-1, near))


def test_small_rectangles():
    """Errors must not grow much more than they have to."""
    side = Interval(-1, 1) / 10**20
    for f, slope in ((lambda z: z**30, lambda z: 30 * z**29), (tan, lambda z: 1 / cos(z)**2),
                     (lambda z: root(z, 5), lambda z: root(z, 5) / (5 * z)),
                     (lambda z: 1 / sin(z), lambda z: cos(z) / sin(z)**2)):
        for center in (Num("1.2+0.7i"), Num("-0.4+1.1i")):
            box = f(center + ComplexInterval(side, side))
            assert box.width <= 8 * abs(slope(center)) * side.width


def test_near_special_points():
    tiny = Num("1e-40")
    for f, point in ((asin, 1 + tiny * I), (acos, 1 - tiny), (acosh, 1 + tiny * I),
                     (atan, I + tiny), (atanh, 1 - tiny), (sqrt, -1 + tiny * I), (tan, tiny * I),
                     (ln, 1 + tiny * I), (asin, tiny + tiny * I)):
        box = f(ComplexInterval(point))
        value = f(Num(point))
        for ours, true in ((box.real, value.real), (box.imag, value.imag)):
            assert ours.width <= Num("1e-45") * max(abs(ours.midpoint), Num("1e-45")), (
                f"{f.__name__} of {point}: {box}")
            assert abs(ours.midpoint - true) <= Num("1e-45") * max(abs(true), Num("1e-10"))


def test_errors():
    box = ComplexInterval(Interval(-1, 1), Interval(-1, 1))
    for f in (ln, lambda z: log(5, z), atan, atanh):
        raises(ValueError, f, box + (1 if f in (atanh,) else 0) + (I if f is atan else 0))
    for f in (lambda: 1 / box, lambda: box**-1, lambda: box**0.3, lambda: 1 / ComplexInterval(0),
              lambda: tan(box + pi() / 2)):
        raises(ZeroDivisionError, f)
    for f in (lambda: box < 1, lambda: box >= box, lambda: box + "1", lambda: ComplexInterval([1]),
              lambda: Interval(1) + I, lambda: Interval(I), ComplexInterval,
              lambda: proven_roots(lambda x: x + ComplexInterval(I), 0, 1)):
        raises(TypeError, f)
    raises(ValueError, ComplexInterval, I, 1)
    raises(ValueError, root, box, 0)
    raises(ValueError, lambda: box & 5)
    raises(ValueError, bool, box)


def test_as_a_set():
    z = ComplexInterval(Interval(1, 3), Interval(0, 2))
    assert 2 + I in z and 1 in z and "3+2i" in z and Interval(1, 2) in z and z in z
    assert 0 not in z and 2 - I not in z and ComplexInterval(2, Interval(1, 3)) not in z
    assert z & ComplexInterval(Interval(2, 5), Interval(-1, 1)) == ComplexInterval(
        Interval(2, 3), Interval(0, 1))
    assert z | 5 == ComplexInterval(Interval(1, 5), Interval(0, 2))
    assert z.midpoint == 2 + I and z.width == 2
    assert z != 1 and ComplexInterval(3, 4) == Num(3, 4) and ComplexInterval(2) == Interval(2) == 2
    assert len({ComplexInterval(2), Interval(2), 2, ComplexInterval(3, 4), Num(3, 4),
                ComplexInterval(Interval(1, 2)), Interval(1, 2), z}) == 4
    assert bool(z) and not ComplexInterval(0)


def test_showing():
    z = ComplexInterval(Interval("1.234", 2), Interval("-0.5", 3))
    assert str(z) == "[1.234, 2] + [-0.5, 3]i" and f"{z:.1f}" == "[1.2, 2.0] + [-0.5, 3.0]i"
    assert repr(z) == "ComplexInterval(Interval('1.234', '2'), Interval('-0.5', '3'))"
    for w in (copy.copy(z), copy.deepcopy(z), pickle.loads(pickle.dumps(z)), eval(repr(z))):
        assert w == z and type(w) is ComplexInterval


if __name__ == "__main__":
    run(globals())
