"""Checks functional analysis: norms that are known exactly, duality, and what theorems promise.

Run: python tests/test_functional_analysis.py [names of tests] [--python]
"""

from checks import close, method_examples, raises, run

import ashmath
from ashmath import *


def test_sequence_spaces():
    l2 = SequenceSpace(2)
    close(l2.norm(lambda n: 1 / n) ** 2, pi() ** 2 / 6, 40)
    assert [(lambda n: 1 / sqrt(n)) in SequenceSpace(p) for p in (2, 3)] == [False, True]
    close(SequenceSpace(3).norm([1, 2, -2]), Num(17) ** (Num(1) / 3))
    assert repr(SequenceSpace(3).dual()) == "<l^1.5>"
    raises(ValueError, SequenceSpace, 0)


def test_lebesgue_spaces():
    root = lambda x: 1 / sqrt(x)                                                   # noqa: E731
    close(LebesgueSpace("1.5", "(0, 1]").norm(root), Num(4) ** (Num(2) / 3), 12)
    assert LebesgueSpace(2, "(0, 1]").norm(root) == inf
    L3 = LebesgueSpace(3, "[0, 1]")
    f = lambda x: x - 0.25                                                         # noqa: E731
    g = L3.norming_function(f)                        # the one that Hahn and Banach promise
    close(L3.dual().norm(g), 1, 12)
    close(L3.pairing(f, g), L3.norm(f), 12)


def test_other_function_spaces():
    close(SobolevSpace(1, on="(-inf, inf)", breaks=[0]).norm(lambda x: exp(-abs(x))), sqrt(2), 9)
    close(SobolevSpace(-1, on="(-inf, inf)", breaks=[0]).norm(lambda x: exp(-abs(x))), sqrt(Num("0.75")), 9)
    close(HardySpace().norm(lambda z: 1 / (1 - z / 2)) ** 2, Num(4) / 3, 14)
    close(FockSpace().norm(exp) ** 2, e(), 14)
    close(BoundedVariation((0, 2 * pi())).variation(sin), 4, 10)
    K = ReproducingKernelSpace.gaussian()
    k = K.kernel_function(1)
    close(K.inner(k, k), 1)


def test_inner_products():
    L2 = LebesgueSpace(2, "[-1, 1]")
    P = L2.gram_schmidt([lambda x: 1, lambda x: x, lambda x: x**2])
    for i in range(3):
        close(P[i](0.3) / legendre(i, 0.3), sqrt(Num(2 * i + 1) / 2), 12)          # Legendre polynomials
    close(L2.parallelogram_gap(sin, exp), 0, 12)
    assert LebesgueSpace(1, "[0, 1]").parallelogram_gap(lambda x: 1, lambda x: 2 * x - 1) != 0


def test_finite_dimensions():
    one = FiniteNormedSpace(1, 3)
    x = Vector(1, -2, 3)
    y = one.norming_functional(x)
    close([one.dual_norm(y), y.dot(x)], [1, 6])
    f, size = hahn_banach_extension([[1, 1, 0]], [2])
    close([f.dot(Vector(1, 1, 0)), size, FiniteNormedSpace(2, 3).dual_norm(f)], [2, sqrt(2), sqrt(2)])
    corners = extreme_points([[0, 0], [2, 0], [0, 2], [0.5, 0.5], [1, 1]])
    assert len(corners) == 3
    n, c = separating_hyperplane([[0, 0], [1, 0]], [[3, 1], [4, 5]])[:2]
    assert min(n.dot(Vector(0, 0)), n.dot(Vector(1, 0))) > c > max(n.dot(Vector(3, 1)), n.dot(Vector(4, 5)))


def test_solving():
    close(fixed_point(lambda x: exp(-x), 1), lambertw(1), 40)
    assert fixed_point(lambda x: 2 * x + 1, 1) == -1
    # Repelling ones: a parabola that doubles, a logistic map, and one with a matrix of slopes 0 and 2.
    assert fixed_point(lambda x: x * x, 1.1) == fixed_point(lambda x: x * x, 0.9) == 1 and fixed_point(lambda x: x * x, 0.1) == 0
    close(fixed_point(lambda x: Num("3.9") * x * (1 - x), 0.6), 1 - 1 / Num("3.9"))
    close(fixed_point(tan, 4.5), find_root(lambda x: tan(x) - x, 4.5))
    close(fixed_point(lambda x: x * x + 1, Num(0, 1)), Num(1, sqrt(3)) / 2)
    assert fixed_point(lambda M: M @ M, Matrix([["1.1", "0.1"], [0, "0.9"]])) == Matrix.identity(2)
    v = fixed_point(lambda v: [2 * v[1] + 1, 3 * v[0] - v[1] ** 2], [1, 1])
    close(v, Vector(2 * v[1] + 1, 3 * v[0] - v[1] ** 2), 40)
    assert fixed_point(lambda x: abs(x) / 2 + 1, -3) == 2 and len(str(fixed_point(cos, 1, precision=80))) > 80
    close(fixed_point(lambda v: [cos(c) for c in v], [1] * 40), [fixed_point(cos, 1)] * 40)          # many unknowns
    raises(ArithmeticError, fixed_point, lambda x: x + 1, 1)
    raises(ArithmeticError, fixed_point, lambda x: x * x + 1, 1)
    mercedes = Frame([[0, 1], [sqrt(3) / 2, -0.5], [-sqrt(3) / 2, -0.5]])
    assert mercedes.is_tight()
    x = Vector(3, 4)
    close(mercedes.synthesize(mercedes.analyze(x)), x, 40)


def test_inequalities():
    f, g = (lambda x: x**2), (lambda x: 1 + x)
    for name in ("holder", "cauchy-schwarz", "minkowski"):
        assert norm_inequality(name, f, g, on="[0, 1]").holds, name
    equal = norm_inequality("heisenberg", lambda x: exp(-x**2 / 2))
    assert equal.is_equality
    close(norm_inequality("hardy", lambda x: exp(-x), on="(0, inf)").left, sqrt(2 * ln(2)), 7)
    raises(ValueError, norm_inequality, "nobody", f, g)


def test_theorems():
    names = analysis_theorems()
    assert len(names) == len(set(names))
    for name in names:
        t = analysis_theorem(name)
        assert t.name == name and t.statement.endswith(".") and t.formula, name
        for f in t.functions:
            assert hasattr(ashmath, f), f"{name} points to {f}"
    assert analysis_theorem("lax").name == "Lax-Milgram"
    raises(ValueError, analysis_theorem, "Hahn")              # more than one
    raises(ValueError, analysis_theorem, "Pythagoras")
    raises(ValueError, analysis_theorems, "cooking")


def test_examples_of_methods():
    method_examples(SequenceSpace, LebesgueSpace, SobolevSpace, HardySpace, FiniteNormedSpace, Frame, ReproducingKernelSpace)


if __name__ == "__main__":
    run(globals())
