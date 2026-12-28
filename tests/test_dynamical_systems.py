"""Checks fixed points, cycles, Lyapunov exponents, bifurcations, subshifts and dimensions: python tests/test_dynamical_systems.py

Against exact formulas where there are any, numbers from books, and by trying all words."""

import random
from itertools import product

from checks import close, method_examples, raises, run
from ashmath import *


def kinds(points):
    return [p.kind for p in points]


def test_fixed_points_of_flows():
    lorenz = DynamicalSystem.lorenz()
    found = lorenz.fixed_points((-20, 20), (-20, 20), (-10, 40))
    close(sorted(p.x[2] for p in found), [0, 27, 27], 40)
    close(sorted(abs(p.x[0]) for p in found), [0, sqrt(72), sqrt(72)], 40)
    assert not any(p.stable for p in found) and lorenz.divergence()(1, 2, 3) == -10 - 1 - Num(8) / 3
    for f, kind in ((lambda x: -x**3, True), (lambda x: x**3, False), (lambda x: x**2, False)):
        assert bool(DynamicalSystem(f).fixed_point(0).stable) == kind
    # Linearly a center, and the terms after that decide
    def turning(s):
        return DynamicalSystem(lambda x, y: [-y + s*x*(x**2 + y**2), x + s*y*(x**2 + y**2)]).fixed_point(0, 0)
    assert turning(-1).stable and not turning(1).stable
    pendulum = DynamicalSystem(lambda x, v: [v, -sin(x)])
    assert kinds(pendulum.fixed_points((-1, 4), (-1, 1))) == ["center", "saddle"]
    assert pendulum.is_conserved(lambda x, v: v**2/2 - cos(x)) and not pendulum.is_conserved(lambda x, v: v**2/2 + cos(x))


def test_lyapunov_function():
    system = DynamicalSystem(lambda x, v: [v, -sin(x) - v/2])
    V = system.lyapunov_function(0, 0)
    rate = system.rate(V)
    assert V(0, 0) == 0
    for k in range(12):
        x, v = cos(k) / 10, sin(k) / 10
        assert V(x, v) > 0 and rate(x, v) < 0


def test_limit_cycles():
    cycle = DynamicalSystem.van_der_pol().limit_cycle(1, 0)
    close(cycle.period, Num("6.66328685932"), 10)      # from the literature
    assert cycle.stable
    close(cycle(cycle.period * 2 + Num("0.1")), cycle("0.1"), 12)
    # x' = y + x(1 - x^2 - y^2) and so on: the unit circle, and what is near comes closer like exp(-4 pi)
    cycle = DynamicalSystem(lambda x, y: [y + x*(1 - x**2 - y**2), -x + y*(1 - x**2 - y**2)]).limit_cycle(2, 0)
    close(cycle.period, 2 * pi(), 13)
    close(min(cycle.multipliers), exp(-4 * pi()), 12)
    raises(ArithmeticError, DynamicalSystem(lambda x, y: [-x, -y]).limit_cycle, 1, 1)


def test_lyapunov_exponents():
    lorenz = DynamicalSystem.lorenz().lyapunov_exponents(1, 1, 1, time=300)
    close(lorenz, [Num("0.906"), 0, Num("-14.572")], 1)
    close(sum(lorenz), -10 - 1 - Num(8) / 3, 3)        # volumes shrink at this rate
    close(DynamicalSystem(lambda x, y: [-x, -3*y + x]).lyapunov_exponents(1, 1, time=100), [-1, -3], 2)
    close(IteratedMap.logistic(4).lyapunov_exponents("0.3"), [ln(2)], 2)
    henon = IteratedMap.henon().lyapunov_exponents([0, 0])
    close(henon, [Num("0.4192"), Num("-1.6232")], 2)
    close(sum(henon), ln(Num("0.3")), 4)


def test_sections():
    points = DynamicalSystem.rossler().poincare_section(1, 1, 0, coordinate="x", count=30)
    assert len(points) == 30 and all(abs(p[0]) < Num("1e-6") for p in points)


def test_saddle_paths():
    # The energy stays the same along both, so the way out and the way in are the same curve
    pendulum = DynamicalSystem(lambda x, v: [v, -sin(x)])
    for path in pendulum.unstable_paths([3, 0], 5) + pendulum.stable_paths([3, 0], 5):
        assert all(abs(v**2/2 - cos(x) - 1) < Num("1e-6") for x, v in path)
    standard = IteratedMap.standard(1)
    for path in standard.unstable_paths([0, 0], 5):
        # the picture of a place on the curve is on the curve again
        x, p = standard.orbit(path[len(path) // 4], 1)[-1]
        assert min((x - a)**2 + (p - b)**2 for a, b in path) < Num("0.02")**2


def test_orbits_keep_their_digits():
    x = IteratedMap.logistic(4).orbit("0.3", 200)[-1]
    old = Num.precision
    Num.precision = 130
    exact = sin(2**200 * asin(sqrt(Num("0.3"))))**2
    Num.precision = old
    close(x, exact, 47)


def test_cycles():
    logistic = IteratedMap.logistic(4)
    # 2^n points stay the same after n steps. Take away those of shorter cycles
    assert [len(logistic.cycles(n, (0, 1))) for n in range(1, 6)] == [2, 1, 2, 3, 6]
    for cycle in logistic.cycles(3, (0, 1)):
        close(abs(cycle.multipliers[0]), 8, 40)
    stable = [c for c in IteratedMap.logistic("3.83").cycles(3, (0, 1)) if c.stable]
    assert len(stable) == 1
    henon = IteratedMap.henon()
    assert [len(henon.cycles(n, (-2, 2), (-2, 2))) for n in range(1, 7)] == [2, 1, 0, 1, 0, 2]
    for f, stable in ((lambda x: x - x**3, True), (lambda x: x + x**3, False), (lambda x: -x + x**3, True), (lambda x: -x - x**3, False)):
        assert bool(IteratedMap(f).fixed_point(0).stable) == stable


def test_rotation_numbers():
    close(IteratedMap.circle("0.25", 0).rotation_number(), Num("0.25"), 10)
    close(IteratedMap.circle("0.5", "0.9").rotation_number(), Num("0.5"), 3)


def test_bifurcations():
    def found(f, start, parameter, **options):
        return [(b.kind, b.supercritical, b.parameter) for b in follow_fixed_points(f, start, parameter, **options).bifurcations]

    def right(ours, theirs, digits=30):
        assert [b[:2] for b in ours] == [b[:2] for b in theirs], ours
        close([b[2] for b in ours], [b[2] for b in theirs], digits)
    right(found(lambda r, x: r + x**2, -1, (-1, 1)), [("fold", None, 0)])
    right(found(lambda r, x: r*x - x**2, 0, (-1, 1)), [("transcritical", None, 0)])
    right(found(lambda r, x: r*x + x**3 - x**5, 0, (-1, 1)), [("pitchfork", False, 0)])
    right(sorted(found(lambda r, x: r + x - x**3, -2, (-2, 2)), key=lambda b: b[2]), [("fold", None, -2 / sqrt(27)), ("fold", None, 2 / sqrt(27))])

    def lorenz(r, x, y, z):
        return [10*(y - x), x*(r - z) - y, x*y - 8*z/3]
    right(found(lorenz, [0, 0, 0], (0, 30)), [("pitchfork", True, 1)])
    right(found(lorenz, [1, 1, 1], (2, 30)), [("hopf", False, Num(470) / 19)], 25)

    def henon(a, x, y):
        return [1 - a*x**2 + y, 3*x/10]
    right(found(henon, ["0.5", "0.1"], (0, "1.5"), is_map=True), [("flip", True, Num("0.3675"))])
    right(found(henon, ["0.5", "0.1"], (0, -1), is_map=True), [("fold", None, Num("-0.1225"))])
    delayed = found(lambda r, x, y: [r*x*(1 - y), x], ["0.3", "0.3"], ("1.5", "2.5"), is_map=True)
    assert len(delayed) == 1 and delayed[0][1] is True
    close(delayed[0][2], 2, 30)


def test_subshifts():
    rng = random.Random(3)
    for _ in range(12):
        bad = {"".join(rng.choice("ab") for _ in range(rng.randint(2, 3))) for _ in range(rng.randint(1, 2))}
        try:
            shift = Subshift.without(*bad, letters="ab")
        except ValueError:                             # nothing is left
            continue
        for n in range(1, 7):
            words = ["".join(w) for w in product("ab", repeat=n)]
            assert shift.count_periodic(n) == sum(not any(b in (w * 5)[:n + 3] for b in bad) for w in words), (bad, n)
            # those that go on for some more letters on both sides
            assert set(shift.words(n)) <= {w for w in words if not any(b in w for b in bad)}
    golden = Subshift([[0, 1], [1, 1]])
    close(golden.entropy(), ln(golden_ratio()))
    p, M = golden.parry_measure()
    close(-sum(p[i] * M[i, j] * ln(M[i, j]) for i in range(2) for j in range(2) if M[i, j]), golden.entropy())
    assert golden.is_mixing() and not Subshift([[0, 1], [1, 0]]).is_mixing() and Subshift([[0, 1], [1, 0]]).is_transitive()


def test_dimensions():
    rng = random.Random(1)
    square = [[rng.random(), rng.random()] for _ in range(3000)]
    assert abs(correlation_dimension(square) - 2) < Num("0.1") and abs(correlation_dimension([p[0] for p in square]) - 1) < Num("0.05")
    assert kaplan_yorke_dimension([1, -1]) == 2 and kaplan_yorke_dimension([-1, -2]) == 0


def test_method_examples():
    method_examples(DynamicalSystem, IteratedMap, Subshift, FixedPoint, LimitCycle, PeriodicOrbit, FixedPointBranch, Bifurcation)


if __name__ == "__main__":
    run(globals())
