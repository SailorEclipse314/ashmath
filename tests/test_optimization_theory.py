"""Checks linear, whole-number, quadratic and semidefinite programs, conditions for a minimum, convex functions and ways downhill:
python tests/test_optimization_theory.py

An answer comes with prices or a reason. These prove that it is right, so most tests check them instead of a second method."""

import random
from fractions import Fraction as F
import itertools
from itertools import product

from checks import close, method_examples, raises, run
from ashmath import *

rng = random.Random(1)


def total(row, names):
    return " + ".join(f"({v})*{x}" for v, x in zip(row, names))


def dot(u, v):
    return sum(F(a) * F(b) for a, b in zip(u, v))


def some_conditions(n, count, size=4):
    rows = [([rng.randint(-size, size) for _ in range(n)], rng.choice(["<=", ">=", "<=", ">=", "="]), rng.randint(-6, 6)) for _ in range(count)]
    return [row for row in rows if any(row[0])]


def holds(rows, x):
    return all(v == b if op == "=" else v <= b if op == "<=" else v >= b for v, op, b in [(dot(a, x), op, b) for a, op, b in rows])


def test_linear_programs():
    seen = {"optimal": 0, "impossible": 0, "unbounded": 0}
    for _ in range(300):
        n = rng.randint(1, 4)
        names, most = "abcd"[:n], rng.random() < 0.5
        rows = some_conditions(n, rng.randint(1, 6)) + [([int(i == k) for i in range(n)], ">=", 0) for k in range(n) if rng.random() < 0.6]
        goal = [rng.randint(-3, 3) for _ in range(n)]
        s = linear_program(total(goal, names) + " + 1", [f"{total(a, names)} {op} {b}" for a, op, b in rows], maximize=most)
        seen[s.status] += 1
        if s.status == "optimal":
            x = [s[k] for k in names]
            assert holds(rows, x) and s.value == dot(goal, x) + 1
            # The prices add the conditions up to the goal, so nothing can be better
            assert sum(F(p) * b for p, (_, _, b) in zip(s.prices, rows)) + 1 == s.value
            for k in range(n):
                assert sum(F(p) * a[k] for p, (a, _, _) in zip(s.prices, rows)) == goal[k]
            assert all(p == 0 or op == "=" or (p > 0) == ((op == "<=") == most) for p, (_, op, _) in zip(s.prices, rows))
        elif s.status == "impossible":                 # the conditions add up to 0 < 0
            signs = [w if op != ">=" else -w for w, (_, op, _) in zip(s.reason, rows)]
            assert all(w >= 0 or op == "=" for w, (_, op, _) in zip(s.reason, rows))
            assert all(sum(F(w) * a[k] for w, (a, _, _) in zip(signs, rows)) == 0 for k in range(n))
            assert sum(F(w) * b for w, (_, _, b) in zip(signs, rows)) < 0
        else:                                          # a direction in which it gets better forever
            d = [s.reason[k] for k in names]
            assert holds([(a, op, 0) for a, op, _ in rows], d) and (dot(goal, d) > 0) == most and dot(goal, d)
    assert min(seen.values()) > 30


def test_dual_and_ranges():
    for _ in range(60):
        n = rng.randint(2, 3)
        names = "abc"[:n]
        A = [[rng.randint(0, 5) for _ in range(n)] for _ in range(3)]
        A[0] = [v + 1 for v in A[0]]
        b, c = [rng.randint(2, 20) for _ in range(3)], [rng.randint(1, 9) for _ in range(n)]
        P = LinearProgram.from_matrix(c, A, b, maximize=True)
        s = P.solve()
        assert P.dual().solve().value == s.value
        assert s.value == max(dot(c, list(corner.values())) for corner in P.corners())
        for k, (low, high) in enumerate(P.right_side_ranges()[:3]):
            for value in (low, high):
                if value is not None and value >= 0:   # the price is right up to here
                    changed = [value if i == k else v for i, v in enumerate(b)]
                    assert LinearProgram.from_matrix(c, A, changed, maximize=True).solve().value == s.value + F(s.prices[k]) * (F(value) - b[k])
        assert P.holds({f"x{i + 1}": 0 for i in range(n)})
    assert LinearProgram("x + y", ["x + 2*y <= 4", "3*x + y <= 6", "x >= 0", "y >= 0"], maximize=True).is_unique()
    assert not LinearProgram("x + y", ["x + y <= 4", "x >= 0", "y >= 0"], maximize=True).is_unique()


def test_whole_numbers():
    for _ in range(60):
        values, weights, room = [rng.randint(1, 9) for _ in range(4)], [rng.randint(1, 6) for _ in range(4)], rng.randint(0, 15)
        for copies in (1, 2):
            best, counts = knapsack(values, weights, room, copies)
            assert best == max(dot(values, c) for c in product(range(copies + 1), repeat=4) if dot(weights, c) <= room)
            assert dot(values, counts) == best and dot(weights, counts) <= room
        costs = [[rng.randint(-9, 9) for _ in range(5)] for _ in range(4)]
        best, chosen = assignment(costs)
        assert best == min(sum(costs[i][j] for i, j in enumerate(p)) for p in itertools.permutations(range(5), 4))
        assert best == sum(costs[i][j] for i, j in enumerate(chosen))
        A = [[rng.randint(1, 5) for _ in range(3)] for _ in range(2)]
        b = [rng.randint(5, 20) for _ in range(2)]
        s = LinearProgram.from_matrix(values[:3], A, b, maximize=True, integers=True).solve()
        assert s.value == max(dot(values, x) for x in product(range(21), repeat=3) if all(dot(row, x) <= v for row, v in zip(A, b)))
    assert linear_program("x", ["2*x = 1"], integers="x").status == "impossible"


def test_quadratic_programs():
    for _ in range(150):
        n = rng.randint(1, 3)
        names, B = "abc"[:n], [[rng.randint(-2, 2) for _ in range(n)] for _ in range(rng.randint(1, n))]
        c, rows = [rng.randint(-4, 4) for _ in range(n)], some_conditions(n, rng.randint(0, 4), 3)
        s = quadratic_program(" + ".join(f"({total(b, names)})**2" for b in B) + " + " + total(c, names), [f"{total(a, names)} {op} {b}" for a, op, b in rows])
        if s.status == "optimal":
            x = [s[k] for k in names]
            assert holds(rows, x) and s.value == sum(dot(b, x) ** 2 for b in B) + dot(c, x)
            for i in range(n):                         # the slope is held up by the conditions that are tight
                assert sum(2 * b[i] * dot(b, x) for b in B) + c[i] == sum(F(p) * a[i] for p, (a, _, _) in zip(s.prices, rows))
            for p, (a, op, b) in zip(s.prices, rows):
                assert op == "=" or p == 0 or dot(a, x) == b and (p > 0) == (op == ">=")
        elif s.status == "unbounded":
            d = [s.reason[k] for k in names]
            assert holds([(a, op, 0) for a, op, _ in rows], d) and not any(dot(b, d) for b in B) and dot(c, d) < 0
    M, q = [[4, -1], [2, 3]], [-3, 1]
    z = linear_complementarity(M, q)
    w = [dot(row, z) + v for row, v in zip(M, q)]
    assert min(z) >= 0 and min(w) >= 0 and dot(z, w) == 0


def test_semidefinite():
    for _ in range(4):
        n = rng.randint(2, 4)

        def even():
            M = [[rng.randint(-3, 3) for _ in range(n)] for _ in range(n)]
            return Matrix([[M[i][j] + M[j][i] for j in range(n)] for i in range(n)])
        A, X, Z = [even() for _ in range(2)], even(), even()
        X, C = X @ X + Matrix.identity(n), Z @ Z + Matrix.identity(n)
        b = [(M @ X).trace() for M in A]
        s = semidefinite_program(C, A, b)
        assert abs(s.gap) < Num("1e-12") * max(1, abs(s.value))
        close([(M @ s.X).trace() for M in A], b, 10)
        close(sum(u * v for u, v in zip(s.y, b)), s.value, 10)
        assert min(e.real for e in eigenvalues(s.X)) > -Num("1e-12") and min(e.real for e in eigenvalues(s.S)) > -Num("1e-12")
    close(lovasz_number(Graph.petersen()), 4, 13)
    close(lovasz_number(Graph.cycle(7)), 7 * cos(pi() / 7) / (1 + cos(pi() / 7)), 13)


def test_conditions():
    assert check_optimum(lambda x: x**4, 0).kind != "saddle point"
    corner = check_optimum(lambda x, y: x + y, [0, 0], nonnegative=lambda x, y: [x, y])
    assert corner.kind == "strict local minimum" and corner.multipliers == [1, 1]
    assert "minimum" not in check_optimum(lambda x, y: x - y, [0, 0], nonnegative=lambda x, y: [x, y]).kind
    found = critical_points(lambda x, y: x**2 + y**2 - 3*x*y, (-2, 2), (-2, 2), nonnegative=lambda x, y: [1 - x**2, 1 - y**2])
    lowest = [c for c in found if c.kind == "strict local minimum"]
    assert sorted(tuple(c.point) for c in lowest) == [(-1, -1), (1, 1)] and all(c.value == -1 for c in lowest)
    assert len(critical_points(lambda x: x**5 - 5*x + 1, (-3, 3))) == 2


def test_convex():
    assert is_convex(lambda x, y: x**2 / y, (-1, 1), (1, 2)) and not is_convex(lambda x, y: x*y, (0, 1), (0, 1))
    g = convex_conjugate(exp)
    close(g(2), 2*ln(2) - 2)
    assert g(0) == 0 and g(-1) == inf
    g = convex_conjugate(lambda x: x*x, 1, 3)          # with ends
    assert [g(0), g(4), g(10)] == [-1, 4, 21]
    close(convex_conjugate(lambda x: sqrt(1 + x*x))("0.6"), Num("-0.8"), 20)


def banana(x, y):
    return (1 - x)**2 + 100*(y - x**2)**2


def test_descent():
    for method in ("conjugate", "bfgs", "newton", "nelder-mead", "adam"):
        path = descend(banana, [-1, 1], method, steps=5000)
        assert path.converged, method
        close(path.x, Vector(1, 1), 3)
    path = descend(lambda x, y: x**2 + 3*y**2, [2, 1], "gradient")
    assert path.converged and all(a >= b for a, b in zip(path.values, path.values[1:]))
    x = global_minimum(lambda x: sin(x) + sin(10*x/3), (0, 8), seed=2)
    close(x.x, Num("5.14573529"), 7)
    assert global_minimum(lambda x, y: x + y, (0, 1), (2, 3), seed=1) == (Vector(0, 2), 2)
    raises(ValueError, descend, banana, [0, 0], "sideways")


def test_mistakes():
    raises(ValueError, linear_program, "x*y", ["x <= 1"])
    raises(ValueError, linear_program, "x", ["x < < 1"])
    raises(ValueError, linear_program, "__import__('os')", ["x <= 1"])
    raises(ValueError, quadratic_program, "x*y", ["x >= 0"])
    raises(ValueError, knapsack, [1, 2], [1], 3)


def test_method_examples():
    method_examples(LinearProgram, OptimalSolution, DescentPath, ConvexConjugate)


if __name__ == "__main__":
    run(globals())
