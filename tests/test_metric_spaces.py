"""Tests for ashmath.geometry: metric geometry.

Run with: python tests/test_metric_spaces.py [--python] [names of tests]"""

import random
from itertools import product

from checks import close, raises, run

from ashmath import (comparison_angle, FiniteMetricSpace, gromov_hausdorff_distance, hausdorff_distance, HyperbolicPlane,
                     inf, Matrix, MetricBall, minkowski_distance, Num, pi, sqrt, Vector)


def test_minkowski_and_balls():
    p, q = (0, 0), (3, 4)
    close([minkowski_distance(p, q, k) for k in (1, 2, inf)], [7, 5, 4])
    close(minkowski_distance(p, q, 3), Num(91) ** (Num(1) / 3))
    raises(ValueError, minkowski_distance, p, q, Num(1) / 2)
    diamond, square = MetricBall((0, 0), 1, 1), MetricBall((0, 0), 1, inf)
    corner = (Num("0.9"), Num("0.9"))
    assert square.contains(corner) and not diamond.contains(corner)
    assert MetricBall((0, 0), 1, HyperbolicPlane().distance).contains((Num("0.4"), 0))


def test_what_is_a_metric():
    raises(ValueError, FiniteMetricSpace.from_matrix, [[0, 1, 5], [1, 0, 1], [5, 1, 0]])         # the triangle inequality
    raises(ValueError, FiniteMetricSpace.from_matrix, [[0, 1], [2, 0]])
    raises(ValueError, FiniteMetricSpace.from_matrix, [[0, 0], [0, 0]])
    raises(ValueError, FiniteMetricSpace.from_graph, [("a", "b"), ("c", "d")])                  # not connected


def test_graphs():
    ring = FiniteMetricSpace.from_graph([(k, (k + 1) % 6) for k in range(6)])
    close(ring.distance(0, 3), 3)
    close([ring.diameter(), ring.radius()], [3, 3])
    assert not ring.is_tree_like() and len(ring.isometries()) == 12
    tree = FiniteMetricSpace.from_graph([("a", "b"), ("b", "c"), ("b", "d", 5)])
    assert tree.is_tree_like()
    close(tree.hyperbolicity(), 0)
    close(tree.gromov_product("a", "c", "d"), 5)
    # the distances from Floyd and Warshall
    rng, n = random.Random(7), 9
    edges = [(i, j, rng.randint(1, 9)) for i in range(n) for j in range(i) if j == i - 1 or rng.random() < 0.3]
    d = [[0 if i == j else 10**6 for j in range(n)] for i in range(n)]
    for i, j, w in edges:
        d[i][j] = d[j][i] = w
    for k, i, j in product(range(n), repeat=3):
        d[i][j] = min(d[i][j], d[i][k] + d[k][j])
    space = FiniteMetricSpace.from_graph(edges)
    for i, j in product(range(n), repeat=2):
        close(space.distance(i, j), d[i][j])


def test_flat_places():
    points = [Vector(0, 0), Vector(3, 0), Vector(0, 4), Vector(3, 4)]
    space = FiniteMetricSpace.from_matrix(Matrix([[abs(p - q) for q in points] for p in points]))
    assert space.euclidean_dimension() == 2
    found = space.coordinates(2)
    for i, j in product(range(4), repeat=2):
        close(abs(found[i] - found[j]), abs(points[i] - points[j]), 20)
    assert FiniteMetricSpace.from_graph([(0, 1), (0, 2), (0, 3)]).euclidean_dimension() is None


def test_distances_between_sets():
    close(hausdorff_distance([(0, 0), (1, 0)], [(0, 0), (5, 0)]), 4)
    one, two = FiniteMetricSpace.from_matrix([[0, 1], [1, 0]]), FiniteMetricSpace.from_matrix([[0, 4], [4, 0]])
    close(gromov_hausdorff_distance(one, two), Num(3) / 2)
    close(gromov_hausdorff_distance(one, one), 0)
    # against every correspondence
    rng = random.Random(8)

    def some(n):
        return [[0 if i == j else 5 + (i * 7 + j * 7 + i * j + n) % 5 for j in range(n)] for i in range(n)]
    a, b = some(3), some(4)
    rng.shuffle(a) if False else None
    pairs, best = list(product(range(3), range(4))), None
    for chosen in range(1, 1 << 12):
        r = [p for k, p in enumerate(pairs) if chosen >> k & 1]
        if len({i for i, _ in r}) == 3 and len({j for _, j in r}) == 4:
            worst = max(abs(a[i][k] - b[j][m]) for i, j in r for k, m in r)
            best = worst if best is None else min(best, worst)
    close(gromov_hausdorff_distance(FiniteMetricSpace.from_matrix(a), FiniteMetricSpace.from_matrix(b)), Num(best) / 2)


def test_curvature():
    close(comparison_angle(5, 3, 4), pi() / 2)
    assert comparison_angle(5, 3, 4, -1) < comparison_angle(5, 3, 4) or comparison_angle(1, 1, 1, -1) < pi() / 3
    close(comparison_angle(pi() / 2, pi() / 2, pi() / 2, 1), pi() / 2)
    star = FiniteMetricSpace.from_graph([(0, 1), (0, 2), (0, 3)])                 # trees are curved less than 0
    assert not star.is_curved_at_least(0)
    square = FiniteMetricSpace.from_matrix([[0, 1, sqrt(2), 1], [1, 0, 1, sqrt(2)], [sqrt(2), 1, 0, 1], [1, sqrt(2), 1, 0]])
    assert square.is_curved_at_least(0)


if __name__ == "__main__":
    run(globals())
