"""Checks counting against lists of everything, and lists against each other: python tests/test_enumerative_combinatorics.py"""

from collections import Counter
from itertools import combinations, product
from itertools import permutations as orders

from checks import method_examples, raises, run
from ashmath import *

Class = CombinatorialClass
Z, L = Class(), Class(labelled=True)


def test_known_counts():
    same = lambda c, f, n=12: [c.count(k) for k in range(n)] == [int(f(k)) for k in range(n)]
    assert same(Z.sequences(at_least=1).multisets(), partition)
    numbers = Class.recursive(lambda N: Z + Z * N)
    assert same(numbers.multisets(), partition, 25)
    assert same(numbers.subsets(), lambda n: partition(n, distinct=True), 25)
    assert same(numbers.multisets(at_most=4), lambda n: partition(n, length=None) if n <= 4 else sum(partition(n, length=k) for k in range(5)), 15)
    assert same((Z + Z).cycles(), lambda n: count_necklaces(n, 2) if n else 0)
    assert same(numbers.sequences(at_least=2, at_most=3), lambda n: len(compositions(n, 2)) + len(compositions(n, 3)) if n else 0)
    assert same(L.sets(at_least=1).sets(), bell, 14)
    assert same(L.cycles().sets(), factorial)
    assert same(L.cycles(at_least=2).sets(), derangements)
    assert same(L.sets(at_least=1).sequences(), lambda n: sum(surjections(n, k) for k in range(n + 1)), 9)
    for k in range(5):
        assert same(L.sets(at_least=1).sets(at_least=k, at_most=k), lambda n: stirling2(n, k))
        assert same(L.cycles().sets(at_least=k, at_most=k), lambda n: abs(stirling1(n, k)))
    tree = Class.recursive(lambda T: L * T.sets(), labelled=True)
    assert same(tree, lambda n: n ** (n - 1) if n else 0)                  # Cayley
    binary = Class.recursive(lambda B: Class.empty() + Z * B * B)
    assert same(binary, catalan, 20) and binary.count(200) == catalan(200)
    even, odd = Class.recursive(lambda a, b: (Class.empty() + Z * b, Z * a))
    assert even.counts(5) == [1, 0, 1, 0, 1] and odd.counts(5) == [0, 1, 0, 1, 0]
    assert L.sets(at_least=1).sets().generating_function().agrees(power_series(lambda x: exp(exp(x) - 1)), 12)
    assert binary.generating_function().coefficients(5) == [1, 1, 2, 5, 14]


def classes():
    """Many classes with things of small sizes."""
    two = Class("a") + Class("b") + Class("c", size=2)
    row = Z.sequences(at_least=1)
    plane, free = Class.recursive(lambda T: Z * T.sequences()), Class.recursive(lambda T: Z * T.multisets())
    for c in (two, row, two * row, free, two * Class.empty() * two):
        yield c.sequences()
        for limits in ({}, {"at_least": 2}, {"at_least": 2, "at_most": 3}):
            yield c.cycles(**limits)
            yield c.multisets(**limits)
            yield c.subsets(**limits)
    yield plane
    yield free
    block, tree = L.sets(at_least=1), Class.recursive(lambda T: L * T.sets(), labelled=True)
    for c in (L, block, L * block + L.cycles(at_least=3), tree):
        for limits in ({}, {"at_least": 2}, {"at_least": 2, "at_most": 3}):
            yield c.sequences(**limits)
            yield c.cycles(**limits)
            yield c.sets(**limits)


def test_lists():
    """There are as many things in each list as were counted, and all are different."""
    for c in classes():
        for n in range(6):
            things = c.list(n)
            assert len(things) == len(set(things)) == c.count(n), f"{c} for {n}"


def test_random():
    """Each thing comes up about as often as the others."""
    for i, c in enumerate(classes()):
        n = 4
        things = c.list(n)
        if not 1 < len(things) <= 40:
            continue
        count = 60 * len(things)
        found = Counter(c.random(n, seed=1000 * i + k) for k in range(count))
        assert set(found) == set(things), f"{c}"
        chi2 = sum((found[x] - 60) ** 2 for x in things) / 60
        free = len(things) - 1
        assert chi2 < free + 5 * (2 * free) ** 0.5 + 5, f"{c}: {chi2} for {free}"
    assert Z.sequences().random(50, seed=1) == ("o",) * 50
    assert len(Class.recursive(lambda T: Z * T.multisets()).random(60, seed=2)) == 2


def test_class_errors():
    raises(ValueError, Class, "x", True, 2)
    raises(ValueError, Class, "x", False, 0)
    raises(ValueError, lambda: Z + L)
    raises(ValueError, Z.sets)
    raises(ValueError, L.multisets)
    raises(ValueError, Class.empty().sequences().count, 0)
    raises(ValueError, Class.recursive(lambda T: T + Z).count, 1)
    raises(ValueError, Class.recursive, lambda T: L * T)
    raises(TypeError, Class.recursive, lambda T: 3)
    raises(ValueError, Z.random, 2)
    raises(TypeError, lambda: Z * 2)
    assert Class.recursive(lambda T: Z * T).counts(5) == [0] * 5            # nothing is that finite
    method_examples(Class)


def test_symmetry():
    for G in (cyclic_group(5), dihedral_group(5), symmetric_group(4), alternating_group(4), PermutationGroup(Permutation((1, 2), (3, 4)))):
        for k in (1, 2, 3):
            found = colorings_up_to_symmetry(G, range(k))
            assert len(found) == G.count_colorings(k)
            # no two of them are the same, and each stands for all of its kind
            whole = set()
            for c in found:
                kind = {tuple(c[g(i) - 1] for i in range(1, G.degree + 1)) for g in G}
                assert not whole & kind and min(kind) == c
                whole |= kind
            assert len(whole) == k ** G.degree
        names = ["r", "g", "b"]
        inventory, counts = pattern_inventory(G, names), Counter(tuple(c.count(x) for x in names) for c in colorings_up_to_symmetry(G, names))
        R = PolynomialRing(ZZ, *names)
        r, g, b = R.variables
        assert inventory == sum((R(m) * r**i * g**j * b**k for (i, j, k), m in counts.items()), R(0))
    index = cycle_index_polynomial(symmetric_group(3))
    assert str(index) == "1/6*s1**3 + 1/2*s1*s2 + 1/3*s3"
    raises(TypeError, pattern_inventory, 5, ["r"])
    raises(ValueError, pattern_inventory, cyclic_group(3), ["r", "r"])
    raises(ValueError, colorings_up_to_symmetry, cyclic_group(30), "ab")


def test_necklaces():
    for n in range(1, 8):
        for k in (1, 2, 3):
            turns = lambda w: [w[i:] + w[:i] for i in range(n)]
            every = [w for w in product(range(k), repeat=n) if w == min(turns(w))]
            assert necklaces(n, k) == every and count_necklaces(n, k) == len(every)
            flips = [w for w in every if w <= min(turns(w[::-1]))]
            assert necklaces(n, k, flips=True) == flips and count_necklaces(n, k, flips=True) == len(flips)
            lyndon = [w for w in every if len(set(turns(w))) == n]
            assert necklaces(n, k, primitive=True) == lyndon and count_necklaces(n, k, primitive=True) == len(lyndon)
    assert count_necklaces(5, 0) == 0 == len(necklaces(5, []))
    raises(ValueError, count_necklaces, 0, 2)
    raises(ValueError, necklaces, 3, 2, True, True)


def test_graphs():
    """Against all graphs with 4 vertices, sorted into kinds by trying all orders."""
    n = 4
    for directed in (False, True):
        for loops in (False, True):
            if directed and loops:
                n = 3
            pairs = [(i, j) for i in range(n) for j in range(n) if (i != j or loops) and (directed or i <= j)]
            kinds = set()
            for some in product((0, 1), repeat=len(pairs)):
                edges = [p for p, x in zip(pairs, some) if x]
                kinds.add(min(tuple(sorted((p[i], p[j]) if directed else tuple(sorted((p[i], p[j]))) for i, j in edges)) for p in orders(range(n))))
            counts = Counter(map(len, kinds))
            assert count_graphs(n, directed=directed, loops=loops) == len(kinds)
            assert [count_graphs(n, k, directed, loops) for k in range(len(pairs) + 2)] == [counts[k] for k in range(len(pairs) + 2)]
    assert count_graphs(10) == 12005168 and count_graphs(0) == 1
    assert sum(count_graphs(8, k) for k in range(29)) == count_graphs(8) == 12346


def test_paths():
    region = lambda x, y: 0 <= x <= 4 and 0 <= y <= 4 and (x, y) != (2, 2)
    king = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]
    for steps, length in (([(1, 0), (0, 1)], None), ([(1, 1), (1, -1), (1, 0)], None), ([(2, 1), (1, 2), (-1, 1)], None), (king, 4), ([(0, 1), (0, -1), (1, 0)], 6)):
        for end in product(range(4), repeat=2):
            for allowed in (region, lambda x, y: -3 < x < 5 and y > -3):
                paths = lattice_paths(end, steps, allowed=allowed, length=length)
                assert len(paths) == len({tuple(p) for p in paths}) == count_paths(end, steps, allowed=allowed, length=length)
                for p in paths:
                    assert p[0] == (0, 0) and p[-1] == end and all(allowed(*q) for q in p)
                    assert all((c - a, d - b) in steps for (a, b), (c, d) in zip(p, p[1:]))
    # all walks of a knight, one by one
    knight = [(a, b) for a in (-2, -1, 1, 2) for b in (-2, -1, 1, 2) if abs(a) != abs(b)]
    board = lambda x, y: 0 <= x < 8 and 0 <= y < 8
    places = [(0, 0)]
    for _ in range(6):
        places = [(x + a, y + b) for x, y in places for a, b in knight if board(x + a, y + b)]
    assert places.count((0, 0)) == count_paths((0, 0), knight, allowed=board, length=6) == 264
    assert count_paths((3, 4, 5), [(1, 0, 0), (0, 1, 0), (0, 0, 1)]) == multinomial(3, 4, 5)
    assert count_paths((0, 0)) == 1 and count_paths((-1, 0)) == 0 and lattice_paths((-1, 0)) == []
    assert count_paths((0, 0), length=0) == 1 and count_paths((1, 0), length=-1) == 0
    assert count_paths((1, 1), allowed=lambda x, y: (x, y) != (0, 0)) == 0
    raises(ValueError, count_paths, (0, 0), [(1, 0), (-1, 0)])
    raises(ValueError, count_paths, (1, 1), [(1, 0, 0)])
    raises(TypeError, count_paths, 5)


def test_famous_numbers():
    strokes = [(1, 1), (1, -1)]
    above = lambda x, y: y >= 0
    for n in range(8):
        assert motzkin(n) == count_paths((n, 0), strokes + [(1, 0)], allowed=above)
        assert schroeder(n) == count_paths((n, n), [(1, 0), (0, 1), (1, 1)], allowed=lambda x, y: y <= x)
        mountains = lattice_paths((2*n, 0), strokes, allowed=above)
        peaks = Counter(sum(a[1] < b[1] > c[1] for a, b, c in zip(p, p[1:], p[2:])) for p in mountains)
        assert [narayana(n, k) for k in range(n + 2)] == [peaks[k] for k in range(n + 2)]
        for m in range(8):
            assert delannoy(m, n) == count_paths((m, n), [(1, 0), (0, 1), (1, 1)])
            assert ballot_number(m, n) == (count_paths((m, n), allowed=lambda x, y: x > y or x == y == 0) if m > n or m == n == 0 else 0)
    assert schroeder(5, small=True) * 2 == schroeder(5)
    raises(ValueError, motzkin, -1)


def test_paths_that_do_not_touch():
    for starts, ends in (([(0, 1), (1, 0)], [(2, 3), (3, 2)]), ([(0, 2), (1, 1), (2, 0)], [(2, 4), (3, 3), (4, 2)]), ([(0, 0), (1, 0)], [(2, 2), (3, 1)]),
                         ([(0, 1), (0, 0)], [(2, 2), (3, 2)])):
        ways = product(*[lattice_paths(b, start=a) for a, b in zip(starts, ends)])
        right = sum(all(not set(p) & set(q) for p, q in combinations(some, 2)) for some in ways)
        assert nonintersecting_paths(starts, ends) == right
    a, b, c = 3, 4, 2                                        # piles of boxes are such paths
    assert nonintersecting_paths([(i, -i) for i in range(a)], [(b + i, c - i) for i in range(a)]) == plane_partitions(a, b, c)
    raises(ValueError, nonintersecting_paths, [(1, 0), (0, 1)], [(3, 2), (2, 3)])
    raises(ValueError, nonintersecting_paths, [(1, 0)], [])


def test_statistics():
    names = list(permutation_statistics([1]))
    for n in range(7):
        every = [permutation_statistics(p) for p in orders(range(1, n + 1))]
        for name in names:
            assert statistic_counts(n, name) == dict(sorted(Counter(s[name] for s in every).items())), f"{name} for {n}"
        assert [eulerian_number(n, k) for k in range(8)] == [sum(s["descents"] == k for s in every) for k in range(8)]
        assert [mahonian_number(n, k) for k in range(20)] == [sum(s["inversions"] == k for s in every) for k in range(20)]
        zigzag = sum(all((a > b) == (i % 2 == 0) for i, (a, b) in enumerate(zip(p, p[1:]))) for p in orders(range(1, n + 1)))
        assert alternating_permutations(n) == zigzag
    for p in orders(range(1, 6)):
        s, q = permutation_statistics(p), Permutation(*[tuple(c) for c in cycles_of(p)])
        assert (-1) ** s["inversions"] == q.sign() and permutation_statistics(q) == permutation_statistics(q.images())
        assert s["longest_increasing"] == len(robinson_schensted(list(p))[0][0])
    assert alternating_permutations(20) == abs(eulernum(20))
    raises(ValueError, permutation_statistics, [1, 1])
    raises(ValueError, statistic_counts, 4, "unknown")
    raises(ValueError, statistic_counts, 11, "peaks")


def cycles_of(p):
    seen, out = set(), []
    for x in range(1, len(p) + 1):
        cycle = []
        while x not in seen:
            seen.add(x)
            cycle.append(x)
            x = p[x - 1]
        if cycle:
            out.append(cycle)
    return out


def test_patterns():
    def has(p, q):
        return any(all((s[i] < s[j]) == (q[i] < q[j]) for i, j in combinations(range(len(q)), 2)) for s in combinations(p, len(q)))
    for patterns in (["132"], ["123", "132"], ["1342"], ["1234", "21"], ["2413", "3142"], ["1"]):
        rows = [[int(c) for c in q] for q in patterns]
        for n in range(7):
            right = [p for p in orders(range(1, n + 1)) if not any(has(p, q) for q in rows)]
            assert avoiding_permutations(n, *patterns) == right and count_avoiding(n, *patterns) == len(right)
    for p in orders(range(1, 6)):
        assert contains_pattern(p, "2413") == has(p, (2, 4, 1, 3))
    raises(ValueError, count_avoiding, 3)
    raises(ValueError, count_avoiding, 3, "113")


def tilings(squares):
    if not squares:
        return 1
    i, j = min(squares)
    return sum(tilings(squares - {(i, j), other}) for other in ((i + 1, j), (i, j + 1)) if other in squares)


def test_tilings():
    for m in range(6):
        for n in range(6):
            assert domino_tilings(m, n) == tilings(frozenset(product(range(m), range(n))))
    ring = {(i, j) for i in range(4) for j in range(6) if not (1 <= i <= 2 and 2 <= j <= 3)}
    steps = {(i, j) for i in range(6) for j in range(i, i + 3)} | {(6, 6), (6, 7)}
    for floor in (ring, steps, {(5, 5), (5, 6)}, {(0, 0), (5, 6)}, {(0, 0), (0, 1), (9, 9), (8, 9)}):
        assert domino_tilings(floor) == tilings(frozenset(floor))
    # Kasteleyn's formula
    right = nprod_of(4*cos(pi()*j/11)**2 + 4*cos(pi()*k/11)**2 for j in range(1, 6) for k in range(1, 6))
    assert abs(domino_tilings(10, 10) - right) < Num("1e-30")
    raises(ValueError, domino_tilings, -1, 3)


def nprod_of(factors):
    out = Num(1)
    for f in factors:
        out *= f
    return out


def test_piles_and_signs():
    def piles(a, b, c):
        """All of them, row by row."""
        rows = [r for r in product(range(c + 1), repeat=b) if all(x >= y for x, y in zip(r, r[1:]))]
        level = Counter({r: 1 for r in rows})
        for _ in range(a - 1):
            level = Counter({r: sum(m for s, m in level.items() if all(x >= y for x, y in zip(s, r))) for r in rows})
        return sum(level.values())
    for a, b, c in ((1, 1, 1), (2, 2, 2), (3, 2, 4), (3, 3, 3), (1, 4, 2)):
        assert plane_partitions(a, b, c) == piles(a, b, c)
    assert plane_partitions(0, 3, 3) == 1
    for n in range(1, 5):
        count = 0
        lines = [r for r in product((-1, 0, 1), repeat=n) if sum(r) == 1 and all(0 <= sum(r[:k]) <= 1 for k in range(n))]
        for M in product(lines, repeat=n):
            count += all(sum(c) == 1 and all(0 <= sum(c[:k]) <= 1 for k in range(n)) for c in zip(*M))
        assert alternating_sign_matrices(n) == count
    raises(ValueError, plane_partitions, 3, 3)
    raises(ValueError, alternating_sign_matrices, -1)


if __name__ == "__main__":
    run(globals())
