"""Finite sets and relations.

Run it with: python tests/test_relations.py
"""

import copy
import itertools
import pickle
import random

from checks import raises, run

from ashmath import Matrix, Relation, bell, binomial, cartesian_product, set_partitions, stirling2, subsets

R = Relation


def test_subsets():
    for n in range(8):
        found = list(subsets(range(n)))
        assert len(found) == len(set(map(frozenset, found))) == 2**n
        assert [len(s) for s in found] == sorted(len(s) for s in found)
        for k in range(-1, n + 2):
            some = list(subsets(range(n), k))
            assert len(some) == (binomial(n, k) if 0 <= k <= n else 0) and all(len(s) == k for s in some)
    assert list(subsets("aba")) == [set(), {"a"}, {"b"}, {"a", "b"}]
    raises(TypeError, subsets, [1], 1.5)


def test_set_partitions():
    for n in range(8):
        found = list(set_partitions(range(n)))
        assert len(found) == bell(n) == len({frozenset(map(frozenset, way)) for way in found})
        for way in found:
            assert all(way) and sorted(x for group in way for x in group) == list(range(n))
        for k in range(-1, n + 2):
            some = list(set_partitions(range(n), k))
            assert some == [way for way in found if len(way) == k], (n, k)
            assert len(some) == (stirling2(n, k) if 0 <= k <= n else 0)
    raises(TypeError, set_partitions, [1], "2")


def test_product():
    assert cartesian_product([1, 2], "a", [3]) == {(1, "a", 3), (2, "a", 3)}
    assert cartesian_product() == {()} and cartesian_product([1], []) == set()


def test_all_small_relations():
    """Every question for all 512 relations on 3 things, straight from the definitions."""
    X = range(3)
    XX = list(itertools.product(X, X))
    counts = {}
    for chosen in itertools.product([0, 1], repeat=9):
        pairs = {p for p, c in zip(XX, chosen) if c}
        r = R(pairs, on=X)
        assert set(r) == pairs and len(r) == len(pairs) and all((p in r) == (p in pairs) for p in XX)
        right = {
            "reflexive": all((a, a) in pairs for a in X), "irreflexive": all((a, a) not in pairs for a in X),
            "symmetric": all((b, a) in pairs for a, b in pairs),
            "antisymmetric": all(a == b or (b, a) not in pairs for a, b in pairs),
            "transitive": all((a, d) in pairs for a, b in pairs for c, d in pairs if b == c),
            "connected": all(a == b or (a, b) in pairs or (b, a) in pairs for a, b in XX),
            "function": all(sum((a, b) in pairs for b in X) == 1 for a in X)}
        right["equivalence"] = right["reflexive"] and right["symmetric"] and right["transitive"]
        right["partial_order"] = right["reflexive"] and right["antisymmetric"] and right["transitive"]
        right["total_order"] = right["partial_order"] and right["connected"]
        right["bijective"] = right["function"] and {b for _, b in pairs} == set(X)
        for name, yes in right.items():
            assert getattr(r, "is_" + name)() == yes, (pairs, name)
            counts[name] = counts.get(name, 0) + yes
        t = r.transitive_closure()
        steps = r | r.then(r) | r**3
        assert t == steps and t.is_transitive() and r <= t
        assert set(r.inverse()) == {(b, a) for a, b in pairs}
        assert set(~r) == set(XX) - pairs
        e = r.equivalence_closure()
        assert e.is_equivalence() and r <= e and R.from_classes(e.classes()) == e
    # 5 = bell(3), 19 orders, 3! total orders, 171 transitive relations
    assert [counts[k] for k in ("equivalence", "partial_order", "total_order", "transitive", "function", "bijective")] \
        == [5, 19, 6, 171, 27, 6]


def test_sets_of_pairs():
    rng = random.Random(4)
    X, Y, Z = list(range(5)), list("abcd"), [True, None, 2.5]

    def some(A, B):
        return {(a, b) for a in A for b in B if rng.random() < 0.4}
    for _ in range(200):
        p, q, s = some(X, Y), some(X, Y), some(Y, Z)
        a, b, c = R(p, X, Y), R(q, X[::-1], Y[::-1]), R(s, Y[::-1], Z)      # the order doesn't matter
        for joined, right in ((a | b, p | q), (a & b, p & q), (a - b, p - q), (a ^ b, p ^ q)):
            assert set(joined) == right
        assert (a <= b) == (p <= q) and (a == b) == (p == q) and a == R(p, X[::-1], Y) and hash(a) == hash(R(p, X[::-1], Y))
        assert set(a.then(c)) == {(x, z) for x, y in p for w, z in s if w == y}
        assert a.domain() == {x for x, _ in p} and a.range() == {y for _, y in p}
        assert a[2] == {y for x, y in p if x == 2} and a.image([1, 2]) == {y for x, y in p if x in (1, 2)}
        assert pickle.loads(pickle.dumps(a)) == copy.copy(a) == eval(repr(a)) == a
    mixed = R([(1, 2), (2, 3), (1, 3)], on=[1, 2, 3], to=[3, 2, 1])
    assert mixed.is_transitive() and mixed.is_irreflexive() and mixed == R(set(mixed))
    assert mixed.reflexive_closure().is_total_order()


def test_functions():
    f = R.where(range(3), lambda a, b: a + 1 == b, to=range(4))
    assert f.is_function() and f.is_injective() and not f.is_surjective() and not f.is_bijective()
    g = R([(1, "a"), (2, "a")], to="a")
    assert g.is_surjective() and not g.is_injective() and not R([(1, 2)]).is_function()
    assert R([(1, 2), (2, 3), (3, 1)])**3 == R.identity([1, 2, 3]) == R([(1, 2), (2, 1)], on=[1, 2, 3])**0
    assert f.matrix() == Matrix([[0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])


def test_errors():
    raises(ValueError, R, [(1, 2)], on=[1])
    raises(ValueError, R, [(1, 2, 3)])
    raises(ValueError, R([(1, 2)]).classes)
    raises(ValueError, R([(1, "a")], on=[1], to="a").is_reflexive)
    raises(ValueError, lambda: R([(1, 2)]) | R([(1, 3)]))
    raises(ValueError, R.from_classes, [[1, 2], [2]])
    raises(ValueError, lambda: R([(1, 2)])**-1)
    raises(ValueError, R([]).matrix)
    raises(KeyError, lambda: R([(1, 2)])[5])
    assert R([]).is_equivalence() and R([]).classes() == [] and not list(R([]))


def test_large():
    n = 600
    line = R([(i, i + 1) for i in range(n - 1)]).transitive_closure()
    assert len(line) == n * (n - 1) // 2 and line.reflexive_closure().is_total_order()
    assert len(R.where(range(n), lambda a, b: a % 7 == b % 7).classes()) == 7


if __name__ == "__main__":
    run(globals())
