"""Partial orders, and their Hasse diagrams in plots.

Run it with: python tests/test_orders.py
"""

import copy
import itertools
import pickle
import random

from checks import raises, run

from ashmath import FiniteSpace, Poset, Relation, binomial, factorial, mobius, set_partitions


def random_poset(rng, n):
    names = rng.sample(range(100), n)                  # so that places and names differ
    pairs = [(names[i], names[j]) for i in range(n) for j in range(i + 1, n) if rng.random() < rng.choice((.15, .4))]
    items = names[:]
    rng.shuffle(items)
    return Poset(pairs, on=items)


def test_random():
    """Everything against the definitions, going through all subsets and orders."""
    rng = random.Random(6)
    for _ in range(300):
        P = random_poset(rng, rng.randint(0, 6))
        X = P.items
        le = {(a, b) for a in X for b in X if P.is_below(a, b)}
        assert P.relation().is_partial_order() and set(P.relation()) == le
        lt = {(a, b) for a, b in le if a != b}
        assert set(P.covers()) == {(a, b) for a, b in lt if not any((a, c) in lt and (c, b) in lt for c in X)}
        assert P.minimal() == [b for b in X if not any((a, b) in lt for a in X)]
        assert P.dual().maximal() == P.minimal() and P.dual().dual() == P
        least = [a for a in X if all((a, b) in le for b in X)]
        assert P.least() == (least[0] if least else None) == P.dual().greatest()
        some = [set(s) for k in range(len(X) + 1) for s in itertools.combinations(X, k)]
        chains = [s for s in some if all((a, b) in le or (b, a) in le for a in s for b in s)]
        antichains = [s for s in some if all((a, b) not in lt for a in s for b in s)]
        assert [s for s in some if P.is_chain(s)] == chains and [s for s in some if P.is_antichain(s)] == antichains
        chain, wide = P.longest_chain(), P.largest_antichain()
        assert len(chain) == P.height() == len(P.levels()) == max(map(len, chains))
        assert all(pair in lt for pair in zip(chain, chain[1:]))
        assert wide in antichains and P.width() == max(map(len, antichains))
        cover = P.chain_cover()
        assert len(cover) == len(wide) and sorted(x for c in cover for x in c) == sorted(X)
        assert all(pair in lt for c in cover for pair in zip(c, c[1:]))
        right = [list(order) for order in itertools.permutations(X)
                 if not any((b, a) in lt for a, b in itertools.combinations(order, 2))]
        found = list(P.linear_extensions())
        assert sorted(found) == sorted(right) and P.count_linear_extensions() == len(right)
        for a, b in itertools.product(X, X):
            above = [c for c in X if (a, c) in le and (b, c) in le]
            join = [c for c in above if all((c, d) in le for d in above)]
            assert P.join(a, b) == (join[0] if join else None) == P.dual().meet(a, b)
            between = P.interval(a, b)
            assert between == {c for c in X if (a, c) in le and (c, b) in le}
            assert sum(P.mobius(a, c) for c in between) == (a == b)
        other = dict(zip(X, rng.sample("abcdef", len(X))))
        Q = Poset([(other[a], other[b]) for a, b in lt], on=sorted(other.values()))
        f = P.isomorphism(Q)
        assert f is not None and {(f[a], f[b]) for a, b in le} == set(Q.relation())
        assert Poset.from_space(P.space()) == P == eval(repr(P)) == pickle.loads(pickle.dumps(P)) == copy.copy(P)
        assert eval(repr(P)).items == X


def test_isomorphic():
    """There are 16 orders on 4 points and 63 on 5, up to their names."""
    for n, right in ((3, 5), (4, 16), (5, 63)):
        found = []
        pairs = list(itertools.combinations(range(n), 2))
        seen = set()
        for chosen in itertools.product([0, 1], repeat=len(pairs)):
            P = Poset([p for p, c in zip(pairs, chosen) if c], on=range(n))
            if P not in seen:
                seen.add(P)
                if not any(P.is_isomorphic(Q) for Q in found):
                    found.append(P)
        assert len(found) == right
    assert not Poset.chain(3).is_isomorphic(Poset.chain(4)) and Poset([]).isomorphism(Poset([])) == {}


def test_known():
    P = Poset.divisors(360)
    assert all(P.mobius(a, b) == (mobius(b // a) if b % a == 0 else 0) for a in P for b in P)
    assert P.is_lattice() and P.join(8, 18) == 72 and P.meet(8, 18) == 2 and P.least() == 1 and P.greatest() == 360
    for n in range(6):
        B = Poset.subsets(range(n))
        assert B.width() == binomial(n, n // 2) and B.height() == n + 1 and B.is_lattice()      # Sperner's theorem
        assert B.mobius(frozenset(), frozenset(range(n))) == (-1)**n
    assert Poset.subsets("ab").is_isomorphic(Poset.chain(2).product(Poset.chain(2)))
    assert Poset.divisors(30).is_isomorphic(Poset.subsets("abc")) and not Poset.divisors(12).is_isomorphic(Poset.divisors(30))
    assert Poset.antichain(12).count_linear_extensions() == factorial(12)
    grid = Poset.chain(2).product(Poset.chain(7))
    assert grid.count_linear_extensions() == 429                                        # a Catalan number
    ways = [frozenset(map(frozenset, w)) for w in set_partitions(range(4))]
    finer = Poset.where(ways, lambda a, b: all(any(x <= y for y in b) for x in a))
    assert finer.mobius(finer.least(), finer.greatest()) == -6                          # (-1)**(n - 1) * (n - 1)!
    assert Poset.chain(300).is_chain() and Poset.chain(300).width() == 1
    assert Poset.chain(0).is_chain() and not Poset([]).is_lattice() and Poset([]).height() == 0
    assert not Poset([(1, 3), (1, 4), (2, 3), (2, 4)]).is_lattice()
    assert Poset.divisors(12).restrict([4, 1, 6]) == Poset([(1, 4), (1, 6)])
    assert P.up_set(120, 180) == {120, 180, 360} and P.down_set(4, 6) == {1, 2, 3, 4, 6}


def test_errors():
    raises(ValueError, Poset, [(1, 2), (2, 3), (3, 1)])
    raises(ValueError, Poset, [(1, 2)], on=[1])
    raises(ValueError, Poset.where, [1, 2, 3], lambda a, b: b == a + 1)
    raises(ValueError, Poset.where, [1, -1], lambda a, b: a % b == 0)
    raises(ValueError, Poset.chain(3).is_below, 1, 7)
    raises(ValueError, Poset.antichain(40).count_linear_extensions)
    raises(ValueError, Poset.from_space, FiniteSpace.indiscrete([1, 2]))
    raises(TypeError, Poset.chain, 1.5)
    assert Poset(Relation([(1, 1), (2, 2)])) == Poset.antichain(2)


def test_drawing():
    """No line runs through something else, and all lines go up."""
    rng = random.Random(7)
    some = [random_poset(rng, rng.randint(1, 9)) for _ in range(200)]
    for P in some + [Poset.divisors(360), Poset.subsets("abcd")]:
        places, lines = P._drawing()
        assert len(set(places)) == len(P) and len(lines) == len(P.covers())
        for (a, b), line in zip(P.covers(), lines):
            assert line[0] == places[P.items.index(a)] and line[-1] == places[P.items.index(b)]
            assert all(q[1] - p[1] == 1 for p, q in zip(line, line[1:])) and not set(line[1:-1]) & set(places)


if __name__ == "__main__":
    run(globals())
