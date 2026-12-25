"""Finding structures, comparing them, and statements about an endless order.

Run it with: python tests/test_model_theory.py
"""

import itertools
import random

from checks import raises, run
from test_first_order import random_formula

from ashmath import (FirstOrderFormula, GF, Poset, Relation, Structure, all_models, cyclic_group, dihedral_group,
                     eliminate_quantifiers, find_model, klein_four_group, quaternion_group, symmetric_group)

F = FirstOrderFormula
GROUP = ["forall x, y, z: x*(y*z) = (x*y)*z", "forall x: x*e = x and e*x = x", "forall x: exists y: x*y = e"]
ORDER = ["forall x: x <= x", "forall x, y: x <= y and y <= x -> x = y", "forall x, y, z: x <= y and y <= z -> x <= z"]


def count(axioms, size):
    found = list(all_models(axioms, size))
    assert all(S.holds(a) for S in found for a in ([axioms] if isinstance(axioms, str) else axioms))
    assert not any(S.is_isomorphic(T) for S, T in itertools.combinations(found, 2))
    return len(found)


def test_how_many():
    assert [count(GROUP, n) for n in range(1, 6)] == [1, 1, 1, 2, 1]
    assert [count(ORDER, n) for n in range(1, 5)] == [1, 2, 5, 16]
    assert [count([a.replace("<=", "<") for a in ORDER[2:]] + ["not exists x: x < x"], n) for n in range(1, 5)] == [1, 2, 5, 16]
    graph = "forall x, y: not E(x, x) and (E(x, y) -> E(y, x))"
    assert [count(graph, n) for n in range(1, 6)] == [1, 2, 4, 11, 34]
    assert [count("forall x: f(x) = f(x)", n) for n in range(1, 5)] == [1, 3, 7, 19]           # functions
    assert [count("forall x: x*x = x*x and x*x*x = x*x*x", n) for n in range(1, 3)] == [1, 10]     # operations
    assert [count("exists x: P(x, c) or d = c", n) for n in range(1, 2)] == [2]


def test_find():
    noncommutative = GROUP + ["exists x, y: x*y != y*x"]
    assert find_model(noncommutative, range(1, 6)) is None
    G = find_model(noncommutative, 6)
    assert all(G.holds(a) for a in noncommutative)
    S3 = Structure.of(symmetric_group(3))
    assert Structure(G.items, {"*": G.meaning["*"]}).is_isomorphic(Structure(S3.items, {"*": S3.meaning["*"]}))
    field = ["forall x, y, z: x + (y + z) = (x + y) + z and x*(y*z) = (x*y)*z and x*(y + z) = x*y + x*z",
             "forall x, y: x + y = y + x and x*y = y*x", "forall x: x + 0 = x and x*1 = x and exists y: x + y = 0", "0 != 1",
             "forall x: x != 0 -> exists y: x*y = 1"]
    F4 = find_model(field, 4)
    assert F4.holds("forall x: x + x = 0") and F4.holds("0 != 1") and find_model(field, 1) is None
    field4 = Structure.of(GF(4))
    assert F4.is_isomorphic(Structure(field4.items, {k: v for k, v in field4.meaning.items() if k != "-"}))
    line = find_model("exists x, y: x > y and forall z: z >= y", 3)
    assert line.holds("exists x, y: x > y and forall z: z >= y")
    raises(ValueError, find_model, "p", 0)
    raises(ValueError, find_model, "f(x) = x and f(x)", 2)
    raises(TypeError, all_models, "p", "3")


def test_random():
    """The solver agrees with going through every structure on 2 things."""
    rng = random.Random(9)
    pairs, seen = list(itertools.product(range(2), repeat=2)), [0, 0]
    everything = [(r, l, s) for r in itertools.product([0, 1], repeat=4) for l in itertools.product([0, 1], repeat=4)
                  for s in itertools.product(range(2), repeat=2)]
    for _ in range(250):
        axioms = [f"exists x, y: {random_formula(rng, ['x', 'y'], 3)[0]}",
                  f"forall x, y: {random_formula(rng, ['x', 'y'], 2)[0]}"]
        if any(" in " in a for a in axioms):
            continue
        found = find_model(axioms, 2)
        seen[found is not None] += 1
        if found is not None:
            assert all(found.holds(a) for a in axioms), axioms
        else:
            for r, l, s in everything:
                S = Structure(range(2), {"R": {p for p, c in zip(pairs, r) if c}, "<": {p for p, c in zip(pairs, l) if c},
                                         "s": dict(enumerate(s))})
                assert not all(S.holds(a) for a in axioms), axioms
    assert min(seen) > 20, seen


def test_isomorphic():
    rng = random.Random(10)
    for _ in range(300):
        n = rng.randint(1, 5)
        r = {p for p in itertools.product(range(n), repeat=2) if rng.random() < 0.3}
        f = {x: rng.randrange(n) for x in range(n)}
        to = rng.sample("abcde", n)
        S = Structure(range(n), R=r, f=f, c=0)
        T = Structure(sorted(to), R=Relation([(to[a], to[b]) for a, b in r], on=to), f=lambda x: to[f[to.index(x)]], c=to[0])
        g = S.isomorphism(T)
        assert g is not None and all(((a, b) in r) == T.holds("R(x, y)", x=g[a], y=g[b]) for a in g for b in g)
        assert g[0] == to[0] and all(T.holds("f(x) = y", x=g[a], y=g[f[a]]) for a in g)
        right = [p for p in itertools.permutations(range(n)) if p[0] == 0 and {(p[a], p[b]) for a, b in r} == r
                 and all(p[f[a]] == f[p[a]] for a in range(n))]
        found = [tuple(h[i] for i in range(n)) for h in S.automorphisms()]
        assert sorted(found) == right
        orbits = {frozenset(p[i] for p in right) for i in range(n)}
        assert set(map(frozenset, S.orbits())) == orbits
        assert S.is_definable({0}) and S.is_definable([]) and S.rounds_to_tell_apart(T) is None


def test_of():
    for G, size in ((klein_four_group(), 6), (cyclic_group(5), 4), (quaternion_group(), 24), (dihedral_group(4), 8)):
        S = Structure.of(G)
        assert all(S.holds(a) for a in GROUP) and S.holds("forall x: x*inverse(x) = e")
        assert sum(1 for f in S.automorphisms()) == size
    assert not Structure.of(quaternion_group()).is_isomorphic(Structure.of(dihedral_group(4)))
    nine = Structure.of(GF(9))
    assert nine.holds("forall x: x + x + x = 0 and x - x = 0 and x + -x = 0") and len(nine.orbits()) == 6
    P = Structure.of(Poset.divisors(12))
    assert P.holds("exists x: forall y: x <= y") and P.is_definable([2]) and not Structure.of(Poset.divisors(6)).is_definable([2])
    assert Structure.of(Relation([(1, 2)])).holds("exists x, y: R(x, y)")
    raises(TypeError, Structure.of, 3)


def test_rounds():
    def line(n):
        return Structure.of(Poset.chain(n))
    # Lines of different lengths agree up to k rounds if both have at least 2**k - 1 things.
    for m, n, rounds in ((1, 2, 2), (2, 3, 2), (3, 4, 3), (3, 6, 3), (5, 6, 3), (6, 7, 3), (7, 8, 4)):
        assert line(m).rounds_to_tell_apart(line(n)) == rounds, (m, n)
    assert Structure([1]).rounds_to_tell_apart(Structure([1, 2])) == 2
    assert Structure([1, 2, 3]).rounds_to_tell_apart(Structure([1, 2, 3, 4])) == 4
    assert Structure([1, 2], c=1).rounds_to_tell_apart(Structure([1, 2], P={1}, c=1)) == 0


def true_in_fractions(tree, values):
    """Is it true for the fractions? It is enough to try the values there are, one between each two, and one on
    each side. The numbers are kept as floats, which are exact for these."""
    op = tree[0]
    if op in ("true", "false"):
        return op == "true"
    if op in ("=", "rel"):
        a, b = (float(t[1]) if t[1].isdigit() else values[t[1]] for t in tree[-2:])
        return {"=": a == b, "<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}["=" if op == "=" else tree[1]]
    if op in ("forall", "exists", "exists!"):
        places = sorted(set(values.values()) | {0.0, 1.0, 2.0})
        between = [(a + b)/2 for a, b in zip(places, places[1:])]
        found = [true_in_fractions(tree[3], {**values, tree[1]: x})
                 for x in places + between + [places[0] - 1, places[-1] + 1]]
        if op == "exists!":                           # a stretch between two places has more than one
            return sum(found[:len(places)]) == 1 and not any(found[len(places):])
        return all(found) if op == "forall" else any(found)
    parts = [true_in_fractions(part, values) for part in tree[1:]]
    return {"not": lambda: not parts[0], "and": lambda: all(parts), "or": lambda: any(parts),
            "xor": lambda: sum(parts) % 2 == 1, "->": lambda: parts[1] or not parts[0], "<->": lambda: parts[0] == parts[1]}[op]()


def random_order_formula(rng, depth):
    if not depth or rng.random() < 0.15:
        a, b = (rng.choice(["x", "y", "z", "x", "y", "z", "1", "2"]) for _ in range(2))
        return f"{a} {rng.choice(['=', '!=', '<', '<=', '>', '>='])} {b}"
    one = random_order_formula(rng, depth - 1)
    if rng.random() < 0.45:
        return f"{rng.choice(['forall', 'exists', 'exists!'])} {rng.choice('xyz')}: {one}"
    return f"({one}) {rng.choice(['and', 'or', '->', '<->', 'xor'])} ({random_order_formula(rng, depth - 1)})"


def test_dense_orders():
    rng = random.Random(11)
    for _ in range(1000):
        text = random_order_formula(rng, rng.randint(1, 4))
        formula = F(text)
        answer = eliminate_quantifiers(formula)
        assert "forall" not in str(answer) and "exists" not in str(answer) and set(answer.free) <= set(formula.free)
        for _ in range(6):
            values = {name: rng.choice([0.0, 0.5, 1.0, 1.5, 2.0, 3.0]) for name in "xyz"}
            assert true_in_fractions(answer._tree, values) == true_in_fractions(formula._tree, values), (text, str(answer))
        if formula.is_sentence():
            assert str(answer) in ("true", "false")
    for text, right in {"exists x: a < x and x < b": "a < b", "exists x: x < a": "true", "exists! x: a <= x and x <= b": "a = b",
                        "forall x, y: x < y -> exists z: x < z < y": "true", "exists x: forall y: x <= y": "false",
                        "exists x: 0 < x < 1": "true", "exists x: 1 < x < 1": "false",
                        "forall x: a < x -> b < x": "b <= a"}.items():
        assert eliminate_quantifiers(text) == F(right), text
    raises(ValueError, eliminate_quantifiers, "x + 1 < y")
    raises(ValueError, eliminate_quantifiers, "P(x, y)")


if __name__ == "__main__":
    run(globals())
