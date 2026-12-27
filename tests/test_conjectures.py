"""Guessed laws, bounds, rules and formulas.

Run it with: python tests/test_conjectures.py
"""

from fractions import Fraction
from itertools import product

from checks import method_examples, raises, run
from ashmath import (bell, catalan, Conjecture, conjecture_bounds, conjecture_formula, conjecture_laws, conjecture_rules, derangements, factorial, fibonacci,
                     find_model, formal_theory, Graph, isprime, Num, partition, Structure, Theory)
from ashmath.conjectures.bounds import _basis, _closed_under


def said(found):
    return [c.statement for c in found]


# ----- laws -----

def test_groups():
    found = conjecture_laws(Theory.groups())
    assert all(c.status == "proven" and c.theorem.check() for c in found)
    assert "forall x, y: inv(x*y) = inv(y)*inv(x)" in said(found) and "forall x, y: x*y = y*x" not in said(found)
    assert {c.known_as for c in found} >= {"associative", "right inverse in groups", "socks and shoes in groups"}


def test_a_larger_counterexample():
    """All groups with fewer than 6 things are commutative. With other names for the signs, no ready-made example helps."""
    T = Theory("G", {"a": "forall x, y, z: f(f(x, y), z) = f(x, f(y, z))", "b": "forall x: f(i, x) = x", "c": "forall x: f(g(x), x) = i"}, "i")
    found = conjecture_laws(T, size=3)
    assert "forall x: f(x, i) = x" in said(found) and "forall x, y: f(x, y) = f(y, x)" not in said(found)


def test_rings():
    found = conjecture_laws(Theory.rings())
    assert "forall x, y: x*y = y*x" not in said(found) and "forall x, y: x*-y = -(x*y)" in said(found)
    assert "forall x, y, z: x*(y + z) = x*y + x*z" in said(found)
    assert all(c.status == "proven" for c in found)


def test_numbers():
    T = Theory.peano()
    found = conjecture_laws(T, "0 1 + *")
    assert all(c.status == "proven" for c in found) and len(found) == 8
    assert "forall x, y, z: x*y*z = x*(y*z)" in said(found)
    assert T.theorems == []                                    # the theory stays as it was
    found = conjecture_laws("numbers", "0 1 2 + * even", size=3, conditions=1, variables=2, seconds=8)
    assert {"even(0)", "even(2)", "forall x: x + x = 2*x"} <= set(said(found))
    assert next(c for c in found if c.statement == "forall x: x + x = 2*x").known_as == "times two"


def test_your_own_signs():
    T = Theory.peano()
    T.define("double", "double(n) = n + n")
    assert "forall x, y: double(x + y) = double(x) + double(y)" in said(conjecture_laws(T, "double +", size=4, variables=2, seconds=4))
    T = T.extend("T", {"f0": "f(0) = 0", "f1": "forall n: f(s(n)) = s(s(f(n)))"})
    raises(ValueError, conjecture_laws, T, "f 0")              # it doesn't know what f means
    raises(ValueError, conjecture_laws, T, "f 0", meaning={"f": lambda n: 3*n})
    assert "forall x: x + x = f(x)" in said(conjecture_laws(T, "f +", size=3, meaning={"f": lambda n: 2*n}, seconds=3))


def test_conditions():
    found = conjecture_laws(Theory.orders(), conditions=2, size=3)
    assert said(found) == ["forall x: x <= x", "forall x, y, z: x <= y and y <= z -> x <= z", "forall x, y: x <= y and y <= x -> y = x"]
    assert [c.known_as for c in found] == ["reflexive", "transitive", "antisymmetric"]
    found = conjecture_laws("groups", "* e inv", conditions=1)
    assert "left cancellation" in [c.known_as for c in found] and "forall x, y: x*y = e -> y*x = e" in said(found)
    assert all(c.status == "proven" for c in found)
    # Also with little time, the definitions in the library don't keep it from finding a group that isn't commutative.
    assert "forall x, y: x*y = y*x" not in said(conjecture_laws("groups", "* e", conditions=1, seconds=1))


def test_guesses_hold():
    """What isn't proven holds at least in all the structures that find_model gives."""
    T = formal_theory("lattices")
    axioms = [T[name].statement for name in T.axioms + T.definitions]
    found = conjecture_laws(T, "join meet <=", conditions=1, size=4, seconds=3)
    assert len(found) > 12
    for n in (1, 2, 3, 4):
        S = find_model(axioms, n)
        for c in found:
            assert c.holds(S) and c.test([S]) is None, c


def test_examples_of_your_own():
    T = Theory("Anything", {"a": "forall x: f(f(x)) = x"})
    turn = Structure(range(3), {"f": lambda x: (3 - x) % 3})
    assert said(conjecture_laws(T, examples=[turn], seconds=3)) == ["forall x: f(f(x)) = x"]
    raises(ValueError, conjecture_laws, T, examples=[Structure(range(3), {"f": lambda x: 0})])
    raises(ValueError, conjecture_laws, T, "g")
    raises(ValueError, conjecture_laws, T, size=0)
    raises(ValueError, conjecture_laws, T, conditions=3)
    raises(TypeError, conjecture_laws, 5)


def test_open_and_false():
    T = Theory.peano()
    T.define("double", "double(n) = n + n")
    found = conjecture_laws(T, "double +", size=4, variables=2, seconds=0)       # no time for proofs
    c = next(c for c in found if c.statement == "forall x, y: double(x + y) = double(x) + double(y)")
    assert c.status == "open" and c.is_new and c.theorem is None and "Not proven" in str(c)
    worse = Structure(range(3), {"+": lambda a, b: (a + b) % 3, "double": lambda a: (a + 1) % 3})
    assert c.test([worse]) is worse and c.status == "false" and c.counterexample is worse and "False for" in str(c)


def test_only_assumed():
    """What rests on an assumption isn't proven."""
    T = Theory.groups()
    T.assume("twice", "forall x: x*x = e")
    found = {c.statement: c for c in conjecture_laws(T, size=3)}
    assert found["forall x: x*x = e"].status == "open" == found["forall x: inv(x) = x"].status
    assert "only assumed: twice" in str(found["forall x: inv(x) = x"])
    assert found["forall x: e*x = x"].status == "proven"


# ----- bounds -----

def graphs(*sizes):
    return [g for n in sizes for g in Graph.all(n, connected=True)]


def test_euler():
    planar = [g for g in graphs(3, 4, 5) if g.is_planar()]
    found = conjecture_bounds(planar, {"faces": lambda g: len(g.faces())}, {"v": len, "e": lambda g: len(g.edges())})
    assert said(found) == ["faces = e - v + 2"]
    assert found[0].holds(Graph.solid("cube")) and found[0].test([Graph.wheel(9)]) is None


def test_bounds_hold():
    others = {"vertices": len, "edges": lambda g: len(g.edges()), "matching": lambda g: len(g.maximum_matching())}
    some = graphs(2, 3, 4, 5)
    for c in conjecture_bounds(some, "independence_number", others, more=graphs(6)):
        assert c.tested == len(some) + 112 and c.examples and c.status == "open"
        assert all(c.holds(g) for g in graphs(2, 3, 4, 5, 6))
        assert c.test(c.examples) is None


def test_counterexamples_change_the_guess():
    points = [(1, 1), (2, 2), (3, 3), (4, 3)]
    ask = {"x": lambda p: p[0]}
    before = conjecture_bounds(points, {"y": lambda p: p[1]}, ask)
    after = conjecture_bounds(points, {"y": lambda p: p[1]}, ask, more=[(5, 9)])
    assert before[0].statement == "y <= x" and any(not c.holds((5, 9)) for c in before)
    assert all(c.holds(p) for c in after for p in points + [(5, 9)])


def test_products_and_known():
    some = graphs(2, 3, 4, 5)
    edges = {"edges": lambda g: len(g.edges())}
    found = conjecture_bounds(some, edges, {"n": len}, products=True)
    assert said(found) == ["edges <= n**2/2 - n/2", "edges >= n - 1"]
    assert conjecture_bounds(some, edges, {"n": len}, products=True, known=found) == []


def test_exact_numbers():
    half = {"half": lambda n: Fraction(n, 2)}
    assert said(conjecture_bounds(range(8), {"n": lambda n: Num(n)}, half)) == ["n = 2*half"]
    raises(ValueError, conjecture_bounds, range(8), {"n": lambda n: n}, {"root": lambda n: Num(n).sqrt()})
    raises(ValueError, conjecture_bounds, [], {"n": abs}, half)
    raises(ValueError, conjecture_bounds, range(3), {"n": abs}, {"n": abs})
    raises(ValueError, conjecture_bounds, range(3), {"n": abs}, half, count=0)


# ----- rules -----

def test_all_rules_follow():
    """From the rules follows everything that is true for the things, and nothing else. Tried with many tables."""
    for rows in product(range(8), repeat=3):
        rules = _basis(set(rows), 3, [])
        for given in range(8):
            right = 15
            for row in rows:
                if not given & ~row:
                    right &= row
            assert _closed_under(given, rules) == right, (rows, rules)
        for k in range(len(rules)):                            # and none is needless
            rest = rules[:k] + rules[k + 1:]
            assert rules[k][1] & ~_closed_under(rules[k][0], rest)


def test_graph_rules():
    some = [g for n in (1, 2, 3, 4, 5) for g in Graph.all(n)]
    found = conjecture_rules(some, ["is_tree", "is_forest", "is_connected", "is_bipartite"])
    assert set(said(found)) == {"is_tree -> is_forest and is_connected", "is_forest and is_connected -> is_tree", "is_forest -> is_bipartite"}
    assert conjecture_rules(some, ["is_tree", "is_forest", "is_connected", "is_bipartite"], known=found) == []
    assert found[0].test([Graph.petersen(), Graph.star(9)]) is None


def test_never_and_always():
    found = conjecture_rules(range(10, 50), {"prime": isprime, "even": lambda n: n % 2 == 0, "large": lambda n: n > 5})
    assert said(found) == ["always large", "never prime and even"]
    found[1].test([2])
    assert found[1].status == "false" and found[1].counterexample == 2
    raises(ValueError, conjecture_rules, [], {"prime": isprime})
    raises(ValueError, conjecture_rules, [1], {})


# ----- formulas -----

def test_formulas():
    for f, shown in [(lambda n: 7, "a(n) = 7"), (lambda n: 0, "a(n) = 0"), (lambda n: n*(n + 1)//2, "a(n) = (n**2 + n)/2"),
                     (lambda n: 2**n, "a(n) = 2*a(n - 1), a(0) = 1"), (lambda n: (-1)**n, "a(n) = -a(n - 1), a(0) = 1"),
                     (factorial, "a(n) = n*a(n - 1), a(0) = 1"), (fibonacci, "a(n) = a(n - 1) + a(n - 2), a(0) = 0, a(1) = 1"),
                     (catalan, "(n + 1)*a(n) = (4*n - 2)*a(n - 1), a(0) = 1"), (lambda n: Fraction(1, n + 1), None),
                     (lambda n: 2**n + 3*n**2, None), (derangements, None)]:
        c = conjecture_formula(f)
        assert shown in (None, c.statement), c
        assert c.tested == 60 and c.status == "open"
        for n in (0, 1, 2, 5, 40, 75):
            assert c.predict(n) == f(n), (c, n)
        assert c.test((n, f(n)) for n in range(60, 80)) is None


def test_no_formula():
    for f in (partition, bell, lambda n: int(isprime(n))):
        assert conjecture_formula(f, count=25) is None


def test_other_starts():
    c = conjecture_formula([n**3 for n in range(-3, 9)], start=-3)
    assert c.statement == "a(n) = n**3" and c.predict(20) == 8000
    raises(ValueError, c.predict, -4)
    c = conjecture_formula(lambda n: (n - 5)*2**n, start=1)    # a factor is 0 on the way
    assert all(c.predict(n) == (n - 5)*2**n for n in range(1, 40))
    raises(ValueError, conjecture_formula, [1, 2, 3])
    raises(ValueError, conjecture_formula, [1, 2, 3, 4, 5, 6, 0.5])
    raises(ValueError, conjecture_bounds(range(3), {"n": abs}, {"m": lambda n: n % 2})[0].predict, 3)


def test_wrong_number():
    c = conjecture_formula([1, 2, 4, 8, 16, 32, 64])
    assert c.test([(7, 128), (8, 255)]) == (8, 255) and c.status == "false"
    raises(TypeError, Conjecture)


def test_methods():
    method_examples(Conjecture)


if __name__ == "__main__":
    run(globals())
