"""The axioms of ZFC and sets made only of sets.

Run it with: python tests/test_set_theory.py
"""

import copy
import itertools
import pickle

from checks import raises, run

from ashmath import FirstOrderFormula, PureSet, Structure, find_model, von_neumann_universe, zfc_axiom, zfc_axioms

E = PureSet()


def closed(V, make):
    """For sets that hold sets of their own world, an axiom like union says that these sets are there too."""
    return all(make(*xs) in V.items for xs in itertools.product(V.items, repeat=make.__code__.co_argcount))


def test_axioms():
    """Each formula says the same as making the set in question."""
    for n in range(1, 5):
        V = von_neumann_universe(n)
        assert len(V.items) == [1, 2, 4, 16][n - 1]
        holds = {a.name: V.holds(a.formula) for a in zfc_axioms()}
        assert holds == {"extensionality": True, "foundation": True, "union": closed(V, lambda x: x.union()),
                         "pairing": closed(V, lambda x, y: PureSet([x, y])),
                         "power set": closed(V, lambda x: x.power_set()), "infinity": False, "choice": True}, n
        assert not holds["pairing"] and not holds["power set"] and holds["union"]
    assert all(a.formula.is_sentence() for a in zfc_axioms()) and len(zfc_axioms()) == 7


def test_other_worlds():
    """In worlds that aren't made of real sets, other axioms fail."""
    twins = Structure([1, 2], {"in": lambda a, b: False})
    assert not twins.holds(zfc_axiom("extensionality").formula) and twins.holds(zfc_axiom("foundation").formula)
    itself = Structure([1], {"in": lambda a, b: True})
    right = {"extensionality", "pairing", "union", "power set", "choice"}
    assert {a.name for a in zfc_axioms() if itself.holds(a.formula)} == right
    # Pairing and foundation together need infinitely many sets.
    both = [zfc_axiom("pairing").formula, zfc_axiom("foundation").formula]
    assert find_model(both, range(1, 5)) is None and find_model(both[:1], 1) is not None
    # Two disjoint sets, but none with one thing from each: 2 = {0}, 3 = {1}, 4 = {2, 3}.
    chosen = Structure(range(5), {"in": {(0, 2), (1, 3), (2, 4), (3, 4)}})
    assert not chosen.holds(zfc_axiom("choice").formula)
    chosen = Structure(range(6), {"in": {(0, 2), (1, 3), (2, 4), (3, 4), (0, 5), (1, 5)}})
    assert chosen.holds(zfc_axiom("choice").formula)
    # Infinity needs infinitely many sets by itself, even with sets that are in themselves.
    assert find_model(zfc_axiom("infinity").formula, range(1, 5)) is None


def test_schemas():
    V = von_neumann_universe(3)
    for text in ["x not in x", "true", "false", "x in B", "exists y: y in x", "x = A or x in c"]:
        axiom = zfc_axiom("separation", text)
        assert axiom.formula.is_sentence() and V.holds(axiom.formula), text
    single = zfc_axiom("replacement", "forall z: z in y <-> z = x")
    assert single.formula.is_sentence() and not V.holds(single.formula)
    assert V.counterexample(single.formula) is not None
    assert V.holds(zfc_axiom("replacement", "y = x").formula) and V.holds(zfc_axiom("replacement", "y = c").formula) is False
    assert V.holds(zfc_axiom("replacement", "false").formula)
    # B in the formula is another one than the B of the axiom.
    assert zfc_axiom("separation", "x in B").formula == FirstOrderFormula(
        "forall B: forall A: exists B1: forall x: x in B1 <-> x in A and x in B")
    raises(ValueError, zfc_axiom, "separation")
    raises(ValueError, zfc_axiom, "pairing", "x = x")
    raises(ValueError, zfc_axiom, "nothing")


def test_russell():
    """No world at all has the set of all sets that aren't in themselves."""
    russell = "exists y: forall x: x in y <-> x not in x"
    assert all(find_model(russell, n) is None for n in range(1, 6))


def test_pure_sets():
    n = [PureSet.number(k) for k in range(6)]
    assert all((n[i] in n[j]) == (i < j) and (n[i] <= n[j]) == (i <= j) for i in range(6) for j in range(6))
    assert all(x.is_number() and x.is_transitive() and x.rank() == len(x) == k for k, x in enumerate(n))
    assert not PureSet([[[]]]).is_number() and not PureSet([[[]]]).is_transitive()
    assert sum(x.is_number() for x in von_neumann_universe(4).items) == 4
    some = von_neumann_universe(3).items
    pairs = {PureSet.pair(a, b): (a, b) for a in some for b in some}
    assert len(pairs) == 16                                                    # each pair is another set
    assert type(n[2] | n[3]) is type(n[3] - n[1]) is type(n[3] & n[2]) is type(n[3] ^ n[2]) is PureSet
    assert n[2] | n[3] == n[3] and n[3] - n[2] == PureSet([n[2]]) and n[4].union() == n[3] == n[3].successor().union()
    assert repr(PureSet([[], [[]], [[[]]]])) == "{∅, {∅}, {{∅}}}" and len(n[4].power_set()) == 16
    assert pickle.loads(pickle.dumps(n[3])) == copy.deepcopy(n[3]) == n[3] and type(copy.copy(n[3])) is PureSet
    raises(TypeError, PureSet, [1])
    raises(TypeError, PureSet, "ab")
    raises(ValueError, PureSet.number, -1)
    raises(ValueError, von_neumann_universe, 5)
    raises(ValueError, von_neumann_universe, 0)


if __name__ == "__main__":
    run(globals())
