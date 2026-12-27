"""The library of theorems, and theorems with other signs.

Run it with: python tests/test_formal_mathematics.py
"""

import copy
import os
import pickle
import sys
import tempfile

from checks import method_examples, raises, run
from ashmath import (find_model, formal_library, formal_theorem, formal_theorems, formal_theory, FormalLibrary, LibraryEntry, LibraryError,
                     Plot, Theory, zfc_axioms)

FLIPS = """
theory flips: Things to do twice
    f undoes itself.
    constants: a

axiom twice: forall x: f(f(x)) = x
    Doing it twice does nothing.

# a remark
theorem one to one: forall x, y:
        f(x) = f(y)
        -> x = y
    Different things go to different things.
    proof:
        take x, y       # any two

        suppose f(x) = f(y)
        x = f(f(x))    by twice
          = f(f(y))
          = y          by twice

assumed fixed: f(a) = a
    a stays.
theorem fixed too: f(f(f(a))) = a
    proof: by twice, fixed
"""


# ----- the library that comes with ashmath -----

def test_every_proof():
    """Every theorem goes back to the axioms, and only what rests on a conjecture isn't proven."""
    library = formal_library()
    assert library.check() is True
    for name in library:
        T = library.theory(name)
        assert name == "conjectures" or not T.assumptions, name
        for t in T.theorems:
            assert T[t].is_proven or name == "conjectures", t
    assert [e.name for e in library.find(theory="conjectures", kind="theorem") if not e.is_proven] == ["primes in the middle"]


def test_words():
    """Every theory says what it is about."""
    for name in formal_library():
        assert len(formal_library()._source(name).about) > 20, name


def test_axioms_do_not_contradict_each_other():
    for name, size in [("orders", 3), ("total orders", 3), ("lattices", 3), ("distributive lattices", 3), ("boolean algebras", 2), ("groups", 3),
                       ("commutative groups", 3), ("rings", 3), ("commutative rings", 3), ("integral domains", 3), ("fields", 3)]:
        T = formal_theory(name)
        world = find_model([T[axiom].statement for axiom in T.axioms], size)
        assert world is not None, name


def test_same_axioms_as_ready_made_theories():
    for name, ready in [("groups", Theory.groups()), ("commutative groups", Theory.groups(commutative=True)), ("orders", Theory.orders()),
                        ("total orders", Theory.orders(total=True)), ("rings", Theory.rings()), ("numbers", Theory.peano()), ("sets", Theory.zfc())]:
        T = formal_theory(name)
        assert T.axioms == ready.axioms, name
        assert [T[a].statement for a in T.axioms] == [ready[a].statement for a in ready.axioms], name
    T = formal_theory("sets")
    assert all(T[axiom.name].statement == axiom.formula for axiom in zfc_axioms())


def test_known_theorems():
    """What the famous ones say, and what they rest on."""
    peano = tuple(formal_theory("numbers").axioms)
    for name, theory, says, rests in [
            ("infinitely many primes", "numbers", "forall k: exists q: prime(q) and k < q", peano),
            ("square root of two", "numbers", "forall a, b: a*a = 2*(b*b) -> b = 0", peano),
            ("commutative squares", "groups", "(forall x: x*x = e) -> (forall x, y: x*y = y*x)", ("associative", "left identity", "left inverse")),
            ("no set of everything", "sets", "not (exists V: forall x: x in V)", ("separation",)),
            ("drinker", "logic", "exists x: P(x) -> (forall y: P(y))", ())]:
        t = formal_theorem(name, theory)
        assert t in formal_theorems(says), name
        assert set(t.rests_on) == set(rests), t.rests_on
        assert t.is_proven and t.theorem.check()


def test_going_on_from_it():
    """A theory from the library is a copy to work with."""
    T = formal_theory("numbers")
    T.prove("four", "divides(2, 2 + 2)", "by divides a sum, divides itself")
    assert "four" not in formal_theory("numbers") and T["four"].is_proven
    p = formal_theory("groups").start_proof("t", "forall x: x*x = x -> x*x = e").do("take x").do("suppose").do("by its own square, left identity")
    assert p.is_done


def test_looking():
    names = {(t.theory, t.name) for t in formal_theorems("prime")}
    assert ("numbers", "euclid lemma") in names and ("groups", "associative") not in names
    assert all(t.kind == "definition" and t.theory == "sets" for t in formal_theorems(theory="sets", kind="definition"))
    assert {t.kind for t in formal_theorems(theory="numbers", kind="axiom")} == {"axiom", "schema"}
    assert formal_theorem("INFINITELY many") == formal_theorem("infinitely many primes", "numbers")
    assert formal_theorem("cantor", "sets").name == "cantor"            # though others have it in their name
    assert formal_theorem("right inverse", "commutative groups").theory == "groups"
    t = formal_theorem("left cancellation for +", "fields")             # it comes from groups
    assert t.kind == "theorem" and t.is_proven and str(t.statement) == "forall a, b, c: a + b = a + c -> b = c"
    raises(ValueError, formal_theorem, "euclid's 5th")
    raises(ValueError, formal_theorem, "a")
    raises(ValueError, formal_theorem, "")
    raises(KeyError, formal_theory, "grups")
    raises(KeyError, formal_theorems, "", "grups")
    raises(ValueError, formal_theorems, "", None, "lemma")
    raises(TypeError, LibraryEntry)


def test_dual_theorems():
    """The dual of the dual of a theorem is the theorem."""
    T = formal_theory("duality")
    duals = [name for name in T.theorems if name.startswith("dual of ")]
    assert "dual of two lines meet once" in duals and "dual of two points on a line" in duals
    assert all(set(T[name].rests_on) <= set(formal_theory("projective planes").axioms) for name in duals)


# ----- a library of your own -----

def test_reading():
    L = FormalLibrary(FLIPS)
    assert repr(L) == "<formal library: 1 theory, 2 theorems, 1 assumed>" and L.theories == ["flips"] == [*L] and "flips" in L and len(L) == 1
    t = L["flips", "one to one"]
    assert (t.kind, t.about) == ("theorem", "Different things go to different things.")
    assert str(t.statement) == "forall x, y: f(x) = f(y) -> x = y"
    assert t.is_proven and t.rests_on == ("twice",) and t.theorem.uses == ("twice",)
    assert not L["flips", "fixed too"].is_proven and not L["flips", "fixed"].is_proven
    assert "f undoes itself." in str(L) and "1 axiom, 1 assumed, 2 theorems" in str(L)
    assert "assumed without a proof in flips" in str(L["flips", "fixed"])
    assert str(FormalLibrary()) == "an empty library"


def test_text_again():
    """What text gives can be read again, and says the same."""
    for L in (FormalLibrary(FLIPS), formal_library()):
        again = FormalLibrary(L.text())
        assert again.text() == L.text()
        assert [e for name in L for e in again.find(theory=name)] == [e for name in L for e in L.find(theory=name)]
    L = FormalLibrary(FLIPS)
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "flips.txt")
        L.save(path)
        new = FormalLibrary()
        new.load(path)
    assert new.text() == L.text() and new.check()
    for other in (pickle.loads(pickle.dumps(L)), copy.deepcopy(L), copy.copy(FormalLibrary())):
        assert other.text() in (L.text(), "")
    assert pickle.loads(pickle.dumps(L["flips", "fixed"])).theorem.kind == "assumed"


def test_adding_more():
    L = FormalLibrary(FLIPS + "\ntheory flops: More\n    goes on from: flips\n")
    assert not L.theory("flops")["fixed too"].is_proven
    L.add("theory flips:\ntheorem onto: forall y: exists x: f(x) = y\n    proof: by twice\n")
    assert "onto" in L.theory("flips") and "onto" in L.theory("flops")
    before = L.text()
    for wrong in ("theory flips: Another title", "theory flips:\naxiom onto: f(a) = a", "theory new: N\ntheory flips:\naxiom twice: a = a"):
        raises(LibraryError, L.add, wrong)
        assert L.text() == before and "new" not in L
    # something assumed can be proven later
    L.add("theory s: S\naxiom a: p\nassumed b: p or q\ntheorem c: q or p\n    proof: by b\n")
    assert not L["s", "c"].is_proven
    L.add("theory s:\ntheorem b: p or q\n    proof: by a\n")
    assert L["s", "c"].is_proven and L["s", "b"].kind == "theorem"


def test_removing():
    L = FormalLibrary(FLIPS + "\ntheory flops: More\n    goes on from: flips\n")
    L.add("theory flips:\ntheorem wrong: forall x: f(x) = x\n    proof: by twice\ntheorem onto: forall y: exists x: f(x) = y\n    proof: by twice\n")
    raises(LibraryError, L.theory, "flips")
    L.remove("flips", "wrong")
    assert L["flips", "onto"].is_proven and "onto" in L.theory("flops") and "wrong" not in L.text()
    raises(ValueError, L.remove, "flips", "wrong")
    L.remove("flips")
    assert L.theories == ["flops"]
    raises(KeyError, L.theory, "flops")
    raises(KeyError, L.remove, "flips")


def test_adding_a_theory():
    G = Theory.groups()
    G.prove("right inverse", "forall x: x*inv(x) = e")
    G.assume("squares", "forall x: x*x = e")
    G.prove("two", "forall x: x*x = inv(x)*x", "by squares, left inverse")
    G.prove("division", "forall a, b: exists! x: a*x = b", "by associative, left identity, left inverse, right inverse")
    G.define_unique("under", "division")
    L = FormalLibrary()
    raises(ValueError, L.add, G)
    L.add(G, "g", "Some group.", {"two": "In words."})
    raises(ValueError, L.add, G, "g")
    R = Theory.rings()
    R.include(G, {"x*y": "x + y", "e": "0", "inv(x)": "-x"}, "{} for +")
    raises(ValueError, FormalLibrary().add, R, "r")
    L.add(R, "r")
    again = FormalLibrary(L.text())
    assert again.check() and [*again.theory("g")] == [*G] and [*again.theory("r")] == [*R]
    assert again["g", "two"].about == "In words." and not again["g", "two"].is_proven
    assert again["g", "under"].kind == "definition" and again["g", "under"].statement == G["under"].statement
    N = Theory.peano()
    N.prove("zero plus", "forall n: 0 + n = n", "by induction, add zero, add next")
    L.add(N, "n")
    assert FormalLibrary(L.text("n"))["n", "zero plus"].is_proven


def problem(text, theory=None):
    """The error for a text, as (message, line)."""
    try:
        L = FormalLibrary(text)
        L.theory(theory or L.theories[-1])
    except LibraryError as error:
        assert pickle.loads(pickle.dumps(error)).line == error.line
        return str(error), error.line
    raise AssertionError(f"no error for {text!r}")


def test_mistakes():
    for text, says, line in [
            ("", "no theory", None),
            ("axiom a: p", "a theory must come first", 1),
            ("    words", "a theory must come first", 1),
            ("theory t: T\nlemma a: p", "should start like", 2),
            ("theory t: T\naxiom a p", "should start like", 2),
            ("theory t: T\n\naxiom a: p and", "ends too early", 3),
            ("theory t: T\naxiom a: p\naxiom a: q", "already something called 'a'", 3),
            ("theory t: T\naxiom a with b: p", "can't be a name", 2),
            ("theory t: T\naxiom a: x = x", "x is free", 2),
            ("theory t: T\ntheorem a: p or not p\n    proof:\naxiom b: p", "there is no proof here", 3),
            ("theory t: T\ntheorem a: p or not p\n    proof: by\n    words", "nothing can come after the proof", 4),
            ("theory t: T\ntheorem a: p or not p\n    proof: by\n        by", "one line after proof:, or several below it", 3),
            ("theory t: T\naxiom z: p\ntheorem a: p\n    proof:\n        # nothing\n        by z, y", "line 6, \"by z, y\": there is nothing called 'y'", 6),
            ("theory t: T\ntheorem a: p or not p\n    proof: by\nunique b: a", "must be like", 4),
            ("theory t: T\nunique b: a", "there is no theorem 'a' before it", 2),
            ("theory t: T\n    constants: 1x", "can't be the name of a constant", None),
            ("theory t: T\n    goes on from: t", "t needs itself", None),
            ("theory t: T\n    goes on from: u\ntheory u: U\ninclude t:", "needs itself", None),
            ("theory u: U\naxiom a: forall x: x = x\ntheory t: T\ninclude u: x+y", "should be like", 4),
            ("theory u: U\naxiom a: forall x: f(x) = x\ntheory t: T\naxiom g: forall x: g(x) != x\ninclude u: f(x) is g(x)", "a must hold in T", 5)]:
        message, where = problem(text)
        assert says in message and where == line, (text, message, where)
    raises(KeyError, FormalLibrary("theory t: T\n    goes on from: u").theory, "t")
    raises(TypeError, FormalLibrary, 3)
    L = FormalLibrary("theory t: T\naxiom z: p\ntheorem a: q\n    proof: by z\ntheorem b: p or q\n    proof: by z")
    for _ in range(2):                                # the error comes each time, and doesn't skip the proof
        raises(LibraryError, L.theory, "t")
    raises(LibraryError, L.check)
    assert L["t", "z"].theorem.kind == "axiom"        # what is before it still works


def test_drawing():
    g = formal_library().graph()
    assert set(g.predecessors("rings")) == {"commutative groups"} and set(g.predecessors("ordered fields")) == {"fields", "total orders"}
    if "--python" not in sys.argv:                    # plots need the C++ core
        Plot().draw(g)


# ----- theorems with other signs -----

def group():
    G = Theory.groups()
    G.prove("right inverse", "forall x: x*inv(x) = e")
    G.prove("cancel", "forall a, b, c: a*b = a*c -> b = c")
    G.prove("homomorphism", "(forall x, y: f(x*y) = f(x)*f(y)) -> f(e)*f(e) = f(e)", "by left identity")
    G.define("commute", "commute(x, y) <-> x*y = y*x")
    G.prove("commute turned", "forall x, y: commute(x, y) -> commute(y, x)", "by commute")
    return G


def test_include():
    G, R = group(), Theory.rings()
    signs = {"x*y": "x + y", "e": "0", "inv(x)": "-x", "commute(a, b)": "plus_commute(b, a)"}
    new = R.include(G, signs, "{} for +")
    assert "cancel for +" in new and "right inverse for +" not in new         # it is an axiom of rings
    assert str(R["cancel for +"].statement) == "forall a, b, c: a + b = a + c -> b = c"
    assert str(R["homomorphism for +"].statement) == "(forall x, y: f(x + y) = f(x) + f(y)) -> f(0) + f(0) = f(0)"
    assert set(R["cancel for +"].rests_on) <= set(R.axioms) and all(R[name].check() for name in R)
    assert R.include(G, signs, "{} for +") == []                              # everything is there
    again = pickle.loads(pickle.dumps(R))
    assert [*again] == [*R] and again["cancel for +"].check()
    assert R.prove("t", "forall x, y: plus_commute(x, y)", "by commute for +, add commutative").is_proven
    assert R.prove("minus", "forall x: x + -x = 0 + 0", "by add negative, add zero").is_proven


def test_include_with_the_order_turned():
    """x <= y becomes y <= x, so everything about least things is about largest ones."""
    T = Theory.orders()
    T.define("least", "least(m) <-> (forall x: m <= x)")
    T.prove("one least", "forall m, n: least(m) and least(n) -> m = n", "by least, antisymmetric")
    U = T.extend("Both ways")
    U.include(T, {"x <= y": "y <= x", "least(x)": "largest(x)"}, "{} from above")
    assert U["one least from above"].is_proven
    assert U.prove("t", "forall m, x: largest(m) -> x <= m", "by least from above").is_proven


def test_variables_that_mean_something():
    """A variable of the old theory can be a constant in the new one."""
    A = Theory("A", {"a": "forall x: f(x, i) = x"}, constants="i")
    A.prove("t", "forall zero, x: f(f(x, i), i) = x and zero = zero")
    B = Theory("B", {"b": "forall x: x + zero = x"}, constants="zero")
    B.include(A, {"f(x, y)": "x + y", "i": "zero"})
    assert str(B["t"].statement) == "forall zero_, x: x + zero + zero = x and zero_ = zero_"
    assert B["t"].check() and B["t"].rests_on == ("b",)


def test_include_mistakes():
    G, R = group(), Theory.rings()
    signs = {"x*y": "x + y", "e": "0", "inv(x)": "-x"}
    before = [*R]
    for wrong in ({"x*y": "x + y"}, {"x*y": "x*y", "e": "1", "inv(x)": "-x"}, {**signs, "x/y": "x"}, {**signs, "x*y": "x + k"}, {**signs, "x*x": "x + x"},
                  {**signs, "commute(x, y)": "x = y"}, {**signs, "x*y": "x + "}):
        raises(ValueError, R.include, G, wrong, "{} b")
        assert [*R] == before
    raises(ValueError, R.include, G, signs, "no place for the name")
    raises(TypeError, R.include, G, "x*y")
    raises(ValueError, R.include, Theory.peano(), {})
    assert "commute" not in R and R.include(G, signs, "{} b")                 # and nothing is left of the attempts


def test_what_is_assumed_stays_behind():
    G = group()
    G.assume("squares", "forall x: x*x = e")
    G.prove("rests on it", "forall x: (x*x)*x = x", "by squares, left identity")
    R = Theory.rings()
    new = R.include(G, {"x*y": "x + y", "e": "0", "inv(x)": "-x"}, "{} b")
    assert "cancel b" in new and "squares b" not in R and "rests on it b" not in R


def test_unique_with_other_signs():
    G = group()
    G.prove("division", "forall a, b: exists! x: a*x = b", "by associative, left identity, left inverse, right inverse")
    G.define_unique("under", "division")
    R = Theory.rings()
    R.include(G, {"x*y": "x + y", "e": "0", "inv(x)": "-x", "under(x, y)": "minus(x, y)"}, "{} b")
    assert str(R["minus"].statement) == "forall a, b: a + minus(a, b) = b" and R["minus"].is_proven


def test_examples_of_methods():
    method_examples(FormalLibrary, LibraryEntry)


if __name__ == "__main__":
    run(globals())
