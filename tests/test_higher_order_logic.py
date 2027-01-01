"""Higher-order logic: terms, unification, proofs and the small file that checks them, and small worlds.

Run it with: python tests/test_higher_order_logic.py
"""

import copy
import pickle
from random import Random

from checks import method_examples, raises, run
from ashmath import higher_order_unify, HigherOrderLogic, HigherOrderTerm, Proposition, TypingError
from ashmath.higher_order_logic.checker import _not, check, WrongProof
from ashmath.higher_order_logic.theory import ProofError

MONOTONE = "(forall A B : i -> o. (forall x. A x -> B x) -> forall x. F A x -> F B x)"
TRUE = f"""exists x : o. x
(forall P : i -> o. P a -> P b) -> b = a
a = b and b = c -> a = c
(forall x. f x = g x) -> f = g
f = g -> f a = g a
forall P Q : o. (P <-> Q) -> P = Q
(\\x. P x and Q x) = (\\x. Q x and P x)
exists S : i -> o. forall x. x in S <-> x in T and not x in U
exists f : (i -> i) -> (i -> i) -> i -> i. forall g h x. f g h x = g (h x)
not exists f : i -> i -> o. forall S. exists x. f x = S
(exists x. forall y. R x y) -> forall y. exists x. R x y
(forall x. P x or Q) <-> (forall x. P x) or Q
exists x. P x -> forall y. P y
(forall x. f (f x) = x) -> forall x y. f x = f y -> x = y
(forall x. g (f x) = x) -> forall y z. f y = f z -> y = z""".split("\n")
FALSE = """forall P : i -> o. exists x. P x
(forall x. exists y. R x y) -> exists y. forall x. R x y
f a = f b -> a = b
exists x. forall y. x = y
(exists x. P x) and (exists x. Q x) -> exists x. P x and Q x
exists f : i -> o. forall S : i -> o. f = S
P a -> P b
(forall x y. R x y -> R y x) -> R a a""".split("\n")


def test_terms():
    term = HigherOrderTerm
    for text in TRUE + FALSE:
        t = term(text)
        assert term(str(t), t.names()) == t and term(t.symbols(), t.names()) == t, text
        assert t.type() == "o" and hash(t) == hash(term(text)) and t.normal_form().is_equivalent(t)
        assert pickle.loads(pickle.dumps(t)) == copy.deepcopy(t) == t
    assert term(r"\x. f x") == term(r"\y. f y") != term("f") and term(r"\x. f x").is_equivalent("f")
    # What is put in must not be caught by a name that is bound.
    assert term("exists x. R x y").replace(y="f x") == term("exists z. R z (f x)")
    assert str(term(r"(\x y. R x y) y", {"R": "i -> i -> o"}).normal_form()) == "R y"
    assert term(r"(\n : (i -> i) -> i -> i. \f x. n f (n f x)) (\f x. f (f x))").normal_form() == term(r"\f x. f (f (f (f x)))")
    assert term("P", {"P": "(i -> o) -> o"}).names() == {"P": "(i -> o) -> o"}
    for wrong in ("P P", "f x and", "forall . P", "(x", "x = (y and z) -> x y", "not (f x) = x x", ""):
        raises(TypingError, term, wrong)
    raises(TypingError, term("f x").replace, x="y = z")


def test_unify():
    found = higher_order_unify("?F a", "g a a", {"?F": "i -> i"})
    assert {str(one["?F"]) for one in found} == {rf"\x : i. g {x} {y}" for x in "ax" for y in "ax"}
    assert higher_order_unify(r"\x y. ?F y x", r"\x y. h x (k y)")[0]["?F"] == HigherOrderTerm(r"\x y. h y (k x)")
    assert higher_order_unify(r"\x y. ?F x", r"\x y. h x y") == [] and higher_order_unify("?x", "f ?x") == [] and higher_order_unify("a", "b") == []
    assert higher_order_unify("?F (f a)", "f (?F a)", {"?F": "i -> i"}, most=4)[:1] and not higher_order_unify(r"f ?x", r"g ?x")
    found = higher_order_unify(r"\v. ?F v", r"\v. ?F (f v)", {"?F": "i -> i"})
    assert [str(one["?F"]) for one in found] == [r"\x : i. ?1"]
    found = higher_order_unify(r"\h. ?F h", r"\h. h (?F (\x. a))", {"?F": "(i -> i) -> i"})    # it is in itself, but not without end
    assert r"\x : i -> i. x a" in [str(one["?F"]) for one in found]
    random, several, none = Random(5), 0, 0

    def text(size, names, unknown):
        if size <= 0 or random.random() < 0.2:
            return random.choice(["a", "b"] + names + ["?x"]*unknown)
        kind = random.choice(["f", "g"] + ["?F"]*unknown)
        inside = (text(size - 1, names, unknown) for _ in range(2 if kind == "g" else 1))
        return f"({kind} {' '.join(inside)})"
    types = {"?F": "i -> i", "f": "i -> i", "g": "i -> i -> i", "?x": "i"}
    for _ in range(250):
        s, t = (rf"\u v. {text(3, ['u', 'v'], unknown)}" for unknown in (True, random.random() < 0.5))
        found = higher_order_unify(s, t, types, most=4, depth=5)
        for one in found or ():
            new = {name.replace("?", "X"): term for name, term in one.items()}
            sides = []
            for side in (s, t):
                # An answer is put in by hand: (\XF Xx. side) F x
                side = rf"(\XF : i -> i. \Xx : i. {side.replace('?', 'X')})"
                given = " ".join("(" + str(new.get(name, one_type)).replace("?", "Y") + ")" for name, one_type in (("XF", "f"), ("Xx", "a")))
                sides.append(HigherOrderTerm(f"{side} {given}", {"f": "i -> i", "g": "i -> i -> i"}).normal_form())
            assert sides[0] == sides[1], (s, t, one)
        several += bool(found)
        none += found == []
        if found == []:                                    # then no small terms work
            for F in (r"\x. x", r"\x. a", r"\x. f x", r"\x. g x x", r"\x. b"):
                for x in ("a", "b", "f a", "g a b"):
                    one, two = (HigherOrderTerm(rf"(\XF : i -> i. \Xx : i. {side.replace('?', 'X')}) ({F}) ({x})",
                                                {"f": "i -> i", "g": "i -> i -> i"}).normal_form() for side in (s, t))
                    assert one != two, (s, t, F, x)
    assert several > 20 and none > 40, (several, none)


def test_found_proofs():
    logic = HigherOrderLogic()
    for text in TRUE:
        theorem = logic.prove(text.replace(",", ";"), text)
        assert theorem.check() and theorem.rests_on == () and theorem.steps() and theorem.statement == HigherOrderTerm(text)
    assert len(logic) == len(TRUE)
    for text in FALSE:
        assert logic.counterexample(text) and logic.follows(text, effort=300) is None, text
        # No proof of something else shows it.
        for name in list(logic)[:8]:
            raises(WrongProof, check, [_not(logic._read(text)[1])], logic[name]._proof, lambda name: logic[name]._known)
    raises(ProofError, logic.prove, "wrong", FALSE[0], effort=300)
    assert "wrong" not in logic
    raises(ValueError, logic.prove, "a, b", TRUE[0])


def test_random_statements():
    """What is proven is true in all small worlds, and for statements without "for all" it is what truth tables say."""
    random, proven, refuted = Random(6), 0, 0

    def plain(size):
        if size <= 0:
            return random.choice("pqr")
        kind = random.choice(["not", "and", "or", "->", "<->"])
        return f"(not {plain(size - 1)})" if kind == "not" else f"({plain(size - 1)} {kind} {plain(size - 1)})"

    def full(size, things, sets):
        kind = random.choice(["not", "and", "or", "->", "x", "x", "P"]) if size > 0 else "is"
        if kind == "is":
            a, b = random.choice(things), random.choice(things)
            return random.choice([f"{random.choice(sets)} {a}", f"{random.choice(sets)} {a}", f"{a} = {b}", f"{random.choice(sets)} = {random.choice(sets)}"])
        if kind in ("x", "P"):
            new = f"{kind}{size}"
            inside = full(size - 1, things + [new], sets) if kind == "x" else full(size - 1, things, sets + [new])
            return f"({random.choice(['forall', 'exists'])} {new}{' : i -> o' * (kind == 'P')}. {inside})"
        return f"(not {full(size - 1, things, sets)})" if kind == "not" else f"({full(size - 1, things, sets)} {kind} {full(size - 1, things, sets)})"
    logic = HigherOrderLogic()
    for _ in range(150):
        text = plain(3)
        right = Proposition(text).is_tautology()
        types = {name: "o" for name in "pqr"}
        assert (logic.counterexample(HigherOrderTerm(text, types), 1) is None) == right
        assert logic.follows(HigherOrderTerm(text, types), effort=3000) == (True if right else None), text
    for k in range(250):
        text = full(3, ["a", "b"], ["S", "T"])
        types = {"a": "i", "b": "i", "S": "i -> o", "T": "i -> o"}
        statement = HigherOrderTerm(text, types)
        wrong = logic.counterexample(statement)
        try:
            theorem = logic.prove(str(k), statement, effort=300)
        except ProofError:
            refuted += wrong is not None
            continue
        assert wrong is None and theorem.check(), text
        proven += 1
    assert proven > 40 and refuted > 40, (proven, refuted)


def test_whole_numbers():
    N = HigherOrderLogic.peano()
    assert N.prove("zero plus", "forall n. plus zero n = n").rests_on == ("add zero", "add next", "induction")
    N.prove("next plus", "forall m n. plus (succ m) n = succ (plus m n)")
    theorem = N.prove("plus commutes", "forall m n. plus m n = plus n m", """
        take m
        forall n. plus m n = plus n m by induction, add zero, add next, zero plus, next plus""")
    assert theorem.check() and "zero plus" in theorem.uses and theorem.rests_on == ("add zero", "add next", "induction")
    assert N.prove("no circle", "forall n. succ n != n").check() and N.prove("cases", "forall n. n = zero or exists m. n = succ m").check()
    assert N.define("even", r"\n. exists m. n = plus m m") == "nat -> o"
    assert N.prove("zero is even", "even zero", "use zero").check()
    assert N.constants["plus"] == "nat -> nat -> nat" and "cases" in N and len(N) == 13
    raises(TypingError, N.prove, "wrong", "plus zero = zero")
    raises(ValueError, N.axiom, "cases", "zero = zero")
    raises(ValueError, N.define, "double", r"\n. twice n")
    raises(ValueError, N.define, "plus", r"\n : nat. n")
    raises(KeyError, N.__getitem__, "nothing")
    again = pickle.loads(pickle.dumps(N))
    assert list(again) == list(N) and again["plus commutes"].check()


def test_scripts():
    logic = HigherOrderLogic()
    # Knaster and Tarski: a function on sets that keeps "is a part of" has a set that it doesn't change.
    fixed = logic.prove("fixed set", f"{MONOTONE} -> exists A : i -> o. forall x. F A x <-> A x", f"""
        suppose {MONOTONE}
        obtain M with forall x. M x <-> (forall A : i -> o. (forall y. F A y -> A y) -> A x)
        forall A : i -> o. (forall y. F A y -> A y) -> forall x. M x -> A x
        forall A : i -> o. (forall y. F A y -> A y) -> forall x. F M x -> F A x
        forall x. F M x -> M x
        forall x. F (F M) x -> F M x
        forall x. M x -> F M x
        use M""")
    assert fixed.check() and fixed.rests_on == ()
    opposite = logic.prove("opposite", "(not not P) -> P", "suppose not not P\nsuppose the opposite\nP")
    assert opposite.check() and "not not" in opposite.text
    used = HigherOrderLogic({"f": "i -> i"}, {"back": "forall x. f (f x) = x", "more": "forall x. f x != x"})
    assert used.prove("onto", "forall y. exists x. f x = y", "take y\nuse f y\nby back").rests_on == ("back",)
    for statement, script, line in (("P -> P and Q", "suppose P\nQ", "Q"), ("P -> P", "suppose Q", "suppose Q"), ("exists x. P x", "use", "use"),
                                    ("P -> P", "take x", "take x"), ("P a -> exists x. P x", "suppose P a\nobtain a with P a", "obtain"),
                                    ("P or not P", "by nothing", "nothing")):
        error = raises(ProofError, logic.prove, "wrong", statement, script, effort=300)
        assert error is None or line in str(error), error
    # With axioms that contradict each other, everything follows, and there is no world for them.
    broken = HigherOrderLogic({}, {"one": "forall x y : i. x = y", "two": "exists x y : i. x != y"})
    assert broken.prove("all", "P a").check() and broken.counterexample("P a") is None
    raises(ValueError, logic.counterexample, "exists F : ((i -> i) -> i) -> i. F = F", 4)


def test_examples_of_methods():
    method_examples(HigherOrderTerm, HigherOrderLogic, type(HigherOrderLogic.peano()["not zero"]))


if __name__ == "__main__":
    run(globals())
