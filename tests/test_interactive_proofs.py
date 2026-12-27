"""Proofs that are made one step at a time.

Run it with: python tests/test_interactive_proofs.py
"""

import builtins
import contextlib
import copy
import io
import os
import pickle
import tempfile
from random import Random

from checks import method_examples, raises, run
from ashmath import Goal, InteractiveProof, ProofError, Theory, TypeTheory

ORDER = Theory.orders(total=True)
ORDER.define("less", "x < y <-> x <= y and x != y")

# (theory, statement, steps). Each must be complete at the end, and not before.
IN_THEORIES = (
    ("peano", "forall n: 0 + n = n", "induction n; by add zero; rewrite add next; rewrite h1"),
    ("peano", "forall m, n: s(m) + n = s(m + n)", "induction n; rewrite add zero; rewrite add zero; rewrite add next; rewrite h1; rewrite add next"),
    ("peano", "forall m, n: m <= m + n", "take m, n; rewrite at most; use n"),
    ("peano", "forall n: n = 0 or (exists m: n = s(m))", "induction n; left; right; use n"),
    ("groups", "forall a, b, c: a*b = a*c -> b = c",
     "take a, b, c; suppose; inv(a)*(a*b) = inv(a)*(a*c); rewrite <- associative in h2; rewrite left inverse in h3; "
     "rewrite <- associative in h4; rewrite left inverse in h5; rewrite left identity in h6; rewrite left identity in h7"),
    ("groups", "forall x: x = e -> x*x = x", "take x; suppose as small; rewrite small; by left identity"),
    ("groups", "forall x, y: x = y -> y*y = x*x", "take x, y; suppose; rewrite <- h1"),
    ("order", "forall x, y: not (x < y and y < x)",
     "take x, y; suppose; cases h1; rewrite less in h2; rewrite less in h3; cases h4; cases h5; contradiction by antisymmetric"),
    ("order", "forall x, y: exists z: z <= x and z <= y and (z = x or z = y)",
     "take x, y; cases x <= y or y <= x by total; use x; split; by reflexive; left; use y; split; by reflexive; right"),
    ("order", "forall a, b, c, d: a <= b and b <= c and c <= d -> a <= d",
     "take a, b, c, d; suppose; cases h1; apply transitive with y: b; apply transitive with y: c"),
    ("order", "forall x, y: x <= y and y <= x <-> x = y", "take x, y; split; apply antisymmetric; suppose; rewrite h1; split; by reflexive"),
    ("logic", "not (p and q) <-> not p or not q",
     "split; suppose; cases p; right; suppose; contradiction; left; suppose; suppose; cases h2; cases h1; contradiction; contradiction"),
    ("logic", "exists x: D(x) -> (forall y: D(y))", "cases forall y: D(y); by; by"),
    ("logic", "(a <-> b) -> (b <-> a)", "suppose; cases h1; split"),
    ("logic", "(exists x: P(x) or Q(x)) -> (exists x: P(x)) or (exists y: Q(y))",
     "suppose; cases h1 as z; cases h2; left; use z; right; use z"),
    ("logic", "p -> q -> p", "suppose; suppose"),
    ("logic", "p or not p", "suppose not (p or not p); show not p; suppose; apply h1; left; apply h1; right"),
    ("logic", "forall A, c: (forall x in A: P(x)) and c in A -> P(c)", "take A, c; suppose; cases h1; apply h2"),
    ("zfc", "forall x, y, z: subset(x, y) and subset(y, z) -> subset(x, z)",
     "take x, y, z; suppose; cases h1; rewrite subset; take a; suppose; rewrite subset in h2; rewrite subset in h3; apply h6; apply h5"),
    ("zfc", "not exists V: forall x: x in V",
     "suppose; cases h1; obtain R where forall x: x in R <-> x in V and x not in x by separation with P(x): x not in x; contradiction"),
)
IN_TYPES = (
    ("(n : Nat) -> n + 0 = n", "take n; induction n; rewrite known"),
    ("(m n : Nat) -> m + succ n = succ (m + n)", "take m, n; induction m; rewrite known"),
    ("(m n : Nat) -> m + n = n + m", "take m, n; induction m; rewrite add_zero; rewrite known; rewrite add_next"),
    ("(a b c : Nat) -> (a + b) + c = a + (b + c)", "take a b c; induction a; rewrite known"),
    ("(n : Nat) -> n * 0 = 0", "induction n; rewrite known"),
    ("(A B : Type) -> A * B -> B * A", "take A B; suppose h; cases h as a, b; split; by b; by a"),
    ("(A B : Type) -> A + B -> B + A", "take A, B; suppose A + B as h; cases h; right; by x; left; by x"),
    ("(n : Nat) * (n * n = 9)", "use 3; by refl"),
    ("(n : Nat) * (n * n = 9)", "by pair 3 _; simplify"),
    ("(A : Type) (P Q : A -> Type) -> (x : A) * (P x * Q x) -> (x : A) * P x",
     "take A P Q h; cases h as a, both; use a; cases both as p, q; by p"),
    ("(A : Type) (a b c : A) -> a = b -> b = c -> a = c", "take A a b c h g; rewrite h; by g"),
    ("(A : Type) (a b c : A) -> a = b -> b = c -> a = c", "take A a b c h g; rewrite g in h; by h"),
    ("(A : Type) (a b c : A) -> a = b -> b = c -> a = c", "take A a b c h g; rewrite <- h in g; by g"),
    ("{A : Type} (t : Tree A) -> mirror (mirror t) = t", "take A t; induction t as l, x, r, one, two; rewrite one; rewrite two"),
    ("(n : Nat) -> Even n -> (k : Nat) * (n = k + k)",
     "take n h; induction h; use 0; by refl; cases known as k, e; use succ k; rewrite e; simplify; rewrite add_next"),
    ("Even 4", "apply even_next; apply even_next; by even_zero"),
    ("(A B C : Type) -> (A -> B) -> (B -> C) -> A -> C", "take A B C f g a; show B as b; apply f; by a; apply g; by b"),
    ("(A : Type) -> Empty -> A", "take A h; cases h"),
    ("(A B : Type) -> A -> (A -> Empty) -> B", "take A B a h; contradiction"),
    ("(b : Bool) -> if b b true = true", "induction b"),
    # What is known about n changes with it.
    ("(n : Nat) -> n = 0 -> 0 = n", "take n h; cases n; by symmetric h"),
)


def theories():
    peano, zfc = Theory.peano(), Theory.zfc()
    return {"peano": peano, "groups": Theory.groups(), "order": copy.copy(ORDER), "logic": Theory("Logic"), "zfc": zfc}


def types():
    T = TypeTheory()
    T.data("Tree (A : Type)\n leaf : Tree A\n node : Tree A -> A -> Tree A -> Tree A")
    T.data("Even : Nat -> Type\n even_zero : Even 0\n even_next : {n : Nat} -> Even n -> Even (succ (succ n))")
    T.define("mirror", r"\t. Tree.rec (\_. Tree _) leaf (\l x r m n. node n x m) t", "{A : Type} -> Tree A -> Tree A")
    T.start_proof("add_zero", "(n : Nat) -> n + 0 = n").do("induction n\nrewrite known").finish()
    T.start_proof("add_next", "(m n : Nat) -> m + succ n = succ (m + n)").do("take m n\ninduction m\nrewrite known").finish()
    return T


def test_theories():
    known = theories()
    for k, (name, statement, steps) in enumerate(IN_THEORIES):
        T, title = known[name], f"theorem {k}"
        p = T.start_proof(title, statement)
        for step in steps.split("; "):
            assert not p.is_done, (statement, step)
            p.do(step)
        assert p.is_done and p.goals == (), (statement, p)
        t = p.finish()
        assert t is T[title] and t.is_proven and t.check(), statement
        # What was written is an ordinary proof, which prove reads again.
        assert t.text and copy.copy(T)[title].text == t.text, statement
        assert p.text == t.text, statement                 # the shorter way to write it always worked here


def test_types():
    T = types()
    for k, (statement, steps) in enumerate(IN_TYPES):
        p = T.start_proof(f"theorem_{k}", statement)
        for step in steps.split("; "):
            assert not p.is_done, (statement, step)
            p.do(step)
        assert p.is_done, (statement, p)
        assert p.finish() is None
        assert T.check(f"theorem_{k}", statement), statement
        assert T.rests_on(f"theorem_{k}") == []
    # The programs in proofs run.
    T.start_proof("swap", "(A B : Type) -> A * B -> B * A").do("take A B h\ncases h as a, b\nsplit\nby b\nby a").finish()
    assert T.normal_form("swap Nat Bool (pair 3 true)") == "pair true 3"


def test_goals():
    p = Theory.groups().start_proof("cancel", "forall a, b, c: a*b = a*c -> b = c")
    assert p.goals == (Goal((), (), "∀a, b, c: a*b = a*c → b = c"),) and len({*p.goals, *p.goals}) == 1
    p.do("take a, b, c\nsuppose as same")
    assert p.goals[0].known == (("same", "a*b = a*c"),) and p.goals[0].names == ("a", "b", "c")
    assert str(p.goals[0]) == "a, b, c\nsame: a*b = a*c\n⊢ b = c"
    assert p.text == "take a, b, c\nsuppose a*b = a*c as same\n# left to show: b = c"
    # A chain of equal things goes on over several steps.
    p.do("b = e*b by left identity").do("= (inv(a)*a)*b by left inverse").do("= inv(a)*(a*b) by associative")
    assert (None, "b = inv(a)*(a*b)") in p.goals[0].known
    p.do("= inv(a)*(a*c)\n= (inv(a)*a)*c by associative\n= c by left inverse, left identity")
    assert p.is_done and p.finish().is_proven
    # Goals can be done in any order.
    q = Theory("Logic", {"one": "p", "two": "q", "three": "r"}).start_proof("all", "p and q and r").do("split")
    assert [goal.statement for goal in q.goals] == ["p", "q", "r"]
    assert [goal.statement for goal in q.do("focus 3").goals] == ["r", "p", "q"]
    assert q.do("by three\nfocus 2\nby two\nby one").is_done and q.finish().rests_on == ("one", "two", "three")
    t = TypeTheory().start_proof("t", "(A B : Type) -> A -> B -> A * B").do("take A B a b\nsplit")
    assert t.goals[1].known == (("A", "Type"), ("B", "Type"), ("a", "A"), ("b", "B")) and str(t.goals[1]).endswith("b : B\n⊢ B")
    assert t.text == r"\A B _ _. pair ?1 ?2" and t.do("focus 2\nby b").text == r"\A B _ b. pair ?1 b"


def test_wrong_steps():
    """A step that doesn't work changes nothing, and says why."""
    known = theories()
    for name, statement, start, wrong, why in (
            ("groups", "forall x: x*x = x", "take x", "by associative", "doesn't follow"),
            ("groups", "forall x: x*x = x", "take x", "take y", "for all"),
            ("groups", "forall x: x*x = x", "take x", "apply left identity", "at its end"),
            ("groups", "forall x: x*x = x", "take x", "rewrite left inverse", "no place"),
            ("groups", "forall x: x*x = x", "take x", "rewrite nothing", "there is nothing called"),
            ("groups", "forall x: x*x = x", "take x", "x*y = x", "y is not known"),
            ("groups", "forall x: x*x = x", "take x", "x or not x", "is a thing"),
            ("groups", "forall x: x*x = x", "", "take e", "already the name"),
            ("groups", "forall x: x*x = x", "take x", "split", "split needs"),
            ("groups", "forall x: x*x = x", "take x", "left", "left needs"),
            ("groups", "forall x: x*x = x", "take x", "focus 2", "number of a goal"),
            ("groups", "forall x: x*x = x", "take x", "cases x = e or x*x = x", "isn't clear"),
            ("groups", "forall x: x*x = x", "", "induction x", "no axiom like induction"),
            ("order", "forall x, y: x <= y", "take x, y", "apply transitive", "say what y should be"),
            ("order", "forall x, y: x <= y", "take x, y", "case x <= y", "cases"),
            ("peano", "forall n: n = n + 0", "take n", "induction n", "before"),
            ("logic", "p", "", "p", "be false"),
            ("logic", "p", "", "split p and", ""),
            ("logic", "p", "", "contradiction", "")):
        p = known[name].start_proof("wrong", statement).do(start)
        before = str(p), p.steps
        for step in (wrong, f"show true\n{wrong}"):
            try:
                p.do(step)
            except ProofError as error:
                assert why in str(error), (wrong, error)
            else:
                raise AssertionError(f"{wrong} worked for {statement}")
            assert (str(p), p.steps) == before
        raises(ProofError, p.finish)
    T = types()
    for statement, start, wrong, why in (
            ("(n : Nat) -> n = 0", "take n", "by refl", "has the type"), ("(n : Nat) -> n = 0", "take n", "take m", "isn't a function"),
            ("(n : Nat) -> n = 0", "take n", "rewrite add_zero", "no place"), ("(n : Nat) -> n = 0", "take n", "rewrite n", "isn't a proof of an equation"),
            ("(m n : Nat) -> n = 0", "", "take n n", "already the name"), ("(n : Nat) -> n = 0", "take n", "auto", "found no proof"),
            ("(n : Nat) -> n = 0", "take n", "dance", "isn't a step"), ("(n : Nat) -> n = 0", "take n", "by (", "ends too early"),
            ("Even 1", "", "apply even_next", ""), ("Even 0 -> Empty", "take h", "cases h", "different variables"),
            ("(A : Type) * A", "", "split", "with use"), ("Type", "", "cases Nat", "no constructors")):
        p = T.start_proof("wrong", statement).do(start)
        before = str(p)
        try:
            p.do(wrong)
        except ProofError as error:
            assert why in str(error), (wrong, error)
        else:
            raise AssertionError(f"{wrong} worked for {statement}")
        assert str(p) == before and "wrong" not in T and not any(name.startswith("?") for name in T.names)
    G = Theory.groups()
    raises(ValueError, G.start_proof, "associative", "forall x: x = x")
    raises(ValueError, G.start_proof, "new")
    raises(ValueError, G.start_proof, "new", "x = x")
    raises(ValueError, T.start_proof, "add_zero", "Nat")
    raises(ValueError, T.start_proof, "new", "Nope")
    raises(TypeError, G.start_proof("new", "forall x: x = e").do, 3)


def test_undo():
    p = Theory.peano().start_proof("zero plus", "forall n: 0 + n = n")
    seen = [str(p)]
    for step in ("induction n", "by add zero", "rewrite add next", "rewrite h1"):
        seen.append(str(p.do(step)))
    for text in seen[-2::-1]:
        assert str(p.undo()) == text
    raises(ValueError, p.undo)
    assert str(p.redo(4)) == seen[-1] and p.is_done
    raises(ValueError, p.redo)
    p.undo(2).do("by add next")                            # another way, after which there is nothing to do again
    raises(ValueError, p.redo)
    assert p.is_done and p.steps == ["induction n", "by add zero", "by add next"]


def test_assumed():
    """What was assumed can be proven in steps, and not from itself."""
    T = Theory("Example", {"first": "p", "second": "p -> q"})
    T.assume("big", "q or r")
    small = T.prove("small", "not q -> r", "by big")
    p = T.start_proof("big")
    assert p.statement == "q or r"
    p.do("left\napply second\nby first")
    assert not small.is_proven
    p.finish()
    assert small.is_proven
    T.assume("other", "q")
    raises(ProofError, T.start_proof("other").do("by other").finish)
    assert not T["other"].is_proven


def test_auto():
    N = Theory.peano()
    N.prove("zero plus", "forall n: 0 + n = n")
    N.prove("next plus", "forall m, n: s(m) + n = s(m + n)")
    p = N.start_proof("commutative", "forall m, n: m + n = n + m").do("take m\ninduction n\nauto\nauto")
    assert p.is_done and p.steps[2:] == ["by add zero, zero plus", "by add next, next plus"]
    assert p.finish().is_proven
    raises(ProofError, N.start_proof("wrong", "forall n: n = 0").do("take n").do, "auto 1")
    T = types()
    for statement in ("(A B : Type) -> A * B -> B * A", "(A B C : Type) -> A * (B + C) -> A * B + A * C",
                      "(A B : Type) -> (A + B -> Empty) -> (A -> Empty) * (B -> Empty)",
                      "(A : Type) -> ((A + (A -> Empty)) -> Empty) -> Empty",
                      "(P : Nat -> Type) -> P 0 -> ((n : Nat) -> P n -> P (succ n)) -> P 3", "2 * 3 = 6"):
        T.start_proof("easy", statement).do("auto").finish()
        assert T.rests_on("easy") == []
        T = types()
    assert T.start_proof("next_zero", "(n : Nat) -> 0 + n = n + 0").do("take n\nauto add_zero, symmetric").is_done
    for statement in ("(A : Type) -> A + (A -> Empty)", "(A : Type) -> A", "(A B : Type) -> (A -> B) -> B -> A", "2 * 3 = 7"):
        raises(ProofError, T.start_proof("wrong", statement).do, "auto")


def test_hints():
    """Every hint works, and those that end a goal come first."""
    known, T = theories(), types()
    for p, needed in (
            (known["groups"].start_proof("t", "forall x: e*x = x").do("take x"), "by left identity"),
            (known["order"].start_proof("t", "forall x, y: x < y -> x <= y").do("take x, y\nsuppose"), "rewrite less"),
            (known["peano"].start_proof("t", "forall n: 0 + n = n"), "induction n"),
            (known["logic"].start_proof("t", "p and q -> q and p").do("suppose"), "split"),
            (known["logic"].start_proof("t", "not p -> not p").do("suppose"), None),
            (T.start_proof("t", "(n : Nat) -> n + 0 = n").do("take n"), "rewrite add_zero"),
            (T.start_proof("t", "(A B : Type) -> A * B -> A").do("take A B h"), "cases h")):
        hints, before = p.hint(), str(p)
        assert needed is None and hints == [] or needed in hints or needed == "rewrite less" and hints, (p, hints)
        ends = []
        for hint in hints:
            count = len(p.goals)
            ends.append(len(p.do(hint).goals) < count)
            assert str(p.undo()) == before
        assert ends == sorted(ends, reverse=True)


def test_any_steps():
    """However hints are followed: if nothing is left, the theorem holds."""
    random, known, T, done = Random(5), theories(), types(), 0
    for k in range(40):
        if k % 2:
            _, (name, statement, _) = random.choice(list(enumerate(IN_THEORIES[:-2])))
            theory = known[name]
        else:
            theory, statement = T, random.choice(IN_TYPES)[0]
        p = theory.start_proof(f"any{k}", statement)
        for _ in range(12):
            if p.is_done:
                p.finish()
                done += 1
                break
            ideas = list(p._way.ideas(p._left[0]))[:12]
            random.shuffle(ideas)
            for step in ideas:
                try:
                    p._way.in_a_hurry = True
                    p.do(step)
                    break
                except ProofError:
                    pass
            p.text, str(p)
    assert done > 10, done
    for theory in known.values():
        assert all(theory[name].check() for name in theory.theorems)


def test_saving():
    N, T = Theory.peano(), types()
    p = N.start_proof("zero plus", "forall n: 0 + n = n").do("induction n\nby add zero   # easy")
    q = T.start_proof("t", "(A B : Type) -> A * B -> B * A").do("take A B h\ncases h as a, b\nsplit\nfocus 2")
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "proof.txt")
        for proof, theory in ((p, N), (q, T)):
            proof.save(path)
            again = InteractiveProof.load(theory, path)
            assert str(again) == str(proof) and again.steps == proof.steps and again.name == proof.name
        with open(path, "a", encoding="utf-8") as file:
            file.write("\n# by hand\nby a\nby b\n")
        assert InteractiveProof.load(T, path).is_done
        with open(path, "a", encoding="utf-8") as file:
            file.write("by a\n")
        try:
            InteractiveProof.load(T, path)
        except ProofError as error:
            assert error.line == 7 and "nothing is left" in str(error)
        with open(path, "w", encoding="utf-8") as file:
            file.write("something else")
        raises(ValueError, InteractiveProof.load, T, path)
    for proof in (p, q):
        for new in (copy.copy(proof), copy.deepcopy(proof), pickle.loads(pickle.dumps(proof))):
            assert str(new) == str(proof)
    p.do("by add next").finish()
    assert copy.deepcopy(p).is_done                         # also when it is in the theory already


def test_interact():
    def talk(proof, *lines):
        lines, out, real = iter(lines), io.StringIO(), builtins.input

        def answer(prompt):
            line = next(lines, None)
            if line is None:
                raise EOFError
            return line
        builtins.input = answer
        try:
            with contextlib.redirect_stdout(out):
                result = proof.interact()
        finally:
            builtins.input = real
        return result, out.getvalue()
    N = Theory.peano()
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "proof.txt")
        t, said = talk(N.start_proof("zero plus", "forall n: 0 + n = n"), "help", "", "hint", "induction n", "undo", "redo", "nonsense (",
                       "undo 7", f"save {path}", "text", "by add zero", "by add next")
        assert t is N["zero plus"] and os.path.exists(path)
    for text in ("induction n", "2 goals left", "That doesn't work: ", "saved", "# left to show", "is proven"):
        assert text in said, text
    p = N.start_proof("other", "forall n: n = n + 0")
    assert talk(p, "take n", "quit")[0] is None and p.steps == ["take n"]
    assert talk(p)[0] is None and "other" not in N
    assert "a goal for each constructor" in talk(TypeTheory().start_proof("t", "Nat"), "help", "by 3")[1]


def test_examples_of_methods():
    method_examples(InteractiveProof, Goal)


if __name__ == "__main__":
    run(globals())
