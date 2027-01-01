"""Programs with types, System F and F-omega, and dependent type theory.

Run it with: python tests/test_type_theory.py
"""

import copy
import math
import pickle
from random import Random

from checks import method_examples, raises, run
from ashmath import LambdaTerm, SystemFTerm, TypedProgram, TypeTheory, TypingError

PLUS_COMMUTATIVE = (
    ("plus_zero", r"\n. Nat.rec (\k. k + 0 = k) refl (\k h. congruent succ h) n", "(n : Nat) -> n + 0 = n"),
    ("plus_succ", r"\m n. Nat.rec (\k. k + succ n = succ (k + n)) refl (\k h. congruent succ h) m",
     "(m n : Nat) -> m + succ n = succ (m + n)"),
    ("plus_commutative", r"""\m n. Nat.rec (\k. k + n = n + k) (symmetric (plus_zero n))
        (\k h. transitive (congruent succ h) (symmetric (plus_succ n k))) m""", "(m n : Nat) -> m + n = n + m"))


def test_programs():
    for text, kind, value in (
            (r"\x. x", "a -> a", r"\x. x"), (r"\x y. x", "a -> b -> a", r"\x y. x"), ("1 + 2 * 3 - 4", "Int", 3), ("10 - 3 - 2", "Int", 5),
            ("-7 / 2", "Int", -4), ("not true or 1 < 2 and 2 == 2", "Bool", True), ("(1, true, [])", "Int * Bool * List a", (1, (True, []))),
            (r"let id = \x. x in (id 3, id true)", "Int * Bool", (3, True)), ("1 :: 2 :: [3]", "List Int", [1, 2, 3]),
            (r"\x. let y = x in (y, y)", "a -> a * a", r"\x. let y = x in (y, y)"), ("[(1, 2)] == [(1, 2)]", "Bool", True),
            ("let rec even n = if n == 0 then true else not (even (n - 1)) in [even 10, even 7]", "List Bool", [True, False]),
            (r"\f. f (\x. x + 1) [2]", "((Int -> Int) -> List Int -> a) -> a", r"\f. f (\x. x + 1) [2]"),
            ("if is_empty [] then first (1, 2) else head [3]", "Int", 1), ("false and 1 / 0 == 1", "Bool", False)):
        p = TypedProgram(text)
        assert (p.type(), p.value()) == (kind, value), (text, p.type(), p.value())
    deep = TypedProgram("let rec product n = if n == 0 then 1 else n * product (n - 1) in product 3000")
    assert deep.value() == math.factorial(3000)                     # deeper than Python's own limit
    sort = TypedProgram(r"""
        let rec keep test some = if is_empty some then [] else
            if test (head some) then head some :: keep test (tail some) else keep test (tail some) in
        let rec join a b = if is_empty a then b else head a :: join (tail a) b in
        let rec sort some = if is_empty some then [] else let x = head some in
            join (sort (keep (\y. y < x) (tail some))) (x :: sort (keep (\y. y >= x) (tail some))) in
        (sort, sort [5, 3, 8, 1, 3])""")
    assert sort.type() == "(List Int -> List Int) * List Int" and sort.value()[1] == [1, 3, 3, 5, 8]
    for wrong in (r"\x. x x", "1 + true", "3 4", "[1, true]", "if 1 then 2 else 3", r"(\id. (id 3, id true)) (\x. x)", "unknown",
                  r"let rec f x = f in f", "first [1]"):
        raises(TypingError, TypedProgram(wrong).type)
        raises(TypingError, TypedProgram(wrong).value)
    for wrong in ("", "(", "let x = 1 in", "1 2 +", "let rec x = 1 in x", "()", "[1, 2"):
        raises(TypingError, TypedProgram, wrong)
    for text in ("head []", "1 / 0", "let rec f x = f x in f 1", r"(\x. x) == (\x. x)"):
        raises(ValueError, TypedProgram(text).value, 10_000)


def test_against_lambda_terms():
    """The same types as LambdaTerm.type, for random terms, and the same terms are accepted with annotated types."""
    def some_term(depth, names):
        r = random.random()
        if names and (not depth or r < 0.3):
            return random.choice(names)
        if not names or r < 0.6:
            name = f"x{len(names)}"
            return f"(\\{name}. {some_term(max(depth - 1, 0), names + [name])})"
        return f"({some_term(depth - 1, names)} {some_term(depth - 1, names)})"
    random, T, typed = Random(1), TypeTheory(), 0
    for _ in range(400):
        text = some_term(5, [])
        kind = LambdaTerm(text).type()
        try:
            found = TypedProgram(text).type()
        except TypingError:
            found = None
        assert found == kind, text
        if kind:
            typed += 1
            names = sorted(set(kind) & set("abcdefghijklmnop"))
            whole = f"({' '.join(names)} : Type) -> {kind}"
            assert T.check(f"\\{' '.join(names)}. {text}", whole), (text, whole)
            normal = str(LambdaTerm(text).normal_form()).replace("λ", "\\")
            assert T.check(f"\\{' '.join(names)}. {normal}", whole), (text, normal)
    assert typed > 100


def test_type_theory():
    T = TypeTheory()
    for term, kind in ((r"\(A : Type) (x : A). x", "(A : Type) -> A -> A"), ("Type", "Type 1"), ("Nat -> Type 3", "Type 4"),
                       ("cons 1 (cons 2 nil)", "List Nat"), ("add 1 (add 2 empty)", "Vector Nat 2"), ("refl {Nat} {3}", "3 = 3"),
                       ("(x : Nat) * (x = 2)", "Type"), ("Nat * Bool + Unit", "Type"), ("Type * Nat", "Type 1"), ("Nat = Bool", "Type 1"),
                       ("List^1", "Type 1 -> Type 1"), (r"\(f : Nat -> Nat). f 0", "(Nat -> Nat) -> Nat"), ("(refl : 2 + 2 = 4)", "2 + 2 = 4"),
                       ("plus 2", "Nat -> Nat"), (r"\(n : Nat) (e : n = 0). e", "(n : Nat) -> n = 0 -> n = 0")):
        assert T.type(term) == kind, (term, T.type(term))
        T._type_term(kind)                                          # it can be read again
    for wrong in (r"\x. x", r"\(A : Type) (x : A). x x", "succ Nat", "succ 1 2", "(Type : Type)", "nothing", "succ Nat.rec", "3 = true", "first 3",
                  r"(\x. x : Nat)", "(refl : 2 + 2 = 5)", "Nat.rec (\\_. Nat) 0 (\\_ _. true) 3", "(x : 3) -> Nat", "f (", "Vector Nat Nat"):
        raises(TypingError, T.type, wrong)
    assert T.normal_form("2 + 3 * 4") == "14" and T.normal_form("if true 1 2") == "1" and T.normal_form("second (pair 1 2)") == "2"
    assert T.check("refl", "120 * 50 = 6000") and not T.check("refl", "120 * 50 = 6001")
    assert T.is_equal(r"\(n : Nat). succ n", "succ") and T.is_equal("2 + 2", "4") and not T.is_equal("2", "3")
    assert T.normal_form(r"\(n : Nat). 2 + n") == r"\n. succ (succ n)" and T.definition("times").startswith(r"\m n. Nat.rec")
    for name, term, kind in PLUS_COMMUTATIVE:
        T.define(name, term, kind)
        assert name in T and T.type(name) == kind and T.rests_on(name) == []
    assert T.type("plus_commutative 2") == "(n : Nat) -> 2 + n = n + 2"
    assert T.normal_form("plus_commutative 2 3") == "refl"
    raises(TypingError, T.define, "plus_zero", "1")                 # the name is taken
    raises(TypingError, T.define, "wrong", r"\m n. refl", "(m n : Nat) -> m + n = n + m")
    assert "wrong" not in T and "plus_zero" not in TypeTheory()
    assert pickle.loads(pickle.dumps(T)).type("plus_zero 1") == copy.deepcopy(T).type("plus_zero 1") == "1 + 0 = 1"
    one = T.copy()
    one.define("three", "3")
    assert "three" in one and "three" not in T


def test_logic():
    T = TypeTheory()
    # 0 isn't 1, the axiom of choice for functions, and the opposite of a pair of things that can't both be.
    T.define("zero_is_not_one", r"\e. transport (\n. Nat.rec (\_. Type) Unit (\_ _. Empty) n) e star", "0 = 1 -> Empty")
    T.define("choice", r"\f. pair (\x. first (f x)) (\x. second (f x))",
             "{A B : Type} {R : A -> B -> Type} -> ((x : A) -> (y : B) * R x y) -> (g : A -> B) * ((x : A) -> R x (g x))")
    T.define("succ_is_one_to_one", r"\m n e. congruent (\k. Nat.rec (\_. Nat) 0 (\j _. j) k) e", "(m n : Nat) -> succ m = succ n -> m = n")
    assert not T.check(r"\A. absurd", "(A : Type) -> Unit -> A")
    T.assume("excluded_middle", "(A : Type) -> A + (A -> Empty)")
    T.define("not_not", r"\A f. case (excluded_middle A) (\a. a) (\g. absurd (f g))", "(A : Type) -> ((A -> Empty) -> Empty) -> A")
    T.define("later", "not_not Nat", "((Nat -> Empty) -> Empty) -> Nat")
    assert T.rests_on("later") == ["excluded_middle"] and T.rests_on("choice") == []
    raises(ValueError, T.rests_on, "unknown")


def test_data():
    T = TypeTheory()
    T.data("""
        Tree (A : Type)
          leaf : Tree A
          node : Tree A -> A -> Tree A -> Tree A""")
    T.define("mirror", r"\t. Tree.rec (\_. Tree _) leaf (\l x r m n. node n x m) t", "{A : Type} -> Tree A -> Tree A")
    T.define("mirror_twice", r"""\{A} t. Tree.rec (\t. mirror (mirror t) = t) refl (\l x r m n.
        transitive (congruent (\s. node s x (mirror (mirror r))) m) (congruent (\s. node l x s) n)) t""",
             "{A : Type} (t : Tree A) -> mirror (mirror t) = t")
    assert T.normal_form("mirror (node (node leaf 1 leaf) 2 leaf)") == "node leaf 2 (node leaf 1 leaf)"
    # The head of a Vector that can't be empty needs no case for the empty one.
    T.define("top", r"\{A n} v. Vector.rec (\m _. Nat.rec (\_. Type) Unit (\_ _. A) m) star (\x _ _. x) v",
             "{A : Type} {n : Nat} -> Vector A (succ n) -> A")
    assert T.normal_form("top (add 5 empty)") == "5"
    raises(TypingError, T.type, "top (empty {Nat})")
    # A type where a constructor has a function: trees with a branch for each number.
    T.data("Wide\n  end : Wide\n  branches : (Nat -> Wide) -> Wide")
    T.define("first_depth", r"\t. Wide.rec (\_. Nat) 0 (\f h. succ (h 0)) t", "Wide -> Nat")
    assert T.normal_form(r"first_depth (branches (\n. branches (\m. end)))") == "2"
    T.data("Even : Nat -> Type\n even_zero : Even 0\n even_next : {n : Nat} -> Even n -> Even (succ (succ n))")
    assert T.check("even_next (even_next even_zero)", "Even 4") and not T.check("even_next even_zero", "Even 3")
    T.data("Color\n red, green, blue : Color")
    assert T.normal_form("Color.rec (\\_. Nat) 1 2 3 green") == "2"
    before = T.names
    for wrong in ("Bad\n bad : (Bad -> Empty) -> Bad",                              # with this one everything could be proven
                  "Bad\n bad : ((Bad -> Empty) -> Empty) -> Bad", "Bad\n bad : List Bad -> Bad", "Bad\n bad : Type -> Bad",
                  "Bad : Nat\n bad : Bad", "Bad\n bad : Nat", "Bad (A : Type)\n bad : Bad Nat", "Nat\n one : Nat", "Bad\n zero : Bad",
                  "Bad\n bad : Bad\n bad : Bad", "Bad : Nat -> Type\n bad : (Bad 0 -> Bad 0) -> Bad 0", "", "Bad\n bad Bad"):
        raises(TypingError, T.data, wrong)
        assert T.names == before, wrong
    T.data("Large : Type 1\n large : Type -> Large")


def test_rec_types():
    """The types that every T.rec gets can be read, and are types."""
    T = TypeTheory()
    for name in T.names:
        T._type_term(T.type(name) if name not in ("pair", "Pair.rec") else "Type")
    assert T.type("Nat.rec") == "(P : Nat -> Type) -> P 0 -> ((x : Nat) -> P x -> P (succ x)) -> (x : Nat) -> P x"


def test_examples_of_methods():
    method_examples(TypedProgram, TypeTheory)


def test_system_f():
    f = SystemFTerm
    nat = "forall A. (A -> A) -> A -> A"
    two, three = (f(rf"/\A. \(s : A -> A) (z : A). {'s (' * n}z{')' * n}") for n in (2, 3))
    plus = f(rf"\(m n : {nat}). /\A. \(s : A -> A) (z : A). m [A] s (n [A] s z)")
    times = f(rf"\(m n : {nat}). /\A. \(s : A -> A). m [A] (n [A] s)")
    power = f(rf"\(m n : {nat}). /\A. n [A -> A] (m [A])")
    assert two.has_type(nat) and plus.type() == f"({nat}) -> ({nat}) -> {nat}" and power.has_type(plus.type())
    for op, right in (("plus", 5), ("times", 6), ("power", 8)):
        term = f(f"{op} two three", plus=plus, times=times, power=power, two=two, three=three)
        assert term.to_int() == right and term.system() == "System F" and term.erase().normal_form().to_int() == right
    # Every step keeps the type, and the term without types goes along.
    random, seen, used = Random(3), {}, 0
    kinds = ["A0", "A0 -> A0", "forall X. X -> X", "(forall X. X -> X) -> A0"]

    def program(size, names, places):
        if size <= 0 or random.random() < 0.15:
            return random.choice(names) if names else "TRUE"
        kind = random.choice(["lam", "app", "app", "all", "at"])
        if kind == "lam":
            x = f"x{len(names)}"
            return rf"(\({x} : {random.choice(kinds + places)}). {program(size - 1, names + [x], places)})"
        if kind == "all":
            A = f"A{len(places)}"
            return rf"(/\{A}. {program(size - 1, names, places + [A])})"
        if kind == "at":
            return f"({program(size - 1, names, places)} [{random.choice(kinds + places)}])"
        return f"({program(size//2, names, places)} {program(size//2, names, places)})"
    for _ in range(6000):
        text = r"/\A0. " + program(5, [], ["A0"])
        term = f(text)
        assert f(str(term)) == term, text
        try:
            kind = term.type()
        except TypingError:
            continue
        seen[term.system()] = seen.get(term.system(), 0) + 1
        steps = term.steps(100)
        assert steps[-1] == term.normal_form() and steps[-1].step() == steps[-1]
        for later in steps:
            assert later.has_type(kind), (text, later)
        used += len(steps) > 1
        assert steps[-1].erase().normal_form() == term.erase().normal_form()
    assert seen["System F"] > 50 and used > 50, (seen, used)
    # Functions from types to types need F-omega.
    higher = f(r"/\a. /\F : * -> *. \(x : F a). x")
    assert higher.system() == "F-omega" and higher.has_type("forall a. forall F : * -> *. F a -> F a")
    assert f(r"/\a. (/\F : * -> *. \(x : F a). x) [\B : *. B -> B]").has_type("forall a. (a -> a) -> a -> a")
    assert f.kind(r"\F : * -> *. \A : *. F (F A)") == "(* -> *) -> * -> *"
    for wrong in (r"/\a. \(x : a). x x", r"/\a. (\(x : a). x) (\(y : a). y)", r"/\A. \(x : A). x [A]", r"/\a. \(x : a a). x"):
        raises(TypingError, f(wrong).type)
    for wrong in ("", r"\x", "(x", r"\(x : ). x", "x [a"):
        raises(TypingError, f, wrong)
    assert pickle.loads(pickle.dumps(plus)) == copy.deepcopy(plus) == plus
    method_examples(SystemFTerm)


if __name__ == "__main__":
    run(globals())
