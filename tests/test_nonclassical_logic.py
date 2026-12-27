"""Modal, intuitionistic, many-valued and linear logic, and Kripke models.

Run it with: python tests/test_nonclassical_logic.py
"""

import copy
import pickle
from fractions import Fraction
from functools import lru_cache
from itertools import product
from random import Random

from checks import method_examples, raises, run
from ashmath import (
    IntuitionisticFormula, KripkeModel, LinearSequent, ManyValuedLogic, ModalFormula, Proposition, Structure, TypeTheory)
from ashmath.nonclassical_logic.deciding import _boxes_only, _by_places, _LOGICS
from ashmath.nonclassical_logic.linear import _read


def some_formula(random, depth, names="pq", agents=None, boxes=2):
    """A random formula, with boxes for these agents if there are any."""
    r = random.random()
    if not depth or r < 0.15:
        return random.choice(list(names) * 4 + ["true", "false"])
    if r < 0.45 and agents and boxes:
        return random.choice(["[{}]", "<{}>"]).format(random.choice(agents)) + \
            f"({some_formula(random, depth - 1, names, agents, boxes - 1)})"
    if r < 0.55:
        return f"not ({some_formula(random, depth - 1, names, agents, boxes)})"
    a, b = (some_formula(random, depth - 1, names, agents, boxes) for _ in range(2))
    return f"({a}) {random.choice(['and', 'or', '->', '->', '<->', 'xor'])} ({b})"


def test_modal_random():
    """Each formula is always true, or has a countermodel with the right arrows. Two methods must agree on K, D and T."""
    random = Random(1)
    for agents in ([""], ["a", "b"]):
        for _ in range(150):
            f = ModalFormula(some_formula(random, 4, agents=agents))
            assert ModalFormula(str(f)) == f == ModalFormula(f.symbols())
            valid = {}
            for logic, rules in _LOGICS.items():
                model = f.countermodel(logic)
                valid[logic] = model is None
                if model:
                    assert not model.holds(f, 0), (f, logic)
                    assert all(rules <= set(model.properties(a)) for a in model.agents), (f, logic)
            for logic in "KDT":
                assert (_by_places(("not", _boxes_only(f._tree)), _LOGICS[logic]) is None) == valid[logic], (f, logic)
            for a, b in product(_LOGICS, repeat=2):
                assert not (_LOGICS[a] <= _LOGICS[b] and valid[a]) or valid[b], (f, a, b)


def test_modal_small_models():
    """What fails in some model with at most 3 worlds isn't always true."""
    models = {logic: [] for logic in _LOGICS}
    for n in (1, 2, 3):
        pairs = list(product(range(n), repeat=2))
        for k in range(1 << len(pairs)):
            arrows = [pair for i, pair in enumerate(pairs) if k >> i & 1]
            found = KripkeModel(range(n), arrows)
            rules = set(found.properties())
            for logic, needed in _LOGICS.items():
                if needed <= rules:
                    models[logic].append(found)
    random = Random(2)
    for _ in range(12):
        f = ModalFormula(some_formula(random, 4, names="p", agents=[""]))
        for logic, some in models.items():
            if not all(m.holds_for_any_values(f) for m in some[::7]):
                assert not f.is_valid(logic), (f, logic)


def test_modal_known():
    known = {"[](p -> q) -> ([]p -> []q)": set(_LOGICS), "[]p -> <>p": {"D", "T", "KDB", "B", "D4", "S4", "D5", "KD45", "S5"},
             "[]p -> p": {"T", "B", "S4", "S5"}, "p -> []<>p": {"KB", "KDB", "B", "S5"},
             "[]p -> [][]p": {"K4", "D4", "S4", "GL", "K45", "KD45", "S5"}, "<>p -> []<>p": {"K5", "D5", "K45", "KD45", "S5"},
             "[]([]p -> p) -> []p": {"GL"}, "[]([]p -> p)": {"T", "B", "S4", "K5", "D5", "K45", "KD45", "S5"}, "p -> []p": set(),
             "[]p or []not p": set(), "<>[]p -> []<>p": {"KB", "KDB", "B", "K5", "D5", "K45", "KD45", "S5"}}
    for text, logics in known.items():
        assert set(ModalFormula(text).logics()) == logics, (text, ModalFormula(text).logics())
    # The same rule for the arrows, as a sentence and as a formula.
    for text, rule in (("[]p -> p", "forall x: R(x, x)"), ("[]p -> [][]p", "forall x, y, z: R(x, y) and R(y, z) -> R(x, z)"),
                       ("p -> []<>p", "forall x, y: R(x, y) -> R(y, x)"), ("[]p -> <>p", "forall x: exists y: R(x, y)")):
        for k in range(0, 512, 5):
            arrows = [(a, b) for a in range(3) for b in range(3) if k >> (3*a + b) & 1]
            assert KripkeModel(range(3), arrows).holds_for_any_values(text) == Structure(range(3), R=set(arrows)).holds(rule)
    f = ModalFormula("[a](p -> <b>q)")
    assert f.agents == ("a", "b") and f.depth == 2 and f.variables == ("p", "q")
    assert f.replace(q="[]r") == ModalFormula("[a](p -> <b>[]r)")
    assert ModalFormula("box p -> diamond q") == ModalFormula("□p → ◇q") == ModalFormula("p").box().implies(ModalFormula("q").diamond())
    assert str(ModalFormula("[](p and q) or not <a>p")) == "[](p and q) or not <a>p"
    for wrong in ("[]", "[a", "[]p q", "", "<>"):
        raises(ValueError, ModalFormula, wrong)
    raises(ValueError, f.is_valid, "S9")
    raises(TypeError, bool, f)
    assert pickle.loads(pickle.dumps(f)) == copy.deepcopy(f) == f
    # What holds in a world is the same as the formula in ordinary logic with "for all".
    M = KripkeModel(range(4), [(0, 1), (1, 2), (2, 0), (2, 3)], {"p": [0, 2], "q": [3]})
    for text in ("[]p -> <>q", "[]<>p", "<>(p and []q)", "[]false or p"):
        sentence = ModalFormula(text).first_order()
        S = Structure(range(4), sees=set(M.arrows()), p={0, 2}, q={3})
        assert [w for w in range(4) if S.holds(sentence, x=w)] == M.where(text), text


def test_kripke():
    M = KripkeModel("abcd", [("a", "b"), ("b", "c"), ("a", "d"), ("d", "c")], {"p": "bd", "q": lambda w: w == "c"})
    assert M.is_bisimilar("b", "d") and not M.is_bisimilar("a", "b") and len(M.minimal()) == 3
    assert M.where("<>p") == ["a"] and M.where("[][]q") == list("abcd") and M.properties() == ["ends"]
    for text in ("<><>q", "[]p", "p or []false"):
        assert [w for w in M.where(text) if w in M.minimal().worlds] == M.minimal().where(text)
    assert KripkeModel([0], [(0, 0)]).properties() == ["reflexive", "serial", "symmetric", "transitive", "euclidean"]
    raises(ValueError, KripkeModel, [0], [(0, 1)])
    raises(ValueError, KripkeModel, [], [])
    raises(ValueError, M.holds, "[a]p")
    raises(ValueError, M.holds, IntuitionisticFormula("p"))
    raises(ValueError, M.announce, "p and not p")
    assert M.graph().distance("a", "c") == 2
    # Muddy children: with k muddy foreheads, everyone who has one knows it after k - 1 times "nobody knows".
    names = "abcd"
    worlds = ["".join(w) for w in product("01", repeat=4)]
    children = KripkeModel.knowledge(worlds, {name: lambda w, i=i: w[:i] + w[i + 1:] for i, name in enumerate(names)},
                                     {f"m{name}": lambda w, i=i: w[i] == "1" for i, name in enumerate(names)})
    for name in names:
        assert children.where(f"[{name}]m{name}") == []
    at_least_one = " or ".join(f"m{name}" for name in names)
    assert children.common_knowledge(at_least_one) == []
    told = children.announce(at_least_one)
    assert told.common_knowledge(at_least_one) == list(told.worlds)
    nobody = " and ".join(f"not [{name}]m{name} and not [{name}]not m{name}" for name in names)
    for k in range(1, 5):
        assert all(told.holds(f"[a]m{'a'}", w) == (w.count("1") <= k) for w in told.worlds if w[0] == "1")
        if k < 4:
            told = told.announce(nobody)
            assert all(w.count("1") > k for w in told.worlds)


def test_intuitionistic():
    """A proof that the type theory accepts, or a countermodel."""
    random, T, count = Random(3), TypeTheory(), 0
    for _ in range(300):
        f = IntuitionisticFormula(some_formula(random, 4, names="pqr"))
        proof = f.proof()
        assert (proof is not None) == f.is_valid() == f.to_modal().is_valid("S4"), f
        if proof:
            count += 1
            T.copy().define("theorem", proof, f.as_type())
            assert f.is_classical() and f.countermodel() is None
        else:
            assert not f.countermodel().holds(f, 0), f
    assert count > 20
    for _ in range(100):
        f = IntuitionisticFormula(some_formula(random, 3, names="pq"))
        assert f.negative_translation().is_valid() == f.is_classical() == (~~f).is_valid(), f       # the last one is Glivenko's theorem


def test_intuitionistic_known():
    for text in ("not not (p or not p)", "not not not p -> not p", "not (p or q) <-> not p and not q", "(p -> q) -> (not q -> not p)",
                 "not p or q -> (p -> q)", "not (p <-> not p)", "false -> p", "(p or q -> r) <-> (p -> r) and (q -> r)"):
        assert IntuitionisticFormula(text).is_valid(), text
    for text in ("p or not p", "not not p -> p", "((p -> q) -> p) -> p", "not (p and q) -> not p or not q", "(p -> q) or (q -> p)",
                 "(not q -> not p) -> (p -> q)", "not p or not not p", "(p -> q) -> not p or q"):
        f = IntuitionisticFormula(text)
        assert not f.is_valid() and f.is_classical() and f.proof() is None, text
    # n statements in a circle, each equal to the next. If each of these gives all, then all hold (de Bruijn).
    for n, provable in ((3, True), (5, True), (4, False)):
        all_ = " and ".join(f"p{i}" for i in range(n))
        known = " and ".join(f"((p{i} <-> p{(i + 1) % n}) -> {all_})" for i in range(n))
        assert IntuitionisticFormula(f"{known} -> {all_}").is_valid() == provable, n
    f = IntuitionisticFormula("p") | "q -> r"
    assert f == IntuitionisticFormula("p or (q -> r)") and pickle.loads(pickle.dumps(f)) == f and f.symbols() == "p ∨ (q → r)"
    raises(TypeError, bool, f)


def test_many_valued():
    random = Random(4)
    fuzzy, order = ManyValuedLogic("lukasiewicz"), ManyValuedLogic("godel")
    found = [0, 0]
    for _ in range(120):
        p, s = some_formula(random, 2), some_formula(random, 3)
        case = fuzzy.counterexample(p, s)
        if case is None:
            found[0] += 1
            assert all(ManyValuedLogic("lukasiewicz", n).entails(p, s) for n in (2, 3, 4, 7)), (p, s)
        else:
            assert fuzzy.value(p, case) == 1 > fuzzy.value(s, case), (p, s)
        case = order.counterexample(p, s)
        if case is None:
            found[1] += 1
            assert ManyValuedLogic("godel", 6).entails(p, s), (p, s)
        else:
            assert order.value(p, case) == 1 > order.value(s, case), (p, s)
        ordinary = Proposition(p).entails(s)
        assert ManyValuedLogic("classical").entails(p, s) == ordinary == ManyValuedLogic("lukasiewicz", 2).entails(p, s)
        if IntuitionisticFormula(s).is_valid():
            assert order.is_tautology(s), s
    assert min(found) > 10
    assert fuzzy.is_tautology("((p -> q) -> q) -> ((q -> p) -> p)") and not order.is_tautology("((p -> q) -> q) -> ((q -> p) -> p)")
    assert order.is_tautology("(p -> q) or (q -> p)") and not order.is_tautology("not not p -> p") and fuzzy.is_tautology("not not p -> p")
    assert fuzzy.is_equivalent("p or q", "(p -> q) -> q") and not fuzzy.is_equivalent("p", "p and p or q")
    assert fuzzy.is_satisfiable("p <-> not p") and fuzzy.value("p <-> not p", p=0.5) == 1
    assert not ManyValuedLogic("lukasiewicz", 4).is_satisfiable("p <-> not p")
    kleene, priest, belnap = map(ManyValuedLogic, ("kleene", "priest", "belnap"))
    assert not kleene.is_tautology("p -> p") and priest.is_tautology("p or not p")
    # Kleene's logic has no tautologies without true and false, and those of Priest's are the ordinary ones.
    for _ in range(100):
        s = some_formula(random, 3).replace("true", "p").replace("false", "q")
        assert not kleene.is_tautology(s) and priest.is_tautology(s) == Proposition(s).is_tautology()
    assert not priest.entails(["p", "p -> q"], "q") and kleene.entails(["p", "p -> q"], "q")
    assert belnap.value("p and q", p="B", q="N") == "F" and belnap.value("p or q", p="B", q="N") == "T"
    assert ManyValuedLogic("bochvar").value("p or true", p="U") == "U" and kleene.value("p or true", p="U") == "T"
    assert ManyValuedLogic("Łukasiewicz", 3).values == (1, Fraction(1, 2), 0)
    # Post's cyclic "not"
    post = ManyValuedLogic([0, 1, 2], designated=[2], operations={"not": {0: 1, 1: 2, 2: 0}, "or": max})
    assert post.is_tautology("p or not p or not not p") and not post.is_tautology("p or not p")
    raises(ValueError, post.value, "p and q", p=0, q=0)
    for wrong in (("fuzzy",), ("kleene", 4), ("godel", 1), ([0, 1],)):
        raises(ValueError, ManyValuedLogic, *wrong)
    raises(ValueError, kleene.value, "p", p="B")
    raises(ValueError, fuzzy.value, "p", p=2)
    raises(ValueError, fuzzy.truth_table, "p")
    raises(ValueError, ManyValuedLogic, [0, 1], designated=[1], operations={"not": lambda a: a + 1})
    for logic in (post, kleene, order, ManyValuedLogic("godel", 3)):
        again = pickle.loads(pickle.dumps(logic))
        assert again.values == logic.values and again.is_tautology("p or not p") == logic.is_tautology("p or not p")
    assert len(belnap.truth_table("p and q")) == 16


# ---------------------------------------------------------------------------
# Linear logic, against a search that simply tries every rule at every place
# ---------------------------------------------------------------------------

def plain(tree, side=1):
    """The formula with "not" only at variables, for the right side, or its opposite."""
    op = tree[0]
    if op == "var":
        return tree[1], side
    if op == "~":
        return plain(tree[1], -side)
    if len(tree) == 1:
        return op if side > 0 else {"one": "bottom", "bottom": "one", "top": "zero", "zero": "top"}[op]
    a, b = plain(tree[1], -side if op == "-o" else side), plain(tree[2], side)
    op = "|" if op == "-o" else op
    return (op if side > 0 else {"*": "|", "|": "*", "&": "+", "+": "&"}[op]), a, b


@lru_cache(None)
def follows(things):
    def also(rest, *more):
        return follows(tuple(sorted(rest + more, key=repr)))
    if "top" in things or things == ("one",):
        return True
    if len(things) == 2 and all(len(t) == 2 for t in things) and things[0][0] == things[1][0] and things[0][1] == -things[1][1]:
        return True
    for k, thing in enumerate(things):
        rest = things[:k] + things[k + 1:]
        if thing == "bottom" and also(rest):
            return True
        if len(thing) != 3 or isinstance(thing, str):
            continue
        op, a, b = thing
        if op == "|" and also(rest, a, b) or op == "&" and also(rest, a) and also(rest, b) or op == "+" and (also(rest, a) or also(rest, b)):
            return True
        if op == "*" and any(also(tuple(t for i, t in enumerate(rest) if m >> i & 1), a)
                             and also(tuple(t for i, t in enumerate(rest) if not m >> i & 1), b) for m in range(1 << len(rest))):
            return True
    return False


def some_linear(random, depth):
    r = random.random()
    if not depth or r < 0.15:
        return random.choice(["A", "B"] * 4 + ["1", "0", "top", "bottom"])
    if r < 0.25:
        return f"~({some_linear(random, depth - 1)})"
    return f"({some_linear(random, depth - 1)}) {random.choice(['*', '|', '&', '+', '-o'])} ({some_linear(random, depth - 1)})"


def test_linear():
    random, count = Random(5), {True: 0, False: 0}
    for _ in range(2500):
        text = f"{some_linear(random, 2)} |- {some_linear(random, 2)}"
        if random.random() < 0.4:
            text = f"{some_linear(random, 1)}, {text}"
        S = LinearSequent(text)
        assert LinearSequent(str(S)) == S == LinearSequent(S.symbols())
        left, right = _read(text)
        found = S.is_provable()                            # every proof that is found is checked rule by rule as well
        assert found == follows(tuple(sorted([plain(t, -1) for t in left] + [plain(t) for t in right], key=repr))), text
        assert S.one_sided().is_provable() == found, text
        count[found] += 1
    assert count[True] > 300


def girard(tree):
    """An intuitionistic formula in linear logic, where what is known has a !."""
    op = tree[0]
    if op == "var":
        return tree[1]
    if op in ("true", "false"):
        return "top" if op == "true" else "0"
    parts = [girard(part) for part in tree[1:]]
    if op == "not":
        return f"(!{parts[0]} -o 0)"
    if op == "->":
        return f"(!{parts[0]} -o {parts[1]})"
    return "(" + (" & " if op == "and" else " + ").join(parts if op == "and" else ["!" + p for p in parts]) + ")"


def test_linear_with_exponentials():
    random, count = Random(6), {}
    for _ in range(400):
        text = some_formula(random, 3)
        if "xor" in text or "<->" in text:
            continue
        f = IntuitionisticFormula(text)
        found, valid = LinearSequent(girard(f._tree)).is_provable(uses=4), f.is_valid()
        assert found in (valid, None), text
        count[found, valid] = count.get((found, valid), 0) + 1
    assert count[True, True] > 10 and count[False, False] > 10
    for text, found in (("!A |- A * A", True), ("A |- A * A", False), ("A, B |- A", False), ("A, !B |- A", True), ("!(A & B) |- !A * !B", True),
                        ("!A * !B |- !(A & B)", True), ("!A |- !!A", True), ("A |- !A", False), ("|- ?A | ~A", True),
                        ("!(A -o B), !(B -o A) |- A", False), ("A, !(A -o A * A) |- A * A * A * A", True),
                        ("h * h, h * h, o, !(h * h * h * h * o -o w * w) |- w * w", True), ("a, !(a -o a * a) |- b", None)):
        assert LinearSequent(text).is_provable() == found, text
    proof = LinearSequent("A * B |- B * A").proof()
    assert proof.rule == "* left" and proof.conclusion == "A * B |- B * A" and len(proof) == 4 and proof.parts[0].rule == "* right"
    assert LinearSequent("A |- B").proof() is None
    for wrong in ("A |-- B", "A *", "A, |- B", "(A", "A |- B |- C"):
        raises(ValueError, LinearSequent, wrong)
    raises(ValueError, LinearSequent("A").is_provable, -1)


def test_examples_of_methods():
    method_examples(ModalFormula, KripkeModel, IntuitionisticFormula, ManyValuedLogic, LinearSequent)


if __name__ == "__main__":
    run(globals())
