"""Modal, intuitionistic, many-valued, linear, paraconsistent and relevant logic, and Kripke models.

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
    IntuitionisticFormula, KripkeModel, LinearSequent, ManyValuedLogic, ModalFormula, ParaconsistentLogic, ProofTree, Proposition, RelevantFormula,
    RoutleyMeyerModel, Structure, TypeTheory)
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


SIGNED = "LFI1", "P1", "mbC", "bC", "Ci"                 # they have "@p" for "p is consistent"


def _random_tree(random, depth, signed):
    if depth == 0 or random.random() < 0.15:
        return "var", random.choice("pq")
    op = random.choice(["not", "not", "and", "or", "->"] + ["@"]*signed)
    return (op, *(_random_tree(random, depth - 1, signed) for _ in range(1 if op in ("not", "@") else 2)))


def _as_text(tree):
    if tree[0] == "var":
        return tree[1]
    return f"{tree[0]} ({_as_text(tree[1])})" if len(tree) == 2 else f"({_as_text(tree[1])}) {tree[0]} ({_as_text(tree[2])})"


def _by_table(name, tree, values):
    """The value T, F, B (both) or N (neither) of a formula, from the tables in books."""
    op = tree[0]
    if op == "var":
        return values[tree[1]]
    told = {"T": (1, 0), "B": (1, 1), "N": (0, 0), "F": (0, 1)}
    back = {both: sign for sign, both in told.items()}
    a = _by_table(name, tree[1], values)
    b = _by_table(name, tree[2], values) if len(tree) > 2 else None
    (p, q), (r, s) = told[a], told.get(b, (0, 0))
    if name == "P1" and op != "@":
        return {"not": "T" if a in "BF" else "F", "and": "FT"[p and r], "or": "FT"[p or r], "->": "FT"[not p or r]}[op]
    if op in ("not", "@"):
        return back[q, p] if op == "not" else "F" if a == "B" else "T"
    if op == "and":
        return back[p & r, q | s]
    if op == "or":
        return back[p | r, q & s]
    if name == "LFI1":
        return b if p else "T"
    if name == "RM3" and "FBT".index(a) > "FBT".index(b):
        return "F"
    return back[q | r, p & s]


def _by_rules(name, premises, conclusion):
    """Does it follow in mbC, bC, Ci or C1? Goes through all ways to give 0 or 1 to all parts. None if there are too many."""
    parts, todo = set(), [*premises, conclusion]
    while todo:
        t = todo.pop()
        if t not in parts:
            parts.add(t)
            todo += t[1:] if t[0] != "var" else ()
            if t[0] == "@":
                todo += [("not", t[1])] + [("not", t)]*(name == "Ci")
            if t[0] == "not" and len(t[1]) == 3:
                todo += [("not", a) for a in t[1][1:]]
    parts = sorted(parts, key=lambda t: len(repr(t)))
    free = [t for t in parts if t[0] in ("var", "not", "@")]
    if len(free) > 9:
        return None
    for bits in product((0, 1), repeat=len(free)):
        v = dict(zip(free, bits))
        for t in parts:
            if t not in v:
                a, b = v[t[1]], v[t[2]]
                v[t] = {"and": a & b, "or": a | b, "->": (1 - a) | b}[t[0]]

        def wrong(t):
            a = t[1]
            if t[0] == "@":
                return v[t] and v[a] and v["not", a]
            if t[0] != "not":
                return False
            if name == "Ci" and a[0] == "@" and v[t] and not (v[a[1]] and v["not", a[1]]):
                return True
            if not v[a]:
                return not v[t]
            if name != "mbC" and a[0] == "not" and v[t] and not v[a[1]]:
                return True
            if name == "C1" and len(a) == 3 and v[t]:
                return a[2] == ("not", a[1]) and a[0] == "and" or not any(v[x] and v["not", x] for x in a[1:])
            return False
        if all(v[t] for t in premises) and not v[conclusion] and not any(wrong(t) for t in parts):
            return False
    return True


def test_paraconsistent():
    random, seen = Random(3), {}
    for k in range(150):
        for name in ("LP", "FDE", "RM3", "LFI1", "P1", "mbC", "bC", "Ci", "C1"):
            logic = ParaconsistentLogic(name)
            premises = [_random_tree(random, 3, name in SIGNED) for _ in range(random.randint(0, 2))]
            conclusion = _random_tree(random, 3, name in SIGNED)
            told = list(map(_as_text, premises)), _as_text(conclusion)
            found = logic.entails(*told)
            if name in ("LP", "FDE", "RM3", "LFI1", "P1"):
                signs = "TFBN" if name == "FDE" else "TFB"

                def fails(values):
                    return all(_by_table(name, t, values) in "TB" for t in premises) and _by_table(name, conclusion, values) not in "TB"
                right = not any(fails({"p": a, "q": b}) for a in signs for b in signs)
                if not found:
                    case = logic.counterexample(*told)
                    assert fails({x: case.get(x, "T") for x in "pq"}), (name, told, case)
            else:
                right = _by_rules(name, premises, conclusion)
                if right is None:
                    continue
            assert found == right, (name, told)
            assert (logic.proof(*told) is not None) == found == (logic.counterexample(*told) is None)
            seen[name, found] = seen.get((name, found), 0) + 1
            if name not in SIGNED and k % 3 == 0:          # with all parts as usual it is ordinary logic
                needed = logic.needs_consistent(*told)
                usual = Proposition(" and ".join(f"({p})" for p in told[0]) or "true").implies(told[1]).is_tautology()
                assert (needed is not None) == usual and (needed == []) == found, (name, told, needed)
    assert len(seen) == 18 and min(seen.values()) > 5, seen
    for name in ("LP", "FDE", "RM3", "LFI1", "P1", "mbC", "bC", "Ci", "C1"):
        logic = ParaconsistentLogic(name)
        assert not logic.explodes() and logic.is_satisfiable("p and not p")
        assert not logic.entails(["p", "not p"], "q") and logic.entails(["p", "q"], "p and q") and logic == pickle.loads(pickle.dumps(logic))
        assert logic.entails(["p", "p -> q"], "q") == (name not in ("LP", "FDE"))
        if name in SIGNED:
            assert logic.entails(["@p", "p", "not p"], "q")
    assert ParaconsistentLogic("LP").needs_consistent(["p or q", "not p"], "q") == ["p"]
    assert ParaconsistentLogic("LP").needs_consistent("p", "q") is None
    proof = ParaconsistentLogic("mbC").proof(["p or q", "not p", "@p"], "q")
    assert len(proof) == 11 and len(proof.parts) == 1 and len(str(proof).splitlines()) == 11
    assert pickle.loads(pickle.dumps(proof)) == copy.deepcopy(proof) == proof != proof.parts[0]
    raises(ValueError, ParaconsistentLogic, "XY")
    raises(ValueError, ParaconsistentLogic("LP").is_valid, "p or")
    assert ParaconsistentLogic("C1").entails(["@p", "p", "not p"], "q") and ParaconsistentLogic("C1").is_equivalent("@p", "not (p and not p)")


def test_relevant():
    for text in ("p -> p", "(p -> q) -> ((q -> r) -> (p -> r))", "(p -> (p -> q)) -> (p -> q)", "p -> ((p -> q) -> q)", "p and q -> p",
                 "(p -> (q -> r)) -> (q -> (p -> r))", "(p -> q) and (p -> r) -> (p -> q and r)", "(p -> r) and (q -> r) -> (p or q -> r)",
                 "p and (q or r) -> (p and q) or (p and r)", "not not p -> p", "(p -> not q) -> (q -> not p)", "(p -> not p) -> not p",
                 "p or not p", "not (p and not p)", "(p or q) and (p or r) -> p or (q and r)", "p and (p -> q) -> q",
                 "(p -> q) and (q -> r) -> (p -> r)", "(p <-> q) -> (not p <-> not q)", "((p -> p) -> q) -> q",
                 "(p -> (q -> r)) -> ((p -> q) -> (p -> r))", "p and (q or r) -> (p and q) or r"):
        f = RelevantFormula(text)
        assert f.is_valid() is True and f.proof() is not None and f.is_classical() and f.countermodel(2) is None, text
        assert ParaconsistentLogic("RM3").is_valid(text)   # RM3 has all theorems of R
    for text in ("p -> (q -> p)", "p -> (q -> q)", "p and not p -> q", "p -> (p -> p)", "(p or q) and not p -> q", "p -> q or not q",
                 "((p -> q) -> p) -> p", "(p and q -> r) -> (p -> (q -> r))", "(p -> q) or (q -> p)", "not p -> (p -> q)",
                 "((p -> q) -> q) -> p or q", "p -> q"):
        f = RelevantFormula(text)
        model = f.countermodel(3)
        assert f.is_valid() is False and f.proof(500) is None and model.problems() == [] and not model.holds(text), text
        assert pickle.loads(pickle.dumps(model)) == copy.deepcopy(model) == model and RelevantFormula(str(f)) == f
    # Whatever has a proof has no model against it, and then both sides of an arrow have something in common.
    random, proven, refuted = Random(4), 0, 0
    for _ in range(150):
        f = RelevantFormula(_as_text(_random_tree(random, 3, False)))
        if f.proof(1000) is not None:
            proven += 1
            assert f.countermodel(2) is None and f.is_classical() and ParaconsistentLogic("RM3").is_valid(str(f)), f
            assert f._tree[0] != "->" or f.shares_variables(), f
        else:
            model = f.countermodel(2)
            refuted += model is not None
            assert model is None or model.problems() == [] and not model.holds(str(f)), f
    assert proven > 10 and refuted > 50, (proven, refuted)
    raises(ValueError, RelevantFormula, "p and")
    raises(ValueError, RelevantFormula, "p -> true")


def test_examples_of_new_methods():
    method_examples(ParaconsistentLogic, RelevantFormula, RoutleyMeyerModel, ProofTree)


if __name__ == "__main__":
    run(globals())
