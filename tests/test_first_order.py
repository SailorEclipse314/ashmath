"""Formulas with "for all" and "there exists", and structures where they hold or not.

Run it with: python tests/test_first_order.py
"""

import itertools
import pickle
import random

from checks import raises, run

from ashmath import FirstOrderFormula, Poset, Relation, Structure

F = FirstOrderFormula


def mod(n):
    return Structure(range(n), {"+": lambda a, b: (a + b) % n, "*": lambda a, b: a*b % n, "-": lambda a, b=None:
                                (-a if b is None else a - b) % n, "<": lambda a, b: a < b})


def test_reading():
    same = {"∀x: ∃y: x ≤ y ∧ ¬(x = y)": "forall x: exists y: x <= y and x != y",
            "forall x, y in A: x in y": "forall x in A: forall y in A: x in y",
            "forall x y. P(x, y)": "forall x: forall y: P(x, y)",
            "forall x: P(x) -> q": "forall x: (P(x) -> q)", "x < y < z": "x < y and y < z",
            "(x + y)*z = 1": "((x + y)*z) = 1", "(x) = y and ((p))": "x = y and p",
            "a - b - c = 0": "(a - b) - c = 0", "a^b^c = -x*y": "a^(b^c) = (-x)*y", "x not in y": "not x in y",
            "p -> q -> r": "p -> (q -> r)", "x ∉ y | x ≠ y": "not (x in y) or not (x = y)"}
    for text, right in same.items():
        assert F(text) == F(right), text
    for text in ["", "x +", "x + y", "forall: p", "forall x p", "(x = y", "x = y)", "forall x in x: p", "x =", "1", "f() = 1",
                 "exists! x, y: p", "and", "x = = y", "p(x) = ", "(x + y)", "forall 1: p", "(" * 100000]:
        raises(ValueError, F, text)
    raises(TypeError, F, 3)
    f = F("(forall x: P(x)) -> exists y, z in A: not (y < z) and -(y + 1)*z^2 != (y - (1 - z))/2")
    assert str(f) == "(forall x: P(x)) -> (exists y, z in A: not (y < z) and -(y + 1)*z^2 != (y - (1 - z)) / 2)"
    assert F(str(f)) == F(f.symbols()) == f == pickle.loads(pickle.dumps(f))
    assert f.free == ("A",) and not f.is_sentence() and F("forall x: x = 1").is_sentence()
    raises(TypeError, bool, f)
    assert F("p") & "q" == F("p and q") and F("p").implies("q") == F("p -> q") and ~F("p") | "q" == F("not p or q")


def random_formula(rng, names, depth):
    """A formula as text, and a function for its value that doesn't use ashmath."""
    kind = rng.random()
    if not depth or kind < 0.2:
        a, b = rng.choice(names), rng.choice(names)
        text, f = rng.choice([(f"{a} = {b}", lambda v: v[a] == v[b]), (f"R({a}, {b})", lambda v: (v[a], v[b]) in R),
                              (f"{a} < {b}", lambda v: v[a] < v[b]), (f"s({a}) = {b}", lambda v: (v[a] + 1) % 3 == v[b])])
        return text, f
    text, f = random_formula(rng, names, depth - 1) if kind < 0.6 else ("", None)
    if kind < 0.3:
        return f"not ({text})", lambda v: not f(v)
    if kind < 0.6:
        other, g = random_formula(rng, names, depth - 1)
        op, rule = rng.choice([("and", lambda a, b: a and b), ("or", lambda a, b: a or b), ("xor", lambda a, b: a != b),
                               ("->", lambda a, b: not a or b), ("<->", lambda a, b: a == b)])
        return f"({text}) {op} ({other})", lambda v: rule(f(v), g(v))
    x, a = rng.choice("xyz"), rng.choice(names)
    text, f = random_formula(rng, sorted(set(names) | {x}), depth - 1)
    word, rule = rng.choice([("forall", all), ("exists", any), ("exists!", lambda c: sum(c) == 1)])
    if x != a and rng.random() < 0.4:
        return f"{word} {x} in {a}: {text}", lambda v: rule([f({**v, x: k}) for k in range(3) if (k + v[a]) % 2])
    return f"{word} {x}: {text}", lambda v: rule([f({**v, x: k}) for k in range(3)])


R = {(0, 1), (1, 1), (2, 0)}


def test_random():
    rng = random.Random(8)
    S = Structure(range(3), {"R": R, "<": lambda a, b: a < b, "s": {0: 1, 1: 2, 2: 0}, "in": lambda a, b: (a + b) % 2 == 1})
    for _ in range(1500):
        text, f = random_formula(rng, ["x", "y"], rng.randint(0, 4))
        formula = F(text)
        assert F(str(formula)) == formula and F(formula.symbols()) == formula, text
        front = formula.prenex()
        tree, count = front._tree, 0
        while tree[0] in ("forall", "exists"):
            tree, count = tree[3], count + 1
        assert "forall" not in str(F._of(tree)) and "exists" not in str(F._of(tree)), text
        assert set(front.free) <= set(formula.free), text
        opposite = formula.negation()
        right = []
        for x, y in itertools.product(range(3), repeat=2):
            value = bool(f({"x": x, "y": y}))
            assert S.holds(formula, x=x, y=y) == value, text
            assert count > 6 or S.holds(front, x=x, y=y) == value, (text, str(front))
            assert S.holds(opposite, x=x, y=y) != value, (text, str(opposite))
            assert S.holds(formula.replace(x="y", y="s(x)"), x=x, y=y) == bool(f({"x": y, "y": (x + 1) % 3})), text
            if value:
                right.append({name: {"x": x, "y": y}[name] for name in formula.free})
        assert S.find(formula) == [v for k, v in enumerate(right) if v not in right[:k]], text
        case = S.counterexample(formula)
        assert (case is None) == S.holds("forall x, y: " + text), text
        assert case is None or set(case) >= set(formula.free)
        assert (S.example("exists x, y: " + text) is None) != S.holds("exists x, y: " + text), text


def test_fields_and_groups():
    inverse = "forall x: x != 0 -> exists! y: x*y = 1"
    assert [n for n in range(2, 14) if mod(n).holds(inverse)] == [2, 3, 5, 7, 11, 13]
    assert mod(6).counterexample(inverse) == {"x": 2} and mod(7).counterexample(inverse) is None
    assert mod(7).find("exists y: y*y = x") == [{"x": 0}, {"x": 1}, {"x": 2}, {"x": 4}]
    assert mod(5).example("exists x: x*x = -1") == {"x": 2} and mod(7).example("exists x: x*x = -1") is None
    assert mod(9).holds("forall x, y, z: x*(y + z) = x*y + x*z")
    assert mod(5).holds("exists x: forall y: y <= x") and mod(5).holds("x > y and x >= y", x=3, y=2)
    assert not mod(5).holds("3 = 4") and mod(5).holds("c = 2", c=2)


def test_meanings():
    P = Structure([1, 2, 3, 6], {"<=": Poset.divisors(6), "top": 6})
    assert P.holds("forall x: x <= top") and P.holds("2 < 6 and not 2 < 2 and 6 >= 2") and not P.holds("2 <= 3 or 3 <= 2")
    S = Structure("abc", next=Relation([("a", "b"), ("b", "c")]), vowel={("a",)}, start="a", up={"a": "b", "b": "c", "c": "c"})
    assert S.holds("forall x: vowel(x) <-> x = start") and S.holds("next(start, up(start)) and up(up(up(start))) = up(up(start))")
    sets = Structure([frozenset(), frozenset([frozenset()])], {"in": lambda a, b: a in b, "e": frozenset()})
    assert sets.holds("exists x: forall y in x: y = e") and sets.example("exists x: e in x") == {"x": frozenset([frozenset()])}


def test_replace():
    assert F("exists y: x < y").replace(x="y + 1") == F("exists y1: y + 1 < y1")
    assert F("exists y: x < y").replace(y="z") == F("exists y: x < y")
    assert F("x < y").replace(x="y", y="x") == F("y < x")
    assert F("(exists x: P(x)) and (forall x: Q(x))").prenex() == F("exists x: forall x1: P(x) and Q(x1)")
    assert F("not forall x: exists y: x < y").prenex() == F("exists x: forall y: not (x < y)")


def test_errors():
    S = mod(4)
    for text in ["forall x: x / x = 1", "forall x: Q(x)", "x = 0", "7 = 7", "forall x: x in x"]:
        raises(ValueError, S.holds, text)
    raises(ValueError, S.holds, "x = 0", x=9)
    raises(ValueError, Structure, [])
    raises(ValueError, Structure, [1], c=2)
    raises(ValueError, Structure, [1], {"=": lambda a, b: True})
    raises(ValueError, Structure([1, 2], {"+": lambda a, b: a + b}).holds, "forall x: x + x != 1")
    raises(ValueError, Structure([1, 2], f={1: 2}).holds, "forall x: f(x) = 2")


if __name__ == "__main__":
    run(globals())
