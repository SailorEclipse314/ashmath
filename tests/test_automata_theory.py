"""Automata, regular expressions, grammars, pushdown and cellular automata, compared with Python's re and with looking at all
short words.

Run it with: python tests/test_automata_theory.py
"""

import re
from itertools import product
from random import Random

from checks import raises, run
from ashmath import (
    CellularAutomaton, DirectedGraph, FiniteAutomaton, Grammar, inf, Polynomial, PushdownAutomaton, RegularExpression)

WORDS = ["".join(p) for n in range(7) for p in product("ab", repeat=n)]
SHORT = [word for word in WORDS if len(word) < 6]


def words_of(x, words=WORDS):
    return {word for word in words if word in x}


def some_regex(random, depth):
    r = random.random()
    if not depth or r < 0.3:
        return random.choice(["a", "b", "a", "b", "[ab]", ".", "()", "[^a]"])
    if r < 0.55:
        return some_regex(random, depth - 1) + some_regex(random, depth - 1)
    if r < 0.8:
        return f"({some_regex(random, depth - 1)}|{some_regex(random, depth - 1)})"
    return f"({some_regex(random, depth - 1)}){random.choice(['*', '+', '?', '{2}', '{1,2}'])}"


def test_regular():
    random, before = Random(1), None
    for _ in range(80):
        text = some_regex(random, 3)
        r, right = RegularExpression(text, "ab"), {word for word in WORDS if re.fullmatch(text, word)}
        a = r.automaton()
        assert words_of(r) == right == words_of(RegularExpression(str(r), "ab")), text
        assert words_of(a.minimal()) == right == words_of(a.determinize()) == words_of(a.trim())
        assert a.minimal().is_deterministic() and a.minimal().is_complete()
        assert words_of(RegularExpression(str(a.regex()), "ab")) == right, text
        assert words_of(a.reverse()) == {word[::-1] for word in right} == words_of(r.reverse())
        assert words_of(~a) == set(WORDS) - right and a.is_finite() == (len(a.words(200)) < 200)
        assert words_of(r.derivative("a"), SHORT) == {word[1:] for word in right if word[:1] == "a"}
        counts = [sum(len(word) == n for word in right) for n in range(7)]
        assert [a.count_words(n) for n in range(7)] == counts
        p, q = a.generating_function()
        left = (q * Polynomial(counts)).coefficients       # q times the series is p
        p = list(p.coefficients) + [0] * 7
        assert [c for c in left[:7]] == p[:len(left[:7])]
        if right:
            assert words_of(a.grammar().automaton()) == right
        if before:
            b, other = before
            assert words_of(a | b) == right | other and words_of(a & b) == right & other
            assert words_of(a - b) == right - other and words_of(a ^ b) == right ^ other
            assert words_of(a + b) == {u + v for u in right for v in other if len(u + v) < 7}
            assert (a <= b) == (a - b).is_empty() and a.is_equivalent(b) == (a.difference_word(b) is None)
        before = a, right


def test_automata():
    a = FiniteAutomaton([(0, "", 1), (1, "x", 0), (1, "y", 2)], 0, [2])
    assert a.accepts("xxy") and not a.accepts("yx") and not a.is_deterministic() and not a.accepts("z")
    assert a.run("x") == [{0, 1}, {0, 1}] and a.transitions() == [(1, "x", 0), (1, "y", 2), (0, "", 1)]
    seven = FiniteAutomaton.divisible_by(7)
    assert all(seven.accepts(str(n)) == (n % 7 == 0) for n in range(300)) and len(seven.minimal().states) == 7
    assert len(FiniteAutomaton.divisible_by(4, 2).minimal().states) == 3
    assert FiniteAutomaton.from_words(["if", "in", "for"]).words(None) == ["if", "in", "for"]
    assert words_of(FiniteAutomaton.containing("aba", "ab")) == {word for word in WORDS if "aba" in word}
    days = FiniteAutomaton({("home", "go"): "work", ("work", "return"): "home"}, "home", ["home"])
    assert days.accepts(["go", "return"]) and days.words(2) == ["", ("go", "return")]
    x, y, z = seven.pumping("12345678") if seven.accepts("12345678") else seven.pumping("7777777")
    assert y and all(seven.accepts(x + y * n + z) for n in range(5))
    assert not RegularExpression("(aa)*").automaton().is_star_free() and RegularExpression("(ab)*").automaton().is_star_free()
    assert len(RegularExpression("(ab)*").automaton().syntactic_monoid()) == 6
    assert isinstance(a.graph(), DirectedGraph) and set(a.graph().edges()) == {(0, 1), (1, 0), (1, 2)}
    empty = RegularExpression("∅").automaton()
    assert empty.is_empty() and empty.is_finite() and empty.words(None) == [] and str(empty.regex()) == "∅"
    raises(ValueError, FiniteAutomaton, [(0, "a", 1)], 0, [1], "b")
    raises(ValueError, FiniteAutomaton, [(0, "a")], 0, [1])
    raises(ValueError, seven.words, None)
    raises(ValueError, seven.pumping, "1")


def test_regex_text():
    for text in ("(", ")", "a)", "*", "a{", "a{2,1}", "[b-a]", "[a", "a|*", "\\"):
        raises(ValueError, RegularExpression, text)
    assert RegularExpression(r"\*\.").matches("*.") and RegularExpression("[a-c]+").matches("abc")
    assert RegularExpression("[^a]*").matches("xyz") and not RegularExpression(".").matches("")
    assert RegularExpression("(ab|a)(c|bcd)").words(None) == ["ac", "abc", "abcd", "abbcd"]
    assert RegularExpression("a") + "b*" == RegularExpression("ab*") and (RegularExpression("a") | "b").matches("b")


def brute(grammar, longest=5):
    """All words of up to this length, by using the rules until nothing new comes."""
    found, more = {v: set() for v in grammar.variables}, True
    while more:
        more = False
        for left, body in grammar.rules:
            some = {""}
            for x in body:
                some = {u + v for u in some for v in found.get(x, {x}) if len(u + v) <= longest}
            if not some <= found[left]:
                found[left] |= some
                more = True
    return found[grammar.start]


def test_grammars():
    random, before = Random(2), None
    for _ in range(100):
        lines = [f"{v} -> " + " | ".join(" ".join(random.choice("abSTUab") for _ in range(random.choice([0, 1, 1, 2, 2, 3]))) or "ε"
                                         for _ in range(random.randint(1, 3))) for v in "STU"]
        g = Grammar("\n".join(lines))
        right = brute(g)
        assert words_of(g, SHORT) == right == brute(Grammar(str(g))) == brute(g.chomsky_normal_form()), lines
        first = g.words(20)
        assert [word for word in first if len(word) < 6] == sorted(right, key=lambda x: (len(x), x))[:len(first)]
        assert g.is_empty() == (not first) and (len(first) == 20 or g.is_finite())
        for word in random.sample(SHORT, 6):
            tree = g.parse(word)
            assert (tree is not None) == (word in right) == (g.count_parses(word) != 0) == g.pushdown().accepts(word)
            if tree:
                todo = [tree]
                for t in todo:
                    if t.children is not None:
                        assert (t.symbol, tuple(x.symbol for x in t.children)) in g.rules
                        todo += t.children
                assert tree.word() == word and tree.derivation()[0] == "S"
        r = RegularExpression(some_regex(random, 2), "ab")
        assert brute(g & r) == {word for word in right if word in r} and brute(g.reverse()) == {x[::-1] for x in right}
        if before:
            other = brute(before)
            assert brute(g | before) == right | other
            assert brute(g + before) == {u + v for u in right for v in other if len(u + v) < 6}
        many = {""}
        for _ in range(5):
            many |= {u + v for u in many for v in right if len(u + v) < 6}
        assert brute(g.star()) == many
        before = g


def test_parses():
    g = Grammar("S -> S S | a")
    assert [g.count_parses("a" * n) for n in range(1, 9)] == [1, 1, 2, 5, 14, 42, 132, 429]
    assert Grammar("S -> S | a").count_parses("a") == inf and g.count_parses("b") == 0
    sums = Grammar("E -> T X\nX -> + T X | ε\nT -> F Y\nY -> * F Y | ε\nF -> ( E ) | x")
    assert sums.is_ll1() and sums.first()["E"] == {"(", "x"} and sums.follow()["T"] == {"+", ")", ""}
    assert not Grammar("E -> E + x | x").is_ll1() and sums.ambiguous_word(7) is None
    words = Grammar("Line -> 'if' Test 'then' Line | Name\nTest -> x | y\nName -> a | b")
    assert words.generates(["if", "x", "then", "b"]) and not words.generates(["if", "b"])
    assert Grammar({"S": ["a S b", ""]}).words(3) == ["", "ab", "aabb"]
    raises(ValueError, Grammar, "S a b")
    raises(ValueError, Grammar, "")
    raises(ValueError, Grammar, "S -> a", "T")
    raises(ValueError, Grammar("S -> a S b | ε").automaton)
    raises(ValueError, Grammar("S -> a S | ε").words, None)


def test_pushdown():
    """Random machines, compared with going through all their steps while the stack is small."""
    def search(m, word):
        start = m.start, 0, (m.bottom,) if m.bottom else ()
        seen, todo = {start}, [start]
        for p, i, stack in todo:
            if i == len(word) and (p in m.accept if m.accept is not None else not stack):
                return True
            for q, a, top, r, push in m.transitions:
                if q == p and (not a or word[i:i + 1] == a) and (not top or stack[:1] == (top,)):
                    new = r, i + len(a), push + stack[len(top):]
                    if len(new[2]) <= 14 and new not in seen:
                        seen.add(new)
                        todo.append(new)
        return False
    random, yes = Random(3), 0
    for _ in range(80):
        moves = [(random.randint(0, 2), random.choice(["a", "b", "a", "b", ""]), random.choice(["Z", "A", ""]),
                  random.randint(0, 2), random.choice(["", "A", "AA", "Z", "AZ"])) for _ in range(random.randint(3, 6))]
        m = PushdownAutomaton(moves, 0, random.choice([None, [1], [2, 1]]), random.choice(["Z", ""]))
        for word in random.sample(SHORT, 8):
            right, way = search(m, word), m.run(word)
            assert m.accepts(word) == right == (way is not None), (moves, word)
            yes += right
            for (p, rest, stack), (q, later, new) in zip(way or [], (way or [])[1:]):
                assert any((a, b) == (p, q) and rest == x + later and stack[:len(top)] == top
                           and new == "".join(push) + stack[len(top):] for a, x, top, b, push in m.transitions)
    assert yes > 10
    m = PushdownAutomaton([(0, "a", "", 0, "A"), (0, "b", "A", 1, ""), (1, "b", "A", 1, "")], 0, bottom="")
    assert m.is_deterministic() and m.accepts("aabb") and m.accepts("") and not m.accepts("aab")
    raises(ValueError, PushdownAutomaton, [(0, "a", 1)], 0)


def test_cellular():
    right = [15, 30, 45, 51, 60, 75, 85, 86, 89, 90, 101, 102, 105, 106, 120, 135, 149, 150, 153, 154, 165, 166, 169, 170, 180,
             195, 204, 210, 225, 240]                      # known from Wolfram's books
    assert [k for k in range(256) if CellularAutomaton(k).is_surjective()] == right
    assert [k for k in range(256) if CellularAutomaton(k).is_reversible()] == [15, 51, 85, 170, 204, 240]
    rows = CellularAutomaton(30).run(steps=8)
    assert [row[8] for row in rows] == [1, 1, 0, 1, 1, 1, 0, 0, 1]
    assert CellularAutomaton(1).run([0, 0, 1, 0, 0], steps=2)[1:] == [[1, 0, 0, 0, 1], [0, 0, 1, 0, 0]]
    assert CellularAutomaton(170).step([1, 0, 0], wrap=True) == [0, 0, 1]
    rule = CellularAutomaton(110)
    outs = {"".join(map(str, rule.step(list(p))[1:-1])) for p in product((0, 1), repeat=8)}
    assert outs == {"".join(p) for p in product("01", repeat=6) if rule.automaton().accepts("".join(p))}
    life = CellularAutomaton("life")
    glider = [[0] * 8 for _ in range(8)]
    for i, j in ((0, 1), (1, 2), (2, 0), (2, 1), (2, 2)):
        glider[i][j] = 1
    after = life.run(glider, steps=32, wrap=True)
    assert after[32] == glider != after[4] and [r[1:] for r in after[4][1:]] == [r[:-1] for r in glider[:-1]]
    assert life.rule == "B3/S23" and CellularAutomaton(777, colors=3, reach=1).step([0, 1, 2])
    raises(ValueError, CellularAutomaton, 256)
    raises(ValueError, CellularAutomaton, "B9/S2")
    raises(ValueError, life.run)
    raises(ValueError, life.is_reversible)
    raises(ValueError, rule.step, [2])


if __name__ == "__main__":
    run(globals())
