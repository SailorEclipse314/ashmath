"""Statements with true and false: reading, truth tables, the solver, and shorter forms.

Run it with: python tests/test_logic.py
"""

import copy
import itertools
import pickle
import random

from checks import raises, run

from ashmath import Proposition, TruthTable, solve_clauses

P = Proposition
RULES = {"and": lambda a, b: a and b, "or": lambda a, b: a or b, "xor": lambda a, b: a != b,
         "->": lambda a, b: not a or b, "<->": lambda a, b: a == b}


def random_statement(rng, names, depth):
    """Text with all its brackets, and a function for its value that doesn't use ashmath."""
    if not depth or rng.random() < 0.15:
        name = rng.choice(names + ["true", "false"]) if rng.random() < 0.1 else rng.choice(names)
        return name, lambda v: v.get(name, name == "true")
    text, f = random_statement(rng, names, depth - 1)
    if rng.random() < 0.25:
        return f"not ({text})", lambda v: not f(v)
    other, g = random_statement(rng, names, depth - 1)
    op = rng.choice(list(RULES))
    return f"({text}) {op} ({other})", lambda v: RULES[op](f(v), g(v))


def cases(names):
    for row in itertools.product([True, False], repeat=len(names)):
        yield dict(zip(names, row))


def test_reading():
    same = {"~p & q | r": "((not p) and q) or r", "p | q ^ r & s": "p or (q xor (r and s))",
            "p -> q -> r": "p -> (q -> r)", "p <-> q <-> r": "(p <-> q) <-> r",
            "p and q -> r or s <-> t": "((p and q) -> (r or s)) <-> t",
            "¬p ∧ q ∨ r → s ↔ t ⊕ u": "~p & q | r => s <=> t ^ u", "!p && q || r": "not p and q or r",
            "p implies q iff r": "(p -> q) <-> r", "1 -> 0": "true -> false", "notp": "((notp))",
            "not not p": "not (not p)", "p and (q and r)": "p and q and r"}
    for text, right in same.items():
        assert P(text) == P(right), text
    for text in ["", " ", "p q", "p and", "and", "(p", "p)", "()", "p -> -> q", "2", "10", "p = q", "p.q", "not",
                 "(" * 100000]:
        raises(ValueError, P, text)
    raises(TypeError, P, 1)
    assert str(P("p and q or not (r -> s)")) == "(p and q) or not (r -> s)"
    assert P("p and not q -> r").symbols() == "p ∧ ¬q → r"
    assert P(P("p").symbols()) == P("p") and P(True) == P("true")


def test_joining():
    p, q, r = P("p"), P("q"), P("r")
    assert (~p & q | r) == P("(not p and q) or r")
    assert p ^ q == P("p xor q") and p.implies(q) == P("p -> q") and p.iff("q or r") == P("p <-> q or r")
    assert p & "q or r" == P("p and (q or r)") and "q or r" & p == P("(q or r) and p")
    assert P.all_of([p, "q", r]) == P("p and q and r") and P.any_of(["p", "q"]) == P("p or q")
    assert P.all_of([]) == P(True) and P.any_of([]) == P(False) and P.any_of([p]) == p
    assert len({p, P("p"), q}) == 2 and p != "p"
    raises(TypeError, bool, p)
    raises(TypeError, lambda: p & 3)
    raises(TypeError, P.all_of, "p and q")
    x = P("(p -> q) xor not r")
    assert pickle.loads(pickle.dumps(x)) == copy.deepcopy(x) == x


def test_values():
    x = P("p and q -> x10 or x2")
    assert x.variables == ("p", "q", "x2", "x10")
    assert x(p=True, q=True, x2=False, x10=False) is False and x({"p": 0, "q": 1, "x2": 0, "x10": 0}) is True
    raises(ValueError, x, p=True)
    raises(TypeError, P("p"), p="yes")
    assert P("p -> q").replace(p="q", q="p") == P("q -> p")
    assert P("p and q").replace(q="r and s") == P("p and r and s")
    assert P("p and q").replace(p=True) == P("true and q")


def test_table():
    table = P("(p -> q) and p").truth_table(steps=True)
    assert table.columns == ("p", "q", "p -> q", "(p -> q) and p")
    assert list(table) == [(True, True, True, True), (True, False, False, False), (False, True, True, False),
                           (False, False, True, False)]
    assert table.count() == 1 and table[-1] == table[3] and table[1:3] == list(table)[1:3]
    assert str(P("p").truth_table()) == "p  p\nT  T\nF  F"
    assert list(P("p").truth_table(steps=True)) == [(True,), (False,)]
    assert list(P("true -> false").truth_table()) == [(False,)]
    assert P("p").truth_table() == TruthTable("p") != TruthTable("not p")
    raises(IndexError, lambda: table[4])
    raises(ValueError, P.all_of([f"x{i}" for i in range(21)]).truth_table)
    assert P.all_of([f"x{i}" for i in range(20)]).truth_table().count() == 1


def test_random_statements():
    """Everything against the values worked out with Python's own and, or and not."""
    rng = random.Random(1)
    for _ in range(1500):
        text, f = random_statement(rng, ["p", "q", "r", "s", "t"][:rng.randint(1, 5)], rng.randint(0, 4))
        x = P(text)
        names = list(x.variables)
        right = [bool(f(v)) for v in cases(names)]
        assert [row[-1] for row in x.truth_table()] == right, text
        assert [x(v) for v in cases(names)] == right, text
        assert P(str(x)) == x and P(x.symbols()) == x, text
        found = [tuple(s[n] for n in names) for s in x.solutions()]
        assert len(found) == len(set(found)) and set(found) == {
            tuple(v.values()) for v, yes in zip(cases(names), right) if yes}, text
        assert x.is_tautology() == all(right) and x.is_contradiction() == (not any(right)), text
        for other in (x.cnf(), x.dnf(), x.simplify()):
            assert set(other.variables) <= set(names) and [other(v) for v in cases(names)] == right, (text, other)
            assert x.is_equivalent(other)
        assert len(str(x.simplify())) <= len(text) + 1, text
        other, g = random_statement(rng, names or ["p"], 2)
        both = sorted(set(names) | set(P(other).variables))
        assert x.entails(other) == all(g(v) or not f(v) for v in cases(both)), (text, other)
        assert x.is_equivalent(other) == all(bool(g(v)) == bool(f(v)) for v in cases(both)), (text, other)


def test_laws():
    for law in ["p or not p", "not (p and q) <-> not p or not q", "not (p or q) <-> not p and not q",
                "(p -> q) <-> (not q -> not p)", "((p -> q) -> p) -> p", "(p -> q) and (q -> r) -> (p -> r)",
                "p and (q or r) <-> (p and q) or (p and r)", "p xor q <-> not (p <-> q)"]:
        assert P(law).is_tautology(), law
    assert not P("(p -> q) -> (q -> p)").is_tautology()
    assert P.all_of(["p -> q", "p"]).entails("q") and not P.all_of(["p -> q", "q"]).entails("p")
    assert P("p and not p").solve() is None and P(True).solve() == {} and P(False).solve() is None


def test_forms():
    assert P("p -> q and r").cnf() == P("(not p or q) and (not p or r)")
    assert P("p xor q").dnf() == P("(p and not q) or (not p and q)")
    assert P("p or not p").cnf() == P(True) and P("p and not p").dnf() == P(False)
    for text, right in {"(p and q) or (p and not q)": "p", "p and (p or q)": "p", "p xor p xor q": "q",
                        "p -> false": "not p", "not not p": "p", "(p <-> q) <-> q": "p", "p xor true": "not p",
                        "(p and q) or (not p and r) or (q and r)": "(p and q) or (not p and r)",
                        "p xor q": "p xor q", "(p and not q) or (not p and q)": "(p and not q) or (not p and q)"}.items():
        assert P(text).simplify() == P(right), text
    many = [f"x{i}" for i in range(30)]
    assert P.all_of(many + ["x3 or y", "y and not not y"]).simplify().is_equivalent(P.all_of(many + ["y"]))
    raises(ValueError, P(" xor ".join(many)).cnf)


def solves(clauses):
    found = solve_clauses(clauses)
    return found is not None and all(set(clause) & set(found) for clause in clauses)


def test_solver():
    rng = random.Random(2)
    for _ in range(1500):                             # small ones, against every case
        n = rng.randint(1, 8)
        clauses = [[rng.choice((1, -1)) * rng.randint(1, n) for _ in range(rng.randint(1, 3))]
                   for _ in range(rng.randint(1, 5 * n))]
        possible = any(all(any(case[abs(x) - 1] == (x > 0) for x in c) for c in clauses)
                       for case in itertools.product([True, False], repeat=n))
        assert solves(clauses) == possible, clauses
        assert possible or solve_clauses(clauses) is None, clauses
    assert solve_clauses([]) == [] and solve_clauses([[]]) is None
    assert solve_clauses([[5], [-7, 5]]) == [5, -7]
    raises(ValueError, solve_clauses, [[0]])
    raises(TypeError, solve_clauses, [["p"]])


def test_large_problems():
    def pigeons(n, holes):
        hole = [[holes * i + j + 1 for j in range(holes)] for i in range(n)]
        return hole + [[-a[j], -b[j]] for a, b in itertools.combinations(hole, 2) for j in range(holes)]
    assert solve_clauses(pigeons(7, 6)) is None and solves(pigeons(30, 30))
    rng = random.Random(3)                            # hidden solution, thousands of variables
    secret = [rng.choice((v, -v)) for v in range(1, 3001)]
    clauses = []
    while len(clauses) < 9000:
        clause = [rng.choice((1, -1)) * v for v in rng.sample(range(1, 3001), 3)]
        if any(secret[abs(x) - 1] == x for x in clause):
            clauses.append(clause)
    assert solves(clauses)
    chain = P.all_of([f"x{i} -> x{i + 1}" for i in range(3000)])
    assert chain.entails("x0 -> x3000") and not chain.entails("x3000 -> x0")
    odd = P("true")
    for i in range(2000):
        odd = odd ^ f"x{i}"
    assert odd.is_satisfiable()


def test_sudoku():
    givens = "800000000003600000070090200050007000000045700000100030001000068008500010090000400"
    answer = "812753649943682175675491283154237896369845721287169534521974368438526917796318452"

    def v(r, c, d):
        return 81*r + 9*c + d + 1
    nine, groups = range(9), []
    for a, b in itertools.product(nine, nine):
        groups += [[v(a, b, k) for k in nine], [v(a, k, b) for k in nine], [v(k, a, b) for k in nine],
                   [v(a//3*3 + k//3, a % 3*3 + k % 3, b) for k in nine]]
    clauses = groups + [[-x, -y] for g in groups for x, y in itertools.combinations(g, 2)]
    clauses += [[v(i//9, i % 9, int(d) - 1)] for i, d in enumerate(givens) if d != "0"]
    assert "".join(str((x - 1) % 9 + 1) for x in solve_clauses(clauses) if x > 0) == answer


if __name__ == "__main__":
    run(globals())
