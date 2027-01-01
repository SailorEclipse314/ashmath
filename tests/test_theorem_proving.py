"""Proofs that ashmath finds by itself, rewriting systems, and conditions about numbers.

Run it with: python tests/test_theorem_proving.py
"""

import copy
import itertools
import pickle
import random
from fractions import Fraction

from checks import method_examples, my_part, raises, run

from ashmath import decide_arithmetic, eliminate_quantifiers, find_model, FirstOrderFormula, formal_theory, ProofError, RewriteSystem, solve_conditions, Theory
from ashmath.logic.arithmetic import _is_true, _Numbers, holds_always
from ashmath.proof_system.automatic import search_proof
from ashmath.proof_system.choosing import in_order, signs_of
from ashmath.proof_system.kernel import check, same_form
from ashmath.proof_system.search import find_proof
from ashmath.proof_system.shortcuts import assume
from ashmath.proof_system.terms import ByPath, ByWeight, match, put, RuleTree, unify, variables

F = FirstOrderFormula


def tree(text):
    return F(text)._tree


def search(facts, goal, most=20000):
    """What the search finds, which must be right in every step."""
    facts = [assume(tree(fact)) for fact in facts]
    found = search_proof(facts, tree(goal), most=most)
    if found:
        assert check(found.sequent) and same_form(found.sequent.says) == same_form(tree(goal))
        assert set(found.sequent.given) <= {same_form(p.says) for p in facts}
        assert found.lines[-1][0] == "⊥"
    return found


GROUP = ["forall x, y, z: (x*y)*z = x*(y*z)", "forall x: e*x = x", "forall x: inv(x)*x = e"]
RING = [str(Theory.rings()[name].statement) for name in Theory.rings().axioms]
LATTICE = ["forall x, y: meet(x, y) = meet(y, x)", "forall x, y: join(x, y) = join(y, x)",
           "forall x, y, z: meet(meet(x, y), z) = meet(x, meet(y, z))", "forall x, y, z: join(join(x, y), z) = join(x, join(y, z))",
           "forall x, y: meet(x, join(x, y)) = x", "forall x, y: join(x, meet(x, y)) = x"]


# ---------------------------------------------------------------------------
# Terms
# ---------------------------------------------------------------------------

def random_term(rng, depth, signs=(("c", 0), ("d", 0), ("g", 1), ("f", 2)), count=3):
    if rng.random() < 0.3:
        return rng.randrange(count) if count else (rng.choice([name for name, n in signs if not n]),)
    name, n = rng.choice([sign for sign in signs if depth or not sign[1]])
    return (name, *(random_term(rng, depth - 1, signs, count) for _ in range(n)))


def test_terms():
    rng = random.Random(1)
    fits = 0
    for _ in range(3000):
        s, t = random_term(rng, 3), random_term(rng, 3)
        values = {}
        if unify(s, t, values):
            assert put(s, values) == put(t, values)
            fits += 1
        else:
            fixed = {x: random_term(rng, 1, count=0) for x in range(3)}
            assert put(s, fixed) != put(t, fixed)
        values = {}
        if match(s, t, values):
            assert put_all(s, values) == t
    assert fits > 300
    patterns = RuleTree()
    many = [random_term(rng, 2) for _ in range(200)]
    many = [p for p in many if isinstance(p, tuple)]
    for k, p in enumerate(many):
        patterns.add(p, k)
    for _ in range(300):
        t = random_term(rng, 3)
        if isinstance(t, tuple):
            assert sorted(k for k, _ in patterns.fitting(t)) == [k for k, p in enumerate(many) if match(p, t, {})]


def put_all(t, values):
    return values[t] if isinstance(t, int) else (t[0], *(put_all(part, values) for part in t[1:]))


def test_orders():
    """An order must stay the same when terms are put in place of variables, and it can't go in circles."""
    rng = random.Random(2)
    ranks = {("c", 1): 0, ("d", 1): 1, ("f", 3): 2, ("g", 2): 3}
    for order in (ByWeight(ranks.get), ByWeight(ranks.get, "g"), ByPath(ranks.get)):
        greater = 0
        for _ in range(1500):
            s, t = random_term(rng, 2), random_term(rng, 2)
            assert not order.greater(s, s) and not (order.greater(s, t) and order.greater(t, s))
            fixed = {x: random_term(rng, 2, count=0) for x in range(3)}
            a, b = put(s, fixed), put(t, fixed)
            assert a == b or order.greater(a, b) or order.greater(b, a)       # all terms without variables can be compared
            if order.greater(s, t):
                greater += 1
                assert order.greater(a, b) and order.greater(("f", s, t), ("f", t, t)) and set(variables(t)) <= set(variables(s))
            c = random_term(rng, 2, count=0)
            assert not (order.greater(a, b) and order.greater(b, c)) or order.greater(a, c)
            if isinstance(s, tuple):
                assert all(order.greater(s, part) for part in s[1:])
        assert greater > 150


# ---------------------------------------------------------------------------
# The search
# ---------------------------------------------------------------------------

def test_known_theorems():
    for facts, goal in my_part([
            (GROUP, "forall x: x*inv(x) = e"), (GROUP, "forall x, y: inv(x*y) = inv(y)*inv(x)"),
            (GROUP, "forall a, b: exists! x: a*x = b"),
            (GROUP + ["forall x: x*x = e"], "forall x, y: x*y = y*x"),
            (GROUP + ["forall x: x*x*x = e", "forall x, y: k(x, y) = x*(y*(inv(x)*inv(y)))"], "forall x, y: k(k(x, y), y) = e"),
            (RING, "forall x: x*0 = 0"), (RING, "forall x, y: -x*-y = x*y"),
            (RING + ["forall x: x*x = x"], "forall x, y: x*y = y*x"),
            (LATTICE, "forall x: meet(x, x) = x"),
            (LATTICE + ["forall x, y, z: meet(x, join(y, z)) = join(meet(x, y), meet(x, z))"],
             "forall x, y, z: join(x, meet(y, z)) = meet(join(x, y), join(x, z))"),
            (["forall x: exists y: R(x, y)", "forall x, y: R(x, y) -> R(y, x)", "forall x, y, z: R(x, y) and R(y, z) -> R(x, z)"],
             "forall x: R(x, x)"),
            (["forall y: exists x: f(x) = y", "forall y: exists x: g(x) = y"], "forall y: exists x: f(g(x)) = y"),
            (["forall x, y: f(x) = f(y) -> x = y", "forall x, y: g(x) = g(y) -> x = y"], "forall x, y: f(g(x)) = f(g(y)) -> x = y"),
            ([], "exists x: P(x) -> forall y: P(y)"), ([], "not exists b: forall x: S(b, x) <-> not S(x, x)"),
            ([], "(forall x: exists y: R(x, y)) or exists x: forall y: not R(x, y)"),
            (["exists! x: P(x)", "P(a)", "P(b)"], "a = b"), (["forall x, y: x = y"], "f(a) = b and (P(a) -> P(b))"),
            (["exists A: forall x: x in A <-> not x in x"], "false")]):
        assert search(facts, goal), goal


def test_what_does_not_follow():
    """False is only for what certainly doesn't follow."""
    assert search(GROUP, "forall x, y: x*y = y*x") is False
    assert search(["forall x: P(x) -> P(f(x))", "P(a)"], "forall x: P(x)") is False
    assert not search(["forall x: not x < x", "forall x, y, z: x < y and y < z -> x < z", "forall x: exists y: x < y"], "false", 3000)
    assert not search(RING, "forall x, y: x*y = y*x", 3000)


def random_formula(rng, names, depth):
    def term():
        return f"f({rng.choice(names + ['c'])})" if rng.random() < 0.3 else rng.choice(names + ["c"])
    if not depth or rng.random() < 0.15:
        return rng.choice([f"{term()} = {term()}", f"R({term()}, {term()})", f"P({term()})", f"P({term()})"])
    kind = rng.random()
    if kind < 0.15:
        return f"not ({random_formula(rng, names, depth - 1)})"
    if kind < 0.6:
        return (f"({random_formula(rng, names, depth - 1)}) {rng.choice(['and', 'or', '->', '<->', 'xor'])} "
                f"({random_formula(rng, names, depth - 1)})")
    x = rng.choice("xyz")
    return f"({rng.choice(['forall', 'exists', 'exists!'])} {x}: {random_formula(rng, names + [x], depth - 1)})"


def test_random_statements():
    """What is proven has no counterexample, and what is said not to follow isn't proven by the other search."""
    rng = random.Random(4)
    counts = {"proven": 0, "refuted": 0, "unknown": 0}
    for _ in range(250):
        facts, goal = [random_formula(rng, [], 3) for _ in range(rng.randrange(4))], random_formula(rng, [], 3)
        found = search(facts, goal, 1000)
        if found:
            assert find_model(facts + [f"not ({goal})"], [1, 2]) is None
        elif found is False:
            assert find_proof([assume(tree(fact)) for fact in facts], tree(goal), 2) is None
        counts["proven" if found else "refuted" if found is False else "unknown"] += 1
    assert counts["proven"] > 50 and counts["refuted"] > 100 and counts["unknown"] < 25, counts


# ---------------------------------------------------------------------------
# In theories
# ---------------------------------------------------------------------------

def test_theorems_without_help():
    T = Theory.groups()
    t = T.prove("product", "forall x, y: inv(x*y) = inv(y)*inv(x)", seconds=60)
    assert t.is_proven and t.check() and t.rests_on == ("associative", "left identity", "left inverse") and t.text == ""
    lines = t.outline().split("\n")
    assert lines[-1].split() == [f"{len(lines)}.", "⊥", *lines[-1].split()[2:]] and "[suppose the opposite]" in t.outline()
    assert "found by ashmath" in str(t) and lines[0] in str(t)
    for U in (copy.deepcopy(T), pickle.loads(pickle.dumps(T))):
        assert U["product"].outline() == t.outline() and U["product"].check()
    again = pickle.loads(pickle.dumps(T.follows("forall x, y: x*inv(y) = inv(y*inv(x))")))
    assert again.check() and again.outline()
    assert T.prove("small", "forall x: e*(e*x) = x").outline() == "by left identity" and T["associative"].outline() == ""


def test_what_a_theory_says():
    T = Theory.groups()
    try:
        T.prove("no", "forall x: x = e")
    except ProofError as error:
        assert "small structure" in str(error) and not error.counterexample.holds("forall x: x = e")
    try:
        T.prove("no", "forall x, y: x*y = y*x", seconds=60)          # the smallest such group has 6 things
    except ProofError as error:
        assert "doesn't follow" in str(error) and error.counterexample is None
    assert "no" not in T and T.follows("forall x, y: x*y = y*x", seconds=60) is None
    try:
        Theory.peano().prove("no", "forall n: n + n = n*n", seconds=0.5)
    except ProofError as error:
        assert "0.5 seconds" in str(error)


def test_larger_steps():
    """A line in a proof can be a larger step than before."""
    T = Theory.rings().extend("Boolean rings", {"squares": "forall x: x*x = x"})
    T.prove("doubles", "forall x: x + x = 0", """
        take x
        (x + x)*(x + x) = x + x     by squares
        by squares, left distributive, right distributive, add associative, add commutative, add zero, add negative
    """)
    assert T["doubles"].check()


def test_inductions():
    N = Theory.peano()
    t = N.prove("times commutative", "forall m, n: m*n = n*m", seconds=300)
    assert t.check() and t.is_proven and "induction" in t.rests_on and "(2) ∀" in t.outline()
    assert set(t.uses) <= set(N.axioms) | set(N.definitions)
    assert pickle.loads(pickle.dumps(N))["times commutative"].outline() == t.outline()
    # Lists, with an induction of their own.
    L = Theory("Lists", {"empty": "forall y: app(nil, y) = y", "longer": "forall x, y, z: app(cons(x, y), z) = cons(x, app(y, z))"},
               "nil", {"induction": "P(nil) and (forall x, y: P(y) -> P(cons(x, y))) -> forall y: P(y)"})
    assert L.prove("associative", "forall x, y, z: app(app(x, y), z) = app(x, app(y, z))", seconds=60).check()
    assert L.prove("nothing after it", "forall x: app(x, nil) = x", seconds=60).check()


# ---------------------------------------------------------------------------
# Rewriting
# ---------------------------------------------------------------------------

def test_groups_completed():
    R = RewriteSystem(Theory.groups())
    assert not R.is_complete() and len(R) == 3 and R.same("x*e", "x") is None and R.same("e*x", "x")
    R = R.complete()
    assert len(R) == 10 and R.is_complete() and R.critical_pairs() == [] and R.same("x*y", "y*x") is False
    # Two products in a free group are the same if they are after taking away x*inv(x).
    rng = random.Random(5)
    for _ in range(200):
        words = [[(rng.choice("xyz"), rng.choice([1, -1])) for _ in range(rng.randrange(1, 7))] for _ in range(2)]
        if rng.random() < 0.5:
            at = rng.randrange(len(words[0]) + 1)
            words[1] = words[0][:at] + [("z", 1), ("z", -1)] + words[0][at:]
        texts, short = [], []
        for word in words:
            parts = [x if sign > 0 else f"inv({x})" for x, sign in word]
            while len(parts) > 1:                     # with brackets anywhere
                k = rng.randrange(len(parts) - 1)
                parts[k:k + 2] = [f"({parts[k]}*{parts[k + 1]})"]
            texts.append(parts[0])
            left = []
            for x, sign in word:
                if left and left[-1] == (x, -sign):
                    left.pop()
                else:
                    left.append((x, sign))
            short.append(left)
        assert R.same(*texts) == (short[0] == short[1]), texts
    assert R.steps("inv(x)*x")[-1] == R.simplify("inv(x)*x") == "e"


def test_other_systems():
    # The symmetries of a triangle: a and b are flips, and three times a*b is nothing.
    S = RewriteSystem(["(x*y)*z = x*(y*z)", "e*x = x", "x*e = x", "a*a = e", "b*b = e", "a*(b*(a*(b*(a*b)))) = e"], "a, b, e").complete()
    words = {S.simplify("*".join(word)) for n in range(1, 6) for word in itertools.product("ab", repeat=n)}
    assert len(words) == 6
    N = RewriteSystem(["x + 0 = x", "x + s(y) = s(x + y)", "x*0 = 0", "x*s(y) = x*y + x"])
    def number(n):
        return "s(" * n + "0" + ")" * n
    assert N.is_complete() and N.simplify(f"{number(3)}*{number(4)}") == number(12)
    D = RewriteSystem("x*(y + z) = x*y + x*z", order="path")
    assert D.rules == ["x*(y + z) -> x*y + x*z"] and D.simplify("a*(b + c*(d + 1))") == "a*b + (a*(c*d) + a*(c*1))"
    assert RewriteSystem(["f(x) = g(x)"], signs="g, f").rules == ["f(x) -> g(x)"]
    assert RewriteSystem(["f(x) = g(x)"], signs="f, g").rules == ["g(x) -> f(x)"]
    assert RewriteSystem("f(f(x)) = g(x)").critical_pairs() in ([("f(g(x))", "g(f(x))")], [("g(f(x))", "f(g(x))")])
    for U in (copy.copy(S), pickle.loads(pickle.dumps(S))):
        assert U.rules == S.rules and U.is_complete() and U.simplify("a*(b*a)") == S.simplify("a*(b*a)")
    raises(ValueError, RewriteSystem, "x*y = y*x")
    raises(ValueError, RewriteSystem, "x < y")
    raises(ValueError, RewriteSystem, "x = x*1", order="other")
    raises(ValueError, RewriteSystem, "x*1 = x", signs="+")
    raises(ArithmeticError, RewriteSystem(["(x*y)*z = x*(y*z)", "x*x = x"]).complete, 0.5)


# ---------------------------------------------------------------------------
# Conditions
# ---------------------------------------------------------------------------

def test_conditions():
    assert solve_conditions("x + y = 10 and x - y = 3") == {"x": Fraction(13, 2), "y": Fraction(7, 2)}
    assert solve_conditions("x + y = 10 and x - y = 3", "x, y") is None
    assert solve_conditions("x < y and y < x + 1", integers=True) is None and solve_conditions("x < y and y < x + 1", "x")
    assert solve_conditions("4*a + 6*b = 2*c + 1", integers=True) is None                     # without any bounds
    assert solve_conditions("3*a + 6*b = 7*c + 1 and c > 5", integers=True)
    assert solve_conditions(["f(f(x)) = x", "f(f(f(x))) = x", "f(x) != x"]) is None
    assert solve_conditions("x = y and P(x) and not P(y)") is None
    assert solve_conditions("2*f(x) = 3", integers="f") is None and solve_conditions("2*f(1) = 3") == {"f(1)": Fraction(3, 2)}
    assert solve_conditions("p xor p") is None and solve_conditions("(p -> q) and p") == {"p": True, "q": True}
    assert solve_conditions([]) == {} and solve_conditions("x/2 + 2^3 = 9") == {"x": 2}
    raises(ValueError, solve_conditions, "x*y = 1")
    raises(ValueError, solve_conditions, "x/0 = 1")
    raises(ValueError, solve_conditions, "forall x: x > 0")
    raises(ValueError, solve_conditions, "x > 0", "z")
    # The queens of a small board: one in each row, none in the same column or diagonal.
    rules = [f"1 <= q{k} and q{k} <= 5" for k in range(5)]
    for i, j in itertools.combinations(range(5), 2):
        rules.append(f"q{i} != q{j} and q{i} - q{j} != {j - i} and q{j} - q{i} != {j - i}")
    found = solve_conditions(rules, integers=True)
    assert sorted(found.values()) == [1, 2, 3, 4, 5]


def holds(t, given):
    """Does a formula hold for these numbers and functions?"""
    op = t[0]
    if op == "name":
        return Fraction(int(t[1])) if t[1].isdigit() else given[t[1]]
    if op == "call":
        a = [holds(part, given) for part in t[2:]]
        return a[0] + a[1] if t[1] == "+" else a[0] - a[1] if t[1] == "-" else a[0]*a[1] if t[1] == "*" else given[t[1]](*a)
    parts = [holds(part, given) for part in (t[1:] if op != "rel" else t[2:])]
    if op == "rel":
        a, b = parts if len(parts) == 2 else (parts[0], None)
        return given["P"](a) if t[1] == "P" else {"<": a < b, "<=": a <= b, ">": a > b, ">=": a >= b}[t[1]]
    return {"=": lambda: parts[0] == parts[1], "not": lambda: not parts[0], "and": lambda: all(parts), "or": lambda: any(parts),
            "->": lambda: not parts[0] or parts[1], "<->": lambda: parts[0] == parts[1], "xor": lambda: sum(parts) % 2 == 1}[op]()


def test_random_conditions():
    rng = random.Random(6)
    names = ["x", "y", "z"]

    def term():
        kind = rng.random()
        if kind < 0.3:
            return str(rng.randrange(5)) if kind < 0.2 else f"f({rng.choice(names)})"
        return rng.choice(names) if kind < 0.6 else f"{rng.randint(1, 3)}*{rng.choice(names)} {rng.choice('+-')} {rng.choice(names + ['1', '2'])}"

    def condition(depth):
        if not depth or rng.random() < 0.2:
            return f"P({rng.choice(names)})" if rng.random() < 0.15 else \
                f"{term()} {rng.choice(['=', '!=', '<', '<=', '>', '>='])} {term()}"
        if rng.random() < 0.15:
            return f"not ({condition(depth - 1)})"
        return f"({condition(depth - 1)}) {rng.choice(['and', 'and', 'or', '->', '<->', 'xor'])} ({condition(depth - 1)})"
    counts = {True: 0, False: 0}
    for _ in range(400):
        text, whole = " and ".join(f"({condition(2)})" for _ in range(rng.randint(1, 5))), rng.random() < 0.5
        found = solve_conditions(text, integers=whole)
        counts[found is not None] += 1
        if found is not None:
            assert not whole or all(isinstance(value, int) for value in found.values())
            given = {**found, "f": lambda a: found[f"f({a})"], "P": lambda a: found[f"P({a})"]}
            assert holds(tree(text), given), (text, found)
        else:                                         # then nothing else works either
            for _ in range(40):
                f = {}
                given = {x: Fraction(rng.randint(-6, 6), 1 if whole else rng.randint(1, 3)) for x in names}
                given["f"] = lambda a: f.setdefault(a, Fraction(rng.randint(-4, 4)))
                given["P"] = lambda a: hash(a) % 3 == 0
                assert not holds(tree(text), given), (text, given)
    assert min(counts.values()) > 50, counts


# ---------------------------------------------------------------------------
# Arithmetic
# ---------------------------------------------------------------------------

def test_deciding():
    for text, whole, real in [
            ("forall n: exists k: n = 2*k or n = 2*k + 1", True, True), ("exists x: 0 < x and x < 1", False, True),
            ("forall x, y: x < y -> x + 1 <= y", True, False), ("forall x, y: x < y -> exists z: x < z and z < y", False, True),
            ("forall n: n >= 8 -> exists a, b: a >= 0 and b >= 0 and n = 3*a + 5*b", True, True),
            ("forall n: n >= 7 -> exists a, b: a >= 0 and b >= 0 and n = 3*a + 5*b", False, True),
            ("(x + y)*(x - y) = x*x - y*y", True, True), ("x*x = x", False, False), ("exists x: forall y: x <= y", False, False)]:
        assert decide_arithmetic(text) is whole and decide_arithmetic(text, "reals") is real, text
    assert decide_arithmetic("forall x: divides(6, x) <-> divides(2, x) and divides(3, x)")
    raises(ValueError, decide_arithmetic, "f(x) = x")
    raises(ValueError, decide_arithmetic, "x = x", "fractions")
    raises(ArithmeticError, decide_arithmetic, "x*x*y*y >= 0 and x*x + y*y >= 2*x*y")
    assert eliminate_quantifiers("exists x: a < x and x < b", "reals") == eliminate_quantifiers("exists x: a < x and x < b")
    f = eliminate_quantifiers("exists x: a < 2*x and 2*x < b", "integers")
    for a in range(-4, 5):
        for b in range(-4, 5):
            assert decide_arithmetic(f"a = {a + 9} - 9 and b = {b + 9} - 9 -> ({f})") is any(a < 2*x < b for x in range(-9, 9))


def test_random_elimination():
    """Without "there exists" it says the same as with it, for numbers close to 0."""
    rng = random.Random(7)

    def term():
        parts = [f"({rng.randint(0, 3)} - {rng.randint(0, 3)})*{x}" for x in rng.sample("xab", rng.randint(1, 2))]
        return " + ".join([*parts, str(rng.randint(0, 5))])

    def formula(depth, whole):
        if not depth:
            return f"divides({rng.randint(2, 4)}, {term()})" if whole and rng.random() < 0.2 else \
                f"{term()} {rng.choice(['<', '<=', '=', '!=', '>'])} {term()}"
        return f"({formula(depth - 1, whole)} {rng.choice(['and', 'or', '->', '<->'])} {formula(depth - 1, whole)})"
    some = sorted({Fraction(p, q) for p in range(-60, 61) for q in range(1, 7)})
    some += [(a + b) / 2 for a, b in zip(some, some[1:])]
    for _ in range(150):
        whole = rng.random() < 0.7
        text = formula(rng.randint(1, 2), whole)
        without, inside = (_Numbers(whole).read(tree(t)) for t in ("exists x: " + text, text))
        for _ in range(5):
            values = {"a": Fraction(rng.randint(-6, 6)), "b": Fraction(rng.randint(-6, 6))}
            there = any(_is_true(inside, {**values, "x": x}) for x in (map(Fraction, range(-90, 91)) if whole else some))
            assert there == _is_true(without, values), (text, values, whole)
        found = holds_always(tree(text), whole)
        assert found is not True or all(_is_true(inside, dict(zip("xab", map(Fraction, v)))) for v in itertools.product(range(-3, 4), repeat=3))


def test_whole_numbers():
    Z = Theory.integers()
    t = Z.prove("gap", "forall x, y: x < y -> 2*x + 1 < 2*y")
    assert t.check() and t.rests_on == ("arithmetic",) and "arithmetic" in str(t)
    assert Z.prove("square", "forall x: 0 <= x*x").check()
    even = Z.prove("even square", "forall n: mod(n*n, 2) = mod(n, 2)", """
        take n
        n = 2*div(n, 2) + mod(n, 2)                       by division
        mod(n, 2) = 0 or mod(n, 2) = 1                    by division
        n*n = 2*(2*div(n, 2)*div(n, 2) + 2*div(n, 2)*mod(n, 2)) + mod(n, 2)*mod(n, 2)
        by division
    """)
    assert even.check() and "division" in even.rests_on
    for bad in ("forall x: x < 5", "forall x, y: x < y -> x + 2 <= y"):
        try:
            Z.prove("bad", bad, seconds=2)
            assert False
        except ProofError as error:
            assert "isn't true for all whole numbers" in str(error)
    try:
        Z.prove("bad", "forall x: 0 <= x", "by arithmetic")
        assert False
    except ProofError:
        pass
    raises(ValueError, Z.define, "less", "x < y <-> x = y")           # these mean something already
    raises(ValueError, Z.prove, "gap", "x = x")
    assert "bad" not in Z
    again = pickle.loads(pickle.dumps(Z))
    assert again["square"].check() and again["even square"].outline() == even.outline() and copy.deepcopy(Z)["gap"].check()
    p = Z.start_proof("step", "forall x, y: x < y -> 3*x + 2 < 3*y")
    p.do("auto")
    assert p.is_done and p.finish().check() and isinstance(Z.start_proof("hints", "forall x: x < x + 1").hint(), list)
    p = Z.start_proof("small rest", "forall n: 0 <= n -> mod(n, 2) < 2").do("auto")
    assert p.is_done and "by division" in p.text and p.finish().check()
    G = Theory.groups()
    G.prove("cancel", "forall a, b, c: a*b = a*c -> b = c")
    assert "cancel for +" in Z.include(G, {"x*y": "x + y", "e": "0", "inv(x)": "-x"}, "{} for +") and Z["cancel for +"].check()
    one = Theory.integers().extend("One thing", {"same": "forall x, y: x < y or x = y"})      # an equation with only variables
    assert one.prove("anything", "forall x: f(x) = 0").check()


def test_inductions_about_numbers():
    S = Theory.integers().extend("Sums", {"none": "s(0) = 0", "next": "forall n: 0 <= n -> s(n + 1) = s(n) + n + 1"})
    t = S.prove("gauss", "forall n: 0 <= n -> 2*s(n) = n*(n + 1)")
    assert t.check() and {"induction", "arithmetic", "none", "next"} <= set(t.rests_on) and "induction" in t.outline()
    assert S.prove("grows", "forall n: 0 <= n -> n <= s(n)").check()
    L = Theory.integers().extend("Fibonacci", {"zero": "f(0) = 0", "one": "f(1) = 1", "sum": "forall n: 2 <= n -> f(n) = f(n - 1) + f(n - 2)"})
    assert L.prove("from 0 up", "forall n: 0 <= n -> 0 <= f(n)").check()
    assert pickle.loads(pickle.dumps(L))["from 0 up"].check()


def test_real_numbers():
    R = Theory.reals()
    assert R.prove("middle", "forall x, y: x < y -> x < (x + y)/2 and (x + y)/2 < y").check()
    raises(ProofError, R.prove, "no", "forall x, y: x < y -> x + 1 <= y", "", 2)
    M = R.extend("A mirror", {"grows": "forall x, y: x <= y -> f(x) <= f(y)", "back": "forall x: f(f(x)) = x"})
    t = M.prove("nothing moves", "forall x: f(x) = x")
    assert t.check() and "grows" in t.rests_on and "⊥" in t.outline()


def test_arithmetic_is_looked_at_again():
    """The kernel trusts no search: what the axiom of arithmetic gives is decided again by check."""
    Z = Theory.integers()
    raises(ValueError, Z._true_for_numbers, tree("forall x: x < 5"))
    raises(ValueError, Z._true_for_numbers, tree("forall x: x/2 + x/2 = x"))
    assert Theory.reals()._true_for_numbers(tree("forall x: x/2 + x/2 = x")) is not None
    t = Z.prove("t", "forall x: x < x + 1")
    form = next(iter(t._sequent.given))
    t._sequent.given[form] = tree("forall x: x < 5")
    assert not t.check()


# ---------------------------------------------------------------------------
# Many theorems
# ---------------------------------------------------------------------------

def test_choosing():
    T = formal_theory("numbers")
    some = [t for t in T._entries.values() if t.kind != "schema"]
    found = [t.name for t in in_order(T["infinitely many primes"]._tree, some)]
    assert sorted(found) == sorted(t.name for t in some) and len(found) > 100
    assert found.index("infinitely many primes") < 10 and found.index("less") < 10 and found.index("prime") < 40
    assert signs_of(tree("forall x: P(x) -> f(x) = c")) == {("P", 1, "rel"): 1, "=": 1, ("f", 1): 1, "c": 1}
    # In a theory with many theorems it finds the few that are needed.
    T = formal_theory("sets")
    words = {f"p{k}": f"forall x: q{k}(x) -> q{k + 1}(x)" for k in range(60)}
    U = T.extend("More", words)
    t = U.prove("chain", "forall x: q20(x) -> q24(x)", seconds=20)
    assert t.check() and set(t.rests_on) == {"p20", "p21", "p22", "p23"}


def test_examples():
    method_examples(RewriteSystem)


if __name__ == "__main__":
    run(globals())
