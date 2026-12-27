"""Theories, theorems and proofs: that right proofs are accepted, and that nothing false can be proven.

Run it with: python tests/test_proof_system.py
"""

import copy
import itertools
import pickle
import random

from checks import method_examples, raises, run

from ashmath import FirstOrderFormula, Proposition, ProofError, Structure, Theorem, Theory, zfc_axiom
from ashmath.proof_system.kernel import check, derive, put_relation, RULES, same_form, Sequent, steps
from ashmath.proof_system.search import find_proof
from ashmath.proof_system.shortcuts import assume

F = FirstOrderFormula


def tree(text):
    return F(text)._tree


def fails(T, name, statement, proof, says, line=None):
    """The proof must be refused, with these words in the message."""
    before = list(T)
    try:
        T.prove(name, statement, proof)
    except ProofError as error:
        assert says in str(error), str(error)
        assert error.line == line, f"line {error.line} instead of {line}: {error}"
        assert list(T) == before
        return error
    raise AssertionError(f"{statement} was proven by {proof!r}")


# ---------------------------------------------------------------------------
# The rules, against structures where everything can be tried
# ---------------------------------------------------------------------------

NAMES = ["a", "b", "x", "y", "0"]


def random_term(rng, depth=1):
    return f"f({random_term(rng, 0)})" if depth and rng.random() < 0.3 else rng.choice(NAMES)


def random_formula(rng, depth):
    if not depth or rng.random() < 0.15:
        return rng.choice([f"{random_term(rng)} = {random_term(rng)}", f"R({random_term(rng)}, {random_term(rng)})",
                           f"P({random_term(rng)})", f"{random_term(rng)} in {random_term(rng)}", "q",
                           f"{random_term(rng)} > {random_term(rng)}", rng.choice(["true", "false"])])
    kind = rng.random()
    if kind < 0.2:
        return f"not ({random_formula(rng, depth - 1)})"
    if kind < 0.6:
        op = rng.choice(["and", "or", "->", "<->", "xor", "and", "or"])
        return f"({random_formula(rng, depth - 1)}) {op} ({random_formula(rng, depth - 1)})"
    x = rng.choice("xyab")
    inside = rng.choice(["", "", " in " + rng.choice([n for n in NAMES if n != x])])
    return f"({rng.choice(['forall', 'exists', 'forall', 'exists', 'exists!'])} {x}{inside}: {random_formula(rng, depth - 1)})"


def random_world(rng):
    n = rng.choice([1, 2, 2, 3])
    things = range(n)
    def some(inputs):
        return {pair for pair in itertools.product(things, repeat=inputs) if rng.random() < 0.5}
    images = [rng.randrange(n) for _ in things]
    names = {name: rng.randrange(n) for name in NAMES + ["c1", "x1", "y1", "a1", "b1", "z"]}
    P, q = some(1), rng.random() < 0.5
    return Structure(things, {"R": some(2), "in": some(2), "<": some(2), "P": lambda x: (x,) in P, "f": lambda x: images[x],
                              "q": lambda: q, **names})


def right(p, worlds):
    """What a sequent says holds wherever its assumptions do."""
    given, says = [F._of(t) for t in p.given.values()], F._of(p.says)
    return all(W.holds(says) for W in worlds if all(W.holds(g) for g in given))


def test_rules_are_right():
    """Put anything into the rules. Whatever comes out must hold in every small structure."""
    rng = random.Random(1)
    worlds = [random_world(rng) for _ in range(25)]
    came = dict.fromkeys(RULES, 0)
    for _ in range(12):
        formulas = [tree(random_formula(rng, rng.choice([0, 1, 2, 2]))) for _ in range(12)]
        formulas += [("not", t) for t in formulas[:4]] + [t for f in formulas for t in f[1:] if isinstance(t, tuple) and
                                                         t[0] in ("not", "and", "or", "->", "=", "rel", "forall", "exists")]
        terms = [("name", n) for n in NAMES] + [("call", "f", ("name", n)) for n in NAMES]
        pool = [assume(t) for t in formulas] + [derive("equal to itself", data=(t,)) for t in terms]
        for _ in range(6000):
            rule = rng.choice(list(RULES))
            count = {"assumption": 0, "true": 0, "equal to itself": 0, "both": 2, "so": 2, "contradiction": 2, "both ways": 2,
                     "call it": 2, "call it a function": 2, "put equal for equal": 2, "already proven": 2, "cases": 3}.get(rule, 1)
            f, t, name, k = rng.choice(formulas), rng.choice(terms), rng.choice(NAMES), rng.randrange(3)
            p = rng.choice(pool)
            data = {"assumption": (f,), "anything follows from false": (f,), "same meaning": (f,), "one of both": (k,),
                    "at least one": (k, f), "suppose": (f,), "impossible": (f,), "the opposite is impossible": (f,),
                    "one way": (k,), "for any": (name, f), "for this one": (t,), "there is one": (t, f), "call it": (name,),
                    "call it a function": ("f", 1),
                    "equal to itself": (t,), "put equal for equal": (name, f),
                    "for any relation": ("P", (rng.choice("xyz"),), f)}.get(rule, ())
            parents = [p] + [rng.choice(pool) for _ in range(count - 1)]
            if rule == "for any" and rng.random() < 0.7:          # these fit more often
                data = (name, ("forall", "z", None, put_name(p.says, name, "z")))
            elif rule == "there is one" and rng.random() < 0.7:
                data = (("name", name), ("exists", "z", None, put_name(p.says, name, "z")))
            elif rule == "call it" and rng.random() < 0.9:
                there = [s for s in pool if s.says[0] == "exists"]
                parents = [rng.choice(there or pool), p]
            elif rule == "call it a function":            # from A(f(t)) to "exists b: A(b)", or to anything else
                every = ("forall", "a", None, ("exists", "b", None, f))
                chosen = ("forall", "a", None, put_name(f, "b", ("call", "f", ("name", "a"))))
                q = derive("for this one", assume(chosen), data=(t,))
                some = ("exists", "z", None, put_name(put_name(f, "a", t), "b", "z"))
                try:
                    q = derive("there is one", q, data=(("call", "f", t), some))
                except ValueError:
                    pass
                parents = [assume(every), derive("both", q, p) if rng.random() < 0.3 else q]
            elif rule in ("impossible", "the opposite is impossible", "suppose") and p.given and rng.random() < 0.7:
                g = rng.choice(list(p.given.values()))
                data = (g[1] if rule[0] == "t" and g[0] == "not" else g,)
            elif rule == "contradiction" and rng.random() < 0.8:
                parents = [assume(("not", p.says)), p]
            elif rule == "so" and rng.random() < 0.8:
                parents = [assume(("->", p.says, f)), p]
            elif rule == "both ways" and rng.random() < 0.8:
                parents = [derive("suppose", p, data=(f,)), assume(("->", p.says, f))]
            elif rule == "at least one" and rng.random() < 0.8:
                data = (0, ("or", p.says, f)) if p.says[0] != "or" and f[0] != "or" else data
            elif rule == "put equal for equal" and rng.random() < 0.8:
                parents = [assume(("=", ("name", name), t)), p]
                data = (name, p.says)
            try:
                new = derive(rule, *parents[:count], data=data)
            except ValueError:
                continue
            came[rule] += 1
            assert right(new, worlds), (rule, [F._of(q.says) for q in parents], data, F._of(new.says))
            if len(pool) < 400 and len(new.given) < 5 and len(str(new.says)) < 600:
                pool.append(new)
    assert min(n for rule, n in came.items() if rule != "cases") > 20, came


def put_name(t, old, new):
    """A name or term in place of a name in all of the tree, if it isn't bound there."""
    from ashmath.logic.first_order import _put
    return _put(t, {old: ("name", new) if isinstance(new, str) else new})


def test_rules_refuse():
    x, P = ("name", "x"), tree("P(x)")
    every = tree("forall x: P(x)")
    raises(ValueError, derive, "for any", assume(P), data=("x", every))            # P(x) is assumed, so x isn't any x
    raises(ValueError, derive, "for any", derive("suppose", assume(P), data=(P,)), data=("x", every))
    # For all y there is something else than y, but not something else than itself.
    p = derive("for this one", assume(tree("forall y: exists x: x != y")), data=(x,))
    assert F._of(p.says) == F("exists x1: x1 != x")
    some = assume(tree("exists x: P(x)"))
    raises(ValueError, derive, "call it", some, assume(P), data=("x",))            # it says something about x
    raises(ValueError, derive, "call it", some, derive("both", assume(P), assume(tree("Q(x)"))), data=("x",))
    # A function that chooses something can't be one that is known already, and it can't stay in what is shown.
    some, chosen = assume(tree("forall x: exists y: R(x, y)")), assume(tree("forall x: R(x, f(x))"))
    good = derive("there is one", derive("for this one", chosen, data=(x,)), data=(("call", "f", x), tree("exists y: R(x, y)")))
    assert list(derive("call it a function", some, good, data=("f", 1)).given.values()) == [some.says]
    raises(ValueError, derive, "call it a function", some, chosen, data=("f", 1))
    raises(ValueError, derive, "call it a function", some, derive("both", good, assume(tree("f(0) = 0"))), data=("f", 1))
    for wrong in ("forall x: exists y: R(x, f(y))", "forall x: R(x, x)", "exists y: forall x: R(x, y)", "forall x, x: exists y: R(x, y)"):
        raises(ValueError, derive, "call it a function", assume(tree(wrong)), good, data=("f", 1))
    raises(ValueError, derive, "so", assume(tree("p -> q")), assume(tree("q")))
    raises(ValueError, derive, "contradiction", assume(tree("not p")), assume(tree("q")))
    raises(ValueError, derive, "cases", assume(tree("p or q")), assume(tree("p")), assume(tree("q")))
    raises(TypeError, Sequent)
    # A formula with y in place of P must not get caught by "for all y".
    new = put_relation(tree("forall y: P(y) -> R(y, x)"), "P", ("x",), tree("x = y"))
    assert F._of(new) == F("forall y1: y1 = y -> R(y1, x)")
    # Numbers are names as well.
    raises(ValueError, derive, "for any", assume(tree("P(0)")), data=("0", every))
    # A step that is changed afterwards doesn't pass.
    p = derive("both", assume(tree("p")), assume(tree("q")))
    assert check(p) and len(steps(p)) == 3
    p.says = tree("r")
    assert not check(p)


def test_same_form():
    same = [("forall x: P(x)", "forall y: P(y)"), ("forall x in A: P(x)", "forall z: z in A -> P(z)"),
            ("exists x in A: P(x) and q", "exists z: z in A and P(z) and q"), ("x > y", "y < x"), ("p xor q", "not (p <-> q)"),
            ("exists! x: P(x)", "exists x: P(x) and forall y: P(y) -> y = x"),
            ("exists! x in A: P(x)", "exists x: x in A and P(x) and forall y: y in A and P(y) -> y = x"),
            ("forall x, y: R(x, y)", "forall y, x: R(y, x)")]
    different = [("forall x, y: R(x, y)", "forall x, y: R(y, x)"), ("forall x: R(x, y)", "forall x: R(x, z)"),
                 ("p and q", "q and p"), ("forall x: P(x)", "forall x: P(y)")]
    assert all(same_form(tree(a)) == same_form(tree(b)) for a, b in same)
    assert not any(same_form(tree(a)) == same_form(tree(b)) for a, b in different)


# ---------------------------------------------------------------------------
# The search
# ---------------------------------------------------------------------------

def test_search_knows_all_tautologies():
    rng = random.Random(2)
    def statement(depth):
        if not depth or rng.random() < 0.1:
            return rng.choice("pqrs")
        kind = rng.random()
        if kind < 0.25:
            return f"not ({statement(depth - 1)})"
        return f"({statement(depth - 1)}) {rng.choice(['and', 'or', '->', '<->', 'xor'])} ({statement(depth - 1)})"
    counts = [0, 0]
    for _ in range(600):
        facts, goal = [statement(2) for _ in range(rng.randrange(3))], statement(rng.choice([2, 3]))
        follows = Proposition.all_of(facts).entails(goal)
        p = find_proof([assume(tree(f)) for f in facts], tree(goal))
        assert (p is not None) == follows, (facts, goal)
        if p:
            assert check(p) and {same_form(tree(f)) for f in facts} >= set(p.given) and p.says == tree(goal)
        counts[follows] += 1
    assert min(counts) > 100, counts


def test_search_finds_nothing_false():
    rng = random.Random(3)
    worlds, found = [random_world(rng) for _ in range(40)], 0
    for _ in range(500):
        facts = [assume(tree(random_formula(rng, 2))) for _ in range(rng.randrange(1, 4))]
        goal = tree(random_formula(rng, 2))
        p = find_proof(facts, goal, 2)
        if p is not None:
            found += 1
            assert p.says == goal and check(p) and right(p, worlds)
            assert {key for f in facts for key in f.given} >= set(p.given)
    assert found > 60, found


def test_search_examples():
    order = ["forall x, y, z: x < y and y < z -> x < z", "forall x: not x < x"]
    both = ["forall x, y: x*y = y*x", "forall x, y, z: (x*y)*z = x*(y*z)"]
    for facts, goal in [
            ([], "exists x: D(x) -> forall y: D(y)"), ([], "not exists y: forall x: R(x, y) <-> not R(x, x)"),
            ([], "(exists x: forall y: R(x, y)) -> forall y: exists x: R(x, y)"), ([], "exists x: x = x"),
            ([], "(exists! x: P(x)) <-> exists x: forall y: P(y) <-> x = y"), (["forall x: P(x)"], "exists x: P(x)"),
            (["f(f(f(a))) = a", "f(f(f(f(f(a))))) = a"], "f(a) = a"), (order, "forall x, y: x < y -> not y < x"),
            (both, "(a*b)*(c*d) = (d*b)*(c*a)"), (["exists! x: P(x)", "P(a)", "P(b)"], "a = b"),
            (["a = b", "b < c", "c = d"], "d > a"), (["forall x: x != a -> P(x)", "not P(b)"], "b = a")]:
        p = find_proof([assume(tree(f)) for f in facts], tree(goal))
        assert p is not None and check(p), goal
    for facts, goal in [(["p"], "q"), (["exists x: P(x)"], "forall x: P(x)"), (order[:1], "forall x: not x < x"),
                        (["forall y: exists x: R(x, y)"], "exists x: forall y: R(x, y)")]:
        assert find_proof([assume(tree(f)) for f in facts], tree(goal)) is None, goal


# ---------------------------------------------------------------------------
# Proofs as text
# ---------------------------------------------------------------------------

def test_groups():
    T = Theory.groups()
    T.prove("right inverse", "forall x: x*inv(x) = e", """
        take x
        x*inv(x) = e*(x*inv(x))                         by left identity
                 = (inv(inv(x))*inv(x))*(x*inv(x))      by left inverse
                 = inv(inv(x))*((inv(x)*x)*inv(x))      by associative
                 = inv(inv(x))*inv(x)                   by left inverse, left identity   # a remark
                 = e                                    by left inverse
    """)
    T.prove("right identity", "forall x: x*e = x", "by right inverse, associative, left inverse, left identity")
    assert T["right identity"].uses == ("associative", "left identity", "left inverse", "right inverse")
    t = T.prove("one identity", "forall u: (forall x: u*x = x) -> u = e", """
        take u
        suppose forall x: u*x = x as h
        u = u*e by right identity
          = e   by h
    """)
    assert t.uses == ("right identity",) and t.rests_on == ("associative", "left identity", "left inverse") and t.is_proven
    T.prove("inverse of a product", "forall a, b: inv(a*b) = inv(b)*inv(a)", """
        take a, b
        (a*b)*(inv(b)*inv(a)) = a*((b*inv(b))*inv(a))   by associative
                              = e                       by right inverse, left identity
        inv(a*b) = inv(a*b)*((a*b)*(inv(b)*inv(a)))     by right identity
                 = (inv(a*b)*(a*b))*(inv(b)*inv(a))     by associative
                 = inv(b)*inv(a)                        by left inverse, left identity
    """)
    T.prove("solving", "forall a, b: exists! x: a*x = b", """
        take a, b
        a*(inv(a)*b) = b                                by associative, right inverse, left identity
        show forall y: a*y = b -> y = inv(a)*b:
            take y
            suppose a*y = b
            y = (inv(a)*a)*y                            by left inverse, left identity
              = inv(a)*b                                by associative
    """)
    T.define_unique("solution", "solving")
    assert str(T["solution"].statement) == "forall a, b: a*solution(a, b) = b" and T["solution"].kind == "definition"
    assert T.prove("s", "forall a: solution(a, a) = e", """
        take a
        a*solution(a, a) = a by solution
        by associative, left inverse, left identity
    """).rests_on == ("associative", "left identity", "left inverse")
    assert all(T[name].check() for name in T)
    # Every theorem holds in a group that isn't commutative.
    S3 = T.counterexample("forall x, y: x*y = y*x", 6)
    assert all(S3.holds(T[name].statement) for name in T) and T.counterexample("forall x, y: x*y = y*x", 5) is None


def test_numbers():
    N = Theory.peano()
    for name, statement in [("zero plus", "forall n: 0 + n = n"), ("next plus", "forall m, n: s(m) + n = s(m + n)"),
                            ("plus commutative", "forall m, n: m + n = n + m"),
                            ("plus associative", "forall k, m, n: (k + m) + n = k + (m + n)")]:
        assert "induction" in N.prove(name, statement).rests_on                    # it finds these by itself
    N.prove("distributive", "forall k, m, n: k*(m + n) = k*m + k*n",
            "take k, m\n by induction, add zero, add next, times zero, times next, plus associative")
    N.prove("each is zero or next", "forall n: n = 0 or (exists m: n = s(m))", "by induction")
    N.prove("cancel", "forall k, m, n: m + k = n + k -> m = n", """
        take k, m, n
        show forall k: m + k = n + k -> m = n:
            by induction, add zero, add next, next is different
    """)
    N.prove("strong induction", "(forall n: (forall m: s(m) <= n -> Q(m)) -> Q(n)) -> (forall n: Q(n))", """
        suppose forall n: (forall m: s(m) <= n -> Q(m)) -> Q(n) as step
        show forall m: not s(m) <= 0:
            take m
            suppose s(m) <= 0
            obtain k where s(m) + k = 0 by at most
            contradiction by next plus, zero is first
        show forall m, n: s(m) <= s(n) -> m = n or s(m) <= n:
            take m, n
            suppose s(m) <= s(n)
            obtain k where s(m) + k = s(n) by at most
            m + k = n by next plus, next is different
            k = 0 or (exists j: k = s(j)) by each is zero or next
            case k = 0:
                by add zero
            case exists j: k = s(j):
                obtain j where k = s(j)
                s(m) + j = n by next plus, add next
                by at most
        show forall n: forall m: s(m) <= n -> Q(m):
            by induction with P(n): forall m: s(m) <= n -> Q(m)
    """)
    # That theorem is about any Q, so it can be used for a formula, also one about other things.
    t = N.prove("plus again", "forall k, n: k + n = n + k", "take k\nby strong induction, plus commutative")
    assert t.is_proven and t.check()
    p = N._for_formula(N["strong induction"], "Q", ("n",), tree("k*n = n*k"))
    assert check(p) and p.says[:2] == ("forall", "k") and {N._instances[form][0] for form in p.given
                                                           if form in N._instances} == {"induction"}
    fails(N, "bad", "forall n: n = 0", "by induction", "can still be false", 1)
    raises(ValueError, N.model)
    N.define("two", "2 = s(1)")
    N.define("double", "double(n) = 2*n")
    N.prove("1 + 1", "1 + 1 = 2", "by one, two, add zero, add next")


def test_sets():
    Z = Theory.zfc()
    Z.prove("empty set", "exists! E: forall x: x not in E", """
        obtain I where (exists E in I: forall x: x not in E) by infinity
        by extensionality
    """)
    Z.define_unique("empty", "empty set")
    Z.prove("empty is a subset", "forall x: subset(empty, x)", "by empty, subset")
    Z.prove("antisymmetric", "forall x, y: subset(x, y) and subset(y, x) -> x = y", "by subset, extensionality")
    Z.prove("no set has everything", "not (exists V: forall x: x in V)", """
        suppose exists V: forall x: x in V
        obtain V where forall x: x in V
        obtain R where forall x: x in R <-> x in V and x not in x  by separation with P(x): x not in x
        contradiction
    """)
    assert Z["no set has everything"].rests_on == ("separation",)
    t = Z.prove("not in itself", "forall x: x not in x", """
        take x
        obtain p where forall z: z in p <-> z = x or z = x  by pairing
        by foundation with x: p
    """)
    assert t.rests_on == ("foundation", "pairing") and t.check()
    Z.prove("intersection", "forall a, b: exists! c: forall x: x in c <-> x in a and x in b", """
        take a, b
        obtain c where forall x: x in c <-> x in a and x in b   by separation with P(x): x in b
        by extensionality
    """)
    Z.define_unique("meet", "intersection")
    Z.prove("meet commutative", "forall a, b: meet(a, b) = meet(b, a)", "by meet, extensionality")
    assert Z["meet commutative"].rests_on == ("extensionality", "separation")
    assert Z["separation"].check() and Z["separation"].rests_on == ("separation",)
    same = zfc_axiom("separation", "x not in c").formula
    p = Z._for_formula(Z["separation"], "P", ("x",), tree("x not in c"))
    assert same_form(p.says) == same_form(same._tree)
    # With sets of all things that have a property, everything can be proven.
    naive = Theory("Naive sets", schemas={"comprehension": "exists S: forall x: x in S <-> P(x)"})
    naive.prove("Russell", "false", """
        obtain R where forall x: x in R <-> x not in x  by comprehension with P(x): x not in x
        contradiction
    """)


def test_lines():
    T = Theory("Logic", constants="A")
    T.prove("not all", "(not (forall x: P(x))) -> (exists x: not P(x))", """
        suppose not (forall x: P(x))
        suppose not (exists x: not P(x)) as none      # the opposite of the goal
        show forall x: P(x) as all:
            take x
            suppose not P(x)
            contradiction by none
        contradiction by all
    """)
    T.prove("bounded", "forall x in A: P(x) -> (exists y in A: P(y))", "take x in A\nsuppose P(x)\nuse x")
    T.prove("bounded too", "forall x: x in A(x) -> (exists y in A(x): y = x)", "take x in A(x)\nuse x")
    T.prove("suppose alone", "p -> q -> p and q", "suppose\nsuppose as h\nby h")
    T.prove("part", "p and q and r -> q", "suppose q")
    T.prove("long lines", "p and q -> q\n and p", "suppose p\n and q\nby")
    T.prove("two", "(exists x, y: R(x, y)) -> (exists y, x: R(x, y))", """suppose
        obtain x, y where R(x, y)
        use y, x""")
    T.prove("mixed chain", "forall a, b, c: a = b and b < c -> a < c", """
        take a, b, c
        suppose a = b and b < c
        a = b
          < c
    """)
    T.prove("cases", "forall x: (P(x) or Q(x)) or r -> Q(x) or r or P(x)", """
        take x
        suppose (P(x) or Q(x)) or r as h
        case P(x) or Q(x) as first:
            by first
        case r:
            by
    """)
    T.prove("alone", "p or not p")
    assert T["alone"].text == "" and "found by ashmath" in str(T["alone"])
    assert all(T[name].rests_on == () and T[name].check() for name in T)
    T.prove("three", "forall x, y: R(x, y) -> R(x, y)", "take x, y")
    # The name of a variable in the theorem can be used for something else in the proof.
    O = Theory("Order", ["forall x, y, z: x < y and y < z -> x < z"])
    assert O.prove("turned", "forall z, x, y: z < x and x < y -> z < y", """
        take a, x, z
        suppose a < x and x < z
        by axiom 1 with x: a, z: z
    """).rests_on == ("axiom 1",)


def test_what_goes_wrong():
    T = Theory.groups()
    error = fails(T, "t", "forall x, y: x*y = y*x", "take x, y\nx*y = y*x by associative", "doesn't follow from associative", 2)
    assert not error.counterexample.holds("x*y = y*x") and error.counterexample.holds(T["associative"].statement)
    assert pickle.loads(pickle.dumps(error)).line == 2
    for statement, proof, says, line in [
            ("forall x: x = x", "take x\ntake y", "take needs a goal", 2), ("forall x: x = x", "take e", "already the name", 1),
            ("forall x, y: x = x", "take x, x", "already the name", 1), ("forall x: x = x", "suppose x = x", "x is not known", 1),
            ("forall x: x = x", "suppose e = e", "take x first", 1), ("e = e -> e = e", "suppose inv(e) = e", "can be supposed", 1),
            ("e = e", "y = y", "y is not known", 1), ("e = e", "e = e by asociative", "Is it 'associative'?", 1),
            ("e = e", "e = ", "ends too early", 1), ("e = e", "by\ne = e", "already complete", 2),
            ("e = e", "= e", "nothing before", 1), ("e = e", "\ne = e\n    e = e", "further to the right", 3),
            ("e = e", "show e = e", "needs a colon", 1), ("e = e", "case e = e:\n    by", "at least two cases", 1),
            ("e = e", "case e = e:\n    by\ncase e != e:\n    by\ne = e", "already complete", 5),
            ("e = e", "case e = inv(e):\n    by\ncase inv(e) = e*e:\n    by", "can be false", 1),
            ("e = e", "use e", "there exists", 1), ("e = e", "obtain x", "should be like", 1),
            ("e = e", "contradiction", "nothing is known yet", 1), ("e = e", "suppose e = inv(e)", "opposite of it", 1),
            ("e = e", "obtain x where x*x = inv(e)", "can be false", 1),
            ("e = inv(e)", "", "at the end", None), ("e = e", "e = e as associative", "already the name of something in the theory", 1),
            ("e = inv(e)", "show e = inv(e):\n    e = e", "under line 1", None),
            ("e = e", "by associative with w: e", "no \"for all w\"", 1)]:
        fails(T, "t", statement, proof, says, line)
    # Something that only holds for one x says nothing about all of them.
    fails(T, "t", "(exists x: x*x = x) -> (forall x: x*x = x)", """
        suppose exists x: x*x = x
        obtain a where a*a = a
        take x
        by
    """, "can still be false", 5)
    for make in [lambda: Theory("T", ["x = x"]), lambda: Theory("T", ["x ="]), lambda: Theory("T", {"a, b": "p"}),
                 lambda: Theory("T", {"by me": "p"}), lambda: Theory("T", constants="1a"), lambda: Theory("T", ["p", "p"]),
                 lambda: Theory("T", schemas={"s": "forall x: Q(x)"}), lambda: Theory("T", ["P(0)"], schemas={"s": "P(1)"}),
                 lambda: T.prove("associative", "e = e"), lambda: T.prove("t"), lambda: T.prove("t", "x = x"),
                 lambda: T.assume("e, f", "e = e"), lambda: T.assume("same", str(T["associative"].statement))]:
        raises(ValueError, make)
    raises(TypeError, Theory, "T", "p")
    raises(TypeError, Theorem)
    raises(TypeError, T.prove, "t", "e = e", 3)
    raises(KeyError, T.__getitem__, "nothing")
    raises(KeyError, T.consequences, "nothing")
    assert T.theorems == []


# ---------------------------------------------------------------------------
# Theories
# ---------------------------------------------------------------------------

def test_assuming():
    T = Theory("T", ["p", "p -> q"])
    T.assume("guess", "q -> r")
    a = T.prove("r holds", "r", "by guess, axiom 1, axiom 2")
    b = T.prove("s or r", "s or r", "by r holds")
    assert a.assumptions == b.assumptions == ("guess",) and not b.is_proven and b.uses == ("r holds",)
    assert T.consequences("guess") == ["r holds", "s or r"] and T.consequences("axiom 1") == ["r holds", "s or r"]
    assert "Not proven yet: guess" in str(a) and "(rests on guess)" in str(T)
    # Its own consequences can't prove it.
    fails(T, "guess", None, "by r holds", "goes in a circle")
    fails(T, "guess", None, "by guess", "goes in a circle")
    raises(ValueError, T.prove, "guess", "q -> s")
    U = T.extend("U", {"more": "q -> r and s"})
    assert T.assumptions == ["guess"] == U.assumptions and "more" not in T and U.axioms == ["axiom 1", "axiom 2", "more"]
    U.prove("guess", proof="by more")
    assert U["s or r"].is_proven and U["s or r"].check() and U["s or r"].rests_on == ("axiom 1", "axiom 2", "more")
    assert not T["s or r"].is_proven and list(U)[:3] == list(T)[:3] and U.assumptions == []
    # A definition from an assumed theorem counts as well.
    T = Theory("T")
    T.assume("there is one", "exists! x: P(x)")
    T.define_unique("c", "there is one")
    assert T.prove("P(c)", "P(c)", "by c").assumptions == ("there is one",)
    fails(T, "there is one", None, "by c", "", 1)
    T.assume("only c", "forall x: P(x) -> x = c")
    fails(T, "there is one", None, "by c, only c", "goes in a circle")
    # What follows if two opposites are assumed? Everything.
    T.assume("no P", "forall x: not P(x)")
    assert T.prove("all is lost", "false", "by c, no P").assumptions == ("there is one", "no P")


def test_defining():
    T = Theory.orders()
    T.define("less", "forall x, y: x < y <-> x <= y and x != y")
    T.prove("less is transitive", "forall x, y, z: x < y and y < z -> x < z", "by less, transitive, antisymmetric")
    assert T["less is transitive"].definitions == ("less",) and T["less"].rests_on == ()
    T.define("greatest", "greatest(x) <-> forall y: y <= x")
    T.assume("top", "exists x: greatest(x)")
    T.prove("one top", "exists! x: greatest(x)", "by top, greatest, antisymmetric")
    T.define_unique("top_one", "one top")
    assert T.prove("t", "forall x: x <= top_one", "by top_one, greatest").assumptions == ("top",)
    raises(ValueError, T.prove, "u", "forall top_one: P(top_one)", "take top_one")
    for name, text in [("a", "x < y <-> x = y"), ("a", "x > y <-> x = y"), ("a", "new(x) <-> new(x)"), ("a", "f(x) = f(x)"),
                       ("a", "f(x, x) = x"), ("a", "f(x) = y"), ("a", "f(top_one) = top_one"), ("a", "f(0) = 0"), ("a", "g(x) or p"),
                       ("a", "top_one = 0"), ("a", "x = y <-> p"), ("less", "f(x) = x"), ("a", "not n(x) <-> p")]:
        raises(ValueError, T.define, name, text)
    T.define("zero", "0 = top_one")
    raises(ValueError, T.define, "zero again", "0 = f(0)")
    T.prove("two of them", "forall x: exists y: x <= y", "by reflexive")
    raises(ValueError, T.define_unique, "next", "two of them")
    raises(ValueError, T.define_unique, "next", "less")
    raises(ValueError, T.define_unique, "in", "one top")
    raises(ValueError, T.define_unique, "0", "one top")
    # A theorem about any relation can't give a name to something.
    L = Theory("L")
    L.prove("drinker", "exists x: D(x) -> (forall y: D(y))")
    raises(ValueError, L.define_unique, "d", "drinker")


def test_looking():
    T = Theory.orders(total=True)
    assert T.model(3) and T.counterexample("exists x: forall y: x <= y") is None
    assert not T.counterexample("forall x, y: x = y").holds("forall x, y: x = y")
    assert T.follows("forall x, y: x <= y or x = y or y <= x").rests_on == ("total",)
    t = T.follows("forall x: x <= x", by="total")
    assert t.name is None and t.uses == ("total",) and T.theorems == [] and T.follows("forall x, y: x = y") is None
    T.prove("least of two", "forall x, y: exists z: z <= x and z <= y", "by total, reflexive")
    G = T.graph()
    assert set(G.edges()) == {("total", "least of two"), ("reflexive", "least of two")} and len(G) == len(T) == 5
    assert "least of two" in T and list(T)[-1] == "least of two"
    assert repr(T) == "<theory Total orders: 4 axioms, 1 theorem>" and "Theorems\n    least of two: ∀x, y:" in str(T)
    lines = T["least of two"].formal_proof().split("\n")
    assert "∀x, y: ∃z: z ≤ x ∧ z ≤ y" in lines[-1] and any("[total]" in line for line in lines)
    assert T["total"].formal_proof() == "1. ∀x, y: x ≤ y ∨ y ≤ x   [axiom]"
    R = Theory.rings()
    R.prove("add cancel", "forall x, y, z: x + z = y + z -> x = y", """
        take x, y, z
        suppose x + z = y + z
        x = x + (z + -z)  by add negative, add zero
          = (x + z) + -z  by add associative
          = (y + z) + -z
          = y + (z + -z)  by add associative
          = y             by add negative, add zero
    """)
    R.prove("times zero", "forall x: x*0 = 0", """
        take x
        x*0 + x*0 = x*(0 + 0)  by left distributive
                  = x*0        by add zero
                  = 0 + x*0    by add zero, add commutative
        by add cancel
    """)
    assert R["times zero"].check() and Theory.groups(commutative=True).model(3)


def test_copies():
    T = Theory.peano()
    T.prove("zero plus", "forall n: 0 + n = n")
    T.assume("guess", "forall n: n + 1 != n")
    T.prove("t", "0 + 1 != 0", "by guess")
    T.prove("guess", proof="by induction, one, add zero, add next, next is different, zero is first")
    for U in (copy.deepcopy(T), pickle.loads(pickle.dumps(T))):
        assert str(U) == str(T) and list(U) != [] and U["t"].rests_on == T["t"].rests_on and U["t"].check()
        U.prove("only here", "0 = 0")
        assert "only here" not in T
    t = pickle.loads(pickle.dumps(T["t"]))
    assert t.statement == T["t"].statement and t.is_proven
    assert repr(pickle.loads(pickle.dumps(T.follows("0 = 0")))) == "<theorem: 0 = 0>"


def test_examples():
    method_examples(Theory, Theorem)


if __name__ == "__main__":
    run(globals())
