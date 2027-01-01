"""Model checking against trying all ways, and proofs about programs against running them.

Run it with: python tests/test_formal_verification.py
"""

import copy
import itertools
import pickle
import random
import sys

from checks import method_examples, raises, run

from ashmath import KripkeModel, Plot, Program, TemporalFormula, Theory, Trace, TransitionSystem, Verification
from ashmath.formal_verification import verifying
from ashmath.formal_verification.temporal import _read, _write, simple

# ---------------------------------------------------------------------------
# Statements about time
# ---------------------------------------------------------------------------


def test_reading():
    for text, same in [("AG p", "A G p"), ("G p -> F q", "(G p) -> (F q)"), ("not p U q", "(not p) U q"), ("p and q U r", "p and (q U r)"),
                       ("AG EF home", "A (G (E (F home)))"), ("X X p", "X (X p)")]:
        assert TemporalFormula(text) == TemporalFormula(same), text
        assert hash(TemporalFormula(text)) == hash(TemporalFormula(same))
    f = TemporalFormula("A (p U q) -> G r")
    assert f.variables == ["p", "q", "r"] and TemporalFormula(f) == f and ~~f == f
    assert [TemporalFormula(t).logic for t in ("p", "AG p", "G p", "A G F p", "AG AF p")] == ["CTL", "CTL", "LTL", "CTL*", "CTL"]
    for bad in ("p U", "G", "(p", "p q", ""):
        raises(ValueError, TemporalFormula, bad)
    raises(TypeError, TemporalFormula, 3)


def random_formula(rng, depth):
    if depth == 0 or rng.random() < 0.15:
        return rng.choice([("var", "p"), ("var", "q"), ("not", ("var", "p"))])
    op = rng.choice(["not", "and", "or", "->", "<->", "X", "F", "G", "U", "W", "R"])
    return (op, *(random_formula(rng, depth - 1) for _ in range(1 if op in ("not", "X", "F", "G") else 2)))


def on(tree, word, loop):
    """Is a formula of LTL true at the start of a word that goes back from its end to place loop? Done by going around often enough."""
    n = len(word)
    after = [k + 1 if k + 1 < n else loop for k in range(n)]

    def until(a, b, start):
        v = [start] * n
        for _ in range(n + 1):
            v = [(b[k] or a[k] and v[after[k]]) if not start else b[k] and (a[k] or v[after[k]]) for k in range(n)]
        return v

    def truth(t):
        op = t[0]
        if op == "var":
            return [t[1] in now for now in word]
        a, b = [truth(part) for part in t[1:]] * (3 - len(t[1:]) if len(t) == 2 else 1)
        every, never = [True] * n, [False] * n
        return {"not": lambda: [not x for x in a], "and": lambda: [x and y for x, y in zip(a, b)], "or": lambda: [x or y for x, y in zip(a, b)],
                "->": lambda: [not x or y for x, y in zip(a, b)], "<->": lambda: [x == y for x, y in zip(a, b)],
                "X": lambda: [a[k] for k in after], "F": lambda: until(every, a, False), "G": lambda: until(never, a, True),
                "U": lambda: until(a, b, False), "R": lambda: until(a, b, True),
                "W": lambda: until(b, [x or y for x, y in zip(a, b)], True)}[op]()
    return truth(tree)[0]


def paths(after, path, most):
    """All ways from a state that go around at the end, as (states, place where it goes back to)."""
    for j in after[path[-1]]:
        for k, x in enumerate(path):
            if x == j:
                yield path, k
        if len(path) < most:
            yield from paths(after, path + [j], most)


def test_against_all_ways():
    rng, wrong = random.Random(1), 0
    for _ in range(4000):
        n = rng.randint(1, 4)
        pairs = [(a, b) for a in range(n) for b in range(n) if rng.random() < 0.4]
        S = TransitionSystem(0, pairs, {name: [k for k in range(n) if rng.random() < 0.5] for name in "pq"})
        tree = random_formula(rng, rng.randint(1, 3))
        text = _write(tree)
        assert simple(_read(text)) == simple(tree), text
        after = [[w for v, w in pairs if v == k] or [k] for k in range(n)]
        now = [{name for name in "pq" if k in S.where(name)} for k in range(n)]
        bad = any(not on(tree, [now[k] for k in path], loop) for path, loop in itertools.islice(paths(after, [0], 5), 1000))
        holds, trace = S.holds(text), S.counterexample(text)
        assert not (bad and holds) and (trace is None) == holds, (text, pairs)
        assert S.holds(f"A ({text})") == holds and S.holds(f"E not ({text})") != holds
        if trace is None:
            continue
        wrong += 1
        path = list(trace)
        assert path[0] == 0 and all(b in after[a] for a, b in zip(path, path[1:]))
        if trace.loop is not None:
            assert trace.loop in range(len(path)) and path[trace.loop] in after[path[-1]]
            assert not on(tree, [now[k] for k in path], trace.loop), (text, pairs, str(trace))
        else:                                         # then it doesn't matter what comes after it
            for _ in range(4):
                more = list(path)
                while more[-1] not in more[len(path) - 1:-1]:
                    more.append(rng.choice(after[more[-1]]))
                loop = more.index(more[-1], len(path) - 1)
                assert not on(tree, [now[k] for k in more[:-1]], loop), (text, pairs, str(trace))
    assert 1000 < wrong < 3000


def test_mixed_formulas():
    """A and E inside others, compared with sets of states that are worked out step by step."""
    rng = random.Random(2)
    for _ in range(300):
        n = rng.randint(1, 6)
        after = [[w for w in range(n) if rng.random() < 0.35] for _ in range(n)]
        S = TransitionSystem(list(range(n)), lambda k: after[k], {name: [k for k in range(n) if rng.random() < 0.5] for name in "pq"})
        after = [some or [k] for k, some in enumerate(after)]
        p, q = set(S.where("p")), set(S.where("q"))
        every = set(range(n))

        def before(some):
            return {k for k in range(n) if set(after[k]) & some}

        def least(change):
            some = set()
            while change(some) != some:
                some = change(some)
            return some
        eu, ef = least(lambda some: q | p & before(some)), least(lambda some: p | before(some))
        eg = every - least(lambda some: every - p | every - before(every - some))
        assert set(S.where("E (p U q)")) == eu and set(S.where("EF p")) == ef and set(S.where("EG p")) == eg
        assert set(S.where("AF not p")) == every - eg and set(S.where("AG not p")) == every - ef
        egf = set(S.where("E G F p"))                 # p again and again: from some p back to the same p
        again = {k for k in p if k in least(lambda some, k=k: before(some | {k}))}
        assert egf == least(lambda some: again | before(some))
        assert set(S.where("EF (q and EG p)")) == least(lambda some: q & eg | before(some))


def turns(me):
    """A program that wants to print, and doesn't look very well if the other one does."""
    def after(state):
        mine, other = state[me], state[1 - me]
        if mine == "waits" and other == "prints":
            return []
        new = {"idle": "waits", "waits": "prints", "prints": "idle"}[mine]
        return [(new, other) if me == 0 else (other, new)]
    return after


def test_fairness():
    values = {"waits": lambda s: s[0] == "waits", "prints": lambda s: s[0] == "prints"}
    steps = {"one": turns(0), "two": turns(1)}
    start = "idle", "idle"
    S = TransitionSystem(start, steps, values)
    assert not S.holds("G (waits -> F prints)")
    # "one" is not possible all the time while the other one prints, so it can still be passed over.
    assert not TransitionSystem(start, steps, values, fair="one").holds("G (waits -> F prints)")
    # Peterson's way: say that the other one goes first.

    def better(me):
        def after(state):
            mine, other, last = state[me], state[1 - me], state[2]
            if mine == "waits" and other != "idle" and last == me:
                return []
            new = {"idle": "waits", "waits": "prints", "prints": "idle"}[mine]
            return [((new, other) if me == 0 else (other, new)) + (me if mine == "idle" else last,)]
        return after
    steps = {"one": better(0), "two": better(1)}
    values["clash"] = lambda s: s[:2] == ("prints", "prints")
    P = TransitionSystem((*start, 0), steps, values, fair=("one", "two"))
    assert P.holds("G not clash") and P.holds("G (waits -> F prints)") and P.holds("AG EF prints") and not P.deadlocks()
    # Without "fair", a step that is always possible may still never come.
    steps = {"wait": lambda k: [k], "go": lambda k: [1]}
    assert TransitionSystem(0, steps, {"done": [1]}, fair="go").holds("F done")
    trace = TransitionSystem(0, steps, {"done": [1]}).counterexample("F done")
    assert trace == Trace([0], ["wait"], 0) and str(trace).endswith("and it stays there forever")


def test_systems():
    # A farmer with a wolf, a goat and a cabbage, and a boat for one of them.
    def alone(state):
        farmer, wolf, goat, cabbage = state
        return goat != farmer and goat in (wolf, cabbage)

    def over(state):
        for k in range(4):
            if state[k] == state[0]:
                new = tuple(1 - v if j in (0, k) else v for j, v in enumerate(state))
                if not alone(new):
                    yield new
    S = TransitionSystem((0, 0, 0, 0), over, {"done": [(1, 1, 1, 1)]})
    trace = S.example("F done")
    assert len(trace) == 8 and trace[0] == (0, 0, 0, 0) and trace[7] == (1, 1, 1, 1) and len(S.trace((1, 1, 1, 1))) == 8
    assert S.holds("EF done") and not S.holds("AF done") and S.example("G (done and not done)") is None
    assert S.states[0] == (0, 0, 0, 0) and len(S) == 10
    # Where nothing can happen anymore, it stays as it is.
    D = TransitionSystem("a", [("a", "b"), ("b", "c")], {"c": ["c"]})
    assert D.deadlocks() == ["c"] and D.holds("F G c") and D.where("X c") == ["b", "c"]
    assert str(D.counterexample("G not c")).startswith("0. a\n1. b\n2. c")
    assert isinstance(D.counterexample("G not c"), Trace)
    if "--python" not in sys.argv:                  # plots need the C++ core
        Plot().draw(D)
    assert len(D.graph()) == 3
    raises(ValueError, TransitionSystem, 0, lambda k: [k + 1], None, (), 100)
    raises(ValueError, D.holds, "F nothing")
    raises(ValueError, TransitionSystem, 0, [(0, 1)], None, "walk")
    raises(ValueError, TransitionSystem, [], [(0, 1)])
    again = pickle.loads(pickle.dumps(D))
    assert again.states == D.states and again.holds("F c") and copy.deepcopy(D).holds("F c")


def test_like_modal_logic():
    """X for all ways to go on is the box of modal logic."""
    rng = random.Random(3)
    for _ in range(50):
        pairs = [(a, b) for a in range(4) for b in range(4) if rng.random() < 0.4]
        pairs += [(a, a) for a in range(4) if not any(v == a for v, _ in pairs)]
        p = [k for k in range(4) if rng.random() < 0.5]
        S, K = TransitionSystem([0, 1, 2, 3], pairs, {"p": p}), KripkeModel(range(4), pairs, {"p": p})
        assert all((k in S.where("AX (p or EX p)")) == K.holds("[](p or <>p)", k) for k in range(4))


# ---------------------------------------------------------------------------
# Programs
# ---------------------------------------------------------------------------

RIGHT = {
    "divide": ("""
def divide(a, b):
    requires a >= 0 and b > 0
    ensures old(a) = b*q + result and 0 <= result < b
    q = 0
    while a >= b:
        a = a - b
        q = q + 1
    return a
""", (17, 5), 2), "gauss": ("""
def gauss(n):
    requires n >= 0
    ensures 2*result = n*(n + 1)
    s = 0
    for k in range(n + 1):
        s += k
    return s
""", (100,), 5050), "factorial": ("""
def fact(n):
    requires n >= 0
    ensures result = factorial(n)
    f = 1
    i = 0
    while i < n:
        i += 1
        f = f*i
    return f
""", (6,), 720), "largest": ("""
def largest(a):
    requires len(a) > 0
    ensures forall k: 0 <= k < len(a) -> a[k] <= result
    ensures exists k: 0 <= k < len(a) and a[k] = result
    m = a[0]
    for i in range(1, len(a)):
        if a[i] > m:
            m = a[i]
    return m
""", ([3, 9, 2],), 9), "find": ("""
def find(a, x):
    ensures result = -1 -> forall k: 0 <= k < len(a) -> a[k] != x
    ensures result != -1 -> 0 <= result < len(a) and a[result] = x
    i = 0
    while i < len(a):
        if a[i] = x:
            return i
        i += 1
    return -1
""", ([5, 7, 7], 7), 1), "euclid": ("""
def euclid(a, b):
    requires a >= 0 and b >= 0
    ensures result = gcd(old(a), old(b))
    while b > 0:
        a, b = b, a % b
    return a
""", (84, 36), 12), "total": ("""
def total(a):
    ensures result = sum(a, len(a))
    s = 0
    for i in range(len(a)):
        s += a[i]
    return s
""", ([4, 5, 6],), 15), "binomial": ("""
def fac(n):
    requires n >= 0
    ensures result = factorial(n) and result >= 1
    if n = 0:
        return 1
    return n*fac(n - 1)

def binomial(n, k):
    requires 0 <= k <= n
    return fac(n) // (fac(k)*fac(n - k))
""", (6, 2), 15), "search": ("""
def search(a, x):
    requires forall i, j: 0 <= i < j and j < len(a) -> a[i] <= a[j]
    ensures result >= 0 -> result < len(a) and a[result] = x
    ensures result < 0 -> forall k: 0 <= k < len(a) -> a[k] != x
    low = 0
    high = len(a)
    while low < high:
        invariant 0 <= low <= high <= len(a)
        invariant forall k: 0 <= k < low -> a[k] < x
        invariant forall k: high <= k < len(a) -> a[k] > x
        middle = (low + high) // 2
        if a[middle] < x:
            low = middle + 1
        elif a[middle] > x:
            high = middle
        else:
            return middle
    return -1
""", ([1, 3, 4, 8, 9], 8), 3), "root": ("""
def root(n):
    requires n >= 0
    ensures result*result <= n and n < (result + 1)*(result + 1)
    r = 0
    while (r + 1)*(r + 1) <= n:
        r += 1
    return r
""", (80,), 8), "fib": ("""
def fib(n):
    requires n >= 0
    ensures result = fibonacci(n)
    a, b = 0, 1
    i = 0
    while i < n:
        a, b = b, a + b
        i += 1
    return a
""", (10,), 55), "swap": ("""
def swap(a, i, j):
    requires 0 <= i < len(a) and 0 <= j < len(a)
    ensures result[i] = old(a)[j] and result[j] = old(a)[i] and len(result) = len(old(a))
    a[i], a[j] = a[j], a[i]
    return a
""", ([1, 2, 3], 0, 2), [3, 2, 1]), "zeros": ("""
def zeros(a):
    ensures forall k: 0 <= k < len(result) -> result[k] = 0
    for i in range(len(a)):
        a[i] = 0
    return a
""", ([1, 2, 3],), [0, 0, 0]), "times": ("""
def times(x, y):
    requires y >= 0
    ensures result = old(x)*old(y)
    z = 0
    while y > 0:
        if y % 2 = 1:
            z += x
        x = 2*x
        y = y // 2
    return z
""", (7, 13), 91)}


def test_right_programs():
    for name, (text, inputs, result) in RIGHT.items():
        P = Program(text)
        assert P(*inputs) == result, name
        v = P.verify()
        assert v and v.is_right and v.always_ends and not v.open and v.counterexample is None, (name, str(v))
        assert all(t.check() for t in v.theorems) and " right, and always end" in str(v), name
        assert set().union(*(t.rests_on for t in v.theorems)) <= {"arithmetic", "product", "division", *verifying._LISTS,
                                                                  *(a for b in verifying.BUILT_IN.values() for a in b[2])}, name


def test_wrong_programs():
    """Change something in each program. Then nothing may be proven if there is an input where it is wrong, also if nobody looks for one."""
    rng, looks, wrong = random.Random(4), verifying._broken, 0
    changes = [("<=", "<"), ("<", "<="), (">=", ">"), (">", ">="), ("+", "-"), ("-", "+"), ("0", "1"), ("1", "0"), ("1", "2"), ("//", "%"), ("*", "+")]
    try:
        for _ in range(60):
            name = rng.choice([name for name in RIGHT if name != "search"])
            text, (old, new) = RIGHT[name][0], rng.choice(changes)
            places = [k for k in range(len(text)) if text.startswith(old, k)]
            if not places:
                continue
            k = rng.choice(places)
            text = text[:k] + new + text[k + len(old):]
            try:
                P = Program(text)
                broken = next((x for f in P._functions.values() for x in [looks(P, f)] if x is not None), None)
                if broken is None:
                    continue
                verifying._broken = lambda *_: None
                assert P.verify(seconds=3).is_right is None, text
                verifying._broken = looks
                v = P.verify()
                assert v.is_right is False and not v and v.counterexample == broken[0] and " wrong: line " in str(v)
                wrong += 1
            except ValueError as error:
                assert str(error).startswith("line ")
            finally:
                verifying._broken = looks
    finally:
        verifying._broken = looks
    assert wrong > 10


def test_what_isnt_proven():
    # It is right, but it may never end.
    v = Program("""
def collatz(n):
    requires n > 0
    ensures result = 1
    while n != 1:
        if n % 2 = 0:
            n = n // 2
        else:
            n = 3*n + 1
    return n
""").verify(seconds=5)
    assert v.is_right and not v.always_ends and "isn't proven" in str(v)
    # Without invariants there is less that can be proven.
    P = Program(RIGHT["gauss"][0])
    v = P.verify(find=False)
    assert v.is_right is None and v.open and v.counterexample is None and "Still open" in str(v) and not v.invariants
    # With a wrong measure it doesn't say that it ends.
    v = Program("""
def count(n):
    requires n >= 0
    ensures result = 0
    while n > 0:
        decreases 5 - n
        n -= 1
    return n
""").verify()
    assert not v.always_ends and v.open and v.is_right is None
    # What a call promises is only known if Python gets there: x > 0 is never a promise for x = -1.
    looks, verifying._broken = verifying._broken, lambda *_: None
    try:
        v = Program("""
def g(x):
    requires x > 0
    ensures result = x and x > 0
    return x
def f(x):
    ensures result = 1
    if x > 0 and g(x) > 0:
        return 1
    return 0
""").verify()
        assert v.is_right is None
    finally:
        verifying._broken = looks


def test_with_a_theory():
    """Programs about a function of your own."""
    T = Theory.integers().extend("Triangles", {"t zero": "t(0) = 0", "t next": "forall n: n > 0 -> t(n) = t(n - 1) + n"})
    T.prove("triangle", "forall n: 0 <= n -> 2*t(n) = n*(n + 1)")
    P = Program("""
def triangle(n):
    requires n >= 0
    ensures result = t(n)
    return n*(n + 1) // 2
""", T)
    v = P.verify()
    assert v and "triangle" in v.theorems[-1].uses + tuple(v.theorems[-1].rests_on)
    raises(ValueError, Program, "def f(n):\n    return n", Theory.peano())


def test_mistakes():
    for text, what in [
            ("x = 1", "functions"), ("def f(x):\nreturn x", "further to the right"), ("def f(x):\n    return y", "y isn't known"),
            ("def f(x):\n    return x / 2", "use //"), ("def f(x):\n    return g(x)", "g isn't known"),
            ("def f(x):\n    while x > 0\n        x -= 1", "colon"), ("def f(x):\n    break", "inside a loop"),
            ("def f(x):\n    x = 1\n    requires x > 0", "at the start"), ("def f(x):\n    for k in range(x):\n        x += 1\n    return k", "loop only"),
            ("def f(a, i):\n    i, a[i] = 1, 2", "the same line"), ("def f(x):\n    return gcd(x, x)", "only for what should hold"),
            ("def g(x):\n    if x > 0:\n        return 1\ndef f(x):\n    return g(x)", "without a \"return\""),
            ("def f(x, x):\n    return x", "different names"), ("def len(x):\n    return x", "already means"),
            ("def f(x):\n    x, y = 1\n    return x", "can't get")]:
        try:
            Program(text)
            assert False, text
        except ValueError as error:
            assert what in str(error), (text, str(error))
    P = Program("def f(a, i):\n    requires i < 5\n    return a[i] // i")
    assert P([4, 6], 1) == 6 and P.name == "f" and P.functions == ("f",) and repr(P) == "<Program f(a, i)>"
    raises(ArithmeticError, P, [4, 6], 2)
    raises(ArithmeticError, P, [4, 6], 0)
    raises(ArithmeticError, P, [4, 6], 7)
    raises(TypeError, P, [4, 6])
    raises(TypeError, P, [4, 0.5], 1)
    raises(TypeError, P, 3, 1)
    v = P.verify()
    assert v.is_right is False and isinstance(v, Verification) and repr(v) == "<verification of f: wrong>"
    raises(ArithmeticError, Program("def f(x):\n    while 0 < 1:\n        x += 1\n    return x"), 1)


def test_examples_of_methods():
    method_examples(TransitionSystem, TemporalFormula, Program, Verification, Trace)


if __name__ == "__main__":
    run(globals())
