"""Turing machines of many kinds, busy beavers, lambda terms, the pi-calculus, recursive functions, register machines and numbers for programs.

Run it with: python tests/test_computability_theory.py
"""

import copy
import operator
import pickle
from random import Random

from checks import method_examples, raises, run
from ashmath import (
    busy_beaver, busy_beaver_search, cantor_pair, cantor_unpair, decode_list, encode_list, fractran, inf, isprime, LambdaMuTerm, LambdaTerm,
    MultitapeTuringMachine, NondeterministicTuringMachine, Num, OracleTuringMachine, PiProcess, post_correspondence, ProbabilisticTuringMachine,
    Proposition, QuantumTuringMachine, RecursiveFunction, RegisterMachine, sqrt, TuringMachine)
from ashmath.core.fraction import Fraction


def test_turing():
    """Random machines against a simple simulation, and halts() against running them for longer."""
    random, seen = Random(1), {True: 0, False: 0, None: 0}
    for _ in range(600):
        n = random.randint(2, 4)
        text = "_".join("".join("---" if random.random() < 0.12 else random.choice("01") + random.choice("LR")
                                + "ABCD"[random.randrange(n)] for _ in range(2)) for _ in range(n))
        m = TuringMachine(text, start="A")
        tape = "".join(random.choice("01") for _ in range(random.randint(0, 6)))
        cells, state, head, k = dict(enumerate(tape)), "A", 0, 0
        while k < 200 and (state, cells.get(head, "0")) in m.rules:
            cells[head], move, state = m.rules[state, cells.get(head, "0")]
            head += 1 if move == "R" else -1
            k += 1
        found = m.run(tape, 200)
        assert (found.steps, found.state, found.head) == (k, state, head), (text, tape)
        assert found.tape == "".join(cells.get(i, "0") for i in range(min(cells, default=0), max(cells, default=0) + 1)).strip("0")
        assert len(m.history(tape, 200)) == k + 1
        halts = m.halts(tape, 300)
        seen[halts] += 1
        if halts is not None:
            assert m.run(tape, 3000).halted == halts, (text, tape)
    assert seen[True] > 100 and seen[False] > 100


def test_turing_machines():
    same = TuringMachine([("go", "a", "_", "R", "find b"), ("go", "_", "_", "N", "yes"), ("find b", "a", "a", "R", "find b"),
                          ("find b", "b", "b", "R", "find b"), ("find b", "_", "_", "L", "last"), ("last", "b", "_", "L", "back"),
                          ("back", "a", "a", "L", "back"), ("back", "b", "b", "L", "back"), ("back", "_", "_", "R", "go")],
                         accept=["yes"])
    assert [same.accepts(word) for word in ("", "ab", "aaabbb", "aab", "ba", "abb")] == [True, True, True, False, False, False]
    assert TuringMachine({("A", "_"): ("_", "R", "A"), ("A", "x"): ("x", "N", "end")}).halts() is False      # along the tape
    assert same.picture("ab", 3)[-1] and same.graph().is_connected()
    for text in ("1RB1LB_1LA1RZ", "1RB---_1LA0RB"):
        assert str(TuringMachine(text)) == text
    for wrong in ("1RB1LB_1L", "xyz", "1RB2XB_1LA1RZ"):
        raises(ValueError, TuringMachine, wrong)
    raises(ValueError, TuringMachine, {("a", "0"): ("0", "X", "b")})
    raises(ValueError, TuringMachine, [("a", "0", "0", "L", "b"), ("a", "0", "1", "L", "b")])


def test_busy_beavers():
    assert [busy_beaver(n).run().steps for n in range(1, 5)] == [1, 6, 21, 107]
    assert [busy_beaver(n).run().count("1") for n in (2, 4)] == [4, 13] and busy_beaver(2, 3).run().steps == 38
    assert not busy_beaver(5).run(steps=10_000).halted
    two, three = busy_beaver_search(2), busy_beaver_search(3, steps=200)
    assert two.steps == 6 and not two.undecided and three.steps == 21 and three.machine.run().steps == 21
    raises(ValueError, busy_beaver, 6)


def some_term(random, depth, names):
    r = random.random()
    if not depth or r < 0.25:
        return random.choice(names + ["a"])
    if r < 0.6:
        name = random.choice("xyz")
        return f"(\\{name}. {some_term(random, depth - 1, names + [name])})"
    return f"({some_term(random, depth - 1, names)} {some_term(random, depth - 1, names)})"


def test_lambda():
    random, typed = Random(2), 0
    for _ in range(800):
        term = LambdaTerm(some_term(random, 5, ["b"]))
        assert LambdaTerm(str(term)) == term, term
        steps = term.steps(60)
        if steps[-1].is_normal():                          # one step at a time, and all at once
            normal = term.normal_form()
            assert normal == steps[-1] and LambdaTerm(str(normal)) == normal and normal.step() == normal
        if term.type():
            typed += 1
            assert term.normal_form().is_normal()
        combined = LambdaTerm(term.combinators())
        assert combined.free_variables() == term.free_variables()
    assert typed > 100
    assert LambdaTerm(LambdaTerm(r"\x y. y x").combinators())("a", "b").normal_form() == LambdaTerm("b a")
    assert LambdaTerm(r"\x. y x").substitute("y", "x") == LambdaTerm(r"\z. x z")
    assert LambdaTerm("f x", f=r"\z. z z").normal_form() == LambdaTerm("x x") and LambdaTerm("f x").size() == 3


def test_lambda_numbers():
    for text, right in [("PLUS 3 4", 7), ("TIMES 6 7", 42), ("POWER 2 10", 1024), ("PRED 5", 4), ("PRED 0", 0), ("MINUS 9 4", 5),
                        ("MINUS 3 5", 0), ("FACTORIAL 5", 120), ("FIRST (PAIR 1 2)", 1), ("SECOND (PAIR 1 2)", 2), ("SUCC 0", 1)]:
        assert LambdaTerm(text).to_int() == right, text
    assert [LambdaTerm(n).to_int() for n in (0, 1, 2, 3000)] == [0, 1, 2, 3000]
    assert LambdaTerm("AND TRUE (NOT FALSE)").to_bool() and not LambdaTerm("LEQ 4 3").to_bool()
    assert LambdaTerm("IF (IS_ZERO 0) a OMEGA").normal_form() == LambdaTerm("a")
    assert [LambdaTerm(name).type() for name in ("I", "K", "Y")] == ["a -> a", "a -> b -> a", None]
    raises(ValueError, LambdaTerm("OMEGA").normal_form, 1000)
    raises(ValueError, LambdaTerm("a").to_int)
    for wrong in ("", "(", r"\x", r"\. x", "a)", r"\x x"):
        raises(ValueError, LambdaTerm, wrong)


def test_recursive():
    known = {"add": operator.add, "multiply": operator.mul, "power": operator.pow, "subtract": lambda a, b: max(a - b, 0),
             "distance": lambda a, b: abs(a - b), "is equal": operator.eq, "is less": operator.lt,
             "remainder": lambda a, b: a % b if b else a, "quotient": lambda a, b: a // b if b else 0}
    for name, right in known.items():
        f = RecursiveFunction(name)
        assert f.is_primitive and f.inputs == 2
        for a in range(6):
            for b in range(5):
                assert f(a, b) == right(a, b), (name, a, b)
    R = RecursiveFunction
    assert R("factorial")(6) == 720 and [R("predecessor")(n) for n in range(3)] == [0, 0, 1] and R.constant(5, 2)(1, 1) == 5
    never = R.successor().of(R.projection(2, 1)).smallest()
    assert not never.is_primitive
    raises(ValueError, never, 3, steps=1000)
    raises(ValueError, R, "nothing")
    raises(ValueError, R("add").of, R.zero())
    raises(ValueError, R.recursion, R.zero(), R.zero())
    raises(TypeError, R("add"), 1)


def test_registers():
    for n in range(3000):
        assert encode_list(decode_list(n)) == n and cantor_pair(*cantor_unpair(n)) == n
        m = RegisterMachine.from_number(n)
        if m.registers == tuple(f"r{k}" for k in range(len(m.registers))):       # the first ones come first
            assert m.number() == n
        if n:
            one, two = m.run(steps=50, r0=3), RegisterMachine(str(m)).run(steps=50, r0=3)
            assert one.registers == two.registers and one.halted == two.halted, n
    halve = RegisterMachine("""
        loop: dec a else end        # two from a for each one in b
              dec a else odd
              inc b
              goto loop
        odd:  inc odd_one
        end:  halt""")
    assert halve.run(a=11).registers == {"a": 0, "b": 5, "odd_one": 1} and halve.run(a=8)["b"] == 4
    assert not RegisterMachine("x: goto x").run(steps=10).halted
    for wrong in ("inc", "goto nowhere", "dec a", "a: inc x\na: inc x"):
        raises(ValueError, RegisterMachine, wrong)


def test_small_languages():
    assert fractran("3/2", 2**3 * 3**4)[-1] == 3**7 and fractran(["1/1"], 5, 3) == [5] * 4
    raises(ValueError, fractran, ["0"], 1)
    raises(ValueError, fractran, ["1/2"], 0)
    assert post_correspondence([("a", "baa"), ("ab", "aa"), ("bba", "bb")]) == [2, 1, 2, 0]
    assert post_correspondence([("ab", "a"), ("b", "bb")]) == [0, 1] and post_correspondence([("a", "b")]) is None
    pairs = [("1", "101"), ("10", "00"), ("011", "11")]
    found = post_correspondence(pairs)
    assert "".join(pairs[k][0] for k in found) == "".join(pairs[k][1] for k in found)
    raises(ValueError, post_correspondence, ["ab"])


def random_rules(random, choices):
    """Rules (state, sign, write, move, next state) for the signs 0, 1 and _, with up to so many for each case."""
    return [(p, a, random.choice("01_"), random.choice("LRN"), random.choice("ABC")) for p in "ABC" for a in "01_"
            for _ in range(random.randint(0, choices))]


def test_several_tapes():
    random = Random(2)
    for _ in range(300):                                   # with one tape it is an ordinary machine
        rules = random_rules(random, 1)
        if not rules:
            continue
        tape = "".join(random.choice("01") for _ in range(4))
        one, many = TuringMachine(rules, "A", "B").run(tape, 60), MultitapeTuringMachine(rules, "A", "B").run(tape, steps=60)
        assert (one.halted, one.accepted, one.steps, one.state, one.head, one.tape) == (
            many.halted, many.accepted, many.steps, many.state, many.heads[0], many.tapes[0]), rules
    # Adds two binary numbers, which start with the last digit, on a third tape.
    rules = {}
    for carry in "01":
        for a in "01_":
            for b in "01_":
                n = sum(x == "1" for x in (a, b, carry))
                if a + b != "__" or carry == "1":
                    rules[carry, a + b + "_"] = (a + b + str(n % 2), "RRR", str(n // 2))
    add = MultitapeTuringMachine(rules, start="0", accept="0")
    for a, b in ((0, 1), (7, 9), (123456, 987654321), (255, 1)):
        run = add.run(f"{a:b}"[::-1], f"{b:b}"[::-1])
        assert int(run.tapes[2][::-1], 2) == a + b and run.accepted
    assert add.run("1", "1", steps=0).steps == 0 and add.accepts("11", "1", steps=1) is None
    assert add.history("1", "1", steps=1) == [("0", (0, 0, 0), ["1", "1", ""]), ("1", (1, 1, 1), ["1", "1", "0"])]
    # Two heads on one tape: one goes to the end, and then they compare from both sides.
    both = MultitapeTuringMachine([("go", "aa", "aa", "NR", "go"), ("go", "ab", "ab", "NR", "go"), ("go", "ba", "ba", "NR", "go"),
                                   ("go", "bb", "bb", "NR", "go"), ("go", "a_", "a_", "NL", "same"), ("go", "b_", "b_", "NL", "same"),
                                   ("same", "aa", "aa", "RL", "same"), ("same", "bb", "bb", "RL", "same"), ("same", "__", "__", "NN", "yes")],
                                  accept="yes", heads=[0, 0])
    for word in ("abba", "aba", "ab", "aab", "b", "abab"):
        assert both.accepts(word) == (word == word[::-1]), word
    clash = MultitapeTuringMachine([("A", "00", "10", "NN", "B")], heads=[0, 0])
    assert clash.run("0").tapes == ["1"]                   # a new sign counts more than one that stays
    for wrong in ({("A", "0"): ("00", "R", "B")}, {("A", "0"): ("0", "X", "B")}, [("A", "0", "0", "R", "B"), ("A", "0", "1", "R", "B")]):
        raises(ValueError, MultitapeTuringMachine, wrong)
    raises(ValueError, MultitapeTuringMachine, [("A", "0", "0", "R", "B")], heads=[1])
    raises(ValueError, add.run, "1", "1", "1", "1")


def test_oracles():
    rules = [("A", "1_", "11", "RR", "A"), ("A", "__", "__", "NN", "ask"), ("no", "__", "_1", "NN", "ask")]
    m = OracleTuringMachine(rules, {"1111", "1"}, accept="yes")
    assert m.accepts("1111") and m.run("1111").questions == [("1111", True)]
    run = m.run("11")
    assert run.questions == [("11", False), ("1", True)] and run.accepted
    halting = OracleTuringMachine([("A", "x_", "xx", "NN", "ask")], lambda word: TuringMachine("1RB1LB_1LA1RZ").halts(), accept="yes")
    assert halting.accepts("x") and halting.run("x", steps=1).halted is False
    assert sorted(p for p, _, text in m._arrows()[0] if text in ("yes", "no")) == ["ask", "ask"]
    raises(ValueError, OracleTuringMachine, [("ask", "__", "__", "NN", "A")], set())
    raises(TypeError, OracleTuringMachine, rules, 5)


def test_nondeterministic():
    random = Random(3)
    for _ in range(300):
        rules = random_rules(random, 2)
        if not rules:
            continue
        m = NondeterministicTuringMachine(rules, "A", "B")
        table = {}
        for p, a, *rest in rules:
            table.setdefault((p, a), set()).add(tuple(rest))
        tape = "".join(random.choice("01") for _ in range(3))
        # All ways of up to 6 steps, without looking for what is the same.
        now, accepted, counts = [("A", 0, dict(enumerate(tape)))], None, []
        for k in range(7):
            counts.append(len(now))
            later = []
            for p, head, cells in now:
                several = table.get((p, cells.get(head, "_")), ())
                if not several and p == "B" and accepted is None:
                    accepted = k
                later += [(q, head + {"L": -1, "R": 1, "N": 0}[move], {**cells, head: b}) for b, move, q in several]
            now = later
        assert m.ways(tape, 6) == counts, rules
        found = m.accepts(tape, 6)
        assert found is True if accepted is not None else found in (False, None), (rules, tape)
        if accepted is not None:
            assert len(m.way(tape)) == accepted + 1
        if found is False:
            assert m.way(tape) is None
    always = NondeterministicTuringMachine([("A", "_", "_", "R", "A")], accept="B")
    assert always.accepts("") is False and always.is_deterministic()
    guess = NondeterministicTuringMachine({("A", "_"): [("0", "R", "A"), ("1", "R", "A"), ("_", "N", "B")]}, accept="B")
    assert guess.accepts("") and not guess.is_deterministic() and guess.ways("", 3) == [1, 3, 6, 12]
    raises(ValueError, guess.outputs, "", 5)
    few = NondeterministicTuringMachine([("A", "_", "0", "N", "B"), ("A", "_", "1", "N", "C")])
    assert few.outputs("") == {"0", "1"} and few.accept == frozenset()
    raises(ValueError, NondeterministicTuringMachine, [("A", "0", "0", "X", "B")])


def test_probabilistic():
    random = Random(4)
    for _ in range(60):
        rules, sums = [], {}
        for p in "ABC":
            for a in "01_":
                n = random.randint(0, 2)
                chances = [Fraction(1)] if n == 1 else [Fraction(1, 3), Fraction(2, 3)][:n]
                rules += [(p, a, x, random.choice("01_"), random.choice("LRN"), random.choice("ABC")) for x in chances]
        if not rules:
            continue
        m = ProbabilisticTuringMachine(rules, "A", "B")
        table = {}
        for p, a, *rest in rules:
            table.setdefault((p, a), []).append(rest)

        def ways(p, head, cells, steps, chance):
            several = table.get((p, cells.get(head, "_")), ())
            if not several:
                sums["yes" if p == "B" else "no"] = sums.get("yes" if p == "B" else "no", 0) + chance
            elif steps:
                for x, b, move, q in several:
                    ways(q, head + {"L": -1, "R": 1, "N": 0}[move], {**cells, head: b}, steps - 1, chance*x)
        ways("A", 0, {0: "1"}, 7, Fraction(1))
        found = m.after(7, "1")
        assert (found.accepted, found.rejected) == (sums.get("yes", 0), sums.get("no", 0)), rules
        assert found.accepted + found.rejected + found.running == 1 and sum(found.tapes.values()) == 1 - found.running
        try:
            last = m.in_the_long_run("1", most=200)
        except ValueError:
            continue
        later = m.after(300, "1")
        assert abs(last.accepted - later.accepted) <= later.running and last.accepted >= later.accepted and last.running <= later.running
    # A walk between 0 and 3 from 1, with equal chances: it gets to 3 with the probability 1/3, after 2 steps on average.
    walk = ProbabilisticTuringMachine({(k, "_"): [("1/2", "_", "N", k - 1), ("1/2", "_", "N", k + 1)] for k in (1, 2)}, accept=[3])
    end = walk.in_the_long_run()
    assert (end.accepted, end.rejected, end.running, end.steps) == (Fraction(1, 3), Fraction(2, 3), 0, 2)
    assert sum(bool(walk.run(seed=k).accepted) for k in range(3000)) in range(900, 1100)
    lost = ProbabilisticTuringMachine([("A", "_", "1/4", "_", "N", "B"), ("A", "_", 0.75, "_", "N", "C"), ("C", "_", 1, "_", "N", "C")], accept="B")
    end = lost.in_the_long_run()
    assert (end.accepted, end.running, end.steps) == (Fraction(1, 4), Fraction(3, 4), inf)
    raises(ValueError, ProbabilisticTuringMachine, [("A", "_", "1/2", "_", "N", "B")])
    forever = ProbabilisticTuringMachine([("A", "_", 1, "1", "R", "A")])
    raises(ValueError, forever.in_the_long_run)


def test_quantum():
    h = 1/sqrt(2)
    # A quantum walk: the coin is the state, and heads and tails go to different sides.
    walk = QuantumTuringMachine([("right", "_", h, "_", "R", "right"), ("right", "_", h, "_", "L", "left"),
                                 ("left", "_", h, "_", "R", "right"), ("left", "_", -h, "_", "L", "left")])
    assert walk.after(3).places() == {-3: Num("0.125"), -1: Num("0.125"), 1: Num("0.625"), 3: Num("0.125")}
    for steps in (10, 31):
        found = walk.after(steps)
        assert round(found.running, 40) == 1 and round(sum(found.places().values()), 40) == 1
    # What is allowed must keep the lengths and angles of everything, which is checked here with rows of cells.
    random, good, bad = Random(5), 0, 0
    choices = [(b, move, q) for b in "01" for move in "LR" for q in "AB"]
    for _ in range(3000):
        rules = []
        for p in "AB":
            for a in "01":
                one, two = random.sample(choices, 2)
                rules += [(p, a, 1, *one)] if random.random() < 0.5 else [(p, a, h, *one), (p, a, random.choice((h, -h)), *two)]
        if random.random() < 0.1:                          # all moves into a state come from one side, and the rest is a rotation
            to = random.sample([(b, move, q) for q, move in zip("AB", random.choice(("LL", "LR", "RL", "RR"))) for b in "01"], 4)
            rules = [(p, a, x, *to[2*(p == "B") + k]) for p in "AB" for a in "01" for k, x in enumerate((h, h if a == "0" else -h))]
        table = {}
        for p, a, x, *rest in rules:
            table.setdefault((p, a), []).append((x, *rest))
        after = []
        for head in (3, 4, 5):
            for p in "AB":
                for k in range(8):                         # the cells 3 to 5, and the others stay as they are
                    cells, state = f"{k:03b}", {}
                    for x, b, move, q in table[p, cells[head - 3]]:
                        new = cells[:head - 3] + b + cells[head - 2:], head + (1 if move == "R" else -1), q
                        state[new] = state.get(new, 0) + x
                    after.append(state)
        right = all(abs(sum((x*other.get(to, 0) for to, x in one.items()), Num(0)) - (i == j)) < Num(10)**-40
                    for i, one in enumerate(after) for j, other in enumerate(after[:i + 1]))
        if (good > 5 and right) or (bad > 30 and not right):
            continue
        try:
            m = QuantumTuringMachine(rules)
        except ValueError:
            assert not right, rules
            bad += 1
            if bad > 30 and good > 3:
                break
        else:
            assert right, rules
            good += 1
            end = m.after(5, "0110")
            assert round(end.accepted + end.rejected + end.running, 40) == 1
    assert good > 3 and bad > 30
    i = Num(0, 1)
    phase = QuantumTuringMachine([("A", "0", i, "0", "R", "B"), ("B", "1", i, "1", "N", "C")], accept="C")
    assert phase.after(1, "01").amplitudes == {("B", 1, "01"): i} and phase.after(2, "01").accepted == 1
    raises(ValueError, QuantumTuringMachine, [("A", "0", h, "0", "R", "B")])


def random_term(random, size, bound=(), labels=None):
    """The text of a random lambda term, or with labels of a lambda-mu term."""
    if size <= 1:
        return random.choice(bound + ("y",))
    kind = random.choice(["lam", "app", "app"] + ["mu"] * 2 * (labels is not None))
    if kind == "lam":
        x = f"x{len(bound)}"
        return f"(\\{x}. {random_term(random, size - 1, bound + (x,), labels)})"
    if kind == "mu":
        a = f"a{len(labels)}"
        inside = labels + (a,)
        return f"(mu {a}. [{random.choice(inside)}] {random_term(random, size - 1, bound, inside)})"
    k = random.randint(1, size - 1)
    return f"({random_term(random, k, bound, labels)} {random_term(random, size - k, bound, labels)})"


def test_orders_of_steps():
    random, ended = Random(6), 0
    for _ in range(400):
        term = LambdaTerm(random_term(random, 10))
        try:
            right = term.normal_form(2000)
        except ValueError:
            continue
        for order in ("name", "value", "inside"):
            try:
                found = term.evaluate(order, 200)
            except ValueError:
                continue
            ended += 1
            assert found.normal_form() == right, (term, order)
            assert order != "inside" or found == right
            assert found.step(order) == found and term.steps(300, order)[-1] == found
    assert ended > 900
    assert LambdaTerm(r"(\x. x x) ((\y. y) a)").step("value") == LambdaTerm(r"(\x. x x) a")
    assert LambdaTerm(r"(\x. x x) ((\y. y) a)").step("name") == LambdaTerm(r"(\y. y) a ((\y. y) a)")
    assert LambdaTerm(r"\x. (\y. y) x").evaluate("value") == LambdaTerm(r"\x. (\y. y) x")
    raises(ValueError, LambdaTerm("y").step, "backwards")


def test_lambda_mu():
    random, typed = Random(7), 0
    for _ in range(1500):
        term = LambdaMuTerm(random_term(random, 9, (), ()))
        assert LambdaMuTerm(str(term)) == term, term
        says = term.type()
        if says is None:
            continue
        typed += 1
        if not term.free_variables():
            assert Proposition(says).is_tautology(), (term, says)
        steps = term.steps(200)
        assert steps[-1].is_normal()                       # what has a type comes to an end
        meaning = term.to_lambda().normal_form()
        for later in steps[1:]:
            assert later.to_lambda().normal_form() == meaning, (term, later)
    assert typed > 200
    for _ in range(300):                                   # without mu it is the lambda calculus
        text = random_term(random, 9)
        assert LambdaMuTerm(text).type() == LambdaTerm(text).type()
        assert str(LambdaMuTerm(text).step()) == str(LambdaTerm(text).step()) or LambdaTerm(str(LambdaMuTerm(text).step())) == LambdaTerm(text).step()
    twice = LambdaMuTerm(r"\f. mu a. [b] (f (\x. mu d. [a] x))")          # from (p -> q) -> q to p, if b gets a q
    assert twice.type() == "((a -> b) -> c) -> a" and twice.free_labels() == {"b"}
    assert LambdaMuTerm("(mu a. [b] x) y z").normal_form() == LambdaMuTerm("mu a. [b] x")
    assert LambdaMuTerm("(mu a. [a] x) y").normal_form() == LambdaMuTerm("x y")
    assert LambdaMuTerm("mu a. [a] (mu b. [a] x)").normal_form() == LambdaMuTerm("x")
    for wrong in ("mu a. x", "mu a [a] x", "\\. x", "(x", "x)", ""):
        raises(ValueError, LambdaMuTerm, wrong)


def random_process(random, size, names=("a", "b")):
    """The text of a random process where everything starts with an action."""
    if size <= 0:
        return "0"
    kind, x, y, new = random.choice("iiooo+|nt!"[:9]), random.choice(names), random.choice(names), f"n{len(names)}"
    if kind == "i":
        return f"{x}({new}).{random_process(random, size - 1, names + (new,))}"
    if kind == "o":
        return f"{x}<{y}>.{random_process(random, size - 1, names)}"
    if kind == "t":
        return f"tau.{random_process(random, size - 1, names)}"
    if kind == "n":
        return f"(new {new}. {random_process(random, size - 1, names + (new,))})"
    a, b = (random_process(random, size // 2, names) for _ in "ab")
    return f"({a} | {b})" if kind == "|" else f"(tau.{a} + {x}<{y}>.{b})"


def test_pi_calculus():
    random = Random(8)
    for _ in range(250):
        p, q, r = (random_process(random, random.randint(0, 5)) for _ in "pqr")
        P = PiProcess(p)
        assert PiProcess(str(P)) == P and hash(PiProcess(str(P))) == hash(P), p
        assert all(PiProcess(str(one)) == one for one in P.next()), p
        assert PiProcess(f"({p} | {q}) | {r}") == PiProcess(f"{r} | ({q} | {p} | 0)") == P | q | r
        assert PiProcess(f"new c. ({p} | c<c>)") == PiProcess(f"(new d. d<d>) | {p}")
        assert P.is_bisimilar(f"new c. {p}") and P.is_bisimilar(f"({p}) | new c. c<a>.{q}")
        assert P.is_bisimilar(f"tau.{p}", weak=True) in (True, None)
        # Two things at the same time are the same as one first and then the other, or both together.
        x, y = random.choice("ab"), random.choice("ab")
        apart = f"{x}<a>.({p} | {y}(z).{q}) + {y}(z).({x}<a>.{p} | {q})" + (f" + tau.({p} | {q})" if x == y else "")
        found = PiProcess(f"{x}<a>.{p} | {y}(z).{q}").is_bisimilar(apart)
        assert found in (True, None), (p, q)
    law = "a<b>.(c<> + d<>)", "a<b>.c<> + a<b>.d<>"
    assert PiProcess(law[0]).is_bisimilar(law[1]) is False and PiProcess(law[0]).is_bisimilar(law[1], weak=True) is False
    assert PiProcess("tau.a<> + b<>").is_bisimilar("a<> + b<>", weak=True) is False           # b can be gone without a sign
    # Who gets a new name can tell it from all others. And a name that is received can be one that is known.
    assert PiProcess("new x. a<x>").is_bisimilar("a<b>") is False
    assert PiProcess("a(x).b(y).[x = y] c<>").is_bisimilar("a(x).b(y)") is False
    assert PiProcess("a(x).(x<> | b())").is_bisimilar("a(x).(x<>.b() + b().x<>)") is False   # x can be b
    assert PiProcess("a(x).(x<> | b())").is_bisimilar("a(x).(x<>.b() + b().x<> + [x = b] tau)")
    assert PiProcess("new x. a<x>.x(y)").is_bisimilar("new x. a<x>.x(y)")
    assert PiProcess("!a<>").is_bisimilar("!a<> | !a<>") and PiProcess("!a<>").is_bisimilar("!a<> | a<>")
    assert PiProcess("!(a<> | a())").next() and len(PiProcess("a<b> | a<c> | a(x).x<>").next()) == 2
    # Numbers and a loop: a counter with a secret channel that adds 1 three times.
    count = PiProcess("new s. (s<> | s().out<>.s<> | s().out<>.s<>)")
    assert [str(one) for one in count.ends()] == ["new s.(out<>.s<> | s().out<>.s<>)"]
    assert PiProcess("x(y, z).y<z> | x<a, b>").ends() == [PiProcess("a<b>")] and not PiProcess("x(y, z) | x<a>").next()
    assert PiProcess("new x. a<x>").actions()[0][0] == "a<_1>" and PiProcess("a(x, y)").actions()[0][0] == "a(_1, _2)"
    assert PiProcess("[a = b] c<> | a<b>").free_names() == {"a", "b", "c"}
    raises(ValueError, PiProcess("!tau.a<>").reachable, 10)
    assert PiProcess("!tau.a<>").is_bisimilar("!tau.b<>", most=20) in (False, None)
    for wrong in ("a<b", "a", "(a<> | b<>) + c<>", "new . a<>", "a(x, x)", "a<b>..0", "[a = b] (a<> | b<>)", ""):
        raises(ValueError, PiProcess, wrong)


def test_examples_of_new_methods():
    for m in (MultitapeTuringMachine([("A", "0", "1", "R", "B")]), NondeterministicTuringMachine([("A", "0", "1", "R", "B")]),
              ProbabilisticTuringMachine([("A", "0", 1, "1", "R", "B")]), QuantumTuringMachine([("A", "0", 1, "1", "R", "B")]),
              LambdaMuTerm("mu a. [a] x"), PiProcess("new x. a<x>.x()")):
        assert str(pickle.loads(pickle.dumps(m))) == str(copy.deepcopy(m)) == str(m) and repr(m)
    method_examples(MultitapeTuringMachine, OracleTuringMachine, NondeterministicTuringMachine, ProbabilisticTuringMachine, QuantumTuringMachine,
                    LambdaMuTerm, PiProcess)


if __name__ == "__main__":
    run(globals())
