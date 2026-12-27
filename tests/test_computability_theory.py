"""Turing machines, busy beavers, lambda terms, recursive functions, register machines and numbers for programs.

Run it with: python tests/test_computability_theory.py
"""

import operator
from random import Random

from checks import raises, run
from ashmath import (
    busy_beaver, busy_beaver_search, cantor_pair, cantor_unpair, decode_list, encode_list, fractran, LambdaTerm,
    post_correspondence, RecursiveFunction, RegisterMachine, TuringMachine)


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


if __name__ == "__main__":
    run(globals())
