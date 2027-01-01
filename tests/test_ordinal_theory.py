"""Ordinals past epsilon_0, cardinals, Goodstein's sequences, hydras and the hierarchies.

Run it with: python tests/test_ordinal_theory.py
"""

import copy
import pickle
from itertools import combinations
from random import Random

from checks import method_examples, raises, run
from ashmath import (
    Cardinal, fast_growing, goodstein_end, goodstein_sequence, graham_number, hardy, Hydra, LargeNumber, omega, Ordinal,
    slow_growing, veblen)

w = omega


def some_ordinals(random, count):
    """Different ordinals in order, many of them from veblen."""
    def one(depth):
        r = random.random()
        if not depth or r < 0.25:
            return Ordinal(random.randint(0, 3))
        if r < 0.5:
            return veblen(*[one(depth - 1) for _ in range(random.randint(1, 3))])
        return one(depth - 1) + one(depth - 1) if r < 0.75 else one(depth - 1) * one(depth - 1)
    return sorted({one(3) for _ in range(count)})


def test_order():
    found = some_ordinals(Random(1), 150)
    assert len(found) > 50
    for a, b in combinations(found, 2):
        assert a < b and not b < a and a != b, (a, b)
    for a in found:
        assert Ordinal(str(a)) == a and hash(Ordinal(str(a))) == hash(a), a
        assert pickle.loads(pickle.dumps(a)) == a == copy.deepcopy(a)


def test_arithmetic():
    """The laws that hold for all ordinals."""
    random = Random(2)
    found = some_ordinals(random, 150)
    for _ in range(1000):
        a, b, c = (random.choice(found) for _ in range(3))
        assert (a + b) + c == a + (b + c) and (a * b) * c == a * (b * c) and a * (b + c) == a * b + a * c
        assert a.natural_sum(b) == b.natural_sum(a) >= a + b
        assert a.natural_product(b) == b.natural_product(a) >= a * b
        if a >= b:
            assert b + (a - b) == a
        if b != 0:
            q, r = divmod(a, b)
            assert b * q + r == a and r < b and (a // b, a % b) == (q, r)
        if max(len(str(x)) for x in (a, b, c)) < 12:
            assert a**(b + c) == a**b * a**c and (a**b)**c == a**(b * c), (a, b, c)
    assert 2**w == w and (w + 1)**w == w**w and 2**(w**2 + 1) == w**w * 2 and w**2 - w == w**2
    raises(ValueError, lambda: w - (w + 1))
    raises(ZeroDivisionError, lambda: w // 0)


def test_limits():
    random = Random(3)
    found = some_ordinals(random, 150)
    for a in found:
        assert a.is_limit() + a.is_successor() + (a == 0) == 1
        if a.is_successor():
            assert a.predecessor() + 1 == a and a.cofinality() == 1
        if a.is_limit():
            steps = [a.step(n) for n in range(6)]
            assert all(x < y for x, y in zip(steps[1:], steps[2:])) and steps[-1] < a and a.cofinality() == w
            for b in random.sample(found, 20):             # nothing below a is above all steps
                assert b >= a or len(str(b)) > 25 or any(a.step(n) > b for n in (3, 6, 12, 300)), (a, b)
    raises(ValueError, w.predecessor)
    raises(ValueError, w.step, -1)


def test_veblen():
    e0 = veblen(1, 0)
    assert w**e0 == e0 == Ordinal("e_0") == Ordinal("ε_0") and e0.is_epsilon_number() and not (e0 + 1).is_epsilon_number()
    assert veblen(3) == w**3 and veblen(0, 0, 3) == w**3 and veblen(0, e0) == e0
    assert veblen(1, veblen(2, 0)) == veblen(2, 0) and veblen(1, veblen(2, 0) + 1) > veblen(2, 0)
    gamma = veblen(1, 0, 0)
    assert gamma == Ordinal("Gamma_0") and veblen(gamma, 0) == gamma and veblen(5, gamma) == gamma < veblen(gamma, 1)
    assert w**(e0 + 1) == e0 * w and (e0 * w).step(3) == e0 * 3 and veblen(1, 1).step(1) == w**(e0 + 1)
    raises(ValueError, veblen)
    raises(ValueError, Ordinal, "phi(1, 0")
    raises(ValueError, Ordinal, "e_")


def test_text():
    for text, value in (("veblen(w, 0)", veblen(w, 0)), ("phi(1,0,0,0)*2+w", veblen(1, 0, 0, 0) * 2 + w), ("epsilon_0", veblen(1, 0)),
                        ("ε₀", veblen(1, 0)), ("zeta_0", veblen(2, 0)), ("omega^omega + 3", w**w + 3), ("veblen(veblen(1, 0), 1)", veblen(veblen(1, 0), 1))):
        assert Ordinal(text) == value, text
    for wrong in ("veblen()", "veblen(w", "veblen w", "zeta", "omega omega"):
        raises(ValueError, Ordinal, wrong)


def test_logarithms():
    random = Random(7)
    found = [a for a in some_ordinals(random, 150) if a != 0]
    for _ in range(400):
        a, b = random.choice(found), random.choice(found[1:])
        c = a.log(b)
        assert b**c <= a < b**(c + 1), (a, b, c)
        total, last = Ordinal(0), None
        for power, digit in a.in_base(b):
            assert 0 < digit < b and (last is None or power < last)
            total, last = total + b**power * digit, power
        assert total == a, (a, b)
    assert (w**3 * 2).log() == 3 and Ordinal(100).log(10) == 2 and Ordinal(0).in_base(w) == []
    assert veblen(w, 0).steps(4) == [veblen(w, 0).step(n) for n in range(4)]
    raises(ValueError, w.log, 1)
    raises(ValueError, Ordinal(0).log)
    raises(ValueError, w.in_base, 1)
    raises(ValueError, w.steps, -1)


def test_from_base():
    for n in range(200):
        for base in (2, 3, 5):
            assert slow_growing(Ordinal.from_base(n, base), base) == n
    assert Ordinal.from_base(100, 3) == w**(w + 1) + w**2 * 2 + 1


def test_hierarchies():
    assert [hardy(w * k, 3) for k in range(4)] == [3, 6, 12, 24] and hardy(7, 5) == 12
    assert hardy(w**2 + w, 4) == fast_growing(2, 8) == 2048 and hardy("e_0", 3) == fast_growing(w, 3)
    assert hardy("w^3", 2) == fast_growing(3, 2) and hardy(w**2, 0) == 0
    assert slow_growing(w**w + w * 2 + 3, 5) == 5**5 + 13 and slow_growing(w, 0) == 0 and slow_growing(w**w, 0) == 1
    assert fast_growing("e_0", 2) == 8 and fast_growing(veblen(1, 0, 0), 4) > graham_number()
    assert str(LargeNumber("f_{e_0}(3)")) == "f_{e_0}(3)"


def test_goodstein():
    assert [goodstein_sequence(n) for n in range(4)] == [[0], [1, 0], [2, 2, 1, 0], [3, 3, 3, 2, 1, 0]]
    assert goodstein_sequence(4, 10) == [4, 26, 41, 60, 83, 109, 139, 173, 211, 253]
    assert goodstein_sequence(16, 3) == [16, 3**27 - 1, 50973998591214355139406377]
    for n in range(1, 40):
        try:
            falls = goodstein_sequence(n, 5, ordinals=True)
        except ValueError:                                 # too large to write down
            continue
        assert all(a > b for a, b in zip(falls, falls[1:]))
    assert [goodstein_end(n) - 2 for n in range(4)] == [len(goodstein_sequence(n)) for n in range(4)]
    assert LargeNumber("2^402653212") < goodstein_end(4) < LargeNumber("2^402653213")
    raises(ValueError, goodstein_sequence, 100, 20)
    raises(ValueError, goodstein_sequence, -1)


def test_hydras():
    # Numbers of cuts from Kirby and Paris, with n more parts in round n
    assert [len(Hydra.path(k).play(copies=lambda n: n)) - 1 for k in range(4)] == [0, 1, 3, 37]
    random = Random(4)
    h = Hydra("((())(()()))")
    for _ in range(60):
        if h.is_dead():
            break
        new = h.cut(random.choice(h.heads()), 2)
        assert new.ordinal() < h.ordinal() and Hydra(str(new)) == new
        h = new
    for a in (Ordinal(3), w**w + w * 2 + 1, w**(w**2 + 1) * 2):
        assert Hydra(a).ordinal() == a and Hydra(a).graph().is_tree()
    assert Hydra("()").is_dead() and Hydra("()").count_heads() == 0
    for wrong in ("", "(", "())", "()()", "x"):
        raises(ValueError, Hydra, wrong)
    raises(ValueError, Hydra, veblen(1, 0))
    raises(ValueError, Hydra("(())").cut, (0,), -1)
    raises(ValueError, Hydra("((()))").cut, (0,))


def test_cardinals():
    aleph, beth = Cardinal.aleph, Cardinal.beth
    n, c = aleph(0), beth(1)
    assert Cardinal(3) + 4 == 7 and Cardinal(2)**5 == 32 and 0 * n == 0 and n**0 == 1 and 1**n == 1 and 0**n == 0
    assert n + 1 == n * n == n and 2**n == n**n == c**n == aleph(1)**n == c and aleph(3)**aleph(3) == 2**aleph(3)
    assert beth("w")**n == 2**beth("w") == beth("w+1") and (2**aleph(1))**aleph(5) == 2**aleph(5)
    assert aleph(5) > aleph(4) > n > 10 and c > n and beth(2) > c
    signs = [(c, aleph(1), ">="), (c, aleph(2), "?"), (2**aleph(1), aleph(2), ">="), (2**aleph(1), c, ">="),
             (beth(2), 2**aleph(1), ">="), (beth("w"), 2**aleph(1), ">"), (aleph("w")**n, aleph("w"), ">"),
             (aleph("w")**n, c, ">="), (n, c, "<")]
    for a, b, sign in signs:
        back = {"<": ">", ">": "<", "<=": ">=", ">=": "<=", "?": "?"}[sign]
        assert a.compare(b) == sign and b.compare(a) == back, (a, b, a.compare(b))
        one, two = a.with_gch(), b.with_gch()              # one possible universe must fit
        assert sign == "?" or (one > two if sign == ">" else one >= two if sign == ">=" else one < two)
    raises(ValueError, lambda: c < aleph(2))
    raises(ValueError, c.successor)
    raises(ValueError, c.cofinality)
    raises(ValueError, Cardinal, "aleph")
    assert (aleph("w")**n).with_gch() == aleph("w+1") and (aleph(2)**n).with_gch() == aleph(2)
    assert aleph("w").cofinality() == n and aleph("w+1").is_regular() and not aleph("w").is_regular() and n.is_regular()
    assert aleph(3).successor() == aleph(4) and Cardinal(w * 2) == n and Cardinal(Ordinal(4)) == 4 and n.is_countable()
    for a in (n, c, aleph("w^2+1"), beth(w + 1), Cardinal(7)):
        assert Cardinal(str(a)) == a


def test_method_examples():
    method_examples(Ordinal, Cardinal, Hydra)


if __name__ == "__main__":
    run(globals())
