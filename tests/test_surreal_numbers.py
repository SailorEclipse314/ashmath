"""Surreal numbers: arithmetic, sign expansions both ways, birthdays and the simplest number between two others.

Run it with: python tests/test_surreal_numbers.py
"""

import copy
import pickle
from random import Random

from checks import method_examples, raises, run

from ashmath import Fraction, Num, Ordinal, Surreal, omega, veblen

w = Surreal("w")
S = Surreal


def some(random, depth, dyadic=False):
    """A random surreal number."""
    total = S(0)
    for _ in range(random.randint(0 if depth < 2 else 1, 3)):
        r = Fraction(random.randint(-7, 7), random.choice([1, 1, 2, 4] if dyadic else [1, 1, 2, 3, 4, 7]))
        total += w**some(random, depth - 1, True) * r if depth and random.random() < 0.8 else S(r)
    return total


def simplest_dyadic(a, b):
    """The simplest number between two fractions, by going down the tree."""
    low, high, x = None, None, Fraction(0)
    while not a < x < b:
        if x <= a:
            low, x = x, x + 1 if high is None else (x + high) / 2
        else:
            high, x = x, x - 1 if low is None else (x + low) / 2
    return x


def test_field():
    random = Random(1)
    numbers = [some(random, 2) for _ in range(60)]
    for _ in range(300):
        a, b, c = (random.choice(numbers) for _ in range(3))
        assert a + b == b + a and a * b == b * a and (a + b) + c == a + (b + c) and (a * b) * c == a * (b * c)
        assert a * (b + c) == a * b + a * c and a - a == 0 and a + 0 == a * 1 == a
        assert (a < b) == (a + c < b + c) == (b - a > 0) and (a < b) + (a == b) + (a > b) == 1
        assert c <= 0 or (a < b) == (a * c < b * c)
        if b:
            assert a * b / b == a
            first = a.divide(b, 3)
            assert first * b == a or abs(a - first * b) < abs(a)
    assert sorted(numbers)[0] == min(numbers)


def test_known_numbers():
    assert 1 + w == w + 1 > w > w - 1 > w / 2 > w**Fraction(1, 2) > 10**100 and w - w == 0
    assert 0 < 1 / w < Fraction(1, 10**50) and (1 / w).is_infinitesimal() and w.is_infinite() and (-w).is_infinite()
    assert (w**2 - 1) / (w - 1) == w + 1 and (w + 1)**3 == w**3 + 3 * w**2 + 3 * w + 1 and (w**2 * 4)**Fraction(1, 2) == 2 * w
    assert w**w == S("w^w") == S(omega**omega) and w**-1 == 1 / w and omega**S("1/2") == S("w^(1/2)") and (w**w)**(1 / w) == w
    assert S("3 - 1/w").floor() == 2 and S("-1/2").floor() == -1 and S("w - 1/2").floor() == w - 1 and S("w/3").is_omnific_integer()
    assert S(Num(3)) == 3 and S(0.5) == Fraction(1, 2) and hash(S(3)) == hash(3) and hash(w) == hash(omega)
    assert omega == w and omega + w == 2 * w and w > omega * 0 and omega < w + 1 and omega > w - 1
    raises(ZeroDivisionError, lambda: w / 0)
    raises(ValueError, lambda: 1 / (w + 1))
    raises(ValueError, lambda: (w + 1)**Fraction(1, 2))
    raises(ValueError, lambda: (2 * w)**Fraction(1, 2))
    raises(TypeError, S, None)
    raises(TypeError, lambda: w + "1")


def test_ordinals():
    """+ and * of ordinals are the natural ones, and the birthday of an ordinal is itself."""
    random = Random(2)
    e0 = veblen(1, 0)
    found = [Ordinal(0), Ordinal(5), omega, omega**omega * 2 + 1, e0, e0 * omega + 3, veblen(2, 0), veblen(1, 0, 0) + e0, omega**(e0 + 1)]
    for a in found:
        assert S(a).ordinal() == a and S(a).birthday() == a and S(str(a)) == a and Surreal(-S(a)).birthday() == a
        for b in found:
            assert S(a) + S(b) == a.natural_sum(b) and S(a) * S(b) == a.natural_product(b) and (S(a) < S(b)) == (a < b)
    assert S(e0) - 1 < e0 and w**S(e0) == e0 and (S(e0) - 1).birthday() == e0 + 1 and (S(e0) / 2).birthday() == e0 * 2
    assert S.between([e0], [S(e0) + 1]) == S(e0) + Fraction(1, 2)
    raises(ValueError, S("w - 1").ordinal)
    assert not S("w/2").is_ordinal() and random


def test_signs():
    for day in range(6):
        numbers = S.born_by(day)
        assert len(numbers) == 2**(day + 1) - 1 and all(a < b for a, b in zip(numbers, numbers[1:]))
        assert all(x.birthday() <= day for x in numbers)
    known = {"0": [], "1/2": "+-", "3/4": "+-+", "w - 1": [("+", omega), ("-", 1)], "w*2": [("+", omega * 2)],
             "1/w": [("+", 1), ("-", omega)], "2/w": [("+", 1), ("-", omega), ("+", 1)], "1 + 1/w": [("+", 2), ("-", omega)],
             "1 - 1/w": [("+", 1), ("-", 1), ("+", omega)], "w/2": [("+", omega), ("-", omega)],
             "w^(1/2)": [("+", omega), ("-", omega**2)], "w^(-2)": [("+", 1), ("-", omega * 2)], "w^(-w)": [("+", 1), ("-", omega**2)],
             "w/4": [("+", omega), ("-", omega * 2)], "w - w^(1/2)": None}
    for text, signs in known.items():
        x = S(text)
        if signs is not None:
            assert S.from_signs(signs) == x, text
            assert isinstance(signs, str) or x.sign_expansion() == signs
        assert S.from_signs(x.sign_expansion()) == x
    assert S("1/3").birthday() == omega and S("1/3 + 1/w").birthday() == omega + 1 and S("1/3 - 1/w").birthday() == omega + 1
    raises(ValueError, S("1/3").sign_expansion)
    raises(ValueError, S.from_signs, "+x")
    assert S("2/3").signs(8) == "+-+-+-+-" and S("1/w").options(3) == ([0], [1, Fraction(1, 2)])


def test_signs_both_ways():
    """Signs give the number back, and compare like words where - comes before the end and + after it."""
    random = Random(3)
    numbers = [x for x in (some(random, 2, random.random() < 0.6) for _ in range(250))]
    from ashmath.surreal_numbers import signs, surreals
    for x in numbers:
        assert surreals._from_pieces(x._pieces()) == x, x
        assert (-x)._pieces() == signs.flipped(x._pieces())
    for a, b in zip(numbers, numbers[1:]):
        _, one, two = signs.compare(a._pieces(), b._pieces())
        value = [0 if not p else 1 if signs.unrolled(p)[0][0] == "+" else -1 for p in (one, two)]
        assert (a < b) == (value[0] < value[1]) and (a == b) == (value[0] == value[1]), (a, b)
    for _ in range(300):                                 # any signs are a number
        runs = [("+-"[(k + random.randint(0, 1)) % 2], random.choice([Ordinal(1), Ordinal(2), omega, omega + 1, omega**2, omega**2 + omega * 2, omega**omega]))
                for k in range(random.randint(1, 5))]
        assert S.from_signs(runs)._pieces() == signs.joined(runs), runs


def test_between():
    random = Random(4)
    for _ in range(300):
        a, b = sorted(Fraction(random.randint(-40, 40), random.choice([1, 2, 3, 5, 8])) for _ in range(2))
        if a < b:
            assert S.between([a], [b]) == simplest_dyadic(a, b), (a, b)
    numbers = sorted({some(random, 2) for _ in range(120)})
    for _ in range(200):
        i, j = sorted(random.sample(range(len(numbers)), 2))
        a, b = numbers[i], numbers[j]
        x = S.between([a], [b])
        assert a < x < b and all(x.birthday() <= c.birthday() for c in numbers[i + 1:j]), (a, b, x)
        assert S.between(a) > a and S.between([], b) < b
    assert S.between([w], []) == w + 1 and S.between([5], [w]) == 6 and S.between([0], [1 / w]) == 1 / (2 * w)
    assert S("{0 | }") == 1 and S("{ | }") == 0 and S("{1, 2 | w - 1}") == 3 and S("{w/2 | w}") == w - 1
    for x in numbers:                                    # the options of a number give it back
        if x.is_real() and x.birthday() < 10:
            assert S.between(*x.options()) == x
    raises(ValueError, S.between, [1], [1])


def test_text():
    random = Random(5)
    for _ in range(100):
        x = some(random, 2)
        assert S(str(x)) == x and copy.deepcopy(x) == x and pickle.loads(pickle.dumps(x)) == x and hash(S(str(x))) == hash(x)
    assert str(S("w^2*3 - w/2 + 1/3 - 1/w")) == "3*w^2 - 1/2*w + 1/3 - w^(-1)" and S("-w^2") == -(w**2) and S("ω") == w
    assert S("e_0 - 1") + 1 == veblen(1, 0) and S("phi(w, 0)/2") * 2 == veblen(omega, 0) and S("0.25") == Fraction(1, 4)
    e0 = S("e_0")
    assert pickle.loads(pickle.dumps(e0)) == e0 and copy.deepcopy(e0 + 1) == e0 + 1
    for wrong in ("", "w +", "x", "{0, 1", "(w", "w w", "{1 | 0}"):
        raises(ValueError, S, wrong)


def test_method_examples():
    method_examples(Surreal)


if __name__ == "__main__":
    run(globals())
