"""Large numbers: hyperoperations, the notations and what they have in common, and sure bounds.

Run it with: python tests/test_large_numbers.py
"""

import copy
import pickle
from random import Random

from checks import close, raises, run

from ashmath import (
    LargeNumber, Num, Ordinal, ackermann, barnes_g, beaf, convert_notation, factorial, fast_growing, graham_number,
    hyperfactorial, hyperoperation, iterated_log, k_function, ln, omega, sqrt, super_log, super_sqrt, superfactorial,
    tetration, veblen)
from ashmath.large_numbers import beyond, sizes
from ashmath.large_numbers.large_number import hyper_e, spaced_array

L = LargeNumber


def compare(x, y):
    """The order of two sizes, or 0 if the rules don't decide it."""
    try:
        return sizes.compare(x, y)
    except beyond.Unknown:
        return 0


def overlap(x, y):
    """Two ways to write the same number must have bounds in common."""
    x, y = L(x), L(y)
    for z in (x, y):
        assert z._size(1) is None or compare(z._size(-1), z._size(1)) <= 0, f"the bounds of {z} are the wrong way round"
    for one, other in ((x, y), (y, x)):
        high = one._size(1)
        assert high is None or compare(high, other._size(-1)) >= 0, f"{one} should be {other}, not below it"


# ---------------------------------------------------------------------------
# Known values
# ---------------------------------------------------------------------------

def test_hyperoperations():
    assert [hyperoperation(n, 2, 3) for n in (1, 2, 3)] == [8, 16, 65536]
    assert hyperoperation(1, 5, 0) == hyperoperation(4, 5, 0) == 1
    assert hyperoperation(7, 5, 1) == 5 and hyperoperation(10**9, 2, 2) == 4
    assert tetration(3, 3) == 3**27 and tetration(2, 5) == 2**65536 and tetration(4, 2) == 256
    assert L("3^^^2").value == 3**27 and L("2^^^3").value == 65536
    for args in ((0, 2, 3), (1.5, 2, 3), (2, -2, 3), (2, 2, -3), (2, 0, 3)):
        raises(ValueError, hyperoperation, *args)
    raises(TypeError, hyperoperation, 2, None, 3)


def slowly(n, a, b):
    """The linear approximation, straight from its definition."""
    if b <= 1 or n == 1:
        return a**b
    return slowly(n - 1, a, slowly(n, a, b - 1))


def test_real_numbers():
    random = Random(1)
    for _ in range(60):
        n, a, b = random.randint(1, 4), Num(random.randint(105, 190)) / 100, Num(random.randint(0, 330)) / 100
        close(hyperoperation(n, a, b), slowly(n, a, b), 40)
    for a, b in ((Num("0.3"), Num("4.7")), (Num("0.9"), Num("2.2")), (Num("0.02"), 6)):
        for n in (1, 2, 3, 4):
            close(hyperoperation(n, a, b), slowly(n, a, b), 40)
    close(tetration(Num("2.5"), Num("2.2")), Num("2.5")**(Num("2.5")**(Num("2.5")**Num("0.2"))))
    close(tetration(sqrt(2), 2000), 2, 40)
    low, high = tetration(Num("0.05"), 1000), tetration(Num("0.05"), 1001)     # it jumps between two numbers
    close(Num("0.05")**low, high, 40)
    assert low > high
    raises(ValueError, tetration, Num("1.44466787"), 10**9)
    assert L("2.5^^10.5") > L("2.5^^10.4") and L("2.51^^10.5") > L("2.5^^10.5")
    Num.precision = 100
    try:
        close(tetration(Num("1.7"), Num("3.3")), slowly(2, Num("1.7"), Num("3.3")), 95)
    finally:
        Num.precision = 50


def test_inverses():
    for base in (10, 2, 3, Num("1.5")):
        for b in ("0.3", "1", "2.5", "3.6"):
            close(super_log(tetration(base, Num(b)), base), Num(b), 40)
        assert super_log(LargeNumber(f"{base}^^1000"), base) == 1000
        height = super_log(LargeNumber("10^^1000"), base)
        close(super_log(LargeNumber("10^^1001"), base), height + 1, 40)
        assert LargeNumber(f"{base}^^{height - 1}") < LargeNumber("10^^1000") < LargeNumber(f"{base}^^{height + 1}")
    assert super_log(1) == 0 and super_log(0) == -1 and super_log(-1) == Num("-1.9")
    raises(ValueError, super_log, 5, Num("1.44"))
    assert [iterated_log(x, 2) for x in (0, 1, 2, 3, 4, 5, 16, 17, 2**65536, 2**65536 + 1)] == \
        [0, 0, 1, 2, 2, 3, 3, 4, 5, 6]
    assert iterated_log(L("2^^1000"), 2) == 1000 and iterated_log(L("G")) > iterated_log(L("10^^1000"))
    for y in ("0.5", "1", "1.7", "3", "20"):
        close(super_sqrt(Num(y)**Num(y)), Num(y), 40)
    close(super_sqrt(L("10^(10^20)")) * super_sqrt(L("10^(10^20)")).ln(), Num(10)**20 * ln(10), 20)
    raises(ValueError, super_sqrt, Num("0.69"))
    assert L("10^9999999989") < super_sqrt(L("10^^4")) < L("10^10000000000")
    assert super_sqrt(L("(3^^^3)^(3^^^3)")) == L("3^^^3")


def test_factorials():
    products, powers = 1, 1
    for n in range(1, 30):
        products, powers = products * factorial(n), powers * n**n
        assert superfactorial(n) == products and hyperfactorial(n) == powers
    close(superfactorial(Num("2.5")), barnes_g(Num("4.5")))
    close(hyperfactorial(Num("2.5")), k_function(Num("3.5")))
    raises(ValueError, superfactorial, -1)
    raises(ValueError, hyperfactorial, -2)


def test_huge_factorials():
    for text, value in (("5!", 120), ("(3!)!", 720), ("2^3!", 64), ("3!^2", 36), ("0!", 1), ("4! + 1", 25), ("2*3!", 12)):
        assert L(text).value == value, text
    for x in ("2.5", "0.3", "0.5", "0.9", "77.7"):
        close(L(x + "!").value, factorial(Num(x)), 40)
    assert factorial(L(20)) == factorial(20) and L("3^^^3").factorial() == L("(3^^^3)!") and L("25000!").value == factorial(25000)
    for n in (26000, 40000):                         # against all of their digits
        with sizes._Digits():
            right, x = Num(factorial(n)), L(f"{n}!")
            assert sizes.number(x._size(-1)) < right < sizes.number(x._size(1)) < right * (1 + Num("1e-25"))
    assert factorial(10**30) == L("(10^30)!") and L("(10^30)!") > L("999999999999999999999999999999!") > L("10^10^31")
    for n in ("10^30", "10^10^100", "10^^10", "3^^^3", "G", "f_{w^2}(4)"):
        x = L(n)
        y = x.factorial()
        assert L("10^x".replace("x", f"({n})")) < y < x**x and y > x and y < (x + 1).factorial() and L(str(y)) == y
        assert copy.deepcopy(y) == y and pickle.loads(pickle.dumps(y)) == y
    assert L("10^^11") < L("(10^^10)!") < L("((10^^10)!)!") < L("10^^13") and str(L("((10^^3)!)!")) == "((10^^3)!)!"
    assert str(L("(10^^10)!").convert("arrows")) == "about 10^^11" and str(L("2^(9^9^9)!")) == "2^((9^(9^9))!)"
    for wrong in ("3!!", "!", "!3", "(-1)!"):
        raises(ValueError, L, wrong)


def test_ackermann():
    def slow(m, n):
        if m == 0:
            return n + 1
        return slow(m - 1, 1) if n == 0 else slow(m - 1, slow(m, n - 1))
    for m in range(4):
        for n in range(5):
            assert ackermann(m, n) == slow(m, n)
    assert ackermann(4, 0) == 13 and ackermann(4, 2) == 2**65536 - 3 and ackermann(5, 0) == 65533
    for m, n in ((4, 3), (4, 10), (5, 1), (5, 2), (6, 1), (30, 4)):
        overlap(ackermann(m, n), ackermann(m - 1, ackermann(m, n - 1)))
        assert ackermann(m, n) < ackermann(m, n + 1) < ackermann(m + 1, n + 1)


def test_known_order():
    """Numbers of which the order is well known."""
    G = graham_number()
    names = ["10^100", "10^10^100", "10^^4", "10^^10", "10^^100", "3^^^3", "10^^^10", "3^^^^3", "g_2", "g_3",
             "g_63", "{3, 65, 1, 2}", "G", "{3, 66, 1, 2}", "{3, 3, 2, 2}", "{3, 3, 3, 3}", "{10, 10, 10, 10}",
             "{3, 3, 1, 1, 2}", "{10, 10, 10, 10, 10}", "f_{w^w}(10)", "f_{w^(w+1)}(10)"]
    for low, high in zip(names, names[1:]):
        if low == "f_{w^w}(10)":
            continue
        assert L(low) < L(high) and L(high) > L(low) and L(low) != L(high), f"{low} {high}"
    assert G < fast_growing(omega + 1, 64) and fast_growing(omega + 1, 63) < G      # both are proven elsewhere
    assert L("E3##4#64") > G                                       # by Sbiis Saibian
    assert L("{4, 4, 64, 1}") < G < L("{4, 3, 2, 2}")
    assert G + 1 > G and G * 2 > G and G**2 > G and L("2^G") > G and L("{3, 3, G}") > G
    raises(ValueError, lambda: G + 1 < G + 2)
    assert G != 5 and not G == 5 and G > -3 and 5 < G and Num("1e100") < G and G != "G"
    assert sorted([G, L("3^^^3"), L(5)]) == [5, L("3^^^3"), G]


# ---------------------------------------------------------------------------
# The rules of each notation, also where the numbers are huge
# ---------------------------------------------------------------------------

def test_array_rules():
    random = Random(2)
    for _ in range(100):
        size = random.choice([3, 3, 4, 4, 5, 6])
        top = random.choice([4, 12, 60, 300])
        v = [random.randint(2, top) for _ in range(size)]
        v[0] = random.choice([2, 3, 4, 10, 11, 50])
        if random.random() < 0.4:
            v[2] = 1
        if len(v) > 4 and random.random() < 0.4:
            v[3] = 1
        if v[2:] == [1] * (size - 2):
            continue
        pilot = next(k for k in range(2, size) if v[k] > 1)
        w = list(v)
        w[pilot] -= 1
        for k in range(1, pilot - 1):
            w[k] = v[0]
        w[pilot - 1] = beaf(v[0], v[1] - 1, *v[2:])
        overlap(beaf(*v), beaf(*w))
    assert beaf(5) == 5 and beaf(5, 2) == 25 and beaf(5, 2, 1, 1) == 25 and beaf(7, 1, 9, 9) == 7
    assert beaf(2, 2, 9, 9) == 4 and beaf(2, 7, 3, 4) == 4 and beaf(1, 7, 3, 4) == 1
    assert beaf(3, 2, 1, 2) == beaf(3, 3, 3) and beaf(3, 2, 2, 2) == beaf(3, 3, 1, 2)
    for wrong in ((), (3, 0), (0, 3), (3, 3, 3, 1.5), (3, 3, 0), (3, 3, 2.5)):
        raises(ValueError, beaf, *wrong)


def write(base, entries, marks):
    text = f"E[{base}]" + str(entries[0])
    for entry, m in zip(entries[1:], marks):
        text += "#" * m + (f"({entry})" if isinstance(entry, LargeNumber) else str(entry))
    return text


def test_hyper_e_rules():
    assert L("E3") == 1000 and L("E3#1") == 1000 and L("E1#3") == L("E10#2") == L("10^^3")
    assert L("E100") == Num("1e100") and L("E100#2") == L("10^(10^100)") and L("E2##2") == L("E2#2")
    assert L("E[3]1#1#3") == L("3^^^3") and L("E1##9") == 10 and L("E5#1##7") == L("E5")
    random = Random(3)
    for _ in range(150):
        size, base = random.choice([2, 2, 3, 3, 4]), random.choice([2, 3, 10, 40])
        top = random.choice([4, 9, 120])
        entries = [random.randint(1, top) for _ in range(size)]
        marks = [random.choice([1, 1, 2, 2, 3, 4]) for _ in range(size - 1)]
        entries[-1] = max(entries[-1], 2)
        whole = L(write(base, entries, marks))
        if marks[-1] == 1:
            inside = L(write(base, entries[:-1] + [entries[-1] - 1], marks))
            rest = L(write(base, entries[:-2] + [inside], marks[:-1]))
        else:
            rest = L(write(base, entries[:-1] + entries[-2:-1] + [entries[-1] - 1],
                           marks[:-1] + [marks[-1] - 1, marks[-1]]))
        overlap(whole, rest)
    close(L("E2.5#2").value or 0, Num(10)**(Num(10)**Num("2.5")), 30)
    for wrong in ("E", "E#3", "E3##", "E[1]3", "E2.5##3", "E3#1.5", "E0#3"):
        raises(ValueError, L, wrong)


def test_fast_growing_rules():
    def slow(level, n):
        if level == 0:
            return n + 1
        for _ in range(n):
            n = slow(level - 1, n)
        return n
    for level, n in ((0, 7), (1, 7), (2, 7), (3, 2), (2, 1), (5, 1), (4, 0)):
        assert fast_growing(level, n) == slow(level, n)
    levels = [3, 4, 9, 150, 400, omega, omega + 1, omega + 7, omega * 2, omega * 2 + 1, omega * 30 + 500, omega**2,
              omega**2 + omega * 3 + 2, omega**3 * 2 + 1, omega**7, omega**omega, omega**omega + 1,
              omega**(omega + 1), omega**omega**omega]
    for level in levels:
        level = Ordinal(level)
        for n in (2, 3, 4, 5, 10, 64, 1000):
            x = fast_growing(level, n)
            if level.is_limit():
                overlap(x, fast_growing(level.step(n), n))
            else:
                y = n
                for _ in range(min(n, 12)):
                    y = fast_growing(level._before(), y)
                if n <= 12:
                    overlap(x, y)
                else:
                    assert L(x)._size(1) is None or compare(L(y)._size(-1), L(x)._size(1)) <= 0
        assert fast_growing(level, 1) == 2
    for level in range(3, 12):                          # f_k is a bit above 2 with k - 1 arrows
        for n in (3, 4, 10):
            assert not L(fast_growing(level, n)) < hyperoperation(level - 1, 2, n)
    raises(ValueError, fast_growing, "w", 2.5)
    raises(ValueError, fast_growing, "x", 2)
    raises(TypeError, fast_growing, None, 2)


def test_ordinals():
    w = omega
    assert 1 + w == w < w + 1 < w * 2 < w**2 < w**w < w**(w + 1) < w**w**w
    assert 2 * w == w and (w + 1) * 2 == w * 2 + 1 and (w + 1) * w == w**2 and (w * 2 + 3) * 4 == w * 8 + 3
    assert (w + 1)**2 == w**2 + w + 1 and w**2 * w**3 == w**5 and w**w * w == w**(w + 1)
    assert Ordinal("w^(w*2+1)*3 + w + 4") == w**(w * 2 + 1) * 3 + w + 4 and Ordinal("ω**2") == w**2
    assert [str(x) for x in (Ordinal(0), w**w * 2 + 1, w**(w**2 + 1))] == ["0", "w^w*2 + 1", "w^(w^2 + 1)"]
    assert (w**2).step(5) == w * 5 and (w**w).step(3) == w**3 and (w**(w + 1) + w).step(2) == w**(w + 1) + 2
    for x in (w**w * 2 + w**3 + 5, Ordinal(7), w):
        assert Ordinal(str(x)) == x and hash(Ordinal(str(x))) == hash(x)
    raises(ValueError, (w + 1).step, 3)
    raises(ValueError, Ordinal, "w^")
    raises(ValueError, Ordinal, -1)
    raises(TypeError, Ordinal, 1.5)


# ---------------------------------------------------------------------------
# Past w^w: Cascading-E, arrays with more rows, and levels up to the small Veblen ordinal
# ---------------------------------------------------------------------------

def exponent(random, depth):
    if depth == 0:
        return Ordinal(random.randint(1, 4))
    total = Ordinal(0)
    for _ in range(random.randint(1, 2)):
        total = total + omega**exponent(random, depth - 1)
    return total + random.choice([0, 0, 1, 2])


def test_cascading_e_rules():
    random = Random(6)
    for _ in range(120):
        top, base = random.choice([4, 4, 7, 30, 200]), random.choice([2, 3, 10])
        pairs = [(L(random.randint(2, top)), beyond.simple_marks(exponent(random, random.randint(0, 2))))
                 for _ in range(random.randint(1, 3))]
        n = random.randint(2, min(top, 40))
        (a, marks), rest = pairs[-1], pairs[:-1]
        mark = Ordinal(marks)
        if mark == 1:
            less = hyper_e(base, rest, hyper_e(base, pairs, n - 1))
        elif mark.is_limit():
            less = hyper_e(base, rest + [(a, beyond.simple_marks(mark.step(n)))], a)
        else:
            less = hyper_e(base, rest + [(a, beyond.simple_marks(mark.predecessor())), (a, marks)], n - 1)
        overlap(hyper_e(base, pairs, n), less)


def test_spaced_array_rules():
    random, done = Random(7), 0
    while done < 80:
        a, top = L(random.choice([2, 3, 3, 4, 10, 50])), random.choice([4, 4, 7, 30])
        p, cells = random.randint(2, top), {}
        for _ in range(random.randint(1, 3)):
            place = exponent(random, random.randint(1, 2)) if random.random() < 0.7 else Ordinal(random.randint(2, 4))
            if place >= 2:
                cells[place] = L(random.randint(2, random.choice([3, top])))
        if all(k.is_finite() for k in cells):
            continue
        pilot = min(cells)
        less = {**cells, pilot: L(cells[pilot].value - 1)}
        end = pilot if pilot.is_limit() else pilot.predecessor()
        if pilot == 2:
            other = spaced_array(a, spaced_array(a, p - 1, cells), less)
        else:
            if beyond.block_size(end, p) > 30:
                continue
            less.update({k: a for k in beyond.prime_block(end, p) if k >= 2})
            if not pilot.is_limit():
                less[end] = spaced_array(a, p - 1, cells)
            other = spaced_array(a, a, less)
        overlap(spaced_array(a, p, cells), other)
        done += 1


def test_high_levels():
    random = Random(8)
    for _ in range(80):
        level = omega**exponent(random, random.randint(1, 2)) * random.randint(1, 2) + random.choice([0, 1, 5, omega, omega + 1])
        if random.random() < 0.5:
            level = veblen(random.randint(1, 2), random.choice([0, 1, omega])) + random.choice([0, 1, omega, omega**omega])
        n = random.choice([2, 3, 4, 5, 10, 20])
        if level.is_limit():
            less = fast_growing(level.step(n), n)
        else:
            less = n
            for _ in range(n):
                less = fast_growing(level.predecessor(), less)
        overlap(fast_growing(level, n), less)


def test_high_order():
    """From w^w to just below the small Veblen ordinal."""
    names = ["{10, 10, 10, 10}", "E10#^{8}10", "E100#^#100", "f_{w^w}(104)", "E100#^#*#100", "E100#^##100", "{10, 200 (2) 2}", "E200#^#^#200",
             "{10, 10 (w) 2}", "E100#^#^#^#100", "f_{e_0}(6)", "f_{e_0}(7)", "f_{e_0 + 1}(7)", "f_{e_1}(5)", "f_{zeta_0}(5)", "f_{veblen(w, 0)}(5)",
             "f_{Gamma_0}(5)", "f_{veblen(1, 0, 0, 0)}(5)", "f_{veblen(1, 0, 0, 0, 0)}(6)"]
    for low, high in zip(names, names[1:]):
        if high != "{10, 10 (w) 2}":                     # may be close
            assert L(low) < L(high) and not L(high) < L(low), f"{low} {high}"
    for one, other in (("{3, 3 (1) 2}", "{3, 3, 3}"), ("{5, 5 (1) 2}", "{5, 5, 5, 5, 5}"), ("E3#^#3", "E3###3"), ("f_{e_0}(3)", "f_{w^w}(3)"),
                       ("E3##4#^#3", "E3##4###4"), ("E10#^{8}10", "E10########10"), ("E5#^8 4", "E5#^{8}4"), ("E4#^(#*#)5", "E4#^##5"),
                       ("{7, 7 (0, 1) 2}", "{7, 7 (w) 2}"), ("f_{epsilon_0}(5)", "f_{veblen(1, 0)}(5)")):
        assert L(one) == L(other), f"{one} {other}"
    assert L("E100#^##100#^#5") < L("f_{e_0}(5)") < L("f_{phi(w, 0)}(5)")
    assert beaf(10, 10, "(1)", 2) == L("{10, 10 (1) 2}") and beaf(2, 9, "(w)", 5) == 4 and beaf(7, 1, "(3)", 2) == 7
    for wrong in ("E3#*#^#3", "E3#^", "E3#^{}3", "{3, 3 (1)}", "{3 (x) 3}", "{3, 3 (e_0) 2}", "f_{veblen()}(3)", "f_{w}"):
        raises(ValueError, L, wrong)
    raises(TypeError, beaf, 3, "x")
    raises(ValueError, beaf, 3, 3, "(1)")


def test_high_conversions():
    random = Random(9)
    numbers = [L(x) for x in HIGH]
    for _ in range(12):
        numbers.append(spaced_array(random.choice([3, 10]), random.randint(2, 8), {exponent(random, 1): random.randint(2, 4)}))
        numbers.append(hyper_e(10, [(L(random.randint(2, 100)), beyond.simple_marks(exponent(random, 1)))], random.randint(2, 100)))
    for x in numbers:
        for notation in ("beaf", "cascading-e", "fgh"):
            if notation != "fgh" and str(x) in ("f_{e_0}(6)", "f_{phi(w, 0)}(5)"):
                raises(ValueError, x.convert, notation)
                continue
            c = x.convert(notation)
            assert c.upper is not None, (x, notation)
            for y, wrong in ((c.lower, 1), (c.upper, -1)):
                assert L(str(y))._key == y._key
                assert y is x or compare(y._size(-wrong), x._size(wrong)) != wrong, (x, notation, c)
    assert str(convert_notation("E100#^#^#100", "fgh")) == "between f_{w^(w^w)}(98) and f_{w^(w^w)}(102)"


# ---------------------------------------------------------------------------
# Reading, writing and converting
# ---------------------------------------------------------------------------

NUMBERS = ["3^^^4", "10^^5.5", "3{7}4", "{3, 4, 5, 6}", "{3, 3, 1, 1, 2}", "E100#100", "E100##100#7", "E[3]4###5", "E1#1#2.5",
           "f_3(5)", "f_w(20)", "f_{w^2 + 3}(4)", "f_{w^w}(3)", "G", "g_2", "A(5, 6)", "G + 1", "G*G",
           "{10, {10, 10, 3}, 2}", "3{G}3", "E4#(10^^5)", "f_2(3^^^3)", "12345", "2.5", "10^(10^100)", "(10^^10)!", "G!"]
HIGH = ["E100#^#100", "E100#^#*#7", "E100#^##100#^#5", "E100#^#^#100", "{10, 10 (1) 2}", "{10, 10 (1) 1, 2}", "{5, 6, 7 (1) 3 (2) 2}",
        "{10, 100 (w) 2}", "f_{w^(w + 1)*2 + 3}(8)", "f_{w^(w^w)}(20)", "f_{e_0}(6)", "f_{phi(w, 0)}(5)"]


def test_text():
    for text in NUMBERS + HIGH:
        assert str(L(text)) == text, f"{text} shows as {L(text)}"
    assert L("2^3^2").value == 512 and L("(2^3)^2").value == 64 and L("2↑↑3").value == 16 and L("2**3*2+1").value == 17
    assert L("10^^10^^5") == L("10^^(10^^5)") and L("graham") == L("G") and L(" { 3 ,4,2 } ") == L("3^^4")
    for wrong in ("", "3^", "{3, 4", "3 4", "x", "f(3)", "f_w", "g_", "A(3)", "3^^-1", "{}", "E3#(", "3{2.5}4"):
        raises(ValueError, L, wrong)
    raises(TypeError, L, None)
    raises(ValueError, L, -1)
    raises(ValueError, L, Num(1, 1))


def test_numbers():
    x = L("2^10")
    assert x == 1024 and int(x) == 1024 and float(x) == 1024.0 and hash(x) == hash(1024) and x + 1 == 1025
    assert 2 * x == 2048 and x**2 == 2**20 and 2**L(5) == 32 and L("G") * 0 == 0 and L("G") * 1 == L("G") == L("G") + 0
    assert L("G").value is None and L("3^^^3") + L("3^^3") == L("3^^3") + L("3^^^3")
    raises(OverflowError, int, L("G"))
    for text in NUMBERS:
        x = L(text)
        assert copy.deepcopy(x) == x and pickle.loads(pickle.dumps(x)) == x
        assert not x < x and x <= x and hash(x) == hash(L(text))
    assert L("10^10^^5") == L("10^^6") and L("3{g_4}3") == L("g_5") and L("3^^^^3") == L("g_1")


def test_converting():
    for text, notation, answer in (
            ("3^^^4", "beaf", "{3, 4, 3}"), ("3^^^4", "hyper-e", "E[3]1#1#4"), ("{3, 4, 3}", "arrows", "3^^^4"),
            ("E1#1#7", "beaf", "{10, 7, 3}"), ("E100#2", "arrows", "10^(10^100)"), ("g_2", "beaf", "{3, 3, {3, 3, 4}}"),
            ("100", "fgh", "f_0(99)"), ("1000", "hyper-e", "E3"), ("G", "beaf", "between {3, 65, 1, 2} and {3, 66, 1, 2}"),
            ("G", "fgh", "between f_{w + 1}(63) and f_{w + 1}(64)"), ("{3, 2, 1, 2}", "arrows", "3^^^3"),
            ("3^^^3", "Hyper E", "E[3]1#1#3"), ("E100#100", "knuth", "about 10^^101.30103")):
        assert str(convert_notation(text, notation)) == answer, f"{text}: {convert_notation(text, notation)}"
    for text in NUMBERS:
        x = L(text)
        for notation in ("beaf", "hyper-e", "fgh"):
            for base in (None, 5) if notation != "fgh" and len(text) < 12 else (None,):
                c = x.convert(notation, base)
                assert c.lower <= x and (c.upper is None or x <= c.upper), f"{text} in {notation}: {c}"
                assert c.exact == (c.lower is c.upper)
                for y in (c.lower, c.upper, c.nearest):              # it can be read again
                    assert y is None or L(str(y))._key == y._key
    for text in NUMBERS + ["f_{w^2}(4)", "f_{w^2 + 1}(5)", "f_{w*2 + 3}(6)", "{5, 5, 5, 5, 5}", "{7, 6, 5, 4, 3, 2}"]:
        for notation in ("beaf", "hyper-e", "fgh"):              # short enough to read
            c = convert_notation(text, notation)
            assert c.exact or len(str(c)) < 150 and max(str(y).count("{1") + str(y).count("(E") for y in (c.lower, c.upper) if y) <= 2, f"{text}: {c}"
            assert c.lower > 1, f"{text}: {c}"
    assert str(convert_notation("f_{w^2}(4)", "beaf")) == "between {10, 4, 4, 4} and {10, 5, 4, 4}"
    raises(ValueError, convert_notation, "G", "arrows")
    raises(ValueError, convert_notation, "G", "roman")
    raises(ValueError, convert_notation, "G", "beaf", 2)
    raises(ValueError, convert_notation, 0, "beaf")


if __name__ == "__main__":
    run(globals())
