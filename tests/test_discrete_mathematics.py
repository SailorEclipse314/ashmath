"""Checks recurrences, generating functions, counting and arrangements: python tests/test_discrete_mathematics.py

The answers come from trying everything out in small cases, and from formulas in books."""

import itertools
import random
from collections import Counter
from itertools import product

from checks import close, method_examples, raises, run
from ashmath import *

RULES = [                                         # (rule, start, first)
    (lambda a, n: a(n - 1) + n**2, [0], 0),
    (lambda a, n: 3*a(n - 1) - 2*a(n - 2) + 2**n + n, [1, 2], 0),
    (lambda a, n: a(n - 1) + a(n - 2) + 1, [0, 1], 0),
    (lambda a, n: -4*a(n - 2), [1, 3], 0),
    (lambda a, n: 2*a(n - 1) - 5*a(n - 2), [1, 3], 0),
    (lambda a, n: a(n - 1) + a(n - 2) + a(n - 3), [0, 0, 1], 0),
    (lambda a, n: 2*a(n - 1) + a(n - 2), [1, 1], 0),
    (lambda a, n: -a(n - 1) - a(n - 2), [1, 0], 0),
    (lambda a, n: -2*a(n - 2) - a(n - 4), [0, 1, 2, 3], 0),
    (lambda a, n: 3*a(n - 1), [2], 5),
    (lambda a, n: a(n - 1)/2 + 1, ["1/3"], 0),
    (lambda a, n: a(n - 1)*(2*n - 1)/n, [1], 0),
    (lambda a, n: n*a(n - 1) + factorial(n), [1], 0),
    (lambda a, n: a(n - 1) + 1/n, [0], 0),
]


def plain(v):
    """A fraction as a Num."""
    if isinstance(v, (int, Num)):
        return Num(v)
    top, _, bottom = str(v).partition("/")
    return Num(top) / Num(bottom or 1)


def test_recurrences():
    for rule, start, first in RULES:
        r = Recurrence(rule, start, first)
        f = solve_recurrence(rule, start, first)
        own = [Num(v) if not isinstance(v, str) else Num(1) / 3 for v in start]
        for n in range(first + len(start), first + 14):          # plainly by the rule
            own.append(Num(rule(lambda k: own[int(k) - first], Num(n))))
        close([plain(r[n]) for n in range(first, first + 14)], own, 40)
        close([f(n) for n in range(first, first + 14)], own, 35)
    r = Recurrence(lambda a, n: 2*a(n - 1) + n*3**n, [1])
    assert r.at(500) == r[500] and r.at(500, modulo=97) == r[500] % 97
    assert Recurrence(lambda a, n: a(n - 1) + a(n - 2), [0, 1]).at(10**15, modulo=1000) == fibonacci(10**15 % 1500) % 1000


def test_recurrence_errors():
    raises(ValueError, solve_recurrence, lambda a, n: a(n - 1)**2, [2])
    raises(ValueError, solve_recurrence, lambda a, n: a(n), [0])
    raises(ValueError, solve_recurrence, lambda a, n: a(n - 1) + a(n - 2), [1])
    raises(ValueError, solve_recurrence, lambda a, n: a(n - 1) + a(n - 2), [1, 1, 5])
    raises(TypeError, Recurrence, 3, [1])
    raises(ValueError, lambda: Recurrence(lambda a, n: a(n - 1), [1], 3)[2])


def test_master_theorem():
    n = 10**6
    for parts, shrink, work, right in ((2, 2, lambda n: n, lambda n: n*ln(n)), (4, 2, lambda n: n, lambda n: n**2),
                                       (2, 2, lambda n: n**2, lambda n: n**2), (8, 2, lambda n: n**3*ln(n)**2, lambda n: n**3*ln(n)**3),
                                       (1, 2, 1, lambda n: ln(n))):
        close(master_theorem(parts, shrink, work)(n), right(n), 35)
    raises(ValueError, master_theorem, 2, 1, 1)


def test_generating_functions():
    for f, first in ((lambda n: n**2, 0), (lambda n: 1/(n + 1), 0), (lambda n: 1/n, 1), (fibonacci, 0), (harmonic, 0), (lambda n: 3**n/(n + 2), 0),
                     (lambda n: factorial(2*n)/factorial(n)**2/(n + 1), 0), (lambda n: 2**n, 3), (lambda n: (n + 1)/factorial(n) + n, 0)):
        for exponential in (False, True):
            try:
                g = generating_function(f, exponential=exponential, first=first)
            except ValueError:
                assert exponential, "every one of these has an ordinary generating function"
                continue
            x = Num("0.01")
            close(g(x), sum(Num(f(Num(n))) * x**n / (factorial(n) if exponential else 1) for n in range(first, 40)), 40)
    x = Num("0.1")
    close(generating_function(bernoulli, exponential=True)(x), x / (exp(x) - 1))
    close(generating_function(derangements, exponential=True)(x), exp(-x) / (1 - x))
    raises(ValueError, generating_function, isprime)


def test_coefficients():
    for f, count in ((lambda x: x/(1 - x - x**2), 15), (lambda x: 1/(1 - x)**3, 15), (lambda x: 1/(1 + x**2), 15),
                     (lambda x: 1/((1 - x)*(1 - x**5)), 15), (lambda x: (2 - x)/(1 - 3*x)**2, 15)):
        formula = coefficient_formula(f)
        close([formula(n) for n in range(count)], [plain(power_series(f)[n]) for n in range(count)], 35)
    raises(ValueError, coefficient_formula, lambda x: 1/x)
    raises(ValueError, coefficient_formula, lambda x: exp(x))


def test_inclusion_exclusion():
    rng = random.Random(1)
    for _ in range(20):
        sets = [{rng.randrange(30) for _ in range(12)} for _ in range(5)]
        times = Counter(x for s in sets for x in s)
        assert inclusion_exclusion(sets) == len(times)
        for k in range(1, 6):
            assert inclusion_exclusion(sets, exactly=k) == sum(v == k for v in times.values())
            assert inclusion_exclusion(sets, at_least=k) == sum(v >= k for v in times.values())
    raises(ValueError, inclusion_exclusion, sets, exactly=1, at_least=1)


def test_counting():
    rng = random.Random(2)
    for n in range(6):
        for k in range(1, 5):
            assert surjections(n, k) == sum(len(set(f)) == k for f in product(range(k), repeat=n))
        for _ in range(5):
            forbidden = [(rng.randrange(n), rng.randrange(n)) for _ in range(6)] if n else []
            allowed = [p for p in itertools.permutations(range(n)) if all((i, p[i]) not in forbidden for i in range(n))]
            assert restricted_permutations(n, forbidden) == len(allowed)
    assert rook_numbers([(i, j) for i in range(4) for j in range(4)]) == [1, 16, 72, 96, 24]
    assert restricted_permutations(6, [(i, i) for i in range(6)]) == derangements(6)
    assert len(list(compositions(8))) == 128 and all(sum(c) == 8 for c in compositions(8))
    assert len(list(compositions(8, 3))) == binomial(7, 2) and len(list(compositions(8, 3, 0))) == binomial(10, 2)


def test_equations():
    rng = random.Random(3)
    for _ in range(40):
        weights = [rng.randint(1, 4) for _ in range(3)]
        lows = [rng.randint(-1, 2) for _ in range(3)]
        limits = [(low, rng.choice([None, low + rng.randint(0, 3)])) for low in lows]
        total = rng.randint(-3, 15)
        ranges = [range(low, 30 if high is None else high + 1) for low, high in limits]
        right = [v for v in product(*ranges) if sum(w * x for w, x in zip(weights, v)) == total]
        assert sorted(tuple(v) for v in integer_solutions(total, weights, limits)) == right
        assert count_solutions(total, weights, limits) == len(right)
    assert count_solutions(100, [1, 5, 10, 25, 50]) == 292          # ways to change a dollar


def test_arrangements():
    for base, n in ((2, 6), (3, 4), (4, 3)):
        code = list(gray_code(n, base))
        assert len(set(code)) == base**n
        assert all(sum(abs(x - y) for x, y in zip(a, b)) == 1 for a, b in zip(code, code[1:]))
    for signs, n in (("01", 6), ("abc", 3), ("a", 2)):
        word = de_bruijn_sequence(signs, n)
        assert len({(word * n)[i:i + n] for i in range(len(word))}) == len(signs)**n == len(word)
    for n in range(1, 40):
        for step in range(1, 9):
            left, i = list(range(1, n + 1)), 0
            while len(left) > 1:
                i = (i + step - 1) % len(left)
                left.pop(i)
            assert josephus(n, step) == left[0]
    pegs = {"A": [4, 3, 2, 1], "B": [], "C": []}
    moves = list(towers_of_hanoi(4))
    for move in moves:
        a, b = [p for p in move if p in pegs]
        disk = pegs[a].pop()
        assert not pegs[b] or pegs[b][-1] > disk
        pegs[b].append(disk)
    assert pegs["C"] == [4, 3, 2, 1] and len(moves) == 15


def test_stable_matching():
    rng, names, others = random.Random(5), "abcdef", "uvwxyz"
    for _ in range(20):
        first, second = {a: rng.sample(others, 6) for a in names}, {b: rng.sample(names, 6) for b in others}
        pairs = stable_matching(first, second)
        back = {b: a for a, b in pairs.items()}
        assert len(back) == 6
        for a in names:                           # nobody has a better partner who agrees
            for b in first[a][:first[a].index(pairs[a])]:
                assert second[b].index(back[b]) < second[b].index(a)


def test_method_examples():
    method_examples(Recurrence)


if __name__ == "__main__":
    run(globals())
