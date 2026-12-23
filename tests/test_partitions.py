"""Partitions with and without conditions, their ranks, cranks and diagrams.

Run it with: python tests/test_partitions.py
"""

from collections import Counter
from itertools import product

from checks import raises, run

from ashmath import (
    conjugate_partition, durfee_square, factorial, ferrers_diagram, frobenius_symbol, hook_lengths, partition,
    partition_crank, partition_crank_counts, partition_rank, partition_rank_counts, partition_series,
    partitions, power_series, specht_dimension)
from ashmath.number_theory.partition_theory import _by_formula, _table


def test_large():
    known = _table(4000)
    for n in list(range(30, 200)) + [2999, 3000, 3001, 4000]:
        assert _by_formula(n) == known[n], n
    assert partition(10**5) % 10**10 == 9421098519
    assert partition(10**6) % 10**10 == 7104673818 and len(str(partition(10**6) // 10**1000)) == 108


def test_conditions():
    """Every mix of conditions, against picking from the list of all."""
    odd = lambda k: k % 2                                                   # noqa: E731
    for n in range(13):
        every = partitions(n)
        assert every == sorted(every, reverse=True) and len(set(every)) == partition(n)
        for parts, length, most, distinct, repeat, gap in product(
                (None, [2, 3, 7], odd), (None, 0, 1, 3), (None, 4), (False, True), (None, 1, 2), (None, 1, 2, 3)):
            right = [p for p in every
                     if (parts is None or all(k % 2 if parts is odd else k in parts for k in p))
                     and (length is None or len(p) == length)
                     and (most is None or not p or p[0] <= most)
                     and (not distinct or len(set(p)) == len(p))
                     and (repeat is None or all(p.count(k) <= repeat for k in p))
                     and (gap is None or all(a - b >= gap for a, b in zip(p, p[1:])))]
            rule = dict(parts=parts, length=length, max_part=most, distinct=distinct, repeat=repeat, gap=gap)
            assert partitions(n, **rule) == right, (n, rule)
            assert partition(n, **rule) == len(right), (n, rule)
    assert partition(100, parts=[1, 5, 10, 25, 50]) == 292
    assert partition(100, length=3) == 833                                  # n**2/12, rounded
    assert partitions(-1) == [] and partition(-1, distinct=True) == 0
    assert partitions(10**5, parts=[2], length=3) == []
    raises(ValueError, partition, 5, length=-1)
    raises(ValueError, partition, 5, repeat=0)
    raises(ValueError, partition, 5, parts=[0, 1])


def test_series():
    plain, odd = partition_series(), partition_series(parts=lambda k: k % 2)
    assert repr(plain) == "1 + q + 2*q**2 + 3*q**3 + 5*q**4 + 7*q**5 + ..." and plain[200] == partition(200)
    assert partition_series(distinct=True).agrees(odd, 300)                 # Euler
    assert partition_series(repeat=2).agrees(partition_series(parts=lambda k: k % 3), 300)       # Glaisher
    assert partition_series(gap=2).agrees(partition_series(parts=lambda k: k % 5 in (1, 4)), 300)
    assert partition_series(parts=[1, 2]).agrees(power_series(lambda q: 1 / ((1 - q) * (1 - q**2))), 300)
    pentagonal = 1 / plain                                                  # 1 - q - q**2 + q**5 + ...
    assert [k for k in range(60) if pentagonal[k] != 0] == [0, 1, 2, 5, 7, 12, 15, 22, 26, 35, 40, 51, 57]


def test_ranks_and_cranks():
    assert partition_rank((4, 2, 1)) == 1 and partition_crank((4, 2, 1)) == 1
    for n in range(15):
        assert partition_rank_counts(n) == Counter(map(partition_rank, partitions(n)))
        assert partition_crank_counts(n) == Counter(map(partition_crank, partitions(n)))

    def shares(counts, m):
        return {sum(c for r, c in counts.items() if r % m == i) for i in range(m)}
    assert shares(partition_rank_counts(104), 5) == {partition(104) // 5}   # Dyson
    assert shares(partition_rank_counts(103), 7) == {partition(103) // 7}
    assert shares(partition_crank_counts(105), 11) == {partition(105) // 11}
    assert len(shares(partition_rank_counts(105), 11)) > 1                  # why cranks were needed


def test_diagrams():
    assert conjugate_partition((4, 2, 1)) == (3, 2, 1, 1) and conjugate_partition(()) == ()
    assert frobenius_symbol((4, 3, 1)) == ((3, 1), (2, 0)) and durfee_square((4, 3, 1)) == 2
    assert hook_lengths((4, 2, 1)) == [[6, 4, 2, 1], [3, 1], [1]]
    assert ferrers_diagram((3, 1)) == "* * *\n*"
    for n in range(13):
        for p in partitions(n):
            turned = conjugate_partition(p)
            assert turned == tuple(sum(1 for k in p if k > i) for i in range(p[0] if p else 0))
            right, below = frobenius_symbol(p)
            assert frobenius_symbol(turned) == (below, right)
            assert sum(right) + sum(below) + durfee_square(p) == n
            hooks = 1
            for row in hook_lengths(p):
                for h in row:
                    hooks *= h
            assert factorial(n) // hooks == specht_dimension(p)
    raises(ValueError, conjugate_partition, (1, 2))
    raises(ValueError, partition_rank, (2, 0))


if __name__ == "__main__":
    run(globals())
