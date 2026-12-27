"""Checks the hypothesis tests: python tests/test_hypothesis_tests.py

The p-values with few digits come from scipy. The exact ones are counted here in a slower way."""

from itertools import combinations, product

from checks import close, raises, run
from ashmath import *

A = [Num(x) for x in "5.1 7.3 6.2 8.8 4.9 9.4".split()]
B = [Num(x) for x in "6.6 3.8 5.5 4.1 7.0".split()]


def all_tails(test, *data, **options):
    return [test(*data, tail=tail, **options).p_value for tail in ("both", "upper", "lower")]


def test_f_tests():
    # for two lists, anova is the t-test, and F is t**2
    t, F = t_test(A, B, equal_variances=True), anova(A, B)
    close(F.statistic, t.statistic**2)
    close(F.p_value, t.p_value)
    assert F.df == (1, 9)
    v = variance_test(A, B)
    close(v.statistic, variance(A) / variance(B))
    close(v.p_value, variance_test(B, A).p_value)
    close(sum(all_tails(variance_test, A, B)[1:]), 1)
    raises(ValueError, anova, A)
    raises(ValueError, anova, [1, 1], [2, 2])
    raises(ValueError, variance_test, A, [1, 1])
    raises(ValueError, variance_test, A, B, tail="left")


def test_correlation():
    xs, ys = A[:5], B
    r = correlation(xs, ys)
    close(correlation_test(xs, ys).statistic, r * sqrt(3 / (1 - r * r)))
    close(correlation_test(xs, ys).p_value, correlation_test(ys, xs).p_value)
    raises(ValueError, correlation_test, [1, 2, 3], [2, 4, 6])
    raises(ValueError, correlation_test, [1, 2], [2, 5])


def test_exact_counts():
    chances = [binomial_pmf(k, 9, "0.3") for k in range(10)]
    both, upper, lower = all_tails(binomial_test, 5, 9, p="0.3")
    close(upper, sum(chances[5:]))
    close(lower, sum(chances[:6]))
    close(both, sum(c for c in chances if c <= chances[5]))
    assert binomial_test(0, 5, 0).p_value == 1 and binomial_test(1, 5, 0).p_value == 0
    raises(ValueError, binomial_test, 6, 5)
    # Fisher's lady who tastes tea
    close(fisher_exact_test([[3, 1], [1, 3]], tail="upper").p_value, Num(17) / 70)
    close(fisher_exact_test([[3, 1], [1, 3]]).p_value, Num(34) / 70)
    assert fisher_exact_test([[4, 0], [1, 3]]).statistic is None
    raises(ValueError, fisher_exact_test, [[1, 2, 3], [1, 2, 3]])
    raises(ValueError, fisher_exact_test, [[0, 0], [1, 2]])


def pairs_won(xs, ys):
    return sum((x > y) + Num("0.5") * (x == y) for x in xs for y in ys)


def test_mann_whitney():
    for xs, ys in ((A, B), ([1, 2, 2, 5, 3], [2, 3, 3, 0]), ([4, 4], [4, 4, 4])):
        U, data = pairs_won(xs, ys), xs + ys
        mixes = []
        for chosen in combinations(range(len(data)), len(xs)):
            mixes.append(pairs_won([data[i] for i in chosen], [data[i] for i in range(len(data)) if i not in chosen]))
        upper, lower = (Num(sum(f(u) for u in mixes)) / len(mixes) for f in (lambda u: u >= U, lambda u: u <= U))
        assert mann_whitney_test(xs, ys).statistic == U
        close(all_tails(mann_whitney_test, xs, ys), [min(1, 2 * min(upper, lower)), upper, lower])
    # many numbers: the normal approximation goes on where the exact counts stop
    xs, ys = [k * k % 101 for k in range(58)], [k * k % 97 + 7 for k in range(60)]
    exact, more = mann_whitney_test(xs, ys).p_value, mann_whitney_test(xs + [30, 60, 20], ys + [31, 61, 21]).p_value
    assert abs(exact - more) < 0.05
    raises(ValueError, mann_whitney_test, [], [1])


def test_wilcoxon():
    gaps = [Num(x) for x in (3, -1, 4, 1, -5, 9, 2)]
    W = 4 + Num("1.5") + 5 + 7 + 3
    places = [Num(x) for x in (4, "1.5", 5, "1.5", 6, 7, 3)]
    sums = [sum((r for r, up in zip(places, signs) if up), Num(0)) for signs in product((0, 1), repeat=7)]
    upper, lower = Num(sum(s >= W for s in sums)) / 128, Num(sum(s <= W for s in sums)) / 128
    result = wilcoxon_test(gaps)
    assert result.statistic == W
    close(all_tails(wilcoxon_test, gaps), [2 * min(upper, lower), upper, lower])
    close(wilcoxon_test([g + 2 for g in gaps] + [2], median=2).p_value, result.p_value)       # a 0 is left out
    raises(ValueError, wilcoxon_test, [1, 1], median=1)
    raises(ValueError, wilcoxon_test, [1, 2], [1])


def test_kruskal_wallis():
    close(kruskal_wallis_test([6, 8, 4, 5, 3], [8, 12, 9, 11, 10], [13, 9, 14, 8, 7]).p_value, "0.01807305121525507", 14)
    raises(ValueError, kruskal_wallis_test, [1, 1], [1])


def test_kolmogorov_smirnov():
    # one number: the gap is at least 1/2, and all gaps from there are equally likely
    one = kolmogorov_smirnov_test(["0.2"], uniform_cdf)
    close((one.statistic, one.p_value), (Num("0.8"), Num("0.4")))
    data = [Num(x) for x in "-0.3 1.2 0.8 2.1 0.4 1.7".split()]
    close(kolmogorov_smirnov_test(data, normal_cdf).p_value, "0.07630631301999546", 14)
    close(kolmogorov_smirnov_test(data, RandomVariable.normal()).p_value, "0.07630631301999546", 14)

    def gap(xs, ys):
        return max(abs(Num(sum(x <= z for x in xs)) / len(xs) - Num(sum(y <= z for y in ys)) / len(ys)) for z in xs + ys)
    for xs, ys in ((A, B), ([1, 2, 2, 5, 3], [2, 3, 3, 0])):
        data, seen = xs + ys, gap(xs, ys)
        mixes = [gap([data[i] for i in chosen], [data[i] for i in range(len(data)) if i not in chosen])
                 for chosen in combinations(range(len(data)), len(xs))]
        result = kolmogorov_smirnov_test(xs, ys)
        close((result.statistic, result.p_value), (seen, Num(sum(g > seen - Num("1e-20") for g in mixes)) / len(mixes)))
    assert kolmogorov_smirnov_test([1, 2], [1, 2]).p_value == 1
    raises(ValueError, kolmogorov_smirnov_test, [], normal_cdf)
    raises(ValueError, kolmogorov_smirnov_test, [3], lambda x: x)


def test_permutations():
    exact = permutation_test(A, B)
    close(exact.statistic, mean(A) - mean(B))
    close(exact.p_value, permutation_test(A, B, lambda a, b: mean(a) - mean(b)).p_value)
    set_seed(2)
    assert abs(permutation_test(A, B, count=400).p_value - exact.p_value) < 0.1
    raises(ValueError, permutation_test, A, [])


def test_adjusted():
    ps = ["0.01", "0.02", "0.03", "0.5"]
    close(adjust_p_values(ps), ["0.04", "0.06", "0.06", "0.5"])
    close(adjust_p_values(ps, "bonferroni"), ["0.04", "0.08", "0.12", 1])
    close(adjust_p_values(ps, "benjamini-hochberg"), ["0.04", "0.04", "0.04", "0.5"])
    assert adjust_p_values([]) == []
    raises(ValueError, adjust_p_values, [2])
    raises(ValueError, adjust_p_values, [0.5], "tukey")


if __name__ == "__main__":
    run(globals())
