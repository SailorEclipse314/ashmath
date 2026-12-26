"""Checks measure theory against integrals and measures that are known exactly, and against its own theorems.

Run: python tests/test_measure_theory.py [names of tests] [--python]
"""

from itertools import combinations

from checks import close, method_examples, raises, run
from ashmath import *


def test_sigma_algebras():
    A = SigmaAlgebra([1, 2, 3, 4], [[1], [1, 2]])
    assert len(A) == 8 and [1, 2] in A and [3] not in A
    assert is_sigma_algebra(range(4), [[], [0, 1], [2, 3], [0, 1, 2, 3]])
    assert not is_sigma_algebra(range(4), [[], [0], [0, 1, 2, 3]])
    # the theorem of Dynkin: from a pi-system, both give the same
    for sets in ([[1, 2], [2]], [[1], [3, 4]], [[1, 2, 3], [2, 3], [3]]):
        sets = sets + [[]]
        if is_pi_system(sets):
            assert {frozenset(s) for s in dynkin_system(range(1, 5), sets)} == \
                {frozenset(s) for s in SigmaAlgebra(range(1, 5), sets).sets()}
    assert is_dynkin_system(range(1, 5), dynkin_system(range(1, 5), [[1, 2], [2, 3]]))


def test_finite_measures():
    mu = FiniteMeasure({"a": 3, "b": -1, "c": -4, "d": 2})
    plus, minus = mu.jordan_decomposition()
    for k in range(5):
        for s in combinations("abcd", k):
            close(plus(s) - minus(s), mu(s))
    close(mu.total_variation(), 10)
    nu = FiniteMeasure([2, 0, 5])
    one, two = FiniteMeasure([1, 7, 1]).lebesgue_decomposition(nu)
    assert one.is_absolutely_continuous(nu) and two.is_singular(nu)
    close(one([1, 2, 3]) + two([1, 2, 3]), 9)
    die = FiniteMeasure.uniform(6)
    algebra = SigmaAlgebra.from_function(6, lambda x: x % 3)
    given = die.conditional_expectation(lambda x: x**2, algebra)
    for s in algebra.sets():                          # what makes it the conditional expectation
        close(die.integral(lambda x: given[x], over=s), die.integral(lambda x: x**2, over=s))
    raises(ValueError, FiniteMeasure.uniform(3).radon_nikodym, FiniteMeasure([1, 0, 1]))


def test_lebesgue_integral():
    close(lebesgue_integral(lambda x: 1 / sqrt(x), "(0, 1]"), 2, 14)
    close(lebesgue_integral(lambda x: exp(-x**2)), sqrt(pi()), 14)
    assert lebesgue_integral(lambda x: 1 / x, "(0, 1]") == inf
    raises(ArithmeticError, lebesgue_integral, lambda x: sin(x) / x, "[1, inf)")     # its size has no finite integral
    half = Num(1) / 2
    close(distribution_function(lambda x: x**2, 0.25, "[0, 1]"), half, 14)
    close(decreasing_rearrangement(lambda x: x, 0.25, "[0, 1]"), 0.75, 12)
    close(essential_supremum(lambda x: x * (1 - x), "[0, 1]"), 0.25, 12)
    s = simple_approximation(lambda x: x, 4, "[0, 1]")
    assert 0 <= half - s.integral() <= Num(2) ** -4


def test_measures():
    mu = Measure(lambda x: 2 * x, "[0, 1]", atoms={3: 1}) + cantor_measure()
    close(mu.total(), 3, 14)
    smooth, points, rest = mu.lebesgue_decomposition()
    close([smooth.total(), points.total(), rest.total()], [1, 1, 1], 14)
    normal = gaussian_measure()
    close(normal.quantile("0.975"), "1.959963984540054", 12)
    close(normal.moment(4), 3, 13)
    close(normal.characteristic_function(1), exp(Num(-1) / 2), 13)
    both = gaussian_measure(1, 2).convolve(gaussian_measure(2, 1))
    close(both.density(0.5), gaussian_measure(3, sqrt(5)).density(0.5), 12)
    close(lebesgue_measure("[0, 1]").stieltjes_transform(2), -ln(2), 14)
    poisson = Measure.discrete(lambda n: exp(-2) * 2**n / factorial(n))
    close([poisson.mean(), poisson.variance()], [2, 2], 13)
    cauchy = Measure(lambda x: 1 / (pi() * (1 + x**2)))
    assert cauchy.moment(2) == inf
    close(normal.pushforward(exp, ln).mean(), exp(0.5), 12)
    close(ProductMeasure(lebesgue_measure("[0, 1]"), lebesgue_measure("[0, 2]")).integral(lambda x, y: x * y), 1, 11)


def test_cantor():
    close(cantor_function(Num(1) / 4), Num(1) / 3, 14)
    close(cantor_measure().cdf(Num(1) / 4), Num(1) / 3, 14)
    close(cantor_measure().variance(), Num(1) / 8, 13)
    close(similarity_dimension([Num(1) / 3] * 2), ln(2) / ln(3), 40)
    close(similarity_dimension(["0.5", "0.25"]), ln(golden_ratio()) / ln(2), 40)
    C = CantorSet()
    assert Num(1) / 4 in C and Num(1) / 2 not in C


def test_distances():
    one, two = gaussian_measure(), gaussian_measure(1)
    phi = gaussian_measure().cdf(0.5)
    close(measure_distance(one, two), 2 * phi - 1, 10)
    close(measure_distance(one, two, "hellinger"), sqrt(1 - exp(Num(-1) / 8)), 10)
    close(measure_distance(one, two, "kolmogorov"), 2 * phi - 1, 10)
    close(relative_entropy(one, two), 0.5, 10)
    close(measure_distance(dirac_measure(0), dirac_measure(3), "wasserstein"), 3, 10)


def test_maps():
    # the density of the logistic map 4x(1 - x) doesn't change
    density = lambda x: 1 / (pi() * sqrt(x * (1 - x)))                             # noqa: E731
    P = transfer_operator([lambda y: (1 - sqrt(1 - y)) / 2, lambda y: (1 + sqrt(1 - y)) / 2])
    close(P(density)(0.3), density(Num("0.3")), 12)
    golden = golden_ratio() - 1
    close(birkhoff_average(lambda x: (x + golden) % 1, lambda x: x, 0, 987), 0.5, 2)


def test_examples_of_methods():
    method_examples(SigmaAlgebra, FiniteMeasure, OuterMeasure, Measure, ProductMeasure, CantorSet, SimpleFunction)


if __name__ == "__main__":
    run(globals())
