"""Checks random variables, joint distributions, Bayes and estimators: python tests/test_probability_theory.py

The answers come from formulas in books, and those with few digits from scipy."""

from checks import close, method_examples, raises, run
from ashmath import *

half = Num("0.5")


def normals():
    return RandomVariable.normal().copies(2)


def test_arithmetic():
    X, Y = RandomVariable.normal(1, 2), RandomVariable.normal(3, 4)
    S = 2 * X - Y + 5
    assert S.mean() == 4 and S.variance() == 32
    close(S.cdf(6), normal_cdf(6, 4, sqrt(32)))
    assert (X - X).variance() == 0 and probability(X - X == 0) == 1              # the same variable
    assert (X + X).variance() == 16 and sum(RandomVariable.normal(1, 2).copies(2)).variance() == 8
    close((X * Y).mean(), 3)
    close((X * Y).variance(), 4 * 16 + 4 * 9 + 16 * 1)
    close((X**2).mean(), 5)
    close(exp(X).mean(), exp(3))
    close(RandomVariable.lognormal(1, 2).variance(), (exp(4) - 1) * exp(6))
    Z, W = normals()
    close((Z**2 + W**2).cdf(3), chi_square_cdf(3, 2))
    close((Z / W).cdf(2), half + atan(2) / pi(), 11)
    raises(TypeError, bool, X)
    raises(TypeError, bool, X > 1)
    raises(ValueError, RandomVariable, {1: "0.5", 2: "0.4"})
    raises(ValueError, RandomVariable.normal, 0, 0)


def test_known_sums():
    a, b = RandomVariable.poisson(3), RandomVariable.poisson(4)
    close((a + b).pmf(5), poisson_pmf(5, 7))
    close(probability(a == 2, given=a + b == 5), binomial_pmf(2, 5, Num(3) / 7))
    A, B = RandomVariable.binomial(10, "0.3"), RandomVariable.binomial(5, "0.3")
    close((A + B).pmf(4), binomial_pmf(4, 15, "0.3"))
    E = sum(RandomVariable.exponential(2).copies(3))
    close(E.cdf(5), gamma_cdf(5, 3, 2))
    U = RandomVariable.uniform().copies(3)
    close((U[0] + U[1]).cdf("0.5"), Num("0.125"))
    close(sum(U).cdf(1), Num(1) / 6)
    close((U[0] + U[1] + U[2]).variance(), Num(1) / 4)
    dice = sum(RandomVariable.die().copies(3))
    close(dice.pmf(10), Num(27) / 216)
    assert sum(dice.chances().values()) == 1 and dice.support() == (3, 18) and dice.median() in (10, 11)


def test_moments():
    X = RandomVariable.gamma(3, 2)
    close(X.moment(4), 16 * 3 * 4 * 5 * 6)
    close(X.skewness(), 2 / sqrt(3))
    close(X.kurtosis() - 3 if X.kurtosis() > 3 else X.kurtosis(), 2)
    for n in range(1, 5):
        close(X.cumulant(n), 3 * factorial(n - 1) * 2**n)
        close(derivative(X.moment_generating_function(), n)(0), X.moment(n))
    P = RandomVariable.poisson(4)
    close(P.characteristic_function()(1), exp(4 * (exp(I) - 1)))
    assert P.probability_generating_function()(1) == 1
    M = RandomVariable.uniform().moment_generating_function()
    assert M(0) == 1
    close(M(1), exp(1) - 1)
    raises(ArithmeticError, RandomVariable.cauchy().mean)
    raises(ArithmeticError, RandomVariable.pareto(2).variance)
    assert RandomVariable.pareto(3).mean() == 1.5
    close(RandomVariable.normal(0, 3).entropy(), ln(2 * pi() * exp(1) * 9) / 2, 40)
    D = RandomVariable({0: half, 1: "0.25", 2: "0.25"})
    close(D.entropy(), 1.5 * ln(2))


def test_events():
    X, Y = normals()
    close(probability((X > 0) & (Y > X)), Num("0.125"), 11)
    close(probability((X > 0) | (Y > 0)), Num("0.75"))
    close(probability(~(X > 1)), normal_cdf(1))
    close(probability(X**2 > 4), 2 * normal_cdf(2, upper=True))
    close(probability(X > 1, given=X > 0), 2 * normal_cdf(1, upper=True))
    close(probability(X**2 + Y**2 < 1), 1 - exp(-half))
    close(probability(sin(X) > 5), 0)
    # given their sum, X is normal with mean 1/2 and variance 1/2
    close(X.given(X + Y == 1).mean(), half, 11)
    close(X.given(X + Y == 1).variance(), half, 11)
    close(expectation(X, given=X > 1), normal_pdf(1) / normal_cdf(1, upper=True), 11)
    a, b = RandomVariable.die().copies(2)
    assert probability(a + b == 7) == probability(a == 3) and (a == 3).is_independent(a + b == 7)
    assert not (a == 3).is_independent(a + b == 8)
    close(probability(a > b), Num(15) / 36)
    close(expectation(a, given=a + b >= 11), Num(17) / 3)
    raises(ValueError, probability, a > 0, given=a > 6)


def test_largest_and_smallest():
    U = RandomVariable.uniform().copies(4)
    close(largest(*U).mean(), Num("0.8"), 11)
    close(smallest(*U).mean(), Num("0.2"), 11)
    X, Y = normals()
    close(largest(X, Y).mean(), 1 / sqrt(pi()), 11)
    E, F = RandomVariable.exponential(3), RandomVariable.exponential(6)
    close(smallest(E, F).mean(), 2, 11)
    close(probability(E < F), Num(2) / 3, 11)
    A, B = JointDistribution.normal([0, 0], [[1, "0.6"], ["0.6", 1]]).variables
    close(largest(A, B).mean(), sqrt(Num("0.8") / (2 * pi())), 11)


def test_samples_agree():
    set_seed(5)
    X, Y = RandomVariable.normal(), RandomVariable.exponential(2)
    Z = X * Y + 1
    sample = Z.sample(1000)
    assert abs(mean(sample) - Z.mean()) < 5 * Z.standard_deviation() / sqrt(1000)
    assert kolmogorov_smirnov_test(sample[:30], Z).p_value > 0.0001
    given = X.given(X > 1).sample(50)
    assert min(given) > 1


def test_joint():
    # a density on a triangle
    J = JointDistribution(lambda x, y: 2, on=[(0, 1), (0, 1)], where=lambda x, y: x + y < 1)
    x, y = J.variables
    close(x.mean(), Num(1) / 3, 10)
    close(x.covariance(y), Num(-1) / 36, 10)
    close(probability(x > 2 * y), Num(1) / 3, 10)
    raises(ValueError, JointDistribution, lambda x, y: 2 if x + y < 1 else 0, on=[(0, 1), (0, 1)])
    T = JointDistribution({(0, 0): "0.4", (0, 1): "0.1", (1, 0): "0.2", (1, 1): "0.3"})
    a, b = T.variables
    close(a.correlation(b), (Num("0.3") - half * Num("0.4")) / sqrt(half * half * Num("0.4") * Num("0.6")))
    close(probability(a == 1, given=b == 1), Num("0.75"))
    N = JointDistribution.normal([1, 2], [[4, 1], [1, 9]])
    p, q = N.variables
    assert p.covariance(q) == 1 and (p + q).variance() == 15 and (p + q).mean() == 3
    close(p.given(q == 5).mean(), 1 + Num(1) / 9 * 3, 11)
    raises(ValueError, JointDistribution.normal, [0, 0], [[1, 2], [2, 1]])


def test_bayes():
    now = bayes({"a": 1, "b": 3}, {"a": "0.5", "b": "0.1"})
    close(now["a"], Num("0.5") / Num("0.8"))
    raises(ValueError, bayes, {"a": 1}, {"a": 0})
    raises(ValueError, bayes, {"a": 1, "b": 1}, {"a": 1})
    P = posterior(RandomVariable.gamma(2, 1), [3, 5, 1], "poisson")
    close(P.mean(), Num(11) / 4)
    Q = posterior(RandomVariable.uniform(), [1, 1, 0], lambda x, p: p if x == 1 else 1 - p)
    close(Q.mean(), Num(3) / 5, 10)
    D = posterior(RandomVariable({"0.5": half, "0.9": half}), [1, 1, 1], "coin")
    close(D.pmf("0.9"), Num("0.729") / (Num("0.729") + Num("0.125")))
    raises(ValueError, posterior, RandomVariable.uniform(), [2], "coin")
    raises(ValueError, posterior, RandomVariable.normal(), [2], "normal")


DATA = [Num(x) for x in "2.1 3.7 1.4 5.2 2.8 0.9 4.4 2.2".split()]


def test_confidence_interval():
    close(confidence_interval([0] * 8, "proportion"), (0, 1 - Num("0.025") ** (Num(1) / 8)))
    close(confidence_interval([3, 1, 0, 5], "poisson"), (chi_square_quantile("0.025", 18) / 8, chi_square_quantile("0.975", 20) / 8))
    low, high = confidence_interval(DATA, level="0.9")
    close((low + high) / 2, mean(DATA))
    assert abs(t_test(DATA, mean=low).p_value - Num("0.1")) < 1e-30                # just not refused
    low, high = confidence_interval(DATA, "variance")
    assert low < variance(DATA) < high and close(confidence_interval(DATA, "standard deviation")[0] ** 2, low) is None
    assert confidence_interval(range(1, 21), "median") == (6, 15)
    raises(ValueError, confidence_interval, [1, 2, 3], "median")
    raises(ValueError, confidence_interval, [5], "mean")
    raises(ValueError, confidence_interval, DATA, "mean", 95)
    raises(ValueError, confidence_interval, DATA, "mode")


def test_fits():
    n, m, logs = len(DATA), mean(DATA), [ln(x) for x in DATA]
    # moving either number must make the data less likely
    models = {"gamma": gamma_pdf, "weibull": lambda x, k, s: k / s * (x / s) ** (k - 1) * exp(-(x / s) ** k)}
    for kind, density in models.items():
        fit = maximum_likelihood(DATA, density, [2, 2])
        X = fit_distribution(DATA, kind)
        close(sum(ln(X.pdf(x)) for x in DATA), fit.log_likelihood, 12)
    fit = maximum_likelihood(DATA, normal_pdf, [2, 2])
    sd = standard_deviation(DATA, population=True)
    close(fit.values, (m, sd), 12)
    close(fit.errors, (sd / sqrt(n), sd / sqrt(2 * n)), 12)
    close(fit_distribution(DATA, "lognormal").median(), exp(mean(logs)))
    for kind in ("gamma", "weibull", "lognormal", "pareto", "laplace", "uniform", "normal"):
        X = fit_distribution(DATA, kind, "moments")
        close((X.mean(), X.variance()), (m, sd**2), 11)
    B = fit_distribution([x / 10 for x in DATA], "beta")
    assert abs(B.mean() - m / 10) < 0.02
    assert fit_distribution([1, 2, 6], "geometric").mean() == 3
    raises(ValueError, fit_distribution, [-1, 2], "gamma")
    raises(ValueError, fit_distribution, [3, 3], "normal")
    raises(ValueError, fit_distribution, [1, 2], "coin")
    raises(ArithmeticError, maximum_likelihood, [1, 2, 3], lambda x, a, b: normal_pdf(x, a + b, 1), [1, 1])
    raises(ValueError, maximum_likelihood, [-1], lambda x, a: exp(-x / a) / a if x > 0 else 0, 1)


def test_information_and_bootstrap():
    close(fisher_information(RandomVariable.coin, "0.3"), 1 / Num("0.21"), 10)
    close(fisher_information(RandomVariable.geometric, "0.3"), 1 / (Num("0.09") * Num("0.7")), 9)
    close(fisher_information(RandomVariable.cauchy, 1, 2), Matrix([["0.125", 0], [0, "0.125"]]), 10)
    close(fisher_information(RandomVariable.exponential, 5), Num("0.04"), 11)
    raises(ValueError, fisher_information, RandomVariable.uniform, 0, 5)
    set_seed(3)
    found = bootstrap(range(100), mean, count=500)
    assert found.value == 49.5 and abs(found.error - 2.89) < 0.4 and found.interval[0] < 49.5 < found.interval[1]
    raises(ValueError, bootstrap, [1], mean)


def test_method_examples():
    method_examples(RandomVariable, Event, JointDistribution)


if __name__ == "__main__":
    run(globals())
