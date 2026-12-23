"""Checks statistics and distributions against known values. Run: python tests/test_statistics.py

The long decimals were worked out with mpmath at 80 digits.
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from ashmath import *


def close(a, b, digits=48):
    """a and b agree to this many significant digits, however small they are."""
    a, b = Num(a), Num(b)
    assert abs(a - b) <= Num(10) ** -digits * abs(b), f"{a} is not {b}"


def fails(f, *args, **kwargs):
    try:
        f(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(f"{f.__name__}{args} should fail")


def test_descriptive():
    data = [2, 4, 4, 4, 5, 5, 7, 9]
    assert mean(data) == 5 and median(data) == Num("4.5") and mode(data) == 4
    assert variance(data, population=True) == 4 and standard_deviation(data, population=True) == 2
    close(variance(data), Num(32) / 7)
    close(standard_deviation(data), sqrt(Num(32) / 7))
    assert mean(["0.1", "0.2", "0.3"]) == Num("0.2")
    assert median([3, 1, 2]) == 2 and median(Vector(1, 10)) == Num("5.5")
    assert mode([3, 1, 1, 3]) == 3
    assert mean(x for x in (1, 2, 6)) == 3 and mean([0, 0]) == 0


def test_quantile():
    data = [4, 1, 3, 2]
    assert [quantile(data, p) for p in (0, 0.25, 0.5, 1)] == [1, Num("1.75"), Num("2.5"), 4]
    assert quantile([7], 0.3) == 7


def test_two_lists():
    xs, ys = [1, 2, 3, 4], [2, 4, 5, 9]
    close(covariance(xs, ys), Num(11) / 3)
    assert covariance(xs, ys, population=True) == Num("2.75")
    close(correlation(xs, ys), 11 / sqrt(Num(130)))
    assert correlation(xs, [-3 * x for x in xs]) == -1


def test_large_numbers_close_together():
    big = 10 ** 80
    assert variance([Num(f"{big}.1"), Num(f"{big}.2"), Num(f"{big}.3")]) == Num("0.01")
    assert correlation([big + 1, big + 2, big + 3], [1, 2, 3]) == 1


def test_normal():
    close(normal_pdf(0), 1 / sqrt(2 * pi()))
    close(normal_pdf(1.5), "0.1295175956658917276140995579547414911838322388329678")
    close(normal_cdf(1.5), "0.9331927987311419339955059590201139204771048143387786")
    close(normal_cdf(130, 100, 20), normal_cdf(1.5))
    close(normal_cdf(40, upper=True), "3.655893540915029703748985802688283665053944619977373e-350")
    assert normal_cdf(-40) == normal_cdf(40, upper=True)
    z = "1.959963984540054235524594430520551527955550077869548"
    close(normal_quantile("0.975"), z)
    close(normal_quantile("0.025"), "-" + z)
    close(normal_quantile("0.975", 100, 15), 100 + 15 * Num(z))
    close(normal_quantile("1e-100", upper=True),
          "21.27345356096532429511721218866222641864876548625168")
    assert normal_quantile(0.5, 3, 2) == 3


def test_gamma():
    close(gamma_pdf(2.5, 3.7), "0.2336134738345527536509682081867484543436992366086454")
    close(gamma_cdf(2.5, 3.7), "0.2985451307009198436488308855904435487308466895501765")
    close(gamma_cdf(5, 3.7, 2), gamma_cdf(2.5, 3.7))
    close(gamma_pdf(5, 3.7, 2), gamma_pdf(2.5, 3.7) / 2)
    close(gamma_cdf(200, 3.7, upper=True), "5.489765201316540056238663771375635642233438580579703e-82")
    close(gamma_quantile("0.95", 3.7, 2), "14.64701485282786390567170495223103899513625230340361")
    close(gamma_quantile(0.3, 0.01), "2.917417191745872101432745388317535393622933612501597e-53")
    close(gamma_cdf(3, 1, 2), 1 - exp(-Num(1.5)))         # the exponential distribution
    close(gamma_quantile("1e-60", 1, upper=True), 60 * ln(10))
    assert gamma_cdf(-1, 2) == 0 and gamma_cdf(-1, 2, upper=True) == 1
    assert gamma_pdf(0, 1, 4) == 0.25 and gamma_pdf(0, 2) == 0 and gamma_quantile(0, 2) == 0


def test_beta():
    close(beta_pdf(0.3, 2.5, 1.2), "0.5228134090254072373654198970429486818254495232827973")
    close(beta_cdf(0.3, 2.5, 1.2), "0.06417089830947952095025375797439787756399238616779676")
    close(beta_quantile(0.9, 2.5, 1.2), "0.935843917190551131875447569199399095699253327348254")
    close(beta_cdf("0.2", 1, 3), 1 - Num("0.8") ** 3)
    close(beta_cdf("0.2", 1, 300, upper=True), Num("0.8") ** 300)
    close(beta_quantile("1e-90", 3, 1), Num("1e-30"))
    close(beta_quantile("0.3", 0.5, 0.5), sin(pi() * Num("0.15")) ** 2)
    assert [beta_cdf(x, 2, 3) for x in (-1, 0, 1, 2)] == [0, 0, 1, 1]
    assert beta_quantile(0, 2, 3) == 0 and beta_quantile(1, 2, 3) == 1
    assert beta_pdf(0, 1, 3) == 3 and beta_pdf(1, 2, 3) == 0


def test_t():
    close(t_pdf(2, 10), "0.06114576632121817585163950770628666924024405352272345")
    close(t_cdf(2.5, 10, upper=True), "0.01572342211830440212471985313795343393997496961743096")
    close(t_cdf(-2.5, 10), t_cdf(2.5, 10, upper=True))
    close(t_quantile("0.975", 10), "2.228138851986274748395490663201806717856019366416733")
    close(t_quantile("0.001", 2.5), "-13.82219311086596463941907947331421279141121644159512")
    # 1 degree of freedom is the Cauchy distribution
    close(t_cdf(3, 1), Num("0.5") + atan(3) / pi())
    close(t_quantile("0.9", 1), tan(pi() * Num("0.4")))
    close(t_quantile("0.500000000000001", 1), tan(pi() * Num("1e-15")))
    close(t_cdf("1e40", 1, upper=True), 1 / (pi() * Num("1e40")))
    assert t_cdf(0, 3) == 0.5 and t_quantile(0.5, 3) == 0


def test_quantiles_undo_cdfs():
    for p in ("1e-30", "0.2", "0.5", "0.77"):
        for upper in (False, True):
            close(normal_cdf(normal_quantile(p, upper=upper), upper=upper), p, 45)
            for a, b in ((0.3, 4), (6, 0.8), (50, 70)):
                close(gamma_cdf(gamma_quantile(p, a, b, upper), a, b, upper), p, 45)
                close(t_cdf(t_quantile(p, a, upper), a, upper), p, 45)
                if (b, upper) != (0.8, True) and (p, upper) != ("1e-30", True):
                    close(beta_cdf(beta_quantile(p, a, b, upper), a, b, upper), p, 45)


def test_other_precisions():
    try:
        for digits in (10, 120):
            Num.precision = digits
            close(t_quantile("0.9", 1), tan(pi() * Num("0.4")), digits - 2)
            close(gamma_quantile("0.3", 1), -ln(Num("0.7")), digits - 1)
            close(beta_quantile("0.3", 0.5, 0.5), sin(pi() * Num("0.15")) ** 2, digits - 1)
            close(normal_cdf(normal_quantile("0.3")), "0.3", digits - 2)
            assert Num.precision == digits
    finally:
        Num.precision = 50


def test_incomplete_beta_for_tiny_x():
    close(incomplete_beta("5e-70", 2, 1), Num("5e-70") ** 2 / 2)      # used to fail
    close(incomplete_beta("6e-70", 0.5, 0.5, regularized=True), 2 * asin(sqrt(Num("6e-70"))) / pi())


def test_bad_arguments():
    for f in (mean, median, mode, variance):
        fails(f, [])
    fails(variance, [1])
    fails(mean, [1, I])
    fails(quantile, [1, 2], 1.5)
    fails(covariance, [1, 2], [1, 2, 3])
    fails(correlation, [1, 1], [1, 2])
    fails(normal_pdf, 0, 0, 0)
    fails(normal_cdf, I)
    fails(normal_quantile, 0)
    fails(gamma_cdf, 1, -1)
    fails(gamma_pdf, 0, 0.5)
    fails(gamma_quantile, 1, 2)
    fails(beta_quantile, 2, 1, 1)
    fails(beta_pdf, 1, 1, 0.5)
    fails(t_cdf, 1, 0)
    fails(t_quantile, 1, 5)


def test_shape():
    data = [2, 4, 4, 4, 5, 5, 7, 9]
    assert skewness(data, population=True) == Num("0.65625")
    assert kurtosis(data, population=True) == Num("-0.21875")
    close(skewness(data), Num("0.65625") * sqrt(Num(56)) / 6)
    close(kurtosis(data), Num("0.940625"))
    assert skewness([1, 2, 3]) == 0


def test_chi_square_f_exponential_uniform():
    close(chi_square_quantile("0.95", 1), normal_quantile("0.975") ** 2)
    close(chi_square_cdf(5, 2, upper=True), exp(-Num("2.5")))
    close(chi_square_pdf(5, 2), exp(-Num("2.5")) / 2)
    close(f_cdf("2.5", 1, 10), 1 - 2 * t_cdf(sqrt(Num("2.5")), 10, upper=True))
    close(f_quantile("0.95", 1, 10), t_quantile("0.975", 10) ** 2)
    close(f_pdf(3, 2, 2), Num(1) / 16)                      # 1/(1 + x)**2
    close(f_cdf(3, 2, 2, upper=True), "0.25")
    assert f_pdf(0, 2, 5) == 1 and f_pdf(0, 3, 5) == 0 and f_cdf(-1, 2, 2) == 0
    close(exponential_cdf(3, 2), 1 - exp(-Num("1.5")))
    close(exponential_quantile("1e-60", upper=True), 60 * ln(10))
    close(exponential_quantile("1e-40", 2), 2 * Num("1e-40") + Num("1e-80"))
    assert uniform_cdf(3, 1, 5) == 0.5 and uniform_cdf(9, 1, 5) == 1 and uniform_pdf(3, 1, 5) == 0.25
    assert uniform_quantile("0.25", 1, 5) == 2 and uniform_quantile("0.25", 1, 5, upper=True) == 4


def test_binomial():
    close(binomial_pmf(3, 10, "0.5"), Num(120) / 1024)
    close(binomial_cdf(3, 10, "0.5"), Num(176) / 1024)
    total = Num(0)
    for k in range(31):                                     # compare with adding it all up
        exact = binomial(30, k) * Num("0.3") ** k * Num("0.7") ** (30 - k)
        total += exact
        close(binomial_pmf(k, 30, "0.3"), exact, 47)
        close(binomial_cdf(k, 30, "0.3"), total, 47)
        if k < 30:
            tail = binomial_cdf(k, 30, "0.3", upper=True)
            assert binomial_quantile(tail, 30, "0.3", upper=True) == k
    assert binomial_pmf(2.5, 10, 0.5) == 0 and binomial_cdf(2.5, 10, 0.5) == binomial_cdf(2, 10, 0.5)
    assert binomial_cdf(-1, 5, 0.5) == 0 and binomial_cdf(5, 5, 0.5) == 1
    assert [binomial_cdf(k, 5, 0) for k in (-1, 0)] == [0, 1]
    assert [binomial_cdf(k, 5, 1) for k in (4, 5)] == [0, 1]
    assert binomial_quantile(0.5, 1, 0.5) == 0 and binomial_quantile(0.975, 100, 0.5) == 60
    assert binomial_quantile(0, 9, 0.5) == 0 and binomial_quantile(1, 9, 0.5) == 9
    close(binomial_pmf(0, 10 ** 60, "1e-60"), exp(-1))      # close to a Poisson variable


def test_poisson():
    close(poisson_pmf(0, 2), exp(-2))
    close(poisson_cdf(1, 2), 3 * exp(-2))
    close(poisson_cdf(1, 2, upper=True), 1 - 3 * exp(-2))
    assert poisson_cdf(-1, 2) == 0 and poisson_pmf(1.5, 2) == 0
    for k in range(0, 60, 7):
        assert poisson_quantile(poisson_cdf(k, 25), 25) == k
        assert poisson_quantile(poisson_cdf(k, 25, upper=True), 25, upper=True) == k


def test_samples():
    set_seed(7)
    first = normal_sample(3) + poisson_sample(3, 100) + random_sample(range(9), 9)
    set_seed(7)
    assert first == normal_sample(3) + poisson_sample(3, 100) + random_sample(range(9), 9)
    assert sorted(first[6:]) == list(range(9))
    # With this seed fixed, the averages always come out the same. They should be
    # within 4 standard errors of the true ones.
    n = 1500
    for xs, average, var in (
            (normal_sample(n, 5, 2), 5, 4), (gamma_sample(n, 3, 2), 6, 12),
            (gamma_sample(n, "0.4"), "0.4", "0.4"), (beta_sample(n, 2, 3), "0.4", "0.04"),
            (t_sample(n, 10), 0, "1.25"), (chi_square_sample(n, 4), 4, 8),
            (f_sample(n, 4, 20), Num(20) / 18, "0.85"), (exponential_sample(n, 3), 3, 9),
            (uniform_sample(n, 2, 5), "3.5", "0.75"), (binomial_sample(n, 10, 0.3), 3, "2.1"),
            (binomial_sample(n, 200, 0.7), 140, 42), (poisson_sample(n, 2), 2, 2),
            (poisson_sample(n, 60), 60, 60)):
        assert len(xs) == n and abs(mean(xs) - Num(average)) < 4 * sqrt(Num(var) / n)
    assert all(isinstance(k, int) for k in binomial_sample(5, 99, 0.5) + poisson_sample(5, 99))
    assert binomial_sample(2, 50, 0) == [0, 0] and binomial_sample(2, 50, 1) == [50, 50]
    assert set(random_sample("ab", 100, repeat=True)) == {"a", "b"} and random_sample([], 0) == []


def test_t_test():
    r = t_test([5, 6, 7, 9], mean=4)                        # mean 6.75, variance 35/12
    close(r.statistic, Num("2.75") / sqrt(Num(35) / 48))
    assert r.df == 3
    close(r.p_value, 2 * t_cdf(r.statistic, 3, upper=True))
    xs, ys = [1, 2, 3, 4], [2, 4, 6, 8, 10]                 # variances 5/3 and 10
    r = t_test(xs, ys)
    square = Num(5) / 12 + 2
    close(r.statistic, Num("-3.5") / sqrt(square))
    close(r.df, square ** 2 / ((Num(5) / 12) ** 2 / 3 + 1))
    r = t_test(xs, ys, equal_variances=True)
    assert r.df == 7
    close(r.statistic, Num("-3.5") / sqrt(Num(45) / 7 * Num("0.45")))
    up, down = t_test(xs, ys, tail="upper").p_value, t_test(xs, ys, tail="lower").p_value
    close(up + down, 1)
    close(t_test(xs, ys).p_value, 2 * down)
    assert t_test(xs, ys[:4], paired=True) == t_test([-1, -2, -3, -4])


def test_chi_square_test():
    r = chi_square_test([18, 22, 16, 25, 12, 27])
    assert r.statistic == Num("8.1") and r.df == 5
    close(r.p_value, chi_square_cdf("8.1", 5, upper=True))
    assert chi_square_test([90, 10], [75, 25]).statistic == 12
    r = chi_square_test([[20, 30], [35, 15]])
    close(r.statistic, Num(100) / 11)
    assert r.df == 1 and r == chi_square_test(Matrix([[20, 30], [35, 15]]))
    assert chi_square_test([5, 9, 6, 8], fitted=1).df == 2


def test_linear_regression():
    fit = linear_regression([1, 2, 3, 4], [2, 4, 5, 9])
    assert fit.coefficients == [Num("-0.5"), Num("2.2")] and fit(5) == Num("10.5")
    assert fit.slope == Num("2.2") and fit.intercept == Num("-0.5") and fit.df == 2
    assert fit.residuals == [Num("0.3"), Num("0.1"), Num("-1.1"), Num("0.7")]
    close(fit.r_squared, correlation([1, 2, 3, 4], [2, 4, 5, 9]) ** 2)
    close(fit.standard_errors[1], sqrt(Num("0.18")))        # sqrt((1.8/2) / 5)
    close(fit.p_values[1], 2 * t_cdf(Num("2.2") / sqrt(Num("0.18")), 2, upper=True))
    # y = 1 + 2a - 3b, with columns that are nearly alike
    rows = [[1, 1], [2, Num("2.0000000000000000000000000000000001")], [3, 3], [4, 5]]
    fit = linear_regression(rows, [1 + 2 * Num(a) - 3 * Num(b) for a, b in rows])
    assert fit.coefficients == [1, 2, -3] and fit.r_squared == 1 and fit(1, 1) == 0
    assert fit.p_values == [0, 0, 0] and fit.standard_errors == [0, 0, 0]
    assert linear_regression([0, 1], [1, 3]).slope == 2


def test_bad_arguments_for_tests_and_samples():
    fails(skewness, [1, 1, 1])
    fails(kurtosis, [1, 2, 3])
    fails(f_pdf, 0, 1, 1)
    fails(uniform_pdf, 0, 2, 2)
    fails(binomial_cdf, 1, 2.5, 0.5)
    fails(binomial_pmf, 1, 2, 1.5)
    fails(poisson_quantile, 1, 3)
    fails(poisson_pmf, 1, 0)
    fails(random_sample, [1, 2], 3)
    fails(random_sample, [], 1, repeat=True)
    fails(normal_sample, -1)
    fails(set_seed, -1)
    fails(t_test, [1])
    fails(t_test, [2, 2, 2])
    fails(t_test, [1, 2], [1, 2, 3], paired=True)
    fails(t_test, [1, 2], tail="left")
    fails(chi_square_test, [5])
    fails(chi_square_test, [5, 6], [5, 7])
    fails(chi_square_test, [[1, 2], [0, 0]])
    fails(linear_regression, [1, 1, 1], [1, 2, 3])
    fails(linear_regression, [1, 2], [1])
    fails(linear_regression, [1], [1])


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
