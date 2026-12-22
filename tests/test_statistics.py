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


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
