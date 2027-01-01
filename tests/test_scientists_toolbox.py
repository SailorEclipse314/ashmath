"""Checks fits against exact formulas and random data, designs by counting, and LaTeX: python tests/test_scientists_toolbox.py"""

import random
import sys
from array import array
from fractions import Fraction
from itertools import combinations

from checks import close, method_examples, raises, run
from ashmath import *


def test_examples():
    method_examples(FitReport, ResponseSurface)


def test_straight_fits():
    """A weighted line has an exact answer: (X^T W X)^-1 X^T W y."""
    xs, ys, errors = [1, 2, 4, 5, 7], [Num("2.1"), 4, Num("7.8"), Num("10.3"), 14], [Num("0.1"), Num("0.3"), Num("0.2"), Num("0.5"), Num("0.2")]
    X = Matrix([[1, x] for x in xs])
    W = Matrix([[1/e**2 if i == j else 0 for j in range(5)] for i, e in enumerate(errors)])
    C = inverse(X.T @ W @ X)
    best = C @ (X.T @ (W @ Vector(ys)))
    fit = fit_report(lambda x, a, b: a + b*x, xs, ys, y_errors=errors)
    close(fit.values, best)
    close(fit.covariance, C)
    close(measurement_covariance(*fit.parameters), C)
    chi = sum(((y - best[0] - best[1]*x)/e)**2 for x, y, e in zip(xs, ys, errors))
    close([fit.chi_square, fit.p_value, fit.df], [chi, chi_square_cdf(chi, 3, upper=True), 3])
    close(sum(r**2 for r in fit.standardized_residuals), chi)
    close([fit.aic, fit.bic], [chi + 4 + 6, chi + 2*ln(5)])
    # the same points as Measurements, as columns with units, and as a polynomial
    for other in (fit_report(1, xs, [Measurement(y, e) for y, e in zip(ys, errors)]), fit_report(1, Column(xs, "s", "t"), Column([Measurement(y, e, "m") for y, e in zip(ys, errors)]), units=["m", "m/s"])):
        close(other.values, best)
        close(other.chi_square, chi)
        assert other.names == ["c0", "c1"]
    assert other["c1"].unit == "m/s" and other.predict(3).unit == "m" and "unit" in other.table()
    # the uncertainty of the curve, from the parameters and directly
    v = Vector(1, 3)
    close(fit.predict(3).uncertainty**2, v.dot(C @ v), 40)
    low, high = fit.band(Num("0.95"))
    if "--python" not in sys.argv:                 # plots need the C++ core
        area = fit.plot().layers[0]                # the band in the plot has the same width
        drawn = [area._values(side, array("d", [2]))[0] for side in (area.function, area.below)]
        assert abs(drawn[0] - float(high(2))) < 1e-9 and abs(drawn[1] - float(low(2))) < 1e-9, drawn
    close(high(3) - low(3), 2*normal_quantile("0.975")*fit.predict(3).uncertainty, 40)
    # for a straight function the profile gives the same as the simple interval
    close(list(fit.interval("b")), list(fit["b"].interval()), 9)
    # without uncertainties: the same as linear_regression
    fit, line = fit_report(1, xs, ys), linear_regression(xs, ys)
    close(fit.values, line.coefficients)
    close([m.uncertainty for m in fit.parameters], line.standard_errors)
    close([fit.r_squared, *fit.p_values], [line.r_squared, *line.p_values], 40)
    close(list(fit.interval("c1", "0.9")), list(fit["c1"].interval("0.9")), 9)
    close(fit_report(1, xs, ys, y_errors=5, scale=True)["c1"].uncertainty, line.standard_errors[1])      # only the ratios count
    raises(ValueError, lambda: fit.p_value)


def test_curved_fits():
    xs, ys = [0, 1, 2, 3], [2, 3, 5, 7]
    f = lambda x, a, b: a*exp(b*x)
    fit, simple = fit_report(f, xs, ys), curve_fit(f, xs, ys, [1, 1])
    close(fit.values, simple.parameters)
    close([m.uncertainty for m in fit.parameters], simple.standard_errors)
    # each end of an interval really makes chi_square larger by the right amount
    fit = fit_report(f, xs, ys, y_errors="0.5")
    low, high = fit.interval("b")
    for b in (low, high):
        a = fit_report(lambda x, a: a*exp(b*x), xs, ys, y_errors="0.5")
        close(a.chi_square - fit.chi_square, normal_quantile("0.975")**2, 8)
    assert low < fit["b"].value < high
    # a parameter that the points don't limit on one side
    fit = fit_report(lambda x, k: exp(-x/k), [0, 1, 2], [1, "0.95", "0.93"], start=20, y_errors="0.05")
    low, high = fit.interval("k")
    assert 0 < low < fit["k"].value and high == inf
    # errors in x: for a line they add up to one in y
    xs, ys = [0, 1, 2, 3, 4], [Num("0.1"), Num("2.2"), Num("3.7"), Num("6.4"), Num("7.9")]
    fit = fit_report(1, xs, ys, x_errors="0.1", y_errors="0.2")
    b = fit["c1"].value
    same = fit_report(1, xs, ys, y_errors=sqrt(Num("0.04") + (b/10)**2))
    close(fit.values, same.values, 10)
    close(fit.covariance, same.covariance, 10)
    # a mistake in the best values would show in many random experiments
    chance, inside, spread = random.Random(3), 0, []
    for _ in range(60):
        data = [5*2.718281828**(-0.4*x) + chance.gauss(0, 0.1) for x in range(8)]
        fit = fit_report(lambda x, a, k: a*exp(-k*x), range(8), data, start=[4, 0.5], y_errors=0.1, precision=12)
        inside += fit["k"].sigmas_from("0.4") < 1
        spread.append(fit.chi_square)
    assert 30 <= inside <= 52 and 4.5 < sum(spread)/60 < 7.5, (inside, sum(spread)/60)
    raises(ValueError, fit_report, f, [1, 2], [1, 2])
    raises(ValueError, fit_report, f, [1, 2, None], [1, 2, 3])
    raises(ValueError, fit_report, f, [1, 2, 3], [1, 2, 3], y_errors=[1, 0, 1])
    raises(ValueError, fit_report, f, [1, 2, 3], [1, 2, 3], start=[1])
    raises(ValueError, fit_report, f, [1, 2, 3], [1, 2])
    raises(TypeError, fit_report, "f", [1, 2, 3], [1, 2, 3])
    raises(KeyError, lambda: fit["z"])


def test_compare_and_plot():
    xs = list(range(9))
    ys = [1 + 2*x - x*x/4 + d for x, d in zip(xs, [0.1, -0.1, 0.05, 0, -0.1, 0.1, 0, -0.05, 0.1])]
    fits = {name: fit_report(k, xs, ys, y_errors=0.1) for k, name in enumerate(["constant", "line", "parabola", "cubic"])}
    t = compare_fits(fits)
    assert t[0]["fit"] == "parabola" and list(t["aic"].numbers) == sorted(t["aic"].numbers)
    close(t["weight"].sum(), 1)
    raises(ValueError, compare_fits, [fits["line"], fit_report(1, xs, ys)])
    if "--python" not in sys.argv:                         # plots need the C++ core
        p = fits["parabola"].plot()
        assert len(p.layers) == 3 and p.layers[2].errors[1][0] == (0.1, 0.1)
        assert "<iframe" in p._repr_html_() and Plot()._repr_html_() is None


def coded(t):
    """The columns with -1 for the lowest and 1 for the highest value."""
    out = []
    for name in t.columns:
        v = t[name].numbers
        out.append([(2*x - min(v) - max(v))/(max(v) - min(v)) for x in v])
    return out


def test_designs():
    t = factorial_design({"a": (1, 2, 3), "b": ("x", "y"), "c [m]": (0, 1)}, copies=2, seed=5)
    assert len(t) == 24 and len(t.unique()) == 12 and t.units == {"c": "m"} and t != factorial_design({"a": (1, 2, 3), "b": ("x", "y"), "c [m]": (0, 1)}, copies=2)
    assert factorial_design({"a": (0, 4)}, center=2)["a"].numbers == [0, 4, 2, 2]
    levels = {name: (0, 10) for name in "ABCDEFG"}
    rules = {"D": "A*B", "E": "A*C", "F": "B*C", "G": "-A*B*C"}
    t = fractional_design(levels, rules)
    columns = coded(t)
    assert len(t) == 8 and all(sum(a*b for a, b in zip(u, v)) == 0 for u, v in combinations(columns, 2))
    # the aliases, against the columns themselves
    resolution, mixed = design_aliases(levels, rules)
    by_name = {}
    for size in (1, 2):
        for g in combinations(range(7), size):
            word = [1]*8
            for k in g:
                word = [a*b for a, b in zip(word, columns[k])]
            by_name["*".join("ABCDEFG"[k] for k in g)] = word
    for name, word in by_name.items():
        right = {other if w == word else "-" + other for other, w in by_name.items() if other != name and (w == word or w == [-v for v in word])}
        assert set(mixed[name]) == right, name
    assert resolution == 3 and design_aliases("ABCDE", {"E": "A*B*C*D"})[0] == 5 and design_aliases("AB", {})[0] == 3
    for k in (3, 7, 11, 15, 19, 23, 27, 30):
        t = plackett_burman_design({f"f{i}": (-1, 1) for i in range(k)})
        columns = [c.numbers for c in (t[n] for n in t.columns)]
        assert len(t) % 4 == 0 and len(t) > k and all(sum(c) == 0 for c in columns) and all(sum(a*b for a, b in zip(u, v)) == 0 for u, v in combinations(columns, 2)), k
    t = central_composite_design({"x": (-1, 1), "y": (-1, 1), "z": (-1, 1)}, center=5)
    assert len(t) == 8 + 6 + 5
    close(t["x"].max()**4, 8)
    for k, runs in ((3, 12), (4, 24), (5, 40)):
        t = box_behnken_design({f"f{i}": (-1, 1) for i in range(k)}, center=1)
        assert len(t) == runs + 1 and all(sum(v != 0 for v in row.values()) in (0, 2) for row in t) and len(t.unique()) == runs + 1
    for seed in (None, 1, 2):
        t = latin_square_design("abcde", seed)
        assert all(len(set(part["treatment"])) == 5 for name in ("row", "column") for _, part in t.group(name)) and len(t) == 25
    t = latin_hypercube_design({"x [m]": (Quantity("0 m"), Quantity("100 cm"))}, 20, seed=1)
    assert sorted(int(20*x) for x in t["x"].numbers) == list(range(20))
    # a D-optimal design is as good as the full one that exists
    grid = factorial_design({"x": (-1, 0, 1), "y": (-1, 0, 1)})
    t = optimal_design(lambda x, y: [1, x, y, x*y], grid, 4)
    assert sorted((int(r["x"]), int(r["y"])) for r in t) == [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    raises(ValueError, optimal_design, lambda x: [1, x, x**2, x**3], grid, 6)
    raises(ValueError, optimal_design, lambda x, y: [1, x, y], grid, 2)
    raises(ValueError, factorial_design, {"a": (1, 1)})
    raises(TypeError, factorial_design, [1, 2])
    raises(ValueError, fractional_design, levels, {"D": "A*Z"})
    raises(ValueError, fractional_design, levels, {"D": "A*B", "E": "A*B"})
    raises(ValueError, central_composite_design, {"a": ("x", "y")})
    raises(ValueError, box_behnken_design, {"a": (0, 1), "b": (0, 1)})


def test_effects():
    t = factorial_design({"a": (0, 10), "b": (1, 3), "c": ("no", "yes")}, copies=2)
    t = t.with_column("y", lambda a, b, c: 5 + 3*a + 2*b + (4 if c == "yes" else 0) + a*b/2, "kg")
    e = {row["effect"]: row["size"].value for row in factor_effects(t, "y", order=3)}
    assert e == {"a": 40, "b": 9, "c": 4, "a*b": 5, "a*c": 0, "b*c": 0, "a*b*c": 0}
    # no runs to spare: only the large ones stand out
    noise = random.Random(2)
    t = factorial_design({name: (-1, 1) for name in "ABCD"})
    t = t.with_column("y", [10*r["A"] + 6*r["B"]*r["C"] + Num(f"{noise.gauss(0, 0.5):.4f}") for r in t])
    found = factor_effects(t, "y", order=4)
    assert len(found) == 15 and {r["effect"] for r in found if r["p-value"] < 0.001} == {"A", "B*C"}
    t = fractional_design({name: (-1, 1) for name in "ABC"}, {"C": "A*B"}).with_column("y", [1, 2, 3, 5])
    found = factor_effects(t, "y")
    assert len(found) == 3 and {r["effect"]: r["same as"] for r in found} == {"A": "B*C", "B": "A*C", "C": "A*B"}
    raises(ValueError, factor_effects, t.with_column("y", [1, 2, 3, None]), "y")
    # a surface with a known top, in units
    t = central_composite_design({"T [degC]": (20, 40), "p [bar]": (1, 3)})
    t = t.with_column("y", lambda T, p: 50 - (T.value - 33)**2/10 - 4*(p.value - Num("1.5"))**2 + (T.value - 33)*(p.value - Num("1.5"))/5, "g")
    s = response_surface(t, "y")
    assert s.kind == "maximum" and s.inside and s.best["T"].unit == "degC"
    close([s.best["T"].value, s.best["p"].value, s.value.value], [33, "1.5", 50], 30)
    close(s(T="306.15 K", p="1500 mbar").value, 50, 30)
    assert response_surface(t.with_column("y", lambda T, p: T.value*p.value), "y").kind == "saddle"
    raises(ValueError, response_surface, factorial_design({"x": (0, 1)}).with_column("y", [1, 2]), "y")


def test_planning():
    # values that other programs give
    for n, d, groups, sides, right in ((64, 0.5, 2, 2, 0.80146), (20, 0.8, 2, 2, 0.69340), (34, 0.5, 1, 2, 0.80778)):
        assert abs(power_of_test(n, d, 1, groups=groups, sides=sides) - Num(right)) < 2e-4, (n, d, power_of_test(n, d, 1, groups=groups, sides=sides))
    assert sample_size(0.5, 1) == 64 and sample_size(0.5, 1, groups=1) == 34 and sample_size(100, 1) == 2
    n = sample_size(0.3, 1, 0.9, sides=1)
    assert power_of_test(n, 0.3, 1, sides=1) >= 0.9 > power_of_test(n - 1, 0.3, 1, sides=1)
    # against experiments with random numbers
    chance, found = random.Random(7), 0
    for _ in range(1500):
        a, b = [chance.gauss(0, 1) for _ in range(10)], [chance.gauss(1.2, 1) for _ in range(10)]
        ma, mb = sum(a)/10, sum(b)/10
        s = ((sum((x - ma)**2 for x in a) + sum((x - mb)**2 for x in b))/18)**0.5
        found += abs(ma - mb)/s/(2/10)**0.5 > 2.10092204
    assert abs(found/1500 - float(power_of_test(10, 1.2, 1))) < 0.04
    raises(ValueError, sample_size, 0, 1)
    raises(ValueError, sample_size, "1 m", "1 s")
    raises(ValueError, power_of_test, 1, 1, 1)


def test_digits_of_the_power():
    for n, d, more in ((10, "1.2", {}), (25, "0.5", {"sides": 1}), (200, "0.2", {"groups": 1})):
        found = power_of_test(n, d, 1, **more)
        Num.precision = 70
        better = power_of_test(n, d, 1, **more)
        Num.precision = 50
        assert abs(found - better) < Num("2e-50"), (n, d, found, better)


def test_latex():
    for x, right in [
            (Num("1.5e-9"), r"1.5 \times 10^{-9}"), (Num("1e20"), "10^{20}"), (pi(), "3.14159"), (Fraction(-3, 4), r"-\frac{3}{4}"), (3 - 2*I, r"3 - 2\, i"), (12345678, "12345678"),
            (Quantity("5 um"), r"5\,\mu \mathrm{m}"), (Quantity("3 kohm"), r"3\,\mathrm{k}\Omega"), (Quantity("5 J/(kg K)"), r"5\,\mathrm{J}\,\mathrm{kg}^{-1}\,\mathrm{K}^{-1}"),
            (Vector(1, 2), r"\begin{pmatrix} 1 \\ 2 \end{pmatrix}"), (lambda x: (x + 1)*(x - 2)**2, r"\left(x + 1\right) \left(x - 2\right)^{2}"), (lambda x: x - (x - 1), None),
            (lambda x: 2**(x/3), r"2^{\frac{x}{3}}"), (lambda x: sin(x)**2, r"\sin^{2}\left(x\right)"), (lambda omega, t_0: sqrt(omega*t_0), None), (lambda x: abs(x) + pi(), r"\left|x\right| + \pi"),
            (lambda x: 3*2**x, r"3 \cdot 2^{x}"), (lambda x: -x**2, "-x^{2}"), (lambda x: x*(-3), None), ([1, 2], r"\left[1, 2\right]"), ("50% & more", r"\text{50\% \& more}")]:
        text = to_latex(x)
        assert right is None or text == right, (text, right)
        assert text.count("{") == text.count("}") or "\\{" in text
        assert text.count(r"\left") - text.count(r"\leftarrow") == text.count(r"\right")
    u = UnknownFunction("y")
    assert to_latex(lambda x: derivative(u)(x)) == r"y'\left(x\right)"
    assert to_latex(lambda x_max: x_max, name="g_1") == r"g_{1}\left(x_{\mathrm{max}}\right) = x_{\mathrm{max}}"
    assert to_latex(Num(1)/3, digits=None).count("3") == 50 and to_latex(electron_mass).startswith(r"(9.1093837139 \pm")
    t = to_latex(Table({"a_b": ["x&y", None], "v [m]": [Measurement("1.0 +- 0.1"), 2]}))
    assert r"a\_b & v [$\mathrm{m}$] \\" in t and r"x\&y & $1.00 \pm 0.10$ \\" in t and "\n & 2 \\\\" in t
    assert r"$\chi^2/\mathrm{df}$" in to_latex(fit_report(1, [0, 1, 2], [0, 1, 3], y_errors=1)) and "scatter" in to_latex(fit_report(1, [0, 1, 2], [0, 1, 3]))
    raises(TypeError, to_latex, object())
    raises(ValueError, to_latex, lambda x: 1 if x > 0 else 2)
    raises(ValueError, to_latex, Table({"a": [1]}), name="t")
    assert notebook_math() is False


if __name__ == "__main__":
    run(globals())
