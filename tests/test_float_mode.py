"""use_floats, and the layer that it switches. Run: python tests/test_float_mode.py"""

import inspect
import pickle

from checks import close, raises, run
import ashmath
from ashmath import *


def near(ours, right, digits=14):
    assert type(ours) is (complex if isinstance(right, Num) and not right.is_real() else float), f"{ours!r} isn't a float"
    close(ours, right, digits)


def test_switch():
    assert type(sin(2)) is Num and Num.precision == 50
    with use_floats() as setting:
        assert repr(setting) == "<16-digit floats>" and Num.precision == 17 and type(sin(2)) is float
        with use_floats(False):
            assert type(sin(2)) is Num and Num.precision == 50
        assert type(sin(2)) is float and Num.precision == 17
        use_floats()                            # twice changes nothing
    assert type(sin(2)) is Num and Num.precision == 50
    Num.precision = 30
    use_floats()
    use_floats(False)
    assert Num.precision == 30 and type(pi()) is Num
    Num.precision = 50
    raises(TypeError, use_floats, 1)


def test_an_error_leaves_it_on():
    with use_floats():
        raises(ValueError, loggamma, -1.5)
        raises(TypeError, integral, 0, 1, 2)
        assert type(besselj(0, 1)) is float
    try:
        with use_floats():
            raise KeyError
    except KeyError:
        pass
    assert type(exp(1)) is Num


def test_functions_of_one_number():
    from ashmath.parallel_computing.float_mode import _ONE
    for name in _ONE:
        f = getattr(ashmath, name)
        for x in (0.7, -0.3, 2, 2.5, 1, -3, 31.25, 1e-7, 0.5 + 0.25j, -2 + 1j, -1.5 - 0.75j):
            try:
                right = Num(f(x))
            except (ValueError, ZeroDivisionError, ArithmeticError) as problem:
                with use_floats():
                    raises(type(problem), f, x)
                continue
            with use_floats():
                found = f(x)
            assert type(found) in (int, float, complex), (name, x, found)
            assert abs(Num(found) - right) <= abs(right) * Num("2e-13") + Num("1e-300"), (name, x, found, right)


def test_outside_the_floats():
    with use_floats():
        near(sqrt(-4), 2 * I)
        near(ln(-1), pi() * I)
        near(asin(2), Num("1.5707963267948966") + I * Num("1.3169578969248167"))
        big = exp(1000)
        assert type(big) is Num and big > Num(10) ** 434
        assert type(gamma(200)) is Num
        assert type(sin(Num(2))) is Num and type(besselj(0, Num(1))) is Num      # a Num stays one
        near(sin("0.5"), Num("0.479425538604203"))
        raises(ZeroDivisionError, csc, 0)


def test_other_direct_functions():
    cases = [(atan2, -1, -2.5), (log, 8, 2), (log, 50), (log, 5, 7), (root, 27, 3), (root, 5.5, 7), (root, -8, 3), (normal_pdf, 3.3, 1, 2),
             (normal_cdf, -9.0), (normal_cdf, 1.5), (mean, [1, 2.5, 3]), (variance, [1, 2.5, 3]), (standard_deviation, [1, 2.5, 3]),
             (median, [3, 1, 2, 9]), (median, [3, 1, 2]), (covariance, [1, 2, 3], [3, 4.5, 1]), (besselj, 1, 2.5), (zeta, 3), (beta, 2.5, 3),
             (normal_quantile, 0.3), (ellipk, 0.5), (golden_ratio,), (euler_gamma,), (pi,), (det, [[1, 2], [3, 4.5]])]
    for f, *args in cases:
        right = Num(f(*args))
        with use_floats():
            near(f(*args), right)
    with use_floats():
        near(variance([1, 2, 4], population=True), Num(14) / 9)
        near(normal_cdf(1, upper=True), Num("0.158655253931457051"))
        raises(ValueError, mean, [])
        raises(ValueError, normal_pdf, 1, 0, -1)


def test_integrals():
    cases = [(0, 1, lambda x: exp(-x * x)), (1, 0, lambda x: exp(-x * x)), (-inf, inf, lambda x: exp(-x * x)), (0, inf, lambda x: exp(-x)),
             (-inf, 1, lambda x: exp(x)), (0, 6, sin), (-1, 1, lambda x: x**3), (0, 3, lambda x: sin(50 * x)**2),
             (0, 1, lambda x: exp(-10**6 * (x - Num("0.4"))**2))]
    for a, b, f in cases:
        right = integral(a, b, f)
        with use_floats():
            near(integral(a, b, f), right)
    with use_floats():
        near(integral(0, 1, lambda x: abs(x - 0.3)), Num("0.29"))       # a corner
        near(integral(0, 1, lambda x, y: x * y, n=2), Num("0.25"))
        near(integral(0, 1, lambda x: 2), Num(2))
        raises(TypeError, integral, lambda x: x, 0, 1)
        assert type(integral(0, 1, exp, precision=30)) is float


def test_roots():
    cases = [(lambda x: cos(x) - x, 1), (cos, (1, 2)), (lambda x: x * x - 2, 1.5), (lambda x: x * x + 1, 1j), (sin, 3), (lambda x: (x - 1)**2, 3),
             (lambda x: x**3, 1), (lambda x: exp(x) - 1e5, 0), (lambda x: x - 1e-9, 1)]
    for f, start in cases:
        right = find_root(f, start)
        with use_floats():
            near(find_root(f, start), right)
    with use_floats():
        raises(ArithmeticError, find_root, lambda x: x * x + 1, 1)


def test_things_inside_results():
    with use_floats():
        assert {type(x) for x in polyroots([1, 2, 3])} == {complex}
        assert {type(x) for x in fft([1, 2, 3, 4.5])} <= {float, complex}
        assert "sqrt(2)" in str(derivative(lambda x: sqrt(2) * x**2))       # formulas stay exact
        near(float(derivative(sin)(1)), Num("0.540302305868139717"))
        assert str(antiderivative(lambda x: x * sin(x))) == "lambda x: sin(x) - x*cos(x)"
        assert Num("0.5") in proven_integral(0, 1, lambda x: x)


def test_matrices_are_fast():
    assert not Matrix([[1, 2], [3, 4]]).is_fast
    with use_floats():
        assert Matrix([[1, 2], [3, 4]]).is_fast and not Matrix([[1, 2], [3, 4]], fast=False).is_fast
        close((Matrix([[1, 2], [3, 4]]) @ Matrix([[0, 1], [1, 0]]))[0, 0], 2, 14)


def test_functions_get_floats_on_all_cores():
    with use_floats():
        assert [type(x) for x in parallel_map(lambda x: sin(x), range(3))] == [float] * 3


def test_layers_look_like_the_functions():
    assert pickle.loads(pickle.dumps(sin)) is sin and pickle.loads(pickle.dumps(integral)) is integral
    assert list(inspect.signature(integral).parameters) == ["lower", "upper", "f", "n", "precision"]
    assert sin.__name__ == "sin" and "sine" in sin.__doc__
    assert str(derivative(sin)) == "lambda x: cos(x)"


if __name__ == "__main__":
    run(globals())
