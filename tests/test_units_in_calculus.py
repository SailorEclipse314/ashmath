"""Checks integrals, derivatives and antiderivatives of numbers with units: against plain numbers in
SI units, against each other, and that units that don't fit are refused.

Run: python tests/test_units_in_calculus.py [names of tests] [--python]
"""

from checks import close, raises, run

from ashmath import *

Q = Quantity


def same(ours, right, digits=14):
    """ours is this quantity, in this very unit."""
    right = Quantity(right) if isinstance(right, str) else right
    assert isinstance(ours, Quantity), f"{ours!r} has no unit"
    assert ours.unit == right.unit, f"{ours} should be in {right.unit}"
    for a, b in zip(*[q.value if isinstance(q.value, Vector) else [q.value] for q in (ours, right)]):
        close(a, b, digits)


def test_derivatives():
    s = lambda t: Q("5 m/s^2") * t**2 / 2 + Q("3 m/s") * t
    same(derivative(s)(Q("3 s")), "18 m/s")
    same(derivative(s, 2)(Q("3 s")), "5 m/s^2")
    same(derivative(s, 3)(Q("3 s")), "0 m/s^3")            # a 0 keeps its unit
    same(derivative(derivative(s))(Q("3 s")), "5 m/s^2")
    assert repr(derivative(lambda t: Q("5 m/s^2") * t**2 / 2)) == "lambda t: Quantity('5 m/s^2')*t"
    same(derivative(lambda x: x**3)(Q("2 m")), "12 m^2")
    same(derivative(sqrt)(Q("4 m^2")), "0.25 1/m")
    same(derivative(lambda x: Q(x, "m")**2)(3), "6 m^2")   # by a plain number
    same(derivative(lambda q: abs(q)**3)(Q("-2 m")), "-12 m^2")
    assert derivative(lambda x: x**3)(2) == 12
    assert derivative(lambda x: 2 * x)(Q("2 m")) == 2
    # with an if, so without a formula
    same(derivative(lambda x: x**2 if x > Q("1 m") else x * Q("1 m"))(Q("300 cm")), "600 cm")
    same(derivative(lambda x: x**2 if x > Q("1 m") else x * Q("1 m"))(Q("30 cm")), "100 cm")


def test_derivative_against_plain_numbers():
    f = lambda t: 5 * exp(-t / 2) * sin(3 * t) / (1 + t**2)
    g = lambda t: (Q("5 m") * exp(-t / Q("2 s")) * sin(Q("3 rad/s") * t) / (1 + (t / Q("1 s"))**2))
    for n, unit in (1, "m/s"), (2, "m/s^2"), (3, "m/s^3"):
        for t in ("0.3", "1.7"):
            ours = derivative(g, n)(Q(t, "s"))
            close(ours.to(unit).value, derivative(f, n)(Num(t)), 35)


def test_temperatures_and_angles():
    heat = lambda T: Q("2 J/K^2") * T**2
    same(derivative(heat)(Q("0 degC")), "1092.6 J/K")      # by kelvins
    same(integral(Q("20 degC"), Q("30 degC"), lambda T: Q("4 J/K")), "40 J")
    close(derivative(sin)(Q("60 deg")), "0.5", 40)         # by radians
    close(integral(0, Q("90 deg"), sin), 1, 14)
    same(integral(0, Q("180 deg"), lambda a: Q("2 N m")), 2 * pi() * Q("1 N m"))


def test_partial():
    f = lambda x, t: x**2 / t
    same(partial(f, "x")(Q("3 m"), Q("2 s")), "3 m/s")
    same(partial(f, "t")(Q("3 m"), Q("2 s")), "-2.25 m^2/s^2")
    same(partial(f, 0, 1)(Q("3 m"), Q("2 s")), "-1.5 m/s^2")
    energy = lambda x, y: Q("3 J/m^2") * (x**2 + y**2)
    same(gradient(energy)(Q("1 m"), Q("2 m")), Q([6, 12], "J/m"))


def test_integrals():
    v = lambda t: Q("9.8 m/s^2") * t
    same(integral(Q("0 s"), Q("3 s"), v), "44.1 m")
    same(integral(0, Q("3 s"), v), "44.1 m")
    same(integral(0, 3, v), "44.1 m/s^2")                  # only f has a unit
    same(integral(0, Q("20 min"), lambda t: Q("90 km/h")), "30 km")
    same(integral(Q("100 cm"), Q("2 m"), lambda x: Q("3 N/m") * x).to("J"), "4.5 J")
    close(integral(Q("1 m"), Q("2 m"), lambda x: 1 / x), ln(2), 14)
    same(integral(Q("3 s"), 0, v), "-44.1 m")
    same(integral(0, Q("1 s"), lambda t: 0), "0 s")
    same(integral(0, 1, derivative(lambda t: Q("5 m") * t**2)), "5 m")
    # with an if, so without the C++ core
    same(integral(0, Q("1 s"), lambda t: v(t) if t < Q("5 s") else 0), "4.9 m")
    ours = integral(0, Q("1 s"), lambda t: Q("1 m/s") * sin(Q("3 rad/s") * t), precision=40)
    close(ours.value, integral(0, 1, lambda t: sin(3 * t), precision=40), 39)


def test_integrals_to_infinity():
    pull = lambda r: Q("6 N m^2") / r**2
    same(integral(Q("2 m"), inf, pull), "3 N m")
    same(integral(Q("2 m"), Q(inf, "m"), pull), "3 N m")
    current = lambda t: Q("6 A") * exp(-t / Q("3 s"))
    same(integral(Q("0 s"), inf, current), "18 A s")
    same(integral(0, Q(inf, "s"), current), "18 A s")
    raises(ArithmeticError, integral, Q("1 m"), inf, lambda r: 1 / r)


def test_several_integrals():
    same(integral([0, 0], [Q("2 m"), Q("3 m")], lambda x, y: Q("5 kg/m^2"), n=2), "30 kg")
    triangle = lambda x, y: Q("5 kg/m^4") * x * y
    same(integral([0, 0], [Q("2 m"), lambda x: x], triangle, n=2), "10 kg")
    same(integral([0, 0], [Q("2 m"), lambda x: Q("1 m")], lambda x, t: x, n=2), "2 m^3")
    same(integral([0, 0], [2, lambda x: Q("1 m")], lambda x, y: x * y, n=2), "1 m^2")
    # the mass of a ball
    ball = integral([0, 0, 0], [Q("2 m"), pi(), 2 * pi()],
                    lambda r, a, b: Q("3 kg/m^3") * r**2 * sin(a), n=3)
    close(ball.to("kg").value, 32 * pi(), 14)


def test_vectors():
    assert Q([Q("1 m"), Q("50 cm")]) == Q([1, Num("0.5")], "m")
    same(Q([Q("1 m"), Q("50 cm")], "cm"), Q([100, 50], "cm"))
    same(Vector(Q("1 m"), 0), Q([1, 0], "m"))
    raises(ValueError, Vector, Q("1 m"), Q("1 s"))
    raises(ValueError, Vector, Q("1 m"), 1)
    path = lambda t: Vector(Q("1 m/s") * t, Q("2 m/s^2") * t**2)
    same(derivative(path)(Q("3 s")), Q([1, 12], "m/s"))
    same(integral(0, Q("3 s"), derivative(path)), Q([3, 18], "m"))


def test_antiderivatives():
    v = integral(lambda t: Q("9.8 m/s^2") * t + Q("3 m/s"))
    assert repr(v) == "lambda t: Quantity('9.8 m/s^2')*t**2/2 + Quantity('3 m/s')*t"
    same(v(Q("2 s")), "25.6 m")
    current = lambda t: Q("6 A") * exp(-t / Q("3 ms"))
    F, a, b = antiderivative(current), Q("1 ms"), Q("5 ms")
    same(F(b) - F(a), integral(a, b, current))
    same(derivative(F)(b).to("A"), current(b))


def test_what_does_not_fit():
    s = Q("1 s")
    for lower, upper, f in [(Q("1 m"), s, lambda x: x), (Q("1 m"), 2, lambda x: x),
                            (0, s, lambda t: t + Q("1 m")),
                            (0, s, lambda t: Q("2 N") if t < s / 2 else Q("2 J")),
                            (0, s, lambda t: Q("2 N") if t < s / 2 else 2)]:
        raises(ValueError, integral, lower, upper, f)
    raises(TypeError, integral, 0, s, lambda t: exp(-t))
    raises(TypeError, integral, 0, 1, lambda t: Num(s))
    raises(TypeError, Num, s)
    raises(TypeError, derivative(exp), s)
    raises(ValueError, derivative(lambda t: Q("5 m") + t), s)
    raises(ValueError, derivative(lambda t: Q("5 m") * t + t**2 * Q("1 m")), s)


if __name__ == "__main__":
    run(globals())
