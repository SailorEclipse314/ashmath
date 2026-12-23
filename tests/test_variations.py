"""Calculus of variations: equations, conserved quantities and best functions.

Run it with: python tests/test_variations.py
"""

from checks import close, raises, run

from ashmath import (
    Extremal, Num, UnknownFunction, Vector, acos, asin, conserved_quantities, cos, cosh, derivative, euler_lagrange, exp,
    extremal, find_root, formula, integral, ln, noether, partial, pi, sin, sinh, solve_ode, sqrt)

D = derivative
y = UnknownFunction("y")
q, x1, y1 = (UnknownFunction(name, "t") for name in ("q", "x", "y"))
r, phi, V = UnknownFunction("r", "t"), UnknownFunction("phi", "t"), UnknownFunction("V", "r")
u = UnknownFunction("u", "x, t")


def length(x):
    return sqrt(1 + D(y)(x)**2)


def oscillator(t, m, k):
    return m * D(q)(t)**2 / 2 - k * q(t)**2 / 2


def central(t, m):
    return m * (D(r)(t)**2 + r(t)**2 * D(phi)(t)**2) / 2 - V(r(t))


def wave(x, t):
    return partial(u, "t")(x, t)**2 / 2 - partial(u, "x")(x, t)**2 / 2


def shows(f, text):
    assert repr(f) == text, repr(f)


def same(f, g):
    """Are these two formulas, or functions that can be written as one, equal?"""
    names = formula(f).vars
    assert names == formula(g).vars, f"{f} and {g}"
    from ashmath.variations.euler_lagrange import _tidy
    left = _tidy(formula(f).tree - formula(g).tree, len(names))
    assert left.op == "c" and not left.args[0], f"{f} is not {formula(g)}"


def test_equations():
    shows(euler_lagrange(lambda x: D(y)(x)**2 + y(x)**2), "lambda x: 2*(y(x) - derivative(y, 2)(x))")
    same(euler_lagrange(oscillator), lambda t, m, k: -k * q(t) - m * D(q, 2)(t))
    same(euler_lagrange(length), lambda x: -D(y, 2)(x) / (1 + D(y)(x)**2) / length(x))
    same(euler_lagrange(lambda x: y(x) * length(x)),
         lambda x: (1 + D(y)(x)**2 - y(x) * D(y, 2)(x)) / length(x)**3)
    same(euler_lagrange(lambda x, E, w: E * D(y, 2)(x)**2 / 2 - w * y(x)), lambda x, E, w: E * D(y, 4)(x) - w)
    same(euler_lagrange(lambda x: x**2 * D(y)(x)**2), lambda x: -4 * x * D(y)(x) - 2 * x**2 * D(y, 2)(x))
    shows(euler_lagrange(lambda x: y(x) * D(y)(x)), "lambda x: 0")
    both = euler_lagrange(central)
    assert list(both) == ["r", "phi"]
    same(both["r"], lambda t, m: m * r(t) * D(phi)(t)**2 - m * D(r, 2)(t) - D(V)(r(t)))
    same(both["phi"], lambda t, m: -derivative(lambda t: r(t)**2 * D(phi)(t))(t) * m)


def test_fields():
    same(euler_lagrange(wave), lambda x, t: partial(u, "x", "x")(x, t) - partial(u, "t", "t")(x, t))
    plate = euler_lagrange(lambda x, t: (partial(u, "x", "x")(x, t) + partial(u, "t", "t")(x, t))**2 / 2)
    assert plate.replace(u=lambda x, t: x**4 + t**3 * x**2)(2, 3) == 24 + 24 * 3
    film = euler_lagrange(lambda x, t: sqrt(1 + partial(u, "x")(x, t)**2 + partial(u, "t")(x, t)**2))
    close(film.replace(u=lambda x, t: ln(cos(t)) - ln(cos(x)))("0.3", "0.8"), 0)   # Scherk's surface
    p, W = UnknownFunction("p", "x, t"), UnknownFunction("W")
    shows(euler_lagrange(lambda x, t: p(x, t)**2 * W(x) / 2), "lambda x, t: p(x, t)*W(x)")


def test_constraints():
    pendulum = euler_lagrange(lambda t, m, g: m * (D(x1)(t)**2 + D(y1)(t)**2) / 2 - m * g * y1(t),
                              zero=lambda t: x1(t)**2 + y1(t)**2 - 1)
    mu = UnknownFunction("mu", "t")
    assert list(pendulum) == ["x", "y", "mu"]
    same(pendulum["y"], lambda t, m, g: 2 * mu(t) * y1(t) - m * g - m * D(y1, 2)(t))
    same(pendulum["mu"], lambda t, m, g: x1(t)**2 + y1(t)**2 - 1)
    dido = euler_lagrange(y, fixed=length)
    same(dido, lambda x, mu: 1 - mu * D(y, 2)(x) / length(x)**3)
    close(dido.replace(y=lambda x: sqrt(4 - x**2))("0.5", -2), 0)          # a circle of radius 2
    two = euler_lagrange(lambda x: D(y)(x)**2, fixed=[y, lambda x: x * y(x)])
    same(two, lambda x, mu1, mu2: mu1 + mu2 * x - 2 * D(y, 2)(x))
    raises(ValueError, euler_lagrange, lambda x, mu: mu * y(x)**2, fixed=y)


def test_which_functions():
    F = UnknownFunction("F", "t")
    pushed = lambda t: D(q)(t)**2 / 2 + F(t) * q(t)
    same(euler_lagrange(pushed, vary="q"), lambda t: F(t) - D(q, 2)(t))
    assert list(euler_lagrange(pushed)) == ["q", "F"]
    raises(ValueError, euler_lagrange, pushed, vary="z")
    for L in (lambda x: x**2, lambda x: y(2 * x) + y(x), lambda x: y(x) * y(0), lambda x: y(x) if x > 0 else 0,
              lambda x, t: y(x) + q(t)):
        raises(ValueError, euler_lagrange, L)
    raises(TypeError, euler_lagrange, 3)


def test_noether():
    same(noether(oscillator, t=1), lambda t, m, k: m * D(q)(t)**2 / 2 + k * q(t)**2 / 2)
    same(noether(central, phi=1), lambda t, m: m * r(t)**2 * D(phi)(t))
    flat = lambda t: D(x1)(t)**2 / 2 + D(y1)(t)**2 / 2 - x1(t)**2 - y1(t)**2
    turn = {"x": lambda t: -y1(t), "y": lambda t: x1(t)}
    same(noether(flat, **turn), lambda t: x1(t) * D(y1)(t) - y1(t) * D(x1)(t))
    raises(ValueError, noether, flat, x=1)
    raises(ValueError, noether, flat, z=1)
    raises(TypeError, noether, flat)
    # these change L by a derivative
    same(noether(lambda t, g: D(q)(t)**2 / 2 - g * q(t), q=1), lambda t, g: D(q)(t) + g * t)
    free = lambda t: D(q)(t)**2 / 2
    same(noether(free, q=lambda t: t), lambda t: t * D(q)(t) - q(t))
    same(noether(free, q=lambda t: t, boundary=lambda t: q(t)), lambda t: t * D(q)(t) - q(t))
    raises(ValueError, noether, free, q=lambda t: t, boundary=lambda t: 2 * q(t))
    # F isn't a polynomial in t here
    spring = lambda t: D(q)(t)**2 / 2 - q(t)**2 / 2
    raises(ValueError, noether, spring, q=exp)
    same(noether(spring, q=sin), lambda t: sin(t) * D(q)(t) - q(t) * cos(t))
    # second derivatives
    beam = noether(lambda x: D(y, 2)(x)**2 / 2 - y(x), x=1)
    solution = lambda x: x**4 / 24 + x**3 - x
    assert beam.replace(y=solution)(1) == beam.replace(y=solution)(3)


def test_energy_really_stays():
    """The change of each conserved quantity is made of the equations of motion."""
    E = euler_lagrange(central)
    energy, turning = conserved_quantities(central)
    slope = lambda f: partial(f, "t")
    same(slope(energy), lambda t, m: -D(r)(t) * E["r"](t, m) - D(phi)(t) * E["phi"](t, m))
    same(slope(turning), lambda t, m: -E["phi"](t, m))
    kepler = lambda t: (D(x1)(t)**2 + D(y1)(t)**2) / 2 + 1 / sqrt(x1(t)**2 + y1(t)**2)
    found = conserved_quantities(kepler)
    assert len(found) == 2
    pull = lambda t, x, y, dx, dy: Vector(-x / sqrt(x**2 + y**2)**3, -y / sqrt(x**2 + y**2)**3)
    path = solve_ode(pull, 0, [1, 0, 0, "1.2"])
    values = []
    for t in (0, 2):
        a, b, da, db = path.state(t)
        values.append([f.replace(x=lambda t: a + da * t, y=lambda t: b + db * t)(0) for f in found])
    close(values[0], values[1], 13)


def test_conserved_quantities():
    assert [repr(f) for f in conserved_quantities(lambda t: D(q)(t)**2 / 2 - q(t)**3)] == \
        ["lambda t: derivative(q)(t)**2/2 + q(t)**3"]
    assert conserved_quantities(lambda t: D(q)(t)**2 / 2 - t * q(t)**3) == []
    M = lambda t, m, M: m * D(x1)(t)**2 / 2 + M * D(y1)(t)**2 / 2 - V(x1(t) - y1(t))
    energy, momentum, center = conserved_quantities(M)
    same(momentum, lambda t, m, M: m * D(x1)(t) + M * D(y1)(t))
    same(center, lambda t, m, M: t * (m * D(x1)(t) + M * D(y1)(t)) - m * x1(t) - M * y1(t))
    fast = conserved_quantities(lambda t, m: -m * sqrt(1 - D(q)(t)**2))      # special relativity
    same(fast[0], lambda t, m: m / sqrt(1 - D(q)(t)**2))
    assert len(fast) == 3
    # the angles of a double pendulum: only the energy
    a, b = UnknownFunction("a", "t"), UnknownFunction("b", "t")
    double = lambda t, g: (D(a)(t)**2 + D(b)(t)**2 / 2 + D(a)(t) * D(b)(t) * cos(a(t) - b(t))
                           + 2 * g * cos(a(t)) + g * cos(b(t)))
    assert len(conserved_quantities(double)) == 1


def test_currents():
    J = noether(wave, t=1)
    same(J["t"], lambda x, t: (partial(u, "t")(x, t)**2 + partial(u, "x")(x, t)**2) / 2)
    same(J["x"], lambda x, t: -partial(u, "x")(x, t) * partial(u, "t")(x, t))
    massive = lambda x, t, m: wave(x, t) - m**2 * u(x, t)**2 / 2
    found = conserved_quantities(massive)
    assert len(found) == 3                              # two shifts, and the boost
    m = 4                                               # 5**2 = 3**2 + m**2
    for J in found:
        there = {v: f.replace(u=lambda x, t: cos(3 * x - 5 * t)) for v, f in J.items()}
        close(partial(there["x"], "x")(1, 2, m) + partial(there["t"], "t")(1, 2, m), 0, 40)
    raises(ValueError, noether, lambda x, t: partial(u, "x", "x")(x, t)**2, t=1)


def test_extremal():
    line = extremal(length, 0, 1, left=0, right=2)
    assert isinstance(line, Extremal)
    close([line("0.5"), line.value], [1, sqrt(5)], 14)
    c = find_root(lambda c: c * cosh(1 / c) - 2, "1.7")
    film = extremal(lambda x: y(x) * length(x), -1, 1, left=2, right=2)
    close([film(0), film("0.5")], [c, c * cosh(1 / (2 * c))], 14)
    close(film.value, c + c**2 * sinh(2 / c) / 2, 13)
    close(derivative(film)("0.5"), sinh(1 / (2 * c)), 13)
    close(integral(-1, 1, film), 2 * c**2 * sinh(1 / c), 13)
    raises(ArithmeticError, extremal, lambda x: y(x) * length(x), -1, 1, 1, 1)     # the rings are too far apart


def test_free_ends():
    best = extremal(lambda x: D(y)(x)**2 + y(x)**2, 0, 1, left=1)
    close([best(1), best.value], [1 / cosh(1), sinh(1) / cosh(1)], 14)
    # a beam that is held at one end: y = w*x**2*(6 - 4*x + x**2)/(24*E)
    beam = extremal(lambda x, E, w: E * D(y, 2)(x)**2 / 2 - w * y(x), 0, 1, left=[0, 0], constants={"E": 2, "w": 3})
    close([beam(1), beam.state(1)[1]], [Num(3) / 16, Num(1) / 4], 14)
    two = extremal(lambda t: D(x1)(t)**2 + D(y1)(t)**2 + 2 * x1(t) * y1(t), 0, 1, [0, 0], [1, -1])
    close(two("0.25"), Vector(1, -1) * (sin("0.25") / sin(1)), 14)


def test_fixed_integrals():
    wave = extremal(lambda x: D(y)(x)**2, 0, 1, 0, 0, fixed={lambda x: y(x)**2: 1})
    close([abs(wave("0.25")), wave.value, wave.multipliers[0]], [1, pi()**2, -pi()**2], 13)
    chain = extremal(lambda x: y(x) * length(x), 0, 1, 0, 0, fixed=[(length, "1.5")])
    c = find_root(lambda c: 2 * c * sinh(1 / (2 * c)) - Num("1.5"), "0.3")
    close(abs(chain("0.5")), c * cosh(1 / (2 * c)) - c, 13)
    rope = extremal(y, 0, 1, 0, 0, fixed={length: "1.1"})
    R = find_root(lambda R: 2 * R * asin(1 / (2 * R)) - Num("1.1"), "0.68")
    close([rope("0.5"), abs(rope.multipliers[0])], [R - sqrt(R**2 - Num("0.25")), R], 13)


def test_fastest_slide():
    """The brachistochrone is a cycloid, x = c + R*(s - sin(s)), y = R*(1 - cos(s))."""
    best = extremal(lambda x: length(x) / sqrt(y(x)), 0, 1, left="0.1", right=1)
    height = best("0.5")
    across = lambda R, h: R * (acos(1 - h / R) - sin(acos(1 - h / R)))
    R = find_root(lambda R: across(R, Num(1)) - across(R, Num("0.1")) - 1, "0.6")
    close(across(R, height) - across(R, Num("0.1")), Num("0.5"), 13)


def test_extremal_errors():
    raises(ValueError, extremal, lambda x: y(x) * D(y)(x), 0, 1, 0, 0)
    raises(ValueError, extremal, lambda x, m: m * D(y)(x)**2, 0, 1, 0, 0)             # m has no value
    raises(ValueError, extremal, lambda x: D(y)(x)**2 + V(y(x)), 0, 1, 0, 0)          # nor has V
    raises(ValueError, extremal, wave, 0, 1, 0, 0)
    raises(ValueError, extremal, length, 0, 1, [0, 1], 0)
    raises(ValueError, extremal, length, 1, 1, 0, 0)
    raises(TypeError, extremal, length, 0, 1, 0, 0, fixed=[y])


def test_simplifying_to_zero():
    """What cancels only without its brackets used to leave cos(x) here."""
    assert repr(formula(lambda x, y: cos(x) * (y + x) * (x - y) - cos(x) * x**2 + cos(x) * y**2)) == "lambda x, y: 0"
    raises(ZeroDivisionError, lambda: formula(
        lambda x, y: 1 / (cos(x) * (y + x) * (x - y) - cos(x) * x**2 + cos(x) * y**2)))


if __name__ == "__main__":
    run(globals())
