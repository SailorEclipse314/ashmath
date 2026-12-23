"""Formulas with functions that haven't been chosen yet.

Run it with: python tests/test_unknown_functions.py
"""

from checks import close, raises, run

from ashmath import (
    Curve, Metric, Surface, TensorField, UnknownFunction, antiderivative, cos, derivative, exp, exterior_derivative,
    formula, gradient, hessian, integral, laplacian, lie_derivative, partial, sin)

a, b = UnknownFunction("a"), UnknownFunction("b")
u = UnknownFunction("u", "x, t")


def shows(f, text):
    """f prints as this, and Python reads it back as the same."""
    assert repr(f) == text, repr(f)
    assert repr(formula(eval(text))) == text


def test_derivatives():
    shows(derivative(lambda t: a(t)**2), "lambda t: 2*a(t)*derivative(a)(t)")
    shows(derivative(a, 3), "lambda x: derivative(a, 3)(x)")
    shows(derivative(lambda t: sin(a(t**2))), "lambda t: 2*t*cos(a(t**2))*derivative(a)(t**2)")
    shows(derivative(lambda t: a(t) / b(t)),
          "lambda t: (derivative(a)(t)*b(t) - a(t)*derivative(b)(t))/b(t)**2")
    shows(derivative(lambda t: a(b(t)), 2),
          "lambda t: derivative(a, 2)(b(t))*derivative(b)(t)**2 + derivative(a)(b(t))*derivative(b, 2)(t)")
    shows(derivative(lambda t: a(t) - a(t)), "lambda t: 0")


def test_several_variables():
    shows(partial(u, "x"), 'lambda x, t: partial(u, "x")(x, t)')
    assert repr(partial(u, "x", "t")) == repr(partial(u, "t", "x"))
    shows(partial(lambda x, t: u(x - 3 * t, 0), "t"), 'lambda x, t: -3*partial(u, "x")(x - 3*t, 0)')
    shows(laplacian(lambda x, t: u(x, t)), 'lambda x, t: partial(u, "x", "x")(x, t) + partial(u, "t", "t")(x, t)')
    assert repr(gradient(lambda x, t: u(x, t))) == \
        'lambda x, t: Vector(partial(u, "x")(x, t), partial(u, "t")(x, t))'
    assert 'partial(u, "x", "t")(x, t)' in repr(hessian(u))
    # every f(x - 3*t) solves the wave equation
    wave = lambda x, t: a(x - 3 * t)
    shows(formula(lambda x, t: partial(wave, "t", "t")(x, t) - 9 * partial(wave, "x", "x")(x, t)), "lambda x, t: 0")


def test_replace():
    f = derivative(lambda t: a(t)**2)
    assert repr(f.replace(a=sin)) == "lambda t: 2*sin(t)*cos(t)"
    close(f.replace(a=lambda t: exp(3 * t))(2), 6 * exp(12))
    assert repr(f.replace(a=b)) == "lambda t: 2*b(t)*derivative(b)(t)"
    assert repr(formula(lambda x: a(0) + x * derivative(a)(0)).replace(a=sin)) == "lambda x: x"
    g = partial(lambda x, t: u(x * t, t), "t")
    close(g.replace(u=lambda x, t: x**2 * t)(2, 3), 3 * 4 * 9)      # x**2 * t**3 by t
    raises(ValueError, f.replace, b=sin)
    raises(ValueError, f.replace, a=lambda x, y: x)
    raises(TypeError, f.replace, a=3)


def test_no_values():
    for f in (lambda: a(2), lambda: derivative(a)(2), lambda: integral(0, 1, a), lambda: antiderivative(a)):
        raises(ValueError, f)
    raises(TypeError, u, 1)
    for name in ("e", "sin", "2a", "erf"):
        raises(ValueError, UnknownFunction, name)
    raises(ValueError, UnknownFunction, "v", "x, x")


def test_universe():
    """The Friedmann equations, for an expanding universe with curvature K."""
    g = Metric(lambda t, r, theta, phi, K: [
        -1, a(t)**2 / (1 - K * r**2), a(t)**2 * r**2, a(t)**2 * r**2 * sin(theta)**2])
    einstein = g.einstein()
    assert repr(einstein[0, 0]) == "lambda t, r, theta, phi, K: 3*(K + derivative(a)(t)**2)/a(t)**2"
    ricci = g.scalar_curvature()
    by_hand = lambda t, r, theta, phi, K: 6 * (derivative(a, 2)(t) / a(t) + (derivative(a)(t)**2 + K) / a(t)**2)
    x = (2, Num1, 1, 1, 3)
    close(ricci.replace(a=exp)(*x), formula(by_hand).replace(a=exp)(*x))
    assert g.weyl().is_zero()
    assert g.divergence(g.raise_index(einstein)).is_zero()         # needs a third derivative
    again = g.covariant_derivative(g.covariant_derivative(einstein))
    assert again.positions == "dddd" and not again.is_zero()
    assert Metric(lambda t, x: [-1, a(t)**2]).replace(a=lambda t: t).scalar_curvature()(1, 2) == 0


def test_black_hole():
    A, B = UnknownFunction("A", "r"), UnknownFunction("B", "r")
    g = Metric(lambda t, r, theta, phi, M: [-A(r), B(r), r**2, r**2 * sin(theta)**2])
    assert not g.ricci().is_zero()
    f = lambda r: 1 - 2 / r
    assert g.replace(A=f, B=lambda r: 1 / f(r)).ricci().is_zero()
    assert g.ricci().replace(A=f, B=lambda r: 1 / f(r)).is_zero()


def test_shapes():
    turned = Surface(lambda s, phi: [a(s) * cos(phi), a(s) * sin(phi), b(s)])
    close(turned.gaussian_curvature().replace(a=sin, b=cos)(1, 2), 1)          # a sphere
    line = Curve(lambda t: [t, a(t), b(t)])
    close(line.torsion().replace(a=lambda t: t**2, b=lambda t: t**3)(0), 3)
    w = exterior_derivative(lambda x, y, z: u(x, y) * a(z))
    assert not w.is_zero() and w.d().is_zero()
    V = TensorField(lambda x, y: [a(y), 0])
    assert repr(lie_derivative(V, lambda x, y: x * y)) == "lambda x, y: y*a(y)"


Num1 = formula(lambda x: x / 2)(1)

if __name__ == "__main__":
    run(globals())
