"""Checks integral equations and Green's functions: python tests/test_integral_equations.py

Solutions are put back into their equations with new integrals, Green's functions are put into differential equations, and different ways are compared."""

from checks import CORE, close, digits, method_examples, raises, run
from ashmath import *


def fits(f, places, digits=12):
    close([f.residual(s) for s in places], [0]*len(places), digits)


def test_fredholm_formulas():
    for kernel, g, z, on in [
        (lambda s, t: s*t, exp, 1, (0, 1)),
        (lambda s, t: sin(s + t), 1, 2, (0, pi())),
        (lambda s, t: cos(s - 2*t) + s, lambda s: s**2, -1, (-1, 2)),
        (lambda s, t: exp(s - t)*(1 + s*t), ln, Num("0.3"), (1, 2)),
        (lambda s, t: (s - t)**2, sin, 3, (0, 1)),
        (lambda s, t: exp(-s - t), 1, 1, (0, inf)),
        (lambda s, t: cosh(s - t) + sinh(s + t), lambda s: s, 1, (0, 1)),
    ]:
        f = solve_fredholm(kernel, g, z, on)
        assert f.formula is not None and not f.free
        fits(f, (Num("1.1"), Num("1.7")))
    close(solve_fredholm(lambda s, t: s*t, lambda s: s)(2), 3)


def test_fredholm_numbers():
    f = solve_fredholm(lambda s, t: exp(-abs(s - t)), 1, z=0.5)
    fits(f, (0, 0.3, 0.8))
    close([f(0), f(0.5)], ["1.5", "1.625"], 13)                       # the solution is 1 + (1 + s - s**2)/2
    f = solve_fredholm(lambda s, t: cos(s*t), lambda s: 1/(1 + s))
    fits(f, (0.1, 0.9))
    f = solve_fredholm(lambda s, t: s*t, lambda s: max(s, Num("0.5")))       # g without a formula
    fits(f, (Num("0.2"), Num("0.7")), 6)


def test_not_linear():
    close(solve_fredholm(lambda s, t, f: s*t*f**2, lambda s: 3*s/4)(0.5), Num("0.5"), 12)
    other = solve_fredholm(lambda s, t, f: s*t*f**2, lambda s: 3*s/4, start=lambda s: 4*s)        # c = 3/4 + c**2/4 also has the root 3
    close(other(0.5), Num("1.5"), 12)
    fits(solve_fredholm(lambda s, t, f: exp(-abs(s - t))*cos(f), lambda s: s), (0.2, 0.9))
    raises(ArithmeticError, solve_fredholm, lambda s, t, f: 1 + f**2, lambda s: s)


def test_alternative():
    f = solve_fredholm(lambda s, t: 1, lambda s: s - 0.5)
    assert len(f.free) == 1
    fits(f, (0.3,))
    raises(ZeroDivisionError, solve_fredholm, lambda s, t: 1, lambda s: s)
    f = solve_fredholm(lambda s, t: cos(s - t), 0, z=1/pi(), on=(0, 2*pi()))        # cos and sin are both free
    assert len(f.free) == 2
    raises(ZeroDivisionError, resolvent_kernel, lambda s, t: 1)


def test_first_kind():
    def g(s):                                                         # belongs to f = exp
        return (exp(s + 1) - 1)/(s + 1)
    rough, good = (solve_fredholm(lambda s, t: exp(s*t), g, kind=1, noise=n) for n in (1e-6, 1e-20))
    assert abs(good(0.4) - exp(0.4)) < Num("1e-9") < abs(rough(0.4) - exp(0.4)) < Num("0.01")
    fits(good, (0.3,), 12)
    raises(ValueError, solve_fredholm, lambda s, t: exp(s*t), lambda s: abs(s - 0.5), kind=1)
    raises(ValueError, solve_fredholm, lambda s, t: s*t, 1, kind=3)


def test_volterra_formulas():
    for kernel, g, z, kind in [
        (lambda s, t: s - t, 1, 1, 2),
        (lambda s, t: exp(s - t), sin, -2, 2),
        (lambda s, t: sin(s - t), lambda s: s**2, Num("0.5"), 2),
        (lambda s, t: cos(s - t), sin, 1, 1),
        (lambda s, t: s - t, lambda s: s**4, 2, 1),
    ]:
        f = solve_volterra(kernel, g, z, kind=kind)
        assert f.formula is not None
        fits(f, (Num("0.7"), Num("2.2")))
    f = solve_volterra(lambda s, t: 1/sqrt(s - t), 1, z=-1)
    close(f(Num(2)), exp(2*pi())*erfc(sqrt(2*pi())), 14)
    close(solve_volterra(lambda s, t: exp(s - t), lambda s: s - 1, start=1)(3), 3/Num(2) - 3/Num(4) + exp(Num(4))/4, 13)


def test_volterra_numbers():
    with digits(50 if CORE else 20):
        f = solve_volterra(lambda s, t: 2*t, 1)                           # exp(s**2)
        close(f(1), e(), 14)
        close(solve_volterra(lambda s, t: s*t, 1)(1), series_of_one(), 13)
        fits(solve_volterra(lambda s, t: exp(s*t), 1), (0.5, 1))
        f = solve_volterra(lambda s, t, f: 1 + f**2, 0)
        close(f(1), tan(1), 13)
        raises(ArithmeticError, f, 2)                                     # it blows up at pi/2
        f = solve_volterra(lambda s, t: 1 + s*t, sin, kind=1)
        fits(f, (1,))
        raises(ValueError, solve_volterra, lambda s, t: 1 + s*t, cos, kind=1)
        raises(ValueError, f, -1)


def series_of_one():
    """f(1) for f(s) = 1 + the integral of s*t*f(t) from 0 to s, from f = the sum of c_k*s**(3k) with c_k = c_(k-1)/(3k - 1)."""
    total, c = Num(1), Num(1)
    for k in range(1, 40):
        c = c/(3*k - 1)
        total += c
    return total


def test_abel():
    close(solve_abel(lambda s: s)(4), 4/pi(), 14)
    fits(solve_abel(lambda s: s**2, alpha=0.3), (1, 2), 10)
    fits(solve_abel(sin, alpha=0.7), (1,), 9)
    raises(ValueError, solve_abel, sin, 1)
    raises(ValueError, solve_abel(sin), -1)


def test_kernels():
    with digits(50 if CORE else 20):
        R = resolvent_kernel(lambda s, t: min(s, t))
        for s, t in ((0.5, 0.25), (0.2, 0.7)):
            close(R(s, t), sin(min(s, t))*cos(1 - max(s, t))/cos(1), 12)

        def kernel(s, t):                                                 # R solves the equation for each g
            return 1 + s*t
        R = resolvent_kernel(kernel, z=0.4)
        f = solve_fredholm(kernel, exp, z=0.4)
        close(f(0.3), exp(0.3) + 0.4*integral(0, 1, lambda t: R(0.3, t)*exp(t)), 13)
        R = resolvent_kernel(lambda s, t: exp(s*t), volterra=True)
        f = solve_volterra(lambda s, t: exp(s*t), 1)
        x, w = gauss_rule("legendre", 12)
        close(f(1), 1 + sum(v/2*R(1, (1 + c)/2) for c, v in zip(x, w)), 11)
        close(resolvent_kernel(lambda s, t: s - t, z=-4, volterra=True)(2, 0.5), sin(3)/2, 14)
        assert str(iterated_kernel(lambda s, t: 1, 3, volterra=True)) == "lambda s, t: (s - t)**2/2"
        close(iterated_kernel(lambda s, t: min(s, t), 2)(1, 1), Num(1)/3, 12)
        close(iterated_kernel(lambda s, t: exp(s*t), 2, volterra=True)(0.7, 0.2), integral(0.2, 0.7, lambda u: exp(0.9*u)), 12)
        assert resolvent_kernel(lambda s, t: exp(s*t), volterra=True)(0.2, 0.5) == 0


def test_green_functions():
    """L G = 0 away from s, the jump at s is that of a spike, and the conditions hold."""
    h = Num("1e-8")

    def slopes(f, x, n):
        """The first n derivatives of f at x, from differences."""
        out = []
        for k in range(n + 1):
            out.append(sum(((-1)**j*binomial(k, j)*f(x + (Num(k)/2 - j)*h) for j in range(k + 1)), Num(0))/h**k)
        return out
    for operator, order, on, left, right in [
        (lambda D: -D**2, 2, (0, 1), None, None),
        (lambda D: -D**2, 2, (0, 1), lambda D: 1 - 2*D, "neumann"),
        (lambda D: 1 - D**2, 2, (-1, 2), "neumann", "neumann"),
        (lambda D: D**2 + 9, 2, (0, 2), None, None),
        (lambda D: D**2 + 3*D + 2, 2, (0, 1), None, lambda D: 1 + D),
        (lambda D: 2*D**2 + D + 5, 2, (0, 3), "initial", None),
        (lambda D: D + 3, 1, (0, 5), None, None),
        (lambda D: D**2 - 2*D + 1, 2, (0, inf), "initial", None),
        (lambda D: D**3 - D, 3, (0, 1), None, None),
        (lambda D: D**4, 4, (0, 1), "clamped", "free"),
        (lambda D: D**4 + 4, 4, (0, 1), "hinged", None),
        (lambda D: 1 - D**2, 2, (0, inf), None, None),
        (lambda D: D**4 + 4, 4, (-inf, inf), None, None),
        (lambda D: D**2 + 9, 2, (0, 1), "periodic", None),
    ]:
        G, s = green_function(operator, on, left, right), Num("0.6")
        for f, x in ((G.below, Num("0.3")), (G.above, Num("0.8"))):
            d = slopes(lambda x: f(x, s), x, order)
            close(sum(v*c for v, c in zip(d, _numbers(operator, order))), 0, 10)
        a, b = (slopes(lambda x: f(x, s), s, order - 1) for f in (G.above, G.below))
        close([p - q for p, q in zip(a, b)], [0]*(order - 1) + [1/_numbers(operator, order)[order]], 10)
    G = green_function(lambda D: D**4, left="clamped", right="free")
    close(slopes(lambda x: G.below(x, 0.6), Num(0), 1), [0, 0], 10)
    close(slopes(lambda x: G.above(x, 0.6), Num(1), 3)[2:], [0, 0], 10)


def _numbers(operator, order):
    """The coefficients of a polynomial, from its values."""
    x = [Num(k) for k in range(order + 1)]
    return list(solve(Matrix([[v**k for k in range(order + 1)] for v in x]), Vector([Num(operator(v)) for v in x])))


def test_green_solutions():
    G = green_function(lambda D: -D**2, on=(1, 3))
    close(G.solve(lambda x: x, left=2, right=5)(2), Num("4.5"), 13)
    close(green_function(lambda D: D**4, left="clamped", right="free").solve(1)(1), Num("0.125"), 14)
    u = green_function(lambda D: 1 - D**2, on=(0, inf)).solve(lambda x: exp(-2*x))
    close(u(1), (exp(-1) - exp(-2))/3, 14)
    values = green_function(lambda D: -D**2).to_integral_operator().eigenvalues(2)
    close(values, [1/pi()**2, 1/(4*pi()**2)], 13)
    G, H = green_function(lambda D: 2 - D**2, on=(0, 1)), SturmLiouvilleOperator(q=2, on=(0, 1)).green_function()
    close(G(0.3, 0.8), H(0.3, 0.8), 11)
    assert G.is_symmetric and not green_function(lambda D: D**2 + D).is_symmetric


def test_green_errors():
    raises(ZeroDivisionError, green_function, lambda D: -D**2, left="neumann", right="neumann")
    raises(ZeroDivisionError, green_function, lambda D: D**2 + pi()**2)
    raises(ZeroDivisionError, green_function, lambda D: D**2, left="periodic")
    raises(ValueError, green_function, lambda D: D**2, left="clamped")
    raises(ValueError, green_function, lambda D: D**2 + 1, on=(-inf, inf))
    raises(ValueError, green_function, lambda D: 3)
    raises(ValueError, green_function(lambda D: -D**2), 2, 0.5)


def test_images():
    """Every one is 0 at the walls or has no slope there, and solves the equation."""
    h = Num("1e-8")
    s2, s3 = (Num("0.4"), Num("0.3")), (Num("0.4"), Num("0.3"), Num("0.2"))
    third = pi()/3
    for G, s, x, wall, normal in [
        (method_of_images("laplace", [None, (0, None)]), s2, (0.7, 0.6), (0.7, 0), None),
        (method_of_images("laplace", [(0, None), (0, None)], "neumann"), s2, (0.7, 0.6), (0.7, 0), (0, 1)),
        (method_of_images("laplace", [None, (0, 1)]), s2, (0.7, 0.6), (0.7, 1), None),
        (method_of_images("laplace", [None, (0, 1)], "neumann"), s2, (0.7, 0.6), (0.7, 1), (0, -1)),
        (method_of_images("laplace", [None, None, (0, None)]), s3, (0.7, 0.6, 0.5), (0.7, 1, 0), None),
        (method_of_images("laplace", radius=1), s2, (0.1, 0.6), (0.6, 0.8), None),
        (method_of_images("laplace", radius=2, dimension=3), s3, (0.1, 0.6, 0.5), (0, 1.2, 1.6), None),
        (method_of_images("laplace", radius="0.25", outside=True), s2, (0.1, 0.6), (0, 0.25), None),
        (method_of_images("laplace", angle=third), s2, (0.7, 0.6), (0.5, sin(third)), None),
        (method_of_images("laplace", angle=pi()/2, boundary=("dirichlet", "neumann")), s2, (0.7, 0.6), (0, 0.3), (1, 0)),
        (method_of_images("yukawa", [None, None, (0, None)], k=2), s3, (0.7, 0.6, 0.5), (0.7, 1, 0), None),
    ]:
        f = G.formula(s)
        if normal is None:
            close(f(*map(Num, wall)), 0, 40)
        else:
            close((f(*[w + h*n for w, n in zip(map(Num, wall), normal)]) - f(*map(Num, wall)))/h, 0, 6)
        x, total = list(map(Num, x)), Num(0)
        close(f(*x), G(x, s), 12)
        for j in range(len(x)):
            total += sum(f(*[v + d*h*(i == j) for i, v in enumerate(x)]) for d in (-1, 1)) - 2*f(*x)
        close(total/h**2, 4*f(*x) if G.name == "yukawa" else 0, 10)


def test_infinitely_many_images():
    for boundary in ("dirichlet", "neumann"):                         # the same as from exact Green's functions
        G = method_of_images("yukawa", (0, 1), boundary, k=2)
        close(G(0.3, 0.5), green_function(lambda D: 4 - D**2, (0, 1), boundary, boundary)(0.3, 0.5), 12)
    # a square, against waves in one direction
    x, y, a, b = Num("0.5"), Num("0.7"), Num("0.25"), Num("0.3")
    total = sum(2*sin(m*pi()*x)*sin(m*pi()*a)*sinh(m*pi()*b)*sinh(m*pi()*(1 - y))/(m*pi()*sinh(m*pi())) for m in range(1, 40))
    close(method_of_images("laplace", [(0, 1), (0, 1)])((x, y), (a, b)), total, 12)
    # a plate in space, against images in pairs
    total = sum(1/sqrt(Num("0.13") + (y - b + 2*m)**2) - 1/sqrt(Num("0.13") + (y + b + 2*m)**2) for m in range(-300, 301))/(4*pi())
    close(method_of_images("laplace", [None, None, (0, 1)])((0.2, 0.3, y), (0, 0, b)), total, 6)
    # heat: short and long times, and what is left in a wrapped rod
    G = method_of_images("heat", (0, 2), "neumann", k=3)
    x, w = gauss_rule("legendre", 40)
    for t in (0.01, 1):
        close(sum(v*G(1 + c, 0.7, t) for c, v in zip(x, w)), 1, 11)
    G = method_of_images("heat", (0, 1), ("dirichlet", "neumann"))
    close(G(1, 0.5, 1), 2*exp(-pi()**2/4)*sin(pi()/4)*sin(pi()/2) + 2*exp(-9*pi()**2/4)*sin(3*pi()/4)*sin(3*pi()/2), 12)
    assert [v for _, v in method_of_images("laplace", [(0, 1), (0, 1)]).images((0.5, 0.25), 5)] == [1, -1, -1, -1, 1]


def test_image_errors():
    raises(ValueError, method_of_images, "laplace", (0, 1))
    raises(ValueError, method_of_images, "laplace", angle=1)
    raises(ValueError, method_of_images, "laplace", angle=pi()/3, boundary=("dirichlet", "neumann"))
    raises(ValueError, method_of_images, "heat", radius=1)
    raises(ValueError, method_of_images("laplace", [(0, 1), (0, 1)], "neumann"), (0.5, 0.5), (0.2, 0.2))
    raises(ZeroDivisionError, method_of_images("laplace", [None, (0, None)]), (0, 1), (0, 1))
    raises(ValueError, method_of_images("laplace", [None, (0, None)]), (0, -1), (0, 1))


def test_table():
    """The table against green_function, method_of_images and its own texts."""
    near = {"L": Num("1.5"), "k": Num("1.3"), "c": Num(2), "R": Num(2), "d": Num("0.4")}
    M, G = method_of_images, green_function
    k, L = near["k"], near["L"]
    line, half, plane, space = [None], [(0, None)], [None]*2, [None]*3
    other = {
        "string": G(lambda D: -D**2, (0, L)), "string with a free end": G(lambda D: -D**2, (0, inf)), "beam on two supports": G(lambda D: D**4, (0, L), "hinged", "hinged"),
        "beam with a free end": G(lambda D: D**4, (0, L), "clamped", "free"), "decay": G(lambda D: D + k, (0, inf), "initial"),
        "oscillator": G(lambda D: D**2 + k**2, (0, inf), "initial"), "oscillator with friction": G(lambda D: D**2 + 2*near["d"]*D + k**2, (0, inf), "initial"),
        "yukawa line": G(lambda D: k**2 - D**2, (-inf, inf)), "yukawa interval": G(lambda D: k**2 - D**2, (0, L)), "helmholtz interval": G(lambda D: -D**2 - k**2, (0, L)),
        "yukawa plane": M("yukawa", plane, k=k), "yukawa space": M("yukawa", space, k=k), "helmholtz line": M("helmholtz", line, k=k),
        "helmholtz plane": M("helmholtz", plane, k=k), "helmholtz space": M("helmholtz", space, k=k), "laplace plane": M("laplace", plane), "laplace space": M("laplace", space),
        "laplace half plane": M("laplace", [None, (0, None)]), "laplace half plane, insulated": M("laplace", [None, (0, None)], "neumann"),
        "laplace half space": M("laplace", [None, None, (0, None)]), "laplace strip": M("laplace", [None, (0, L)]), "laplace disc": M("laplace", radius=2),
        "laplace ball": M("laplace", radius=2, dimension=3), "heat line": M("heat", line, k=k), "heat plane": M("heat", plane, k=k), "heat space": M("heat", space, k=k),
        "heat half line": M("heat", half, k=k), "heat half line, insulated": M("heat", half, "neumann", k=k),
    }
    table = known_green_functions()
    assert {entry.name for entry in table} == other.keys() | {"wave line", "wave plane"}
    for entry in table:
        given = {name: near[name] for name in entry.parameters}
        x, s = [Num("0.9"), Num("0.8"), Num("0.7")][:entry.dimension], [Num("0.4"), Num("0.5"), Num("0.2")][:entry.dimension]
        a, b = (x[0], s[0]) if entry.dimension == 1 else (tuple(x), tuple(s))
        time = (Num("0.6"),) if entry.has_time else ()
        v = entry(a, b, *time, **given)
        if entry.name in other:
            close(v, other[entry.name](a, b, *time), 11)
        if entry.dimension > 1 and "|x|" in entry.formula or entry.name == "laplace strip":
            continue                                                  # those texts are not for Python
        formula = entry.formula
        for end in (" for ", ", a =", ", r ="):
            formula = formula.partition(end)[0]
        r = sqrt(sum((p - q)**2 for p, q in zip(x, s)))
        q = sqrt(sum((p - q)**2 for p, q in zip(x, s[:-1] + [-s[-1]])))
        names = {**{n: globals()[n] for n in ("exp", "sin", "sinh", "sqrt", "ln", "pi", "I", "besselk", "hankel1")}, "abs": abs, "min": min, "max": max, "Num": Num,
                 **given, "x": x[0], "s": s[0], "r": r, "q": q, "a": min(x[0], s[0]), "b": max(x[0], s[0]), "t": Num("0.6")}
        if "d" in given:
            names["w"] = sqrt(k**2 - given["d"]**2)
        close(v, eval(formula, names), 13)
    raises(ValueError, known_green_function, "nothing")
    raises(TypeError, known_green_function("heat line"), 0, 1)
    raises(TypeError, known_green_function("string"), 0, 1, R=2)
    assert len(known_green_functions("beam")) == 2


def test_methods():
    method_examples(GreenFunction, ImageGreenFunction, IntegralEquationSolution, KnownGreenFunction)


if __name__ == "__main__":
    run(globals())
