"""Checks ODEs, boundary value problems and PDEs with known solutions.

Run: python tests/test_differential_equations.py [names of tests] [--python]
"""

from checks import close, raises, run

from ashmath import *
from ashmath.differential_equations import chebyshev

HALF, X, Y = Num("0.5"), Num("0.3"), Num("0.8")


# ode_exact.py

def test_exact_solutions():
    sol = solve_ode(lambda t, y, dy: -y, 0, [1, 0])
    assert isinstance(sol, ODESolution)
    assert str(sol) == "<solution of an equation of order 2: y = lambda t: cos(t)>"
    close(sol(2), cos(2), 14)
    close(sol.state(2), [cos(2), -sin(2)], 14)
    close(solve_ode(lambda t, y, d, dd: -y - 3 * d - 3 * dd, 0, [1, 0, 0])(1), Num("2.5") / e(), 14)
    close(solve_ode(lambda t, y, dy: -y + sin(t), 0, [0, 0])(2), sin(2) / 2 - cos(2), 14)


# ode.py, ode_engines.py

def test_equations():
    close(solve_ode(lambda t, y: y**2, 0, 1)(HALF), 2, 14)
    close(solve_ode(lambda t, y: y * cos(t), 0, 1)(-3), exp(sin(-3)), 14)
    close(solve_ode(lambda t, y: -2 * t * y, 0, 1, precision=30)(1), exp(-1), 29)
    sol = solve_ode(lambda t, y, dy: -dy / t - y, 1, [besselj(0, 1), -besselj(1, 1)])
    close(sol(5), besselj(0, 5), 14)
    raises(ArithmeticError, solve_ode(lambda t, y: y**2, 0, 1), 2)      # blows up at 1


def test_systems():
    close(solve_ode(lambda t, x, y: Vector(-y, x), 0, [1, 0])(1), Vector(cos(1), sin(1)), 14)
    orbit = solve_ode(lambda t, x, y, dx, dy: Vector(-x, -y) / sqrt(x * x + y * y) ** 3,
                      0, [1, 0, 0, 1])
    close(orbit(2), Vector(cos(2), sin(2)), 14)


def test_stiff_equations():
    f = lambda t, y: -1000 * (y - cos(t))
    right = (10**6 * cos(1) + 1000 * sin(1)) / (10**6 + 1)
    close(solve_ode(f, 0, 1)(1), right, 14)
    # y' = -500 (y**2 - 1/(1 + t)**2) - 1/(1 + t)**2 has the solution 1/(1 + t)
    f = lambda t, y: -500 * (y**2 - 1 / (1 + t) ** 2) - 1 / (1 + t) ** 2
    close(solve_ode(f, 0, 1)(1), HALF, 14)


def test_equations_without_a_formula():
    """An if statement, or a special function, needs a different method."""
    f = lambda t, y: y if t < 100 else -y
    close(solve_ode(f, 0, 1, precision=10)(1), e(), 9)
    sol = solve_ode(lambda t, y: gamma(t), 2, loggamma(2), precision=10)
    close(sol(3), integral(2, 3, gamma), 9)


def test_stopping():
    ball = solve_ode(lambda t, y, dy: -10, 0, [0, 20], stop=lambda t, y, dy: y)
    raises(ValueError, ball, 5)                             # even before end is asked for
    assert ball.end == 4 and ball(4) == 0 and ball(1) == 15 and ball(-1) == -25
    assert "up to t = 4>" in str(ball)
    wave = lambda t, y, dy: -y
    for g, end in ((lambda t, y, dy: y, pi() / 2), (lambda t, y, dy: dy, pi()),
                   (lambda t, y, dy: y + Num("0.99999"), acos(Num("-0.99999"))),       # a narrow dip
                   (lambda t, y, dy: -1 if y > 0 else 1, pi() / 2)):
        close(solve_ode(wave, 0, [1, 0], stop=g).end, end, 13)
    close(solve_ode(wave, 0, [1, 0], precision=40, stop=lambda t, y, dy: y).end, pi() / 2, 38)
    # it blows up at 1, but stops before that
    sol = solve_ode(lambda t, y: y**2, 0, 1, stop=lambda t, y: y - 100)
    raises(ValueError, sol, 2)
    close(sol.end, "0.99", 14)
    sol = solve_ode(lambda t, y: y if t < 100 else -y, 0, 1, precision=10, stop=lambda t, y: y - 3)
    close(sol.end, ln(3), 9)
    sol = solve_ode(lambda t, x, y: Vector(-y, x), 0, [1, 0], stop=lambda t, x, y: x - y)
    close(sol.end, pi() / 4, 14)
    close(integral(0, ball.end, ball), Num(160) / 3, 13)
    raises(ArithmeticError, lambda: solve_ode(lambda t, y: 1, 0, 1, stop=lambda t, y: y).end)
    raises(ValueError, lambda: solve_ode(wave, 0, [1, 0]).end)
    raises(ValueError, solve_ode, wave, 0, [1, 0], stop=lambda t: t)


def test_each_method():
    for method in ("taylor", "extrapolation", "stiff"):
        close(solve_ode(lambda t, y: y**2, 0, 1, precision=10, method=method)(HALF), 2, 9)
    raises(ValueError, solve_ode, lambda t, y: y, 0, 1, method="guess")


def test_solutions_work_with_calculus():
    close(integral(0, 1, solve_ode(lambda t, y: y, 0, 1)), e() - 1, 14)
    close(derivative(solve_ode(lambda t, y: y * cos(t), 0, 1))(1), cos(1) * exp(sin(1)), 13)
    close(find_root(solve_ode(lambda t, y, dy: -y, 0, [1, 0]), "1.5"), pi() / 2, 14)


# chebyshev.py

def test_chebyshev_points():
    """Values at 9 points must give a polynomial of degree 8, and its slope, exactly."""
    x, w, D = chebyshev._chebyshev(8, Num(0), Num(2))
    values = [t**8 - 3 * t for t in x]
    assert x[0] == 0 and x[-1] == 2 and len(x) == 9
    close(chebyshev._barycentric(x, w, values, X), X**8 - 3 * X, 44)
    slopes = [sum((d * v for d, v in zip(row, values)), Num(0)) for row in D]
    close(slopes, [8 * t**7 - 3 for t in x], 44)


# bvp.py

def test_boundary_value_problems():
    for method in ("collocation", "shooting"):
        sol = solve_bvp(lambda t, y, dy: -y, 0, pi() / 2, left=[0, None], right=[1, None],
                        method=method)
        close(sol(1), sin(1), 13)
    sol = solve_bvp(lambda t, y, dy: Num("1.5") * y**2, 0, 1, left=[4, None], right=[1, None],
                    guess=lambda t: 4 - 3 * t)
    close(sol(HALF), 4 / Num("2.25"), 13)
    sol = solve_bvp(lambda t, y, dy: -y, 0, 1,
                    conditions=lambda ya, yb: [ya[1] + ya[0] - 1, yb[0]])
    close(sol(HALF), sin(HALF) / (sin(1) - cos(1)), 13)
    sol = solve_bvp(lambda t, y, dy: y, 0, 1, left=[0, None], right=[sinh(1), None])
    for t in (0, HALF, 1):                 # also at grid points
        close([derivative(sol)(t), derivative(sol, 2)(t)], [cosh(t), sinh(t)], 13)
    assert isinstance(sol, BVPSolution)
    close(sol.state(1), [sinh(1), cosh(1)], 13)


# pde.py, pde_series.py

def heat(t, x, u, D):
    return D("x", "x")


def test_heat_and_wave():
    u = solve_pde(heat, (0, 1), boundary={"all": 0}, initial=lambda x: sin(pi() * x))
    assert isinstance(u, PDESolution)
    close(u("0.1", X), exp(-pi() ** 2 / 10) * sin(pi() * X), 9)
    u = solve_pde(heat, (0, 1), boundary={"all": 0}, initial=[lambda x: sin(pi() * x), 0])
    close(u(X, HALF), cos(pi() * X), 9)


def test_boundary_conditions():
    u = solve_pde(heat, (0, 1), boundary={"all": neumann()}, initial=lambda x: cos(pi() * x))
    close(u("0.1", X), exp(-pi() ** 2 / 10) * cos(pi() * X), 9)
    u = solve_pde(heat, (0, 2 * pi()), boundary={"all": periodic()}, initial=sin)
    close(u(1, 1), sin(1) / e(), 9)
    u = solve_pde(heat, (0, 1), boundary={"left": dirichlet(1), "right": dirichlet(2)},
                  initial=lambda x: 1 + x + sin(pi() * x))
    close(u("0.1", HALF), Num("1.5") + exp(-pi() ** 2 / 10), 9)
    # u'' = 0 with u(0) + du/dn(0) = 0 and u(1) = 1 is (1 + x)/2
    u = solve_pde(lambda x, u, D: D("x", "x"), (0, 1), boundary={"left": robin(1, 1, 0), "right": 1})
    close(u(HALF), "0.75", 9)


def test_moving_boundary():
    u = solve_pde(heat, (0, 1), boundary={"left": lambda t, x: exp(t), "right": lambda t, x: exp(t + 1)},
                  initial=exp)
    close(u("0.1", HALF), exp(Num("0.6")), 9)


def test_steady_equations():
    laplace = lambda x, y, u, D: D("x", "x") + D("y", "y")
    square = [(0, 1), (0, 1)]
    u = solve_pde(laplace, square, boundary={"all": lambda x, y: exp(x) * sin(y)})
    close(u(X, Y), exp(X) * sin(Y), 9)
    source = lambda x, y, u, D: laplace(x, y, u, D) + 2 * pi() ** 2 * sin(pi() * x) * sin(pi() * y)
    u = solve_pde(source, square, boundary={"all": 0})
    close(u(X, Y), sin(pi() * X) * sin(pi() * Y), 9)


if __name__ == "__main__":
    run(globals())
