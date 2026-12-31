"""Checks differential-algebraic equations: python tests/test_differential_algebraic_equations.py

Against formulas, ordinary differential equations for the same thing, and systems that were made from known ones. Solutions are also put back into the equations."""

from random import Random

from checks import close, method_examples, raises, run
from ashmath import *

PENDULUM = lambda t, x, y, L, dx, dy, dL, ddx, ddy, ddL: [ddx + L*x, ddy + L*y + 9.81, x**2 + y**2 - 1]


def put_back(f, y, times, digits=13):
    """What f gives for the solution and its derivatives must be 0."""
    for t in times:
        t = Num(t)
        n = len(y.dae.names)
        orders = (f.__code__.co_argcount - 1)//n
        x = [v for k in range(orders) for v in ([y.slope(t, k)] if n == 1 else y.slope(t, k))]
        size = max(1, *map(abs, x))**2
        for v in f(t, *x):
            assert abs(v) < Num(10)**-digits*size, f"{v} is not 0 at t = {t}"


def test_index():
    for f, index, freedom in [
            (lambda t, x, dx: [dx - x], 0, 1),
            (lambda t, x, z, dx, dz: [dx - z, x + z - 1], 1, 1),
            (lambda t, x, z, dx, dz: [dx - z, x - sin(t)], 2, 0),
            (PENDULUM, 3, 2),
            (lambda t, x, y, u, v, L, dx, dy, du, dv, dL: [dx - u, dy - v, du + L*x, dv + L*y + 1, x**2 + y**2 - 1], 3, 2),
            (lambda t, a, b, c, d, da, db, dc, dd: [da - b, db - c, dc - d, a - t**5], 4, 0),
            (lambda t, x, y, dx, dy: [x - t, y - x**2], 1, 0),
            (lambda t, x, y, dx, dy: [dx + dy + x, x + y - sin(t)], 2, 0),                 # the slopes cancel
            (lambda t, x, y, dx, dy: [dx + dy + x, dx + dy + y - t], 1, 1),
            (lambda t, x, y, dx, dy: [dx + t*dy, x + t*y - exp(t)], 2, 0),                  # with factors that change
            (lambda t, x, y, dx, dy: [x*dx + y*dy - x, x**2 + y**2 - t], 2, 0)]:
        D = DAE(f)
        assert (D.index, D.freedom) == (index, freedom), f"{D} should have {index}, {freedom}"
    assert DAE(PENDULUM).differentiated == [0, 0, 2]
    assert DAE(PENDULUM).names == ["x", "y", "L"]


def test_not_determined():
    raises(ValueError, DAE, lambda t, x, y, dx, dy: [dx + y, 2*dx + 2*y])
    raises(ValueError, DAE, lambda t, x, y, dx, dy: [dx + x, dx - t])
    raises(ValueError, DAE, lambda t, x, y, dx, dy: [x + y - 1, x + y - 2])
    raises(ValueError, DAE, lambda t, x, y: [x - y, x - t, y])
    raises(ValueError, DAE, lambda t, x, dx: [dx - x if x > 0 else dx])
    raises(TypeError, DAE, 3)


def test_starts():
    D = DAE(PENDULUM)
    start = D.consistent(0, {"x": "0.6", "y": "0.8", "dx": 4}, precision=40)
    close([start["dy"], start["L"]], [-3, 25 - Num("9.81")*Num("0.8")], 38)
    # one value less: y follows, but there are two of them
    for sign in (1, -1):
        close(D.consistent(0, {"x": "0.6", "dx": 0}, near={"y": sign})["y"], sign*Num("0.8"), 14)
    raises(ValueError, D.consistent, 0, {"x": 1})
    raises(ValueError, D.consistent, 0, {"x": 1, "y": 1})
    raises(ValueError, D.consistent, 0, {"x": 1, "y": 0, "dx": 1, "dy": 0})
    raises(ValueError, D.consistent, 0, {"x": 2, "dx": 0})
    raises(ValueError, D.consistent, 0, {"w": 2})
    raises(ValueError, D.consistent, 0, {"x": 1, "y": 0, "dy": 0, "dL": 3})
    raises(ValueError, D.consistent, 0, [1]*10)
    # a list, with None for what isn't known
    close(D.consistent(0, [1, 0, None, None, 2])["L"], 4, 14)
    # values that are rounded a little are moved to the nearest that fit
    s = D.consistent(0, {"x": 0.7071067811, "y": 0.7071067812, "dx": 0, "dy": 0})
    close(s["x"]**2 + s["y"]**2, 1, 14)
    # nothing is free
    close(list(DAE(lambda t, x, z, dx, dz: [dx - z, x - sin(t)]).consistent(1).values()), [sin(1), cos(1), cos(1)], 14)


def test_pendulum():
    y = solve_dae(PENDULUM, 0, {"x": 1, "y": 0, "dy": 0})
    angle = solve_ode(lambda t, a, w: -Num("9.81")*sin(a), 0, [pi()/2, 0], precision=22)
    for t in (Num("0.7"), 2):
        a, w = angle.state(t)
        close(y(t), [sin(a), -cos(a), w**2 + Num("9.81")*cos(a)], 12)
    put_back(PENDULUM, y, ["0.3", 2])
    x = y(2)
    close(x[0]**2 + x[1]**2, 1, 14)                               # it doesn't drift away
    a, w = angle.state(-1)
    close(y(-1)[0], sin(a), 13)
    fine = solve_dae(PENDULUM, 0, {"x": 1, "y": 0, "dy": 0}, precision=20)
    close(fine(1)[0], sin(angle(1)), 19)
    # with index 1
    easier = DAE(PENDULUM).reduced(0, {"x": 1, "y": 0, "dy": 0})
    assert easier.index == 1
    close(list(solve_dae(easier, 0, {"x": 1, "y": 0, "dy": 0}, near={"L": 0})("0.3"))[:3], y("0.3"), 13)


def test_against_lagrangian():
    # a bead on a parabola
    x, y = UnknownFunction("x", "t"), UnknownFunction("y", "t")
    L = Lagrangian(lambda t, g: (derivative(x)(t)**2 + derivative(y)(t)**2)/2 - g*y(t), zero=lambda t: y(t) - x(t)**2)
    s = solve_dae(DAE.from_lagrangian(L, {"g": 2}), 0, {"x": 1, "dx": 0})
    motion = L.solve([1, 1], 0, {"g": 2})
    close(list(s(2))[:2], motion(2), 13)
    # a wheel with a condition on the speeds
    L = Lagrangian(lambda t: derivative(x)(t)**2 + derivative(y)(t)**2/2 + x(t), rolling=lambda t: derivative(x)(t) - derivative(y)(t))
    D = DAE.from_lagrangian(L)
    assert D.index == 2, D
    close(solve_dae(D, 0, {"x": 0, "y": 0, "dx": 0})(3)[0], Num(9)/6, 14)


def test_formulas():
    y = solve_dae(lambda t, x, z, dx, dz: [dx - z, x + z - 1], 0, [0])
    close(y(2), [1 - exp(-2), exp(-2)], 14)
    # x = sin(t), z = exp(-t), with an equation for z that isn't linear
    f = lambda t, x, z, dx, dz: [dx - cos(t) + (x - sin(t))*z, z**3 + z + x - sin(t) - exp(-3*t) - exp(-t)]
    y = solve_dae(f, 0, [0], precision=20)
    close(y(2), [sin(2), exp(-2)], 19)
    close(y.slope(2, 3), [-cos(2), -exp(-2)], 18)
    # the slopes only come as a square
    y = solve_dae(lambda t, x, dx: [dx**2 - 4*x], 0, [1], near={"dx": 2})
    close(y(3), 16, 13)
    y = solve_dae(lambda t, x, dx: [dx**2 - 4*x], 0, [1], near={"dx": -2})
    close(y("0.5"), "0.25", 13)
    # index 4: only derivatives of what is given
    y = solve_dae(lambda t, a, b, c, d, da, db, dc, dd: [da - b, db - c, dc - d, a - sin(2*t)], 0)
    close(y(1), [sin(2), 2*cos(2), -4*sin(2), -8*cos(2)], 14)


def test_cancelling():
    y = solve_dae(lambda t, x, y, dx, dy: [dx + dy + x, dx + dy + y - t], 0, [0])
    # y = x + t, and so 2 x' + 1 + x = 0
    close(y(2)[0], exp(-1) - 1, 14)
    f = lambda t, x, y, dx, dy: [dx + t*dy, x + t*y - exp(t)]
    y = solve_dae(f, 1)                                           # y = exp(t), x = (1 - t)*exp(t)
    close(y(2), [-exp(2), exp(2)], 13)


def test_random_linear():
    """Systems made from w' = J w and N v' = v + g by mixing equations and unknowns."""
    random = Random(5)
    for r, chains in ((1, [2]), (2, [1, 1]), (2, [3]), (0, [2, 1])):
        n = r + sum(chains)
        E, A = [[Num(0)]*n for _ in range(n)], [[Num(0)]*n for _ in range(n)]
        for i in range(r):
            E[i][i] = Num(1)
            for j in range(r):
                A[i][j] = Num(random.randint(-2, 2)) - 3*(i == j)
        k = r
        for size in chains:
            for i in range(size):
                A[k + i][k + i] = Num(1)
                if i + 1 < size:
                    E[k + i][k + i + 1] = Num(1)
            k += size
        def mix():
            while True:
                M = Matrix([[random.randint(-2, 2) for _ in range(n)] for _ in range(n)])
                if abs(det(M)) > 0.5:
                    return M
        P, Q = mix(), mix()
        J = Matrix([row[:r] for row in A[:r]]) if r else None
        E, A = P @ Matrix(E) @ Q, P @ Matrix(A) @ Q
        push = lambda t: [sin(t)*(k + 1) for k in range(n)]
        S = LinearDAE(E, A, push)
        assert (S.index, S.freedom) == (max(chains), r)
        if r:
            close(sorted(v.real for v in S.rates()), sorted(v.real for v in eigenvalues(J)), 15)
        P1, Q1, J1, N1 = S.weierstrass()
        close((P1 @ E @ Q1).entries[:r] or [0], [[int(i == j) for j in range(n)] for i in range(r)] or [0], 40)
        start = S.consistent([1]*n)
        x = S.solve(start)
        close(x(0), start, 13)
        t = Num("0.8")
        slope = [derivative(lambda s, k=k: x(s)[k])(t) for k in range(n)]
        close(E @ Vector(slope), A @ x(t) + Vector(push(t)), 11)
        # the same with the general solver, which must find what cancels by itself
        rows, right = E.entries, A.entries
        text = ", ".join([f"x{k}" for k in range(n)] + [f"d{k}" for k in range(n)])
        f = eval(f"lambda t, {text}: g(t, [{text}])", {"g": lambda t, v: [sum((rows[i][j]*v[n + j] - right[i][j]*v[j] for j in range(n)), Num(0)) - push(t)[i] for i in range(n)]})
        D = DAE(f)
        assert D.freedom == r and D.index == S.index, f"{D} is not {S}"
        y = solve_dae(D, 0, list(start))
        close(y(t), x(t), 11)


def test_linear():
    raises(ValueError, LinearDAE, [[1, 0], [0, 0]], [[1, 0], [0, 0]])
    raises(ValueError, LinearDAE, [[1, 0]], [[1, 0]])
    raises(ValueError, LinearDAE, [[1, 0], [0, 0]], [[0, 1], [1, 0]], [1])
    S = LinearDAE([[1, 0], [0, 0]], [[0, 1], [1, 1]])
    raises(ValueError, S.solve)
    raises(ValueError, S.solve, [1, 1])
    assert S.is_stable() and not LinearDAE([[1, 0], [0, 0]], [[0, 1], [1, -1]]).is_stable()
    S = LinearDAE([[2, 1], [1, 1]], [[1, 0], [0, 1]])               # no hidden part at all
    assert (S.index, S.freedom) == (0, 2)
    M = inverse(Matrix([[2, 1], [1, 1]]))
    close(S.solve([1, 2])(1), expm(M) @ Vector(1, 2), 13)


def test_stiff():
    # van der Pol with a very small number, as an equation for x and one for the fast part
    f = lambda t, x, z, dx, dz: [dx - z, dz/10**6 - (1 - x**2)*z + x]
    y = solve_dae(f, 0, [2, Num(-2)/3])
    # on the slow part ln(x) - x**2/2 falls like t, up to the small number
    x = y("0.5")[0]
    close(ln(x) - x**2/2 - (ln(2) - 2), "0.5", 5)
    assert len(y._sides[1].pieces) < 200
    f = lambda t, x, dx: [dx + 10**8*(x - cos(t))]
    y = solve_dae(f, 0, [1])
    e = Num(10)**-8                                                # x = (cos(t) + e*sin(t))/(1 + e**2), after a very short time
    close(y(3), (cos(3) + e*sin(3))/(1 + e**2), 14)
    # Robertson's reaction, against more digits
    rob = lambda t, a, b, c, da, db, dc: [da + 0.04*a - 10**4*b*c, db - 0.04*a + 10**4*b*c + 3*10**7*b**2, a + b + c - 1]
    y = solve_dae(rob, 0, [1, 0], precision=12)
    z = solve_dae(rob, 0, [1, 0], precision=17)
    for t in (Num("0.4"), 400, 4*10**7):
        for a, b in zip(y(t), z(t)):
            assert abs(a/b - 1) < Num(10)**-10, f"{a} is not {b}"
    close(sum(y(400)), 1, 11)


def test_calculus():
    y = solve_dae(lambda t, x, z, dx, dz: [dx - z, x + z - 1], 0, [0])
    close(integral(0, 1, y["z"]), 1 - exp(-1), 14)
    close(derivative(y["x"], 2)(1), -exp(-1), 14)
    close(find_root(lambda t: y["z"](t) - Num("0.5"), (0, 2), precision=20), ln(2), 19)
    raises(KeyError, lambda: y["w"])
    raises(ValueError, y.slope, 1, -1)
    raises(ValueError, y, I)


def test_ends():
    blows = solve_dae(lambda t, x, z, dx, dz: [dx - z, z - x*x], 0, [1])       # 1/(1 - t)
    close(blows("0.9"), [10, 100], 12)
    raises(ArithmeticError, blows, 2)
    # z = sqrt(1 - t), so at t = 1 the equations stop saying what comes next
    ends = solve_dae(lambda t, x, z, dx, dz: [dx + 1/z, x - 2*z], 0, near=[2, 1], start=[2])
    close(ends("0.99")[1], "0.1", 11)
    raises(ArithmeticError, ends, 2)


def honest(s, exact, places):
    """The error that s gives must be about right, compared with formulas."""
    off = max(abs(a - b) for t, x in places for a, b in zip(s(t, x) if isinstance(s(t, x), Vector) else [s(t, x)], exact(t, x)))
    assert off < 3*s.error + Num("1e-6"), f"it is off by {off}, but says {s.error}"
    return off


def test_grid_formulas():
    places = [(Num(t), Num(x)) for t in ("0.05", "0.1", "0.2") for x in ("0.21", "0.5", "0.9")]
    # u_t = u_xx - v with v'' = -pi**2 v, so both keep their form
    s = solve_pdae(lambda t, x, u, v, D: [D(u, "t") - D(u, "x", "x") + v, D(v, "x", "x") + pi()**2*u], (0, 1), [lambda x: sin(pi()*x), None], "0.2", {"u": 0, "v": 0})
    honest(s, lambda t, x: [exp(-(pi()**2 + 1)*t)*sin(pi()*x)]*2, places)
    # twice as many points, an error 4 times smaller
    offs = [honest(solve_pdae(lambda t, x, u, D: [D(u, "t") - D(u, "x", "x")], (0, 1), [lambda x: sin(pi()*x)], "0.2", {"u": 0}, points=n, error="1e-5"),
                   lambda t, x: [exp(-pi()**2*t)*sin(pi()*x)], places) for n in (20, 40)]
    assert 3 < offs[0]/offs[1] < 5
    # a ring, on which a wave goes around
    s = solve_pdae(lambda t, x, u, v, D: [D(u, "t") + v, v - D(u, "x")], (0, 1), [lambda x: sin(2*pi()*x), None], "0.2", {"u": periodic(), "v": periodic()}, error=0.01)
    close(s["u"]("0.2", "0.45"), 1, 2)
    # sides that change in time: u = x**2 + 2t and v = u_xx = 2
    s = solve_pdae(lambda t, x, u, v, D: [D(u, "t") - D(u, "x", "x"), D(u, "x", "x") - v], (0, 1), [lambda x: x*x, None], 1, {"u": {"left": lambda t: 2*t, "right": neumann(2)}}, points=10)
    close(s(1, "0.37"), [2 + Num("0.37")**2, 2], 8)


def test_hot_wire():
    # with the same conductance everywhere the voltage is a straight line, and T goes to V**2 x (1 - x)/2
    s = solve_pdae(lambda t, x, T, v, D: [D(T, "t") - D(T, "x", "x") - D(v, "x")**2, D(v, "x", "x")], (0, 1), [0, None], 3, {"T": 0, "v": {"left": 0, "right": 3}})
    close(s(3, "0.3"), [Num("0.945"), Num("0.9")], 7)
    # if it conducts less where it is hot, the current must still be the same everywhere
    f = lambda t, x, T, v, D: [D(T, "t") - D(T, "x", "x") - D(v, "x")**2/(1 + T), D(D(v, "x")/(1 + T), "x")]
    s = solve_pdae(f, (0, 1), [0, None], 1, {"T": 0, "v": {"left": 0, "right": 3}})
    h = Num("0.02")
    currents = [(s["v"](1, x + h) - s["v"](1, x - h))/(2*h)/(1 + s["T"](1, x)) for x in (Num("0.1"), Num("0.35"), Num("0.6"))]
    close(currents[1:], [currents[0]]*2, 2)


def test_grid_problems():
    f = lambda t, x, u, v, D: [D(u, "t") - D(u, "x", "x") - v, u - sin(t)*x*(1 - x)]
    raises(ValueError, solve_pdae, f, (0, 1), [0, None], 1, {"u": 0})                    # index 2
    f = lambda t, x, u, v, D: [D(u, "t") - D(u, "x", "x") + v, D(v, "x", "x") + u]
    raises(ValueError, solve_pdae, f, (0, 1), [1, None], 1, {"u": 0, "v": neumann(0)})    # v can be any larger
    raises(ValueError, solve_pdae, f, (0, 1), [1, None], 1, {"u": 0})
    raises(ValueError, solve_pdae, f, (0, 1), [None, None], 1, {"u": 0, "v": 0})
    raises(ValueError, solve_pdae, f, (0, 1), [1], 1, {"u": 0, "v": 0})
    raises(ValueError, solve_pdae, f, (1, 0), [1, None], 1, {"u": 0, "v": 0})
    raises(ValueError, solve_pdae, lambda t, x, u, D: [D(u, "t") - D(u, "x", "x", "x")], (0, 1), [1], 1, {"u": 0})
    raises(ArithmeticError, solve_pdae, lambda t, x, u, D: [D(u, "t") - u*u], (0, 1), [1], 2)
    s = solve_pdae(f, (0, 1), [1, None], "0.1", {"u": 0, "v": 0}, points=20)
    raises(ValueError, s, 1, 0)
    raises(ValueError, s, 0, 2)
    raises(KeyError, lambda: s["w"])


def test_method_examples():
    method_examples(DAE, DAESolution, LinearDAE, PDAESolution)


if __name__ == "__main__":
    run(globals())
