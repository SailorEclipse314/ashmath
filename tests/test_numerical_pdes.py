"""Checks the numerical methods for partial differential equations: python tests/test_numerical_pdes.py

Against exact solutions: polynomials, Fourier series, Bessel functions, characteristics, shocks from Riemann's problem. The estimated errors must be honest, and nothing may get lost."""

from checks import close, method_examples, raises, run
from ashmath import *

L_SHAPE = [(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)]


def wing(t):
    a = 2*pi()*t
    return (1 + cos(a))/2, sin(a)*(1 + Num("0.9")*cos(a))*Num("0.06")


def sound(mesh, area=None, digits=9):
    """Every triangle goes round to the left, every edge has a neighbor or is on the edge, and the edge is closed (Euler's formula)."""
    assert all(mesh._twice(t) > 0 for t in mesh.triangles)
    for a, b in mesh._across:
        assert ((b, a) in mesh._across) != ((a, b) in mesh._sides)
    if area is not None:
        close(mesh.area(), area, digits)
    edges = (len(mesh._across) + len(mesh._sides)) // 2
    return len(mesh.points) - edges + len(mesh.triangles)       # 1 - holes


def test_meshes():
    assert sound(TriangleMesh.of(L_SHAPE, size="0.15"), 3) == 1
    assert sound(TriangleMesh.of(L_SHAPE[::-1], size="0.3"), 3) == 1
    ring = TriangleMesh.of(Circle((0, 0), 2), "0.3", [Circle((0, 0), 1)])
    assert sound(ring) == 0
    fine = ring.refine().refine()
    sound(fine)
    assert abs(fine.area() - 3*pi()) < abs(ring.area() - 3*pi()) / 10          # new points are on the circles
    assert all(abs(hypot - 2) < 1e-12 or abs(hypot - 1) < 1e-12 for hypot in
               ((fine.points[a][0]**2 + fine.points[a][1]**2)**0.5 for a, _ in fine._sides))
    flow = TriangleMesh.of([(-2, -1), (3, -1), (3, 1), (-2, 1)], "0.2", [wing])
    assert sound(flow) == 0 and flow.smallest_angle() > 15
    holes = [Circle((i + 0.7, j + 0.7), 0.3) for i in range(3) for j in range(3)]
    many = TriangleMesh.of(Polygon((0, 0), (4, 0), (4, 4), (0, 4)), "0.3", holes)
    assert sound(many) == -8 and many.smallest_angle() > 20
    assert "hole 9" in many.names
    star = TriangleMesh.of([(cos(k*pi()/5)*(1 if k % 2 else 3), sin(k*pi()/5)*(1 if k % 2 else 3)) for k in range(10)], "0.4")
    assert sound(star) == 1
    sound(TriangleMesh.of([(0, 0), (10, 0), (10, "0.3")], "0.5"), "1.5")          # a needle


def test_side_numbers():
    for corners in (L_SHAPE, L_SHAPE[::-1]):                      # side k goes from corner k to the next one, in both directions
        mesh = TriangleMesh.of(corners, size="0.5")
        for k in range(6):
            (a, b), (c, d) = corners[k], corners[(k + 1) % 6]
            for i in {i for edge in mesh._named(k) for i in edge}:
                x, y = mesh.points[i]
                assert abs((c - a)*(y - b) - (d - b)*(x - a)) < 1e-12 and min(a, c) <= x <= max(a, c) and min(b, d) <= y <= max(b, d)


def test_refining():
    mesh = TriangleMesh.of(L_SHAPE, size="0.5")
    before = mesh.smallest_angle()
    for _ in range(12):                                          # only around the inner corner
        near = min(range(len(mesh.triangles)), key=lambda k: sum((mesh.points[i][0] - 1)**2 + (mesh.points[i][1] - 1)**2 for i in mesh.triangles[k]))
        mesh = mesh.refine([near])
        assert sound(mesh, 3) == 1
    assert mesh.smallest_angle() >= before / 2 - 1e-6
    assert len(mesh.triangles) < 500
    for k, t in enumerate(mesh.triangles[:50]):
        x, y = [sum(mesh.points[i][j] for i in t)/3 for j in (0, 1)]
        assert mesh._find(x, y)[0] == k
    assert not mesh.contains(1.5, 1.5) and mesh.contains(0.5, 1.5)
    assert mesh.to_mesh().dimension == 2


def test_mesh_mistakes():
    raises(ValueError, TriangleMesh.of, [(0, 0), (1, 1), (1, 0), (0, 1)])          # the sides cross
    raises(ValueError, TriangleMesh.of, [(0, 0), (1, 0)])
    raises(ValueError, TriangleMesh.of, Circle((0, 0), 1), "0.3", [Circle((3, 0), 1)])
    raises(ValueError, TriangleMesh.of, Circle((0, 0), 2), "0.3", [Circle((0, 0), 1), Circle((0, 0), "0.5")])
    raises(ValueError, TriangleMesh.of, lambda t: (t, t**2))
    raises(ValueError, TriangleMesh.of, L_SHAPE, "0.001", (), 1000)
    raises(ValueError, TriangleMesh, [(0, 0), (1, 1), (2, 2)], [(0, 1, 2)])
    raises(ValueError, TriangleMesh, [(0, 0), (1, 0), (0, 1), (1, 1)], [(0, 1, 2), (0, 1, 3)])
    raises(TypeError, TriangleMesh.of, 3)


def test_polynomials():
    """Degree 1 must find planes exactly, and degree 2 quadratic functions, with any coefficients and conditions."""
    mesh = TriangleMesh.of(L_SHAPE, size="0.5")
    for degree, u in ((1, lambda x, y: 2*x - 3*y + 1), (2, lambda x, y: x**2 - 3*x*y + 2*y**2 + x)):
        f = lambda x, y: 0 if degree == 1 else -6
        out = FiniteElements(mesh, {"all": u}, source=f, degree=degree).solve()
        close([out(0.3, 1.7), out(1.234, 0.5)], [u(Num("0.3"), Num("1.7")), u(Num("1.234"), Num("0.5"))], 11)
        assert out.error < 1e-10
    # everything at once: -div((1 + x) grad u) + (2, y).grad u + 3u = f with u = x^2 + x*y, and du/dn or u + 2du/dn on two sides
    u = lambda x, y: x**2 + x*y
    f = lambda x, y: -((2*x + y) + (1 + x)*2) + 2*(2*x + y) + y*x + 3*u(x, y)
    square = TriangleMesh.rectangle(columns=3)
    out = FiniteElements(square, {"left": u, "bottom": u, "right": neumann(lambda x, y: 2*x + y), "top": robin(1, 2, lambda x, y: u(x, y) + 2*x)}, source=f,
                         conduct=lambda x, y: 1 + x, flow=lambda x, y: [2, y], absorb=3).solve()
    close([out(0.9, 0.8), *out.gradient(0.5, 0.25)], [Num("1.53"), Num("1.25"), Num("0.5")], 10)
    assert out.error < 1e-8
    # a material with a direction: div(A grad(x*y)) = 2*A12
    out = FiniteElements(square, {"all": lambda x, y: x*y}, source=-2, conduct=Matrix([[2, 1], [1, 3]])).solve()
    close(out(0.3, 0.6), "0.18", 11)


def test_curved_elements():
    """On a disk, 1 - r^2. Straight sides alone would leave an error of about size^2/8."""
    wrong = [abs(FiniteElements(TriangleMesh.of(Circle((0, 0), 1), h), source=4).solve()(0, 0) - 1) for h in ("0.4", "0.2", "0.1")]
    assert wrong[0] < 3e-3 and wrong[1] < wrong[0]/6 and wrong[2] < 1e-5
    u = FiniteElements(TriangleMesh.of(Circle((0, 0), 1), "0.2"), source=4).solve()
    assert abs(u(0.6, "0.7999999999")) < 1e-3                    # between the side of the triangle and the circle
    assert abs(u.integral() - pi()/2) < 1e-3 and abs(u.flux() - 4*pi()) < 1e-3
    raises(ValueError, u, 0.8, 0.8)


def test_flux():
    """What comes in goes out, also through parts that share a corner, and with a wind."""
    mesh = TriangleMesh.of([(0, 0), (4, 0), (4, 2), (0, 2)], "0.4", [Circle((1, 1), "0.5"), Circle((3, 1), "0.5")])
    u = FiniteElements(mesh, {"hole 1": 100, "hole 2": 20, "outer": neumann(0)}).solve()
    assert abs(u.flux("hole 1") + u.flux("hole 2")) < 1e-9 and abs(u.flux(0)) < 1e-9
    assert abs(u.flux("hole 2") - 117.0146) < 0.3
    u = FiniteElements(TriangleMesh.rectangle(columns=5), source=1).solve()
    close([u.flux(), u.flux("left"), u.flux("top")], [1, "0.25", "0.25"], 10)
    u = FiniteElements(TriangleMesh.of([(0, 0), (3, 0), (0, 2)], "0.5"), source=1).solve()
    close([u.flux(), u.flux(0) + u.flux(1) + u.flux(2)], [3, 3], 10)
    v = 3                                                        # -u'' + v*u' = 1 has the slopes (1 - v/(exp(v) - 1))/v and (1 - v*exp(v)/(exp(v) - 1))/v
    u = FiniteElements(TriangleMesh.rectangle(columns=5), {"left": 0, "right": 0}, source=1, flow=(v, 0)).solve()
    close([u.flux("left"), u.flux("right")], [(1 - v/(exp(v) - 1))/v, -(1 - v*exp(v)/(exp(v) - 1))/v], 4)
    w = FiniteElements(TriangleMesh.rectangle(columns=5), {"left": 1, "right": 0}).heat(0, 10)
    close(w.at(10).flux("right"), 1, 3)


def test_honest_errors():
    """The estimate against the true error, which is known through the energy: |grad(u - u_h)|^2 = |grad u|^2 - integral of f*u_h."""
    f = lambda x, y: 2*pi()**2*sin(pi()*x)*sin(pi()*y)
    whole = pi()**2/2
    for degree, order in ((1, 1), (2, 2)):
        true = []
        for n in (4, 8, 16):
            u = FiniteElements(TriangleMesh.rectangle(columns=n), source=f, degree=degree).solve()
            true.append(sqrt((whole - u.integral(lambda x, y, u: f(x, y)*u))/whole))
            assert 0.7 < u.error/true[-1] < 1.4, (degree, n, u.error, true[-1])
        assert abs(ln(true[1]/true[2])/ln(2) - order) < 0.1


def test_adapting():
    """At the inner corner of an L, u goes like r^(2/3), where even grids are bad. The exact solution is r^(2/3)*sin(2/3*angle)."""
    def u(x, y):
        x, y = Num(x), Num(y)
        if not x and not y:
            return Num(0)
        a = atan2(y, x)
        return (x*x + y*y)**(Num(1)/3) * sin(2*(a if a >= 0 else a + 2*pi())/3)
    corners = [(0, 0), (1, 0), (1, 1), (-1, 1), (-1, -1), (0, -1)]
    P = FiniteElements(TriangleMesh.of(corners, "0.5"), {"all": u})
    even, good = P.solve(), P.solve(error="0.01")
    assert good.error <= Num("0.01") < even.error
    assert abs(good("0.1", "0.1") - u("0.1", "0.1")) < 1e-3
    size = lambda s: sum(s.mesh._twice(t) for t in s.mesh.triangles if any(s.mesh.points[i] == (0, 0) for i in t))
    assert size(good) < size(even)/100
    assert len(good.values) < 1500
    raises(ArithmeticError, P.solve, "0.0001", 0, 500)


def test_torsion():
    """The torsion function of a square by its Fourier series."""
    n = [2*k + 1 for k in range(15)]
    middle = 16/pi()**4 * sum((-1)**((i + j)//2 - 1)/(Num(i*j)*(i*i + j*j)) for i in n for j in n)
    u = FiniteElements(TriangleMesh.rectangle(columns=12), source=1).solve()
    assert abs(u(0.5, 0.5) - middle) < 3e-5
    value, place = u.highest()
    close([value, *place], [u(0.5, 0.5), "0.5", "0.5"], 10)


def test_wind():
    """A strong wind makes a thin layer at the wall. The exact solution is x/v - (exp(v*x) - 1)/(exp(v) - 1)/v."""
    P = FiniteElements(TriangleMesh.rectangle(columns=8), {"left": 0, "right": 0}, source=1, flow=(1000, 0))
    u = P.solve()
    close(u("0.5", "0.5"), Num("0.0005"), 5)
    assert u.highest()[0] < 0.0013 and u.lowest()[0] > -0.0002   # it doesn't wiggle much
    u = FiniteElements(TriangleMesh.rectangle(columns=8), {"left": 0, "right": 0}, source=1, flow=(20, 0)).solve(error="0.02")
    for x in (Num("0.5"), Num("0.9"), Num("0.97")):
        assert abs(u(x, "0.5") - (x - (exp(20*x) - 1)/(exp(20) - 1))/20) < 1e-4


def test_newton():
    """Bratu's equation u'' + 2*exp(u) = 0."""
    a = find_root(lambda a: a - cosh(a/2), 1)                   # u = 2*ln(cosh(a/2)/cosh(a*(x - 1/2))) with a = cosh(a/2)
    exact = lambda x: 2*ln(cosh(a/2)/cosh(a*(x - Num("0.5"))))
    u = FiniteElements(TriangleMesh.rectangle(columns=16), {"left": 0, "right": 0}, source=lambda x, y, u: 2*exp(u)).solve()
    assert abs(u("0.5", "0.5") - exact(Num("0.5"))) < 1e-4
    raises(ArithmeticError, FiniteElements(TriangleMesh.rectangle(columns=4), source=lambda x, y, u: 50*exp(u)).solve)


def test_only_slopes_given():
    mesh = TriangleMesh.rectangle(columns=8)
    u = FiniteElements(mesh, {"all": neumann(0)}, source=lambda x, y: cos(pi()*x)).solve()
    assert abs(u(0, 0) - 1/pi()**2) < 1e-4 and abs(u.integral()) < 1e-12
    raises(ValueError, FiniteElements(mesh, {"all": neumann(0)}, source=1).solve)


def test_problem_mistakes():
    mesh = TriangleMesh.rectangle(columns=3)
    raises(ValueError, FiniteElements, mesh, {"hole 1": 0})
    raises(ValueError, FiniteElements, mesh, {"left": periodic()})
    raises(ValueError, FiniteElements, mesh, conduct=-1)
    raises(ValueError, FiniteElements, mesh, degree=3)
    raises(ValueError, FiniteElements, mesh, source=lambda x: x)
    raises(ValueError, FiniteElements(mesh, source=lambda t, x, y: t).solve)
    raises(ValueError, FiniteElements(mesh, flow=(1, 0)).vibrations)
    raises(ValueError, FiniteElements(mesh, flow=(1, 0)).waves, 0, 1)


def test_vibrations():
    """The tones of a round drum are the squares of the zeros of Bessel functions."""
    tones = FiniteElements(TriangleMesh.of(Circle((0, 0), 1), "0.2")).vibrations(6)
    right = [find_root(lambda x: besselj(n, x), guess)**2 for n, guess in ((0, 2.4), (1, 3.8), (1, 3.8), (2, 5.1), (2, 5.1), (0, 5.5))]
    for (k, u), r in zip(tones, right):
        assert 0 <= k/r - 1 < 0.002
    close([tones[0][1].integral(lambda x, y, u: u*u), tones[1][1].integral(lambda x, y, u: u*u)], [1, 1], 10)
    assert tones[0][1].lowest()[0] >= 0
    # quantum mechanics: -laplacian + r^2 in a large box has the energies 2, 4, 4
    P = FiniteElements(TriangleMesh.rectangle((-5, 5), (-5, 5), columns=20), absorb=lambda x, y: x*x + y*y)
    close([k for k, _ in P.vibrations(3)], [2, 4, 4], 2)


def test_heat():
    mesh = TriangleMesh.rectangle(columns=12)
    P = FiniteElements(mesh)
    u = P.heat(lambda x, y: sin(pi()*x)*sin(pi()*y), "0.1", error="0.0001")
    for t in ("0.013", "0.05", "0.1"):                           # also between two steps
        assert abs(u(t, 0.5, 0.5) - exp(-2*pi()**2*Num(t))) < 1e-4
    assert abs(u.speed("0.05")(0.5, 0.5) + 2*pi()**2*exp(-pi()**2/10)) < 0.02
    # sources and edges that change with time: u = t^2*(x + y^2) + x
    exact = lambda t, x, y: t**2*(x + y**2) + x
    P = FiniteElements(mesh, {"all": exact}, source=lambda t, x, y: 2*t*(x + y**2) - 2*t**2)
    u = P.heat(lambda x, y: x, 1)
    close([u(1, 0.3, 0.7), u("0.4", 0.3, 0.7)], [exact(1, Num("0.3"), Num("0.7")), exact(Num("0.4"), Num("0.3"), Num("0.7"))], 4)
    # nothing goes out, so all the heat stays
    P = FiniteElements(mesh, {}, capacity=2)
    u = P.heat(lambda x, y: x**2, "0.3")
    close([u.at("0.1").integral(), u.at("0.3").integral()], [Num(1)/3]*2, 6)


def test_growing():
    """The logistic equation, the same everywhere: u' = u*(1 - u). And u' = u^2 goes to infinity at t = 1."""
    mesh = TriangleMesh.rectangle(columns=2)
    u = FiniteElements(mesh, {}, source=lambda x, y, u: u*(1 - u)).heat("0.1", 5)
    close(u(5, 0.3, 0.3), 1/(1 + 9*exp(-5)), 3)
    raises(ArithmeticError, FiniteElements(mesh, {}, source=lambda x, y, u: u**2).heat, 1, 2)


def test_waves():
    P = FiniteElements(TriangleMesh.rectangle(columns=8), conduct=4)
    w = 2*sqrt(2)*pi()
    u = P.waves(lambda x, y: sin(pi()*x)*sin(pi()*y), 1, push=lambda x, y: 3*sin(pi()*x)*sin(pi()*y))
    for t in (Num("0.31"), Num(1)):
        assert abs(u(t, 0.5, 0.5) - cos(w*t) - 3*sin(w*t)/w) < 0.005
    assert abs(u.energy(1)/u.energy(0) - 1) < 1e-3
    # damping: exp(-t)*(cos(q t) + sin(q t)/q) with q^2 = w^2 - 1
    u, q = P.waves(lambda x, y: sin(pi()*x)*sin(pi()*y), 1, damping=2), sqrt(w*w - 1)
    assert abs(u(1, 0.5, 0.5) - exp(-1)*(cos(q) + sin(q)/q)) < 0.005


def test_scalar_laws():
    burgers = ConservationLaw(lambda u: u**2/2)
    u = burgers.solve(lambda x: sin(2*pi()*x), (0, 1), "0.1", cells=200, boundary="periodic")
    for x in (Num("0.1"), Num("0.37"), Num("0.9")):              # before the shock: u = sin(2 pi (x - u t))
        assert abs(u("0.1", x) - find_root(lambda v: v - sin(2*pi()*(x - v/10)), sin(2*pi()*x))) < 1e-3
    assert abs(u.total("0.1")) < 1e-13
    # a flux that isn't convex: a fan, and then a shock where the tangent from the other state touches (Buckley and Leverett)
    f = lambda u: u**2/(u**2 + (1 - u)**2/2)
    law = ConservationLaw(f)
    r = law.riemann(1, 0)
    front = 1/sqrt(Num(3))                                       # f'(u) = f(u)/u
    (kind, a, b), (shock, c, d) = r.waves
    assert (kind, shock) == ("fan", "shock") and a == 0
    close([b, c, d], [f(front)/front]*3, 5)
    close(r(c - Num("0.0001")), front, 3)
    u = law.solve(lambda x: 1 if x < 0 else 0, (-0.2, 1.6), 1, cells=150)
    assert sum(abs(u(1, x) - r(x)) for x in (Num(k)/40 for k in range(1, 60)))/60 < 0.01
    # shocks run at the right speed, also on the way back
    jam = ConservationLaw.traffic(100, 150)
    assert jam.riemann(30, 150).waves == [("shock", -20, -20)]
    assert jam.riemann(150, 30).waves == [("fan", -100, 60)]
    u = jam.solve(lambda x: 30 if x < 0 else 150, (-10, 10), "0.25", cells=100, boundary={"left": 30, "right": 150})
    assert abs(u("0.25", -6) - 30) < 0.1 and abs(u("0.25", -4) - 150) < 0.1


def test_gas():
    """Sod's tube, with the numbers from Toro's book: p = 0.30313, u = 0.92745, densities 0.42632 and 0.26557."""
    gas, left, right = ConservationLaw.gas(), [1, 0, 1], ["0.125", 0, "0.1"]
    r = gas.riemann(left, right)
    close(r(0), ["0.42632", "0.92745", "0.30313"], 5)
    close(r(1), ["0.26557", "0.92745", "0.30313"], 5)
    # his other tests: two fans with almost nothing in between, and a strong shock
    close(gas.riemann([1, -2, "0.4"], [1, 2, "0.4"])(0)[2], "0.00189", 5)
    r = gas.riemann([1, 0, 1000], [1, 0, "0.01"])(15)
    assert abs(r[2] - 460.894) < 0.001 and abs(r[1] - 19.5975) < 0.001
    raises(ValueError, gas.riemann, [1, -20, 1], [1, 20, 1])
    # the shock moves so that mass, momentum and energy are kept (Rankine and Hugoniot)
    r = gas.riemann(left, right)
    s = r.waves[-1][1]
    a, b = r(s - Num("1e-6")), r(s + Num("1e-6"))
    close(s*(a[0] - b[0]), a[0]*a[1] - b[0]*b[1], 10)

    def start(x):
        return left if x < 0 else right
    exact = gas.riemann(left, right)
    wrong = []
    for cells, adapt in ((40, 0), (40, 3)):
        u = gas.solve(start, (-1, 1), "0.4", cells=cells, adapt=adapt)
        wrong.append(sum(abs(u("0.4", Num(k)/50)[0] - exact(Num(k)/20)[0]) for k in range(-49, 50))/99)
        before, after = u.total(0), u.total("0.4")
        close([after[0], after[1], after[2]], [before[0], Num("0.4")*(1 - Num("0.1")), before[2]], 8)      # pressure on both ends
    assert wrong[1] < wrong[0]/4 and u.cells("0.4") < 200
    edges = u.edges("0.4")
    assert min(b - a for a, b in zip(edges, edges[1:])) == Num("0.00625")


def test_water():
    water = ConservationLaw.shallow_water()
    r = water.riemann([2, 0], [1, 0])
    s = r.waves[-1][1]
    a = r(s - Num("1e-6"))
    close([s*(a[0] - 1), s*a[0]*a[1]], [a[0]*a[1], a[0]*a[1]**2 + Num("9.81")*(a[0]**2 - 1)/2], 8)
    # Ritter's broken dam on dry ground: h = (2c - x/t)^2/(9g)
    r, c = water.riemann([1, 0], [0, 0]), sqrt(Num("9.81"))
    close([r(1)[0], r(-1)[0]], [(2*c - 1)**2/(9*Num("9.81")), (2*c + 1)**2/(9*Num("9.81"))], 12)
    u = water.solve(lambda x: [1, 0] if x < 0 else [0, 0], (-1, 1.5), "0.2", cells=150)
    assert max(abs(u("0.2", Num(k)/20)[0] - r(Num(k)/4)[0]) for k in range(-18, 29)) < 0.03
    # between walls no water gets lost
    u = water.solve(lambda x: [1 + x, 0], (0, 1), 1, cells=40, boundary="wall")
    close([u.total(1)[0], u.total("0.5")[0]], ["1.5", "1.5"], 11)


def test_own_system():
    """Sound in two unknown functions: p_t + u_x = 0, u_t + 4 p_x = 0 has waves with speeds 2 and -2."""
    law = ConservationLaw(lambda p, u: [u, 4*p])
    hill = lambda x: exp(-10*x**2)
    s = law.solve(lambda x: [hill(x), 0], (-2, 2), "0.5", cells=200)
    close([s("0.5", 1)[0], s("0.5", -1)[0], s("0.5", 0)[0]], ["0.5", "0.5", 0], 1)
    assert abs(s("0.5", 1)[1] - 1) < 0.05
    raises(ValueError, ConservationLaw(lambda p, u: [u, -p]).solve, [1, 0], (0, 1), 1)          # no waves
    raises(ValueError, ConservationLaw, lambda a, b, c: [a, b, c])
    raises(ValueError, law.solve, [1, 0], (0, 1), 1, 10, "wall")
    # a source: u_t + u_x = -u
    s = ConservationLaw(lambda u: u, source=lambda x, u: -u).solve(1, (0, 1), "0.5", cells=20, boundary={"left": lambda t: exp(-t)})
    close(s("0.5", "0.7"), exp(-Num("0.5")), 3)


def test_plane():
    mesh = TriangleMesh.of([(-1, -1), (1, -1), (1, 1), (-1, 1)], "0.12")
    gas = ConservationLaw.gas(dimensions=2)
    u = gas.solve(lambda x, y: [1, 0, 0, 1 + 3*exp(-20*(x*x + y*y))], mesh, "0.2", boundary="wall", frames=4)
    before, after = u.total(0), u.total("0.2")
    close([after[0], after[3]], [before[0], before[3]], 11)
    assert abs(after[1]) < 0.01 and u("0.2", 0, 0)[3] < u(0, 0, 0)[3]
    # nothing happens in a gas at rest, also along slanted walls
    still = gas.solve([1, 0, 0, 1], TriangleMesh.of(Circle((0, 0), 1), "0.4"), "0.5", boundary="wall", frames=2)
    close(still("0.5", 0.3, 0.2), [1, 0, 0, 1], 12)
    # a tube as a strip of the plane, against the exact solution
    strip = TriangleMesh.rectangle((-1, 1), (0, "0.1"), columns=80)
    u = gas.solve(lambda x, y: [1, 0, 0, 1] if x < 0 else ["0.125", 0, 0, "0.1"], strip, "0.3", boundary={"left": "open", "right": "open", "all": "wall"}, frames=2)
    r = ConservationLaw.gas().riemann([1, 0, 1], ["0.125", 0, "0.1"])
    assert sum(abs(u("0.3", Num(k)/20, "0.05")[0] - r(Num(k)/6)[0]) for k in range(-19, 20))/39 < 0.015
    hill = ConservationLaw(lambda u: (u, u/2), dimensions=2).solve(lambda x, y: exp(-20*(x*x + y*y)), mesh, "0.4", boundary=0, frames=2)
    assert max((hill("0.4", Num(x)/10, Num(y)/10), x, y) for x in range(-9, 10) for y in range(-9, 10))[1:] == (4, 2)


def test_schemes():
    D = DifferenceScheme
    r = Num("0.3")
    close(D.heat(r).growth(1), 1 - 4*r*sin(Num("0.5"))**2, 48)
    close(D.heat(r, "implicit").growth(1), 1/(1 + 4*r*sin(Num("0.5"))**2), 48)
    close(D.stable_up_to(D.heat), "0.5", 8)
    assert D.stable_up_to(lambda c: D.advection(c, "central")) == 0
    assert D.heat(100, "crank-nicolson").is_stable()
    c = Num("0.4")
    close(D.advection(c).effective(2), [0, -c, c*(1 - c)/2], 45)
    close(D.advection(c, "lax-wendroff").effective(3), [0, -c, 0, -c*(1 - c*c)/6], 45)
    close(D.heat(r).effective(4), [0, 0, r, 0, r/12 - r*r/2], 45)
    assert abs(D.heat(Num(1)/6).effective(4)[4]) < Num("1e-45")          # the famous one with order 4
    # a wave gets multiplied by growth
    n = 16
    wave = [sin(2*pi()*j/n) for j in range(n)]
    for kind in ("explicit", "implicit", "crank-nicolson"):
        S = D.heat(r, kind)
        close(S.run(wave, 5), [v*S.growth(2*pi()/n)**5 for v in wave], 12)
    close(D.heat(1, "implicit").run([3, 3, 3], 4, ends=3), [3, 3, 3], 12)
    assert repr(D.advection("0.5", "central")) == "<scheme new[j] = 0.25*old[j-1] + old[j] - 0.25*old[j+1]>"
    raises(ValueError, D, {0.5: 1})
    raises(ValueError, D.heat, 1, "magic")
    raises(ValueError, grid_convergence, [1, 2])
    raises(ValueError, grid_convergence, [1, 2, 4])


def test_method_examples():
    method_examples(TriangleMesh, FiniteElements, FiniteElementSolution, FiniteElementMotion, ConservationLaw, FiniteVolumeSolution, RiemannSolution, DifferenceScheme)


if __name__ == "__main__":
    run(globals())
