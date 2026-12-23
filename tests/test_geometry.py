"""Checks curves, surfaces, differential forms and ready-made spaces against known answers.

Run: python tests/test_geometry.py [names of tests] [--python]
"""

from checks import close, raises, run

from ashmath import *

TORUS = Surface(lambda u, v, R, r: [(R + r*cos(v))*cos(u), (R + r*cos(v))*sin(u), r*sin(v)])
BALL = Surface(lambda theta, phi, R: [R*sin(theta)*cos(phi), R*sin(theta)*sin(phi), R*cos(theta)])
WHOLE = [0, 0], [2*pi(), 2*pi()]


# curves.py

def test_curves():
    helix = Curve(lambda t, a, b: [a*cos(t), a*sin(t), b*t])
    assert str(helix) == "lambda t, a, b: Curve(a*cos(t), a*sin(t), b*t)"
    assert helix.speed().text == "sqrt(a**2 + b**2)"
    assert helix.curvature().text == "abs(a)/(a**2 + b**2)"
    assert helix.torsion().text == "b/(a**2 + b**2)"
    close(helix.length(0, 2*pi(), constants={"a": 3, "b": 4}), 10 * pi(), 14)
    assert helix(0, 3, 4) == Vector(3, 0, 0) and helix.constants == ("a", "b")
    cubic = Curve(lambda t: [t, t**2, t**3])
    assert cubic.torsion().text == "3/(9*t**4 + 9*t**2 + 1)"
    t = Num("0.7")
    T, N, B = cubic.tangent(), cubic.normal(), cubic.binormal()
    close(cross(T(t), N(t)), B(t))
    close([dot(T(t), N(t)), abs(T(t)), abs(N(t)), abs(B(t))], [0, 1, 1, 1])
    # the Frenet formulas: T' = speed*curvature*N and B' = -speed*torsion*N
    speed = cubic.speed()(t)
    close(derivative(T)(t), speed * cubic.curvature()(t) * N(t))
    close(derivative(B)(t), -speed * cubic.torsion()(t) * N(t))
    raises(ValueError, Curve(lambda t: [t, 2*t, 3*t]).torsion)
    raises(ValueError, Curve(lambda t: [t, 2*t]).normal)
    raises(ValueError, Curve, lambda t: [1, 2])
    raises(ValueError, helix.length, 0, 1)


def test_plane_curves():
    circle = Curve(Vector(cos, sin))
    assert circle.signed_curvature().text == "1" and circle.curvature().text == "1"
    assert Curve(lambda t: [cos(t), -sin(t)]).signed_curvature().text == "-1"
    parabola = Curve(lambda t: [t, t**2])
    assert str(parabola.evolute()) == "lambda t: Curve(-4*t**3, (6*t**2 + 1)/2)"
    close(parabola.length(0, 1), (2*sqrt(5) + asinh(2)) / 4, 14)
    close(Curve(lambda t: [t - sin(t), 1 - cos(t)]).length(0, 2*pi()), 8, 14)
    wave = Curve(lambda t: [t, t**3])
    close(wave.signed_curvature()(-1), -6 / Num(10)**Num("1.5"))
    close(wave.curvature()(-1), 6 / Num(10)**Num("1.5"))
    assert Curve(lambda t: [2*t, 1 - t]).curvature().text == "0"
    # in 4 dimensions
    close(Curve(lambda t: [cos(t), sin(t), t, t**2]).curvature()(1), sqrt(Num(14) / 216))
    raises(ValueError, parabola.torsion)


# surfaces.py

def test_surfaces():
    assert TORUS.gaussian_curvature().text == "cos(v)/(r*(R + r*cos(v)))"
    assert TORUS.mean_curvature().text == "-(R + 2*r*cos(v))/(2*r*(R + r*cos(v)))"
    assert {k.text for k in TORUS.principal_curvatures()} == {"-1/r", "-cos(v)/(R + r*cos(v))"}
    assert str(TORUS.normal()) == "lambda u, v, R, r: Vector(cos(v)*cos(u), cos(v)*sin(u), sin(v))"
    sizes = {"R": 2, "r": 1}
    close(TORUS.area(*WHOLE, constants=sizes), 8 * pi()**2, 14)
    assert TORUS.total_curvature(*WHOLE, constants=sizes) == 0
    assert BALL.mean_curvature().text == "-1/R" and BALL.gaussian_curvature().text == "1/R**2"
    close(BALL.area([0, 0], [pi(), 2*pi()], 3), 36 * pi(), 14)
    close(BALL.total_curvature([0, 0], [pi(), 2*pi()], 3), 4 * pi(), 14)
    pipe = Surface(lambda u, v: [cos(u), sin(u), v])
    assert pipe.gaussian_curvature().text == "0" and pipe.metric().riemann().is_zero()
    for soap_film in (Surface(lambda u, v: [cosh(v)*cos(u), cosh(v)*sin(u), v]),
                      Surface(lambda u, v: [u*cos(v), u*sin(v), v]),
                      Surface(lambda u, v: [u - u**3/3 + u*v**2, v - v**3/3 + u**2*v, u**2 - v**2])):
        assert soap_film.is_minimal() and soap_film.mean_curvature().text == "0"
    assert not BALL.is_minimal()
    raises(ValueError, Surface, lambda u, v: [u + v, u + v, 2])
    raises(ValueError, Surface, lambda u, v: [u, v])
    raises(ValueError, Surface, lambda u: [u, u, u])


def test_any_surface():
    s = Surface.graph(lambda x, y: x**2 * y + exp(y))
    K, H = s.gaussian_curvature(), s.mean_curvature()
    x, y = Num("0.6"), Num("-0.3")
    # for z = f(x, y), from the derivatives of f
    p, q, a, b, c = 2*x*y, x**2 + exp(y), 2*y, 2*x, exp(y)
    size = 1 + p**2 + q**2
    close(K(x, y), (a*c - b**2) / size**2)
    close(H(x, y), ((1 + q**2)*a - 2*p*q*b + (1 + p**2)*c) / (2 * size**Num("1.5")))
    # Gauss: the curvature can be measured without leaving the surface
    close(s.metric().scalar_curvature()(x, y), 2 * K(x, y))
    k1, k2 = (k(x, y) for k in s.principal_curvatures())
    close([k1 * k2, k1 + k2], [K(x, y), 2 * H(x, y)])
    operator = s.shape_operator()(x, y)
    close([contract(operator), det(Matrix(operator))], [2 * H(x, y), K(x, y)])
    close(s.normal()(x, y), Vector(-p, -q, 1) / sqrt(size))


# forms.py

def test_forms():
    dx, dy, dz = differentials("x, y, z")
    f = lambda x, y, z: x**2 * y * sin(z)
    assert dx * dy == -(dy * dx) == wedge(dx, dy) and (dx * dx).is_zero()
    assert str((lambda x, y, z: x - y) * dx * dy - 2 * dz * dx) == "lambda x, y, z: (x - y)*dx*dy + 2*dx*dz"
    assert (dx * dy * dz)["z", "y", "x"].text == "-1" and (dx * dy)(1, 2, 3)[1, 0] == -1
    assert str(exterior_derivative(lambda x, y: x**2 * y)) == "lambda x, y: 2*x*y*dx + x**2*dy"
    v = DifferentialForm(lambda x, y, z: [y*z, x**2, exp(x*z)])
    w = DifferentialForm(lambda x, y, z: [[0, x*y, z], [-x*y, 0, sin(y)], [-z, -sin(y), 0]])
    assert exterior_derivative(f).is_closed() and v.d().is_closed() and not v.is_closed()
    assert (v * w).d() == v.d() * w - v * w.d()                                 # the product rule
    assert wedge(f, v).d() == exterior_derivative(f) * v + f * v.d()
    # curl and divergence
    F = VectorField(lambda x, y, z: y*z, lambda x, y, z: x**2, lambda x, y, z: exp(x*z))
    turn, point = v.d(), (Num("0.3"), 2, Num("0.7"))
    close([turn["y", "z"](*point), turn["z", "x"](*point), turn["x", "y"](*point)], curl(F)(*point))
    V = TensorField(lambda x, y, z: [x*y, z, x])
    assert interior_product(V, interior_product(V, w)).text == "0"
    assert lie_derivative(V, v).tensor() == lie_derivative(V, v.tensor())
    assert lie_derivative(V, w).tensor() == lie_derivative(V, w.tensor())
    raises(ValueError, lambda: dx + dx * dy)
    raises(ValueError, lambda: dx + differentials("a, b, c")[0])
    raises(ValueError, DifferentialForm, lambda x, y: x)
    raises(ValueError, DifferentialForm, lambda x, y: [[0, 1], [1, 0]])
    raises(ValueError, DifferentialForm, lambda x, y: [[1, 1], [-1, 0]])


def test_integrals_of_forms():
    w = DifferentialForm(lambda x, y: [-y, x])
    close(w.integral(lambda t: [cos(t), sin(t)], 0, 2*pi()), 2 * pi(), 14)
    dx, dy = differentials("x, y")
    assert str((dx * dy).pullback(lambda r, phi: [r*cos(phi), r*sin(phi)])) == "lambda r, phi: r*dr*dphi"
    # the theorem of Stokes, on half a ball
    v = DifferentialForm(lambda x, y, z, a: [a*z - y, x + z**2, x*y])
    cap = lambda u, t: [sin(u)*cos(t), sin(u)*sin(t), cos(u)]
    edge = lambda t: [cos(t), sin(t), 0]
    inside = v.d().integral(cap, [0, 0], [pi()/2, 2*pi()], constants={"a": 3})
    close(inside, v.integral(edge, 0, 2*pi(), constants={"a": 3}), 13)
    close(inside, 2 * pi(), 13)
    assert v.pullback(cap).d() == v.d().pullback(cap)
    raises(ValueError, v.integral, edge, 0, 1)                                  # a isn't given
    raises(ValueError, w.pullback, edge)


def test_hodge_star():
    flat, (dx, dy, dz) = flat_space(3), differentials("x, y, z")
    assert hodge_star(dx, flat) == dy * dz and hodge_star(dy, flat) == dz * dx
    assert hodge_star(dx * dy * dz, flat).text == "1"
    assert str(volume_form(sphere(2, "R"))) == "lambda theta, phi, R: R**2*sin(theta)*dtheta*dphi"
    # the Laplace operator, in a space that isn't flat
    g = Metric(lambda x, y, z: [1 + x**2, exp(y), z**2])
    f = lambda x, y, z: x**2 * y * sin(z)
    ours = hodge_star(exterior_derivative(hodge_star(exterior_derivative(f), g)), g)
    close(ours(1, 2, 3), g.laplacian(f)(1, 2, 3))
    # twice gives the same form back, with a minus for some degrees if there's a time
    w = DifferentialForm(lambda x, y, z: [y, x*z, 1])
    assert hodge_star(hodge_star(w, g), g) == w
    # Maxwell's equations hold for a wave of light
    A = DifferentialForm(lambda t, x, y, z: [0, 0, sin(x - t), 0])
    space = flat_space(3, time=True)
    assert hodge_star(A.d(), space).is_closed() and not A.is_closed()
    assert hodge_star(hodge_star(A.d(), space), space) == -A.d()


def test_codifferential():
    g, flat = Metric(lambda x, y, z: [1 + x**2, exp(y), z**2]), flat_space(3)
    w = DifferentialForm(lambda x, y, z: [x*y, z**2, exp(x)*z])
    assert str(codifferential(w, flat)) == "lambda x, y, z: -(y + exp(x))"
    for G in (g, flat, Metric(lambda x, y, z: [[2, x, 0], [x, 3 + x**2, 0], [0, 0, 1]])):
        close(codifferential(w, G)(1, 2, 3), -hodge_star(hodge_star(w, G).d(), G)(1, 2, 3))
        assert codifferential(w.d(), G) == hodge_star(hodge_star(w.d(), G).d(), G)
        assert w.d().codifferential(G).is_coclosed(G)
        V = G.raise_index(w.tensor())
        close(codifferential(w, G)(1, 2, 3), -G.divergence(V)(1, 2, 3))
    assert codifferential(lambda x, y, z: x, flat).text == "0"
    # the field of a charge
    space = Metric(lambda t, r, theta, phi: [-1, 1, r**2, r**2 * sin(theta)**2])
    F = DifferentialForm(lambda t, r, theta, phi, q: [-q/r, 0, 0, 0]).d()
    assert F.is_coclosed(space) and codifferential(F, space).constants == ("q",)
    raises(TypeError, codifferential, w, 3)
    raises(ValueError, codifferential, w, flat_space(2))


def test_hodge_laplacian():
    g, flat, ball = Metric(lambda x, y, z: [1 + x**2, exp(y), z**2]), flat_space(3), sphere(2, "R")
    f = lambda x, y, z: x**2 * y * sin(z)
    close(hodge_laplacian(f, g)(1, 2, 3), -g.laplacian(f)(1, 2, 3))
    w = DifferentialForm(lambda x, y, z: [x**2, y*z, x*z**3])
    assert hodge_laplacian(w, flat) == DifferentialForm(lambda x, y, z: [-2, 0, -6*x*z])
    assert hodge_laplacian(w, g).d() == hodge_laplacian(w.d(), g)
    assert hodge_star(hodge_laplacian(w, g), g) == hodge_laplacian(hodge_star(w, g), g)
    assert str(hodge_laplacian(lambda theta, phi: cos(theta), ball)) == "lambda theta, phi, R: 2*cos(theta)/R**2"
    assert volume_form(ball).is_harmonic(ball) and not w.is_harmonic(flat)
    a = UnknownFunction("a")
    space = Metric(lambda t, x, y, z: [-1, a(t)**2, a(t)**2, a(t)**2])
    p = lambda t, x, y, z: t**2 * x
    close(hodge_laplacian(p, space).replace(a=exp)(1, 2, 3, 4), -space.replace(a=exp).laplacian(p)(1, 2, 3, 4))


def test_potentials():
    assert str(potential(DifferentialForm(lambda x, y: [2*x*y, x**2]))) == "lambda x, y: x**2*y"
    assert str(potential(VectorField(lambda x, y: x, lambda x, y: y))) == "lambda x, y: (x**2 + y**2)/2"
    angle = DifferentialForm(lambda x, y: [-y/(x**2 + y**2), x/(x**2 + y**2)])
    assert str(angle.potential()) == "lambda x, y: atan(y/x)"
    r = lambda x, y, z: sqrt(x**2 + y**2 + z**2)
    pull = DifferentialForm(lambda x, y, z, k: [k*x/r(x, y, z)**3, k*y/r(x, y, z)**3, k*z/r(x, y, z)**3])
    assert str(pull.potential()) == "lambda x, y, z, k: -k/sqrt(x**2 + y**2 + z**2)"
    for f in (lambda x, y, z: x * sin(x*y + z), lambda x, y, z: exp(x*y)*z + ln(x + y*z),
              lambda x, y, z: x/(y + z) + sqrt(x*y), lambda x, y, z: atan(x*y) * exp(-z**2),
              lambda x, y, z: atan(z / sqrt(x**2 + y**2)), lambda x, y, z: ln(x) * ln(y) + z):
        w = exterior_derivative(f)
        F = potential(w)
        assert exterior_derivative(F) == w
    for f in (lambda x, y, z: [x*y*sin(z), z*exp(x*y), x], lambda x, y, z: [y/(x**2 + z**2), x*z, ln(x*y)],
              lambda x, y, z: [sqrt(x**2 + y**2), z**2/x, x*y*z]):
        w = DifferentialForm(f).d()
        assert potential(w).degree == 1 and potential(w).d() == w
    around = hodge_star(exterior_derivative(lambda x, y, z: -1/r(x, y, z)), flat_space(3))
    assert potential(around).d() == around                       # the field of a magnetic pole
    assert potential(volume_form(sphere(3))).d() == volume_form(sphere(3))
    raises(ValueError, potential, DifferentialForm(lambda x, y: [-y, x]))
    raises(ValueError, potential, DifferentialForm(lambda x, y: [x**x, y]))
    raises(TypeError, potential, sin)


# meshes.py

def ring_mesh():
    """A hexagon with a hole in the middle, made of equal triangles."""
    places = [(i, j) for i in range(-2, 3) for j in range(-2, 3) if 1 <= max(abs(i), abs(j), abs(i + j)) <= 2]
    number = {p: k for k, p in enumerate(places)}
    pieces = [[number[c] for c in s] for i in range(-3, 3) for j in range(-3, 3)
              for s in (((i, j), (i+1, j), (i, j+1)), ((i+1, j), (i, j+1), (i+1, j+1))) if all(c in number for c in s)]
    loop = [number[p] for p in ((1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1), (1, 0))]
    return Mesh([[i + Num(j)/2, j * sqrt(3)/2] for i, j in places], pieces), list(zip(loop, loop[1:]))


def test_meshes():
    m = Mesh.rectangle(2, 1, 4, 3)
    close([sum(m.volumes(2)), sum(m.dual_volumes(0))], [2, 2])
    close(sum(a * b for a, b in zip(m.volumes(1), m.dual_volumes(1))) / 2, 2)
    assert m.dimension == 2 and m.complex.describe() == "disk"
    fine = m.refine()
    close(sum(fine.volumes(2)), 2)
    assert len(fine.simplices(2)) == 4 * len(m.simplices(2))
    ends = Mesh([[1, 0], [0, 1], [-1, 0], [0, -1]], [[0, 1], [1, 2], [2, 3], [3, 0]])
    circle = ends.refine(onto=lambda x, y: Vector(x, y) / norm(Vector(x, y)))
    close(sum(circle.volumes(1)), 16 * sin(pi() / 8))
    solid = Mesh([[0, 0, 0], [1, 1, 0], [1, 0, 1], [0, 1, 1]], [[0, 1, 2, 3]])
    close(solid.volumes(3) + [sum(solid.dual_volumes(0))], [Num(1)/3, Num(1)/3])
    close(sum(a * b for a, b in zip(solid.volumes(1), solid.dual_volumes(1))) / 3, Num(1)/3)
    raises(ValueError, Mesh, [[0, 0], [1, 1], [2, 2]], [[0, 1, 2]])
    raises(ValueError, Mesh, [[0, 0], [1, 1], [2, 2]], [[0, 1]])
    raises(ValueError, Mesh, [[0, 0], [1, 0], [0, 1]], [[0, 1, 3]])


def test_discrete_forms():
    m = Mesh.rectangle(2, 1, 3, 2)
    w = DifferentialForm(lambda x, y, a: [-y**2, a*x*y])
    a, b = m.sample(w, 3), m.sample(w.d(), constants={"a": 3})
    close(a.d().values, b.values, 14)                              # the theorem of Stokes
    assert a.d().degree == 2 and a[1, 0] == -a[0, 1]
    f, g = m.sample(lambda x, y: x**2 + y), m.sample(lambda x, y: x*y - 1)
    close(f.d().d().values, [0] * len(m.simplices(2)))
    assert f.integral([0, 1]) == f[0] + f[1]
    close((f * g).d().values, (f.d() * g + f * g.d()).values)       # the product rule
    close((f * a).d().values, (f.d() * a + f * a.d()).values)
    close((f.d() * a).values, (-(a * f.d())).values)
    close(f.d().inner(a), f.inner(a.codifferential()))
    close(m.laplacian_matrix(0) * Vector(f.values), Vector(f.laplacian().values))
    close(m.laplacian_matrix(1) * Vector(a.values), Vector(a.laplacian().values))
    # on evenly spaced points it is right for x**2 + y**2, but for the points at the edge
    m = Mesh.rectangle(2, 1, 4, 3)
    inside = [i for i, p in enumerate(m.points) if 0 < p[0] < 2 and 0 < p[1] < 1]
    values = m.sample(lambda x, y: x**2 + y**2).laplacian().values
    middle = [i for i in inside if abs(m.points[i][0] - 1) < Num("0.5")]
    close([values[i] for i in middle], [-4] * len(middle))
    line = Mesh([[0], [1], [3]], [[0, 1], [1, 2]])
    close(line.laplacian_matrix(0), Matrix([[2, -2, 0], [-Num(2)/3, 1, -Num(1)/3], [0, "-0.5", "0.5"]]))
    raises(ValueError, m.form, 1, [1, 2])
    raises(ValueError, lambda: f + a)
    raises(ValueError, m.sample, w)
    square = Mesh([[0, 0], [1, 0], [1, 1], [0, 1]], [[0, 1, 2], [0, 2, 3]])
    # each corner has area 1/4 and the sides have cot(45 degrees)/2, so 1/2 / (1/4)
    close(square.laplacian_matrix(0), Matrix([[4, -2, 0, -2], [-2, 4, -2, 0], [0, -2, 4, -2], [-2, 0, -2, 4]]))
    raises(ValueError, square.harmonic_forms, 1)


def test_hodge_decomposition():
    m, loop = ring_mesh()
    assert m.complex.betti_numbers() == [1, 1, 0] == [len(m.harmonic_forms(k)) for k in range(3)]
    h, = m.harmonic_forms(1)
    assert h.is_closed() and h.is_coclosed()
    close(h.norm(), 1)
    close(h.laplacian().values, [0] * len(h.values))
    w = m.sample(DifferentialForm(lambda x, y: [-y/(x**2 + y**2), x/(x**2 + y**2) + x*y]))
    exact, coexact, harmonic = w.decompose()
    close((exact + coexact + harmonic).values, w.values)
    close([exact.inner(coexact), exact.inner(harmonic), coexact.inner(harmonic)], [0] * 3)
    assert exact.is_closed() and coexact.is_coclosed() and not w.is_closed()
    close(exact.integral(loop), 0)
    angle = m.sample(DifferentialForm(lambda x, y: [-y/(x**2 + y**2), x/(x**2 + y**2)]))
    close([angle.integral(loop), angle.decompose().harmonic.integral(loop)], [2 * pi()] * 2, 12)


# spaces.py

def test_spaces():
    for n in (2, 3, 4):
        for g, K in ((sphere(n, "R"), "1/R**2"), (hyperbolic_space(n, "R"), "-1/R**2"),
                     (hyperbolic_space(n, "R", model="ball"), "-1/R**2")):
            first, last = g.coordinates[0], g.coordinates[-1]
            assert g.sectional_curvature(first, last).text == K
            assert g.scalar_curvature()(*[Num("0.3")] * n, 2) == Num(n * (n - 1)) / (4 if K[0] == "1" else -4)
    assert flat_space(3).riemann().is_zero() and flat_space(1, time=True)(0, 0) == Matrix([[-1, 0], [0, 1]])
    assert len(sphere(3).killing_fields()) == 6 and len(hyperbolic_space(3).killing_fields()) == 6
    g = product_space(sphere(2, "R"), sphere(2, 3))
    assert g.names == ("theta", "phi", "theta2", "phi2", "R")
    assert g.sectional_curvature("theta", "theta2").text == "0"
    close(g.sectional_curvature("theta2", "phi2")(1, 1, 1, 1, 1), Num(1) / 9)
    for wrong in ((0,), (2, -1), (2, "theta")):
        raises(ValueError, sphere, *wrong)
    raises(ValueError, hyperbolic_space, 2, 1, "disk")


def test_distances_in_spaces():
    close(sphere().distance([0, 0], [pi()/2, 1]), pi() / 2)
    close(sphere(2, "R").distance([1, 0], [pi() - 1, pi()], constants={"R": 2}), 2 * pi())
    close(hyperbolic_space().distance([0, 1], [0, e()]), 1)
    close(hyperbolic_space(2, model="ball").distance([0, 0], ["0.5", 0]), ln(3))
    close(product_space(sphere(), flat_space(1)).distance([0, 0, 0], [pi()/2, 0, 1]), sqrt(pi()**2 / 4 + 1))
    # the formulas, against the paths that solve_bvp finds
    for g, p, q in ((sphere(3, 2), [1, 1, 0], [Num("1.3"), 2, 1]),
                    (hyperbolic_space(2, model="ball"), ["0.1", "0.2"], ["-0.3", "0.4"])):
        close(Metric(g.tensor()).distance(p, q), g.distance(p, q), 13)
    raises(ValueError, hyperbolic_space().distance, [0, 1], [0, -1])
    raises(ValueError, flat_space(1, time=True).distance, [0, 0], [1, 0])


if __name__ == "__main__":
    run(globals())
