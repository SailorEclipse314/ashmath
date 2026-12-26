"""Checks tensors, tensor fields, metrics and curvature against known answers.

Run: python tests/test_tensors.py [names of tests] [--python]
"""

import sys

from checks import close, raises, run

from ashmath import *

SPHERE = Metric(lambda theta, phi, R: [R**2, R**2 * sin(theta)**2])
POLAR = Metric(lambda r, phi: [1, r**2])
BLACK_HOLE = Metric(lambda t, r, theta, phi, M:
                    [-(1 - 2*M/r), 1/(1 - 2*M/r), r**2, r**2 * sin(theta)**2])


# tensor.py

def test_tensors():
    T = Tensor([[[1, 2], [3, 4]], [[5, 6], [7, 8]]])
    assert T.shape == (2, 2, 2) and T.rank == 3 and len(T) == 2
    assert T[1, 0, 1] == 6 and T[-1, -1, -1] == 8 and T[0] == Matrix([[1, 2], [3, 4]])
    assert str(T[1, 1]) == "Tensor([7, 8])"
    assert T + T == 2 * T and T - T == Tensor.zeros(2, 2, 2) and (T / 2)[0, 0, 0] == Num("0.5")
    assert T.transpose(2, 0, 1)[1, 0, 1] == T[0, 1, 1]
    assert T.T[0, 1, 1] == T[1, 1, 0]
    assert T.contract(0, 1) == Vector(1 + 7, 2 + 8)
    assert contract(Matrix([[1, 2], [3, 4]])) == 5
    assert Matrix(T[0]) == Matrix([[1, 2], [3, 4]]) and Vector(*T[0, 1]) == Vector(3, 4)
    A = Tensor([[1, 2], [4, 3]])
    assert A.symmetric() == Tensor([[1, 3], [3, 3]]) and A.antisymmetric() == Tensor([[0, -1], [1, 0]])
    assert T.symmetric(1, 2)[0] == Tensor([[1, "2.5"], ["2.5", 4]])
    assert T.antisymmetric() == Tensor.zeros(2, 2, 2)
    raises(ValueError, Tensor, [1, [2]])
    raises(ValueError, Tensor, [])
    raises(IndexError, lambda: T[2])
    raises(ValueError, lambda: T + A)
    raises(TypeError, lambda: T * A)
    raises(ValueError, T.contract, 1, 1)


def test_sums_of_products():
    A, B = Matrix([[1, 2], [3, 4]]), Matrix([[0, 1], [5, 2]])
    v, w = Vector(1, 2, 3), Vector(4, 5, 7)
    assert einsum("ij,jk->ik", A, B) == A * B
    assert einsum("ij,kj", A, B) == A * B.T
    assert einsum("ij,ij->", A, B) == 0 + 2 + 15 + 8
    assert einsum("ii->", A) == 5 and einsum("ii->i", A) == Vector(1, 4)
    assert einsum("i,j->ji", v, w) == tensor_product(w, v)
    e = levi_civita(3)
    assert e[0, 1, 2] == 1 and e[1, 0, 2] == -1 and e[0, 0, 1] == 0
    assert einsum("ijk,j,k->i", e, v, w) == cross(v, w)
    d = Matrix.identity(3)
    assert einsum("ijk,ilm->jklm", e, e) == \
        einsum("jl,km->jklm", d, d) - einsum("jm,kl->jklm", d, d)
    raises(ValueError, einsum, "ij,jk", A)
    raises(ValueError, einsum, "ij,j->i", A, v)
    raises(ValueError, einsum, "ij->ik", A)
    raises(ValueError, levi_civita, 0)


# fields.py

def test_fields():
    V = TensorField(lambda x, y: [x*y, x**2])
    T = TensorField(lambda x, y: [[x, 0], [y, x*y]], "ud")
    assert V.positions == "u" and T.shape == (2, 2)
    assert str(V) == "lambda x, y: Tensor([x*y, x**2])"
    assert V(2, 3) == Vector(6, 4) and T[1, 0](5, 7) == 7 and str(T["y", "y"]) == "lambda x, y: x*y"
    assert {i: f.text for i, f in T.nonzero().items()} == {(0, 0): "x", (1, 0): "y", (1, 1): "x*y"}
    assert einsum("ij,j->i", T, TensorField(lambda x, y: [1, x]))(2, 3) == Vector(2, 3 + 12)
    assert T.contract(0, 1)(2, 3) == 2 + 6
    assert (V + V) == 2 * V and (V - V).is_zero() and (V * (lambda x, y: 1 / x))(2, 3) == Vector(3, 2)
    W = tensor_product(V, V)
    assert W.positions == "uu" and W.antisymmetric().is_zero() and W.transpose(1, 0) == W
    assert TensorField(gradient(lambda x, y: x * y))(2, 3) == Vector(3, 2)      # from a VectorField
    raises(ValueError, W.contract, 0, 1)                                        # both are up
    raises(ValueError, T.symmetric)                                             # one up, one down
    raises(ValueError, lambda: V + TensorField(lambda x, y: [x, y], "d"))
    raises(TypeError, TensorField, lambda x, y: [[1, 0], [0, 1]])               # up or down?
    raises(ValueError, TensorField, lambda x, y: [x if x > 0 else y, 1])
    raises(IndexError, lambda: V["z"])


def test_lie_derivative():
    turn = TensorField(lambda x, y: [-y, x])
    assert lie_derivative(turn, lambda x, y: x**2 + y**2).text == "0"
    assert lie_derivative(turn, lambda x, y: x).text == "-y"
    assert lie_derivative(TensorField(lambda x, y: [1, 0]), TensorField(lambda x, y: [0, x]))(5, 6) == Vector(0, 1)
    assert lie_derivative(turn, Metric(lambda x, y: [1, 1])).is_zero()
    assert not lie_derivative(turn, Metric(lambda x, y: [1, 2])).is_zero()
    # the sphere can also turn around the x axis
    about_x = TensorField(lambda theta, phi: [sin(phi), cos(phi) * cot(theta)])
    assert lie_derivative(about_x, SPHERE).is_zero()


# metric.py

def test_metrics():
    assert str(POLAR) == "lambda r, phi: Matrix([[1, 0], [0, r**2]])"
    assert POLAR(2, 1) == Matrix([[1, 0], [0, 4]])
    assert SPHERE.coordinates == ("theta", "phi") and SPHERE.constants == ("R",)
    assert POLAR == Metric.from_map(lambda r, phi: [r*cos(phi), r*sin(phi)])
    assert SPHERE == Metric.from_map(lambda theta, phi, R: [
        R*sin(theta)*cos(phi), R*sin(theta)*sin(phi), R*cos(theta)], coordinates=2)
    assert SPHERE.det().text == "R**4*sin(theta)**2"
    assert SPHERE.volume_element().text == "R**2*abs(sin(theta))"
    assert Metric(lambda x, y: [2, 8]).volume_element().text == "4"
    assert einsum("ij,jk->ik", BLACK_HOLE, BLACK_HOLE.inverse()) == \
        TensorField(lambda t, r, theta, phi: Matrix.identity(4), "du")
    raises(ValueError, Metric, lambda x, y: [[1, x], [0, 1]])                  # not symmetric
    raises(ValueError, Metric, lambda x, y: [[1, 1], [1, 1]])                  # determinant 0
    raises(ValueError, Metric, lambda x: [1, x])
    raises(ValueError, Metric, lambda x, y: [1 if x > 0 else 2, 1])


def test_derivatives():
    G = SPHERE.christoffel()
    assert {i: f.text for i, f in G.nonzero().items()} == {
        (0, 1, 1): "-sin(theta)*cos(theta)",
        (1, 0, 1): "cos(theta)/sin(theta)", (1, 1, 0): "cos(theta)/sin(theta)"}
    for g in (POLAR, SPHERE, BLACK_HOLE):
        assert g.covariant_derivative(g).is_zero()
    # in polar coordinates, against the same in x and y
    assert POLAR.laplacian(lambda r, phi, n: r**n * cos(n * phi)).text == "0"
    assert POLAR.laplacian(lambda r, phi: r**2).text == "4"
    assert SPHERE.laplacian(lambda theta, phi: cos(theta)).text == "-2*cos(theta)/R**2"
    unit = TensorField(lambda r, phi: [cos(phi), -sin(phi) / r])                # points along x
    assert POLAR.covariant_derivative(unit).is_zero()
    assert POLAR.gradient(lambda r, phi: r * cos(phi)) == unit
    V = TensorField(lambda r, phi: [r**3, phi])
    assert POLAR.divergence(V)(2, 1) == 4 * 2**2 + 1
    # the order of two derivatives matters by the curvature
    W = TensorField(lambda theta, phi: [cos(phi), theta])
    twice = SPHERE.covariant_derivative(SPHERE.covariant_derivative(W))
    assert twice.transpose(0, 2, 1) - twice == einsum("ijkl,j->ikl", SPHERE.riemann(), W)
    raises(TypeError, SPHERE.covariant_derivative, G)
    raises(TypeError, SPHERE.laplacian, W)


def test_moving_indices():
    V = TensorField(lambda r, phi: [r, 1])
    down = POLAR.lower_index(V)
    assert down.positions == "d" and down(3, 0) == Vector(3, 9)
    assert POLAR.raise_index(down) == V
    raises(ValueError, POLAR.raise_index, V)
    raises(ValueError, POLAR.lower_index, V, 1)


def test_curved_surfaces():
    assert SPHERE.scalar_curvature().text == "2/R**2"
    assert SPHERE.lower_index(SPHERE.riemann())["theta", "phi", "theta", "phi"].text == "R**2*sin(theta)**2"
    assert SPHERE.einstein().is_zero()                                         # as in all 2D spaces
    torus = Metric.from_map(lambda u, v, R, r: [
        (R + r*cos(v)) * cos(u), (R + r*cos(v)) * sin(u), r * sin(v)], coordinates=2)
    assert torus.scalar_curvature().text == "2*cos(v)/(r*(R + r*cos(v)))"
    assert Metric(lambda x, y: [1/y**2, 1/y**2]).scalar_curvature().text == "-2"
    catenoid = Metric.from_map(lambda u, v: [cosh(v)*cos(u), cosh(v)*sin(u), v])
    assert catenoid.scalar_curvature().text == "-2/cosh(v)**4"
    tractrix = Metric.from_map(lambda u, v: [cos(u)/cosh(v), sin(u)/cosh(v), v - tanh(v)])
    assert tractrix.scalar_curvature().text == "-2"
    saddle = Metric.from_map(lambda x, y: [x, y, x*y])
    close(saddle.scalar_curvature()(1, 2), Num(-2) / 36)                        # -2/(1 + x^2 + y^2)^2
    upper_half = Metric.from_map(lambda x, y, R: [x, y, sqrt(R**2 - x**2 - y**2)], coordinates=2)
    assert upper_half.scalar_curvature().text == "2/R**2"


def test_flat_in_disguise():
    for g in (Metric.from_map(lambda u, v: [u*v, (u**2 - v**2)/2]),
              Metric.from_map(lambda u, v: [cosh(u)*cos(v), sinh(u)*sin(v)]),
              Metric.from_map(lambda u, v: [exp(u)*cos(2*v), exp(u)*sin(2*v)]),
              Metric.from_map(lambda x, y: [x + sin(x + y), y - cos(x)]),
              Metric.from_map(lambda x, y: [x*sqrt(y), y + ln(x)]),
              Metric(lambda t, x: [-x**2, 1]),
              Metric.from_map(lambda r, theta, phi: [
                  r*sin(theta)*cos(phi), r*sin(theta)*sin(phi), r*cos(theta)])):
        assert g.riemann().is_zero(), g


def test_black_holes():
    assert BLACK_HOLE.ricci().is_zero()
    assert BLACK_HOLE.kretschmann().text == "48*M**2/r**6"
    assert BLACK_HOLE.christoffel()["r", "t", "t"].text == "M*(r - 2*M)/r**3"
    assert BLACK_HOLE.weyl() == BLACK_HOLE.lower_index(BLACK_HOLE.riemann())
    s2 = lambda theta: sin(theta)**2
    rho = lambda r, theta, a: r**2 + a**2 * cos(theta)**2
    kerr = Metric(lambda t, r, theta, phi, M, a: [
        [2*M*r/rho(r, theta, a) - 1, 0, 0, -2*M*a*r*s2(theta)/rho(r, theta, a)],
        [0, rho(r, theta, a)/(r**2 - 2*M*r + a**2), 0, 0],
        [0, 0, rho(r, theta, a), 0],
        [-2*M*a*r*s2(theta)/rho(r, theta, a), 0, 0,
         (r**2 + a**2 + 2*M*r*a**2*s2(theta)/rho(r, theta, a)) * s2(theta)]])
    assert kerr.ricci().is_zero()                                               # it turns
    charged = Metric(lambda t, r, theta, phi, M, Q: [
        -(1 - 2*M/r + Q**2/r**2), 1/(1 - 2*M/r + Q**2/r**2), r**2, r**2 * s2(theta)])
    assert charged.scalar_curvature().text == "0" and not charged.ricci().is_zero()
    assert charged.ricci()["theta", "theta"].text == "Q**2/r**2"


def test_universes():
    H = Metric(lambda t, x, y, z, H: [-1] + [exp(2*H*t)] * 3)
    assert H.scalar_curvature().text == "12*H**2"
    assert H.einstein() == -3 * (H.tensor() * (lambda t, x, y, z, H: H**2))
    assert H.weyl().is_zero()
    # the Friedmann equation, with a(t) = t**n
    g = Metric(lambda t, r, theta, phi, k, n: [-1, t**(2*n)/(1 - k*r**2), t**(2*n)*r**2,
                                               t**(2*n)*r**2*sin(theta)**2])
    t, k, n = Num(2), Num(3), Num("0.4")
    close(g.einstein()["t", "t"](t, 1, 1, 1, k, n), 3 * (n**2 / t**2 + k / t**(2*n)))
    assert g.divergence(g.einstein()).is_zero()
    # any metric at all: this must be 0
    g = Metric(lambda x, y, z: [[3 + x**2, x*y, 0], [x*y, 2 + sin(z), z], [0, z, 5]])
    assert g.divergence(g.einstein()).is_zero() and g.weyl().is_zero()


def test_formulas_that_are_hard_to_simplify():
    # the values must be right however long the formula is
    g = Metric(lambda x, y: [[2 + sin(3*x), cos(2*x - y)], [cos(2*x - y), 5 + sin(y)/2 + cos(x)]])
    x, y = Num("0.7"), Num("1.1")
    a, b, c = lambda x: 2 + sin(3*x), lambda x, y: cos(2*x - y), lambda x, y: 5 + sin(y)/2 + cos(x)
    # the Brioschi formula for the Gaussian curvature
    d = lambda f, *by: partial(f, *by)(x, y)
    E, F, G = (lambda x, y: a(x)), b, c
    first = Matrix([[d(F, 0, 1) - d(E, 1, 1)/2 - d(G, 0, 0)/2, d(E, 0)/2, d(F, 0) - d(E, 1)/2],
                    [d(F, 1) - d(G, 0)/2, E(x, y), F(x, y)], [d(G, 1)/2, F(x, y), G(x, y)]])
    second = Matrix([[0, d(E, 1)/2, d(G, 0)/2], [d(E, 1)/2, E(x, y), F(x, y)], [d(G, 0)/2, F(x, y), G(x, y)]])
    K = (det(first) - det(second)) / (E(x, y) * G(x, y) - F(x, y)**2)**2
    close(g.scalar_curvature()(x, y), 2 * K, 40)


def test_paths():
    ball = Metric(lambda theta, phi: [1, sin(theta)**2])
    path = ball.geodesic([pi()/2, 0], [0, 1])                                   # the equator
    close(path(2), [pi()/2, 2], 14)
    # any other: compare with a great circle
    path = SPHERE.geodesic([1, 0], [0, 1], constants={"R": 5})
    theta, phi = path(2)
    speed = sin(1)
    close(cos(theta), cos(1) * cos(2 * speed), 13)
    close(sin(theta) * sin(phi), sin(2 * speed), 13)
    # around the parallel at angle 1 from the pole, a vector turns by 2*pi*cos(1)
    carried = ball.parallel_transport([1, 0], Vector(lambda t: 1, lambda t: t))(2 * pi())
    close(carried, [cos(2*pi()*cos(1)), -sin(2*pi()*cos(1)) / sin(1)], 13)
    raises(ValueError, SPHERE.geodesic, [1, 0], [0, 1])                         # R isn't given
    raises(ValueError, ball.geodesic, [1], [0, 1])


def test_paths_that_stop():
    # a straight line in polar coordinates, up to the circle with radius 5
    path = POLAR.geodesic([3, 0], [0, Num(1) / 3], stop=lambda r, phi: r - 5)
    close(path.end, 4, 13)
    close(path(path.end)[1], atan(Num(4) / 3), 13)
    path = SPHERE.geodesic([1, 0], [1, 0], {"R": 2}, stop=lambda theta, phi: theta - 2)
    close(path.end, 1, 13)


def test_lambertw_and_long_exponents():
    # x = w*exp(w) for w = lambertw(x), so this plane is flat in the coordinate x too
    flat = Metric(lambda x, y: [(exp(-lambertw(x)) / (1 + lambertw(x)))**2, 1])
    assert flat.scalar_curvature().text == "0"
    product = TensorField(lambda x: [lambertw(x) * exp(lambertw(x)) - x])
    assert product.is_zero()
    # 2/3 with 50 digits counts as 2/3
    g = Metric(lambda t, x: [-1, t**(Num(4) / 3)])
    close(g.scalar_curvature()(2, 0), 2 * (Num(2) / 3) * (Num(-1) / 3) / 4)


def test_sectional_curvature():
    assert SPHERE.sectional_curvature().text == "1/R**2"
    half = Metric(lambda x, y, z: [1/z**2] * 3)
    turn = TensorField(lambda x, y, z: [-y, x, z])
    assert half.sectional_curvature("x", "z").text == "-1"
    assert half.sectional_curvature([1, 2, 3], turn).text == "-1"
    # a sphere times a line: curved only along the sphere
    g = Metric(lambda theta, phi, z: [1, sin(theta)**2, 1])
    assert g.sectional_curvature("theta", "phi").text == "1" and g.sectional_curvature("theta", "z").text == "0"
    assert g.sectional_curvature([1, 0, 0], [0, 1, 1])(1, 0, 0) == sin(1)**2 / (sin(1)**2 + 1)
    # the sum over the planes through one direction is the Ricci curvature of it
    g = Metric(lambda x, y, z: [1 + x**2, 1 + z**2, 2 + x*y])
    total = g.sectional_curvature("x", "y")(1, 2, 3) + g.sectional_curvature("x", "z")(1, 2, 3)
    close(total, g.ricci()["x", "x"](1, 2, 3) / 2)
    raises(TypeError, g.sectional_curvature)
    raises(ValueError, g.sectional_curvature, "x", "x")
    raises(ValueError, g.sectional_curvature, "x", "w")


def test_distances():
    half = Metric(lambda x, y: [1/y**2, 1/y**2])
    close(half.distance([0, 1], [0, 2]), ln(2), 14)
    close(half.distance([0, 1], [3, 2]), acosh(1 + Num(3**2 + 1) / 4), 13)
    close(SPHERE.distance([1, 0], [2, 1], constants={"R": 3}),
          3 * acos(cos(1) * cos(2) + sin(1) * sin(2) * cos(1)), 13)
    assert half.distance([1, 1], [1, 1]) == 0
    path = half.geodesic_between([-1, 1], [1, 1])                               # on x^2 + y^2 = 2
    close(path(Num("0.5")), [0, sqrt(2)], 13)
    close(half.length(lambda t: Vector(t, 1), -1, 1), 2, 14)
    close(SPHERE.length(lambda t: Vector(1, t), 0, 2*pi(), constants=3), 6 * pi() * sin(1), 13)
    close(SPHERE.volume([0, 0], [pi(), 2*pi()], constants=3), 36 * pi(), 13)
    raises(ValueError, BLACK_HOLE.distance, [0, 8, 1, 0], [1, 9, 1, 0], 1)      # it has a time
    raises(ValueError, half.distance, [0, 1], [0])
    raises(TypeError, half.length, lambda t: t, 0, 1)


# killing.py

def test_killing_fields():
    for g, count in ((POLAR, 3), (SPHERE, 3), (BLACK_HOLE, 4), (Metric(lambda x, y: [1/y**2, 1/y**2]), 3),
                     (Metric(lambda t, x: [-x**2, 1]), 3), (Metric(lambda x, y: [1, exp(2*x)]), 3),
                     (Metric(lambda x, y, z: [1, 1, 1]), 6),
                     (Metric(lambda a, theta, phi: [1, sin(a)**2, sin(a)**2 * sin(theta)**2]), 6),
                     (Metric(lambda x, y: [1 + x**2, 1 + x**2 * y**4]), 0)):
        fields = g.killing_fields()
        assert len(fields) == count, (g, len(fields))
        assert all(g.is_killing(V) for V in fields)
    assert [str(V) for V in Metric(lambda x, y: [1, 1]).killing_fields()] == [
        "lambda x, y: Tensor([0, 1])", "lambda x, y: Tensor([1, 0])", "lambda x, y: Tensor([-y, x])"]
    assert not POLAR.is_killing(TensorField(lambda r, phi: [1, 0]))



# multilinear.py

A3, B3 = Matrix([[2, 1, 0], [1, 3, 4], [0, 1, 5]]), Matrix([[1, 2, 3], [0, 1, 4], [5, 6, 0]])


def test_tensors_as_maps():
    u, v = Vector(1, 2, 0), Vector(0, 1, 1)
    T = Tensor.from_map(cross, 3, 3)
    assert T == levi_civita(3) and T(None, u, v) == cross(u, v)
    assert levi_civita(3)(*A3.T) == det(A3) and T(None, None, v).shape == (3, 3)
    assert Tensor.from_map(lambda v: A3 * v, 3) == A3
    S = Tensor([[[1, 2], [3, 4], [5, 6]]])
    assert S.unfold(1) == Matrix([[1, 2], [3, 4], [5, 6]]) and S.unfold(0, 2) == Matrix([[1, 3, 5], [2, 4, 6]])
    raises(ValueError, Tensor.from_map, lambda u, v: u[0] * v[0] + 1, 3, 3)
    raises(ValueError, Tensor.from_map, lambda u, v: u[0] * u[0] * v[0], 3, 3)
    raises(TypeError, T, u, v)


def test_powers():
    for power in (exterior_power, symmetric_power):
        for k in (0, 1, 2, 3):
            assert power(A3 * B3, k) == power(A3, k) * power(B3, k)
        assert power(A3, 1) == A3 and power(A3, 0) == Matrix([[1]])
    assert exterior_power(A3, 3)[0, 0] == det(A3)
    assert exterior_power(Matrix([[1, 2, 3], [4, 5, 6]]), 2) == Matrix([[-3, -6, -3]])
    assert symmetric_power(Matrix([[1, 2], [3, 4]]), 2) == Matrix([[1, 2, 4], [6, 10, 16], [9, 12, 16]])
    values = [Num(2), Num(3), Num(5)]
    D = Matrix.diagonal(values)
    assert exterior_power(D, 2) == Matrix.diagonal([6, 10, 15])
    assert symmetric_power(D, 2) == Matrix.diagonal([4, 6, 10, 9, 15, 25])
    # det(1 + A) is the sum of the traces
    assert sum(exterior_power(A3, k).trace() for k in range(4)) == det(Matrix.identity(3) + A3)
    raises(ValueError, exterior_power, A3, 4)
    raises(ValueError, symmetric_power, A3, -1)


def test_wedge_of_vectors():
    u, v, w = Vector(1, 2, 0), Vector(0, 1, 1), Vector(2, 0, 5)
    assert wedge(u, v) == tensor_product(u, v) - tensor_product(v, u) == -wedge(v, u)
    assert wedge(wedge(u, v), w) == wedge(u, wedge(v, w)) == levi_civita(3) * det(Matrix([u, v, w]))
    dx, dy, dz = differentials("x, y, z")                       # the same as for forms
    assert wedge(Vector(1, 0, 0), Vector(0, 1, 0)) == (dx * dy)(0, 0, 0)
    assert wedge(*wedge_factors(wedge(u, v))) == wedge(u, v)
    a, b = Vector(sqrt(2), 1, 3, Num(1) / 3), Vector(1, sqrt(3), 0, 7)
    for x, y in zip(wedge(*wedge_factors(wedge(a, b))), wedge(a, b)):
        close(Vector(*x), Vector(*y))
    e = [Vector([1 if i == k else 0 for i in range(4)]) for k in range(4)]
    raises(ValueError, wedge_factors, wedge(e[0], e[1]) + wedge(e[2], e[3]))
    raises(ValueError, wedge_factors, Matrix([[1, 0], [0, 1]]))
    raises(ValueError, wedge, u, Vector(1, 2))
    raises(ValueError, wedge, u, Matrix.identity(3))


def test_symmetric_tensors():
    u, v = Vector(1, 2, 0), Vector(0, 1, 1)
    assert symmetric_product(u, v) == symmetric_product(v, u) and symmetric_product(u, u) == tensor_product(u, u)
    assert polarization(lambda x, y: x**2 + 3*x*y) == Tensor([[1, "1.5"], ["1.5", 0]])
    f = lambda x, y, z: x**3 - x*y*z / 7 + 2*y*z**2
    T = polarization(f)
    assert T.rank == 3 and all(T.transpose(*order) == T for order in ((1, 0, 2), (1, 2, 0)))
    close(T(Vector(2, 3, 5), Vector(2, 3, 5), Vector(2, 3, 5)), f(Num(2), 3, 5))
    close(T(u, v, v), polarization(lambda x, y, z: x*0 + f(x, y, z))(v, u, v))
    raises(ValueError, polarization, lambda x, y: x**2 + y)
    raises(ValueError, polarization, lambda x, y: x - x)


# ranks.py

W = Tensor([[[0, 1], [1, 0]], [[1, 0], [0, 0]]])
COMPLEX = Tensor([[[1, 0], [0, -1]], [[0, 1], [1, 0]]])            # products of complex numbers


def test_tucker():
    u, v, w = Vector(1, 2, 0), Vector(0, 1, 1), Vector(2, 0, 5)
    T = tensor_product(u, v, w) + 2 * tensor_product(v, w, u)
    assert multilinear_rank(T) == (2, 2, 2) and multilinear_rank(A3) == (3, 3)
    D = tucker(T)
    assert D.core.shape == (2, 2, 2) and D.error == 0
    for U in D.factors:
        close(U.T @ U, Matrix.identity(2))
    one = tucker(T, (1, 1, 1))
    assert one.core.shape == (1, 1, 1) and 0 < one.error
    close(sum(c * c for c in T._entries) - one.error**2, one.core[0, 0, 0]**2, 40)
    close([abs(tucker(A3).core[i, i]) for i in range(3)], svd(A3)[1], 40)            # for a matrix, the SVD
    raises(ValueError, tucker, T, (1, 1))
    raises(ValueError, tucker, Tensor.zeros(2, 2))


def test_cp_decomposition():
    u, v, w = Vector(1, 2, 0), Vector(0, 1, 1), Vector(2, 0, 5)
    T = tensor_product(u, v, w) + 2 * tensor_product(v, w, u) - tensor_product(w, u, v)
    D = cp_decomposition(T)
    assert len(D) == 3 and D.error == 0
    # with 3 terms there is only one way, so the first vectors are along u, v and w
    assert all(any(rank([a, b]) == 1 for a, _, _ in D) for b in (u, v, w))
    assert len(cp_decomposition(A3)) == 3 and len(cp_decomposition(Tensor.zeros(2, 2, 2))) == 0
    four = tensor_product(u, v, w, u) + tensor_product(v, u, u, w)
    assert len(cp_decomposition(four)) == 2 == tensor_rank(four)
    # the closest matrix of rank 1 leaves out the smaller singular values
    s = svd(A3)[1]
    close(cp_decomposition(A3, 1, approximate=True).error, sqrt(s[1]**2 + s[2]**2), 7)
    raises(ValueError, cp_decomposition, COMPLEX, 2, tries=2)
    D = cp_decomposition(COMPLEX, 2, allow_complex=True)
    assert D.error == 0 and len(D) == 2


def test_tensor_rank():
    u, v, w = Vector(1, 2, 0), Vector(0, 1, 1), Vector(2, 0, 5)
    assert tensor_rank(tensor_product(u, v, w)) == 1 and tensor_rank(A3) == 3 and tensor_rank(Tensor.zeros(2, 3)) == 0
    assert tensor_rank(W) == 3 and hyperdeterminant(W) == 0
    assert tensor_rank(COMPLEX) == 3 and hyperdeterminant(COMPLEX) == -4
    assert tensor_rank(COMPLEX, allow_complex=True) == 2
    split = Tensor([[[1, 0], [0, 1]], [[0, 1], [1, 0]]])              # (a + b)(c + d), (a - b)(c - d)
    assert tensor_rank(split) == 2 and hyperdeterminant(split) == 4
    raises(ValueError, hyperdeterminant, A3)
    if "--python" not in sys.argv:                                    # slower without C++
        assert tensor_rank_bounds(levi_civita(3), tries=3) == (4, 5)
        raises(ValueError, tensor_rank, levi_civita(3), tries=1)


def test_strassen():
    """Two 2 x 2 matrices can be multiplied with 7 products instead of 8."""
    if "--python" in sys.argv:
        return
    T = Tensor.from_map(lambda a, b: Matrix([a[:2], a[2:]]) * Matrix([b[:2], b[2:]]), 4, 4)
    T = Tensor([row for part in T for row in part])
    D = cp_decomposition(T, 7)
    assert len(D) == 7 and D.error == 0


if __name__ == "__main__":
    run(globals())
