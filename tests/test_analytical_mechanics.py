"""Lagrangian and Hamiltonian mechanics, central forces and rigid bodies, against exact answers and
against numbers from scipy's solve_ivp.

Run: python tests/test_analytical_mechanics.py [names of tests] [--python]
"""

from checks import close, raises, run

from ashmath import *
from ashmath.variations.euler_lagrange import _tidy

D = derivative
x, y, r, phi, a, b, theta = (UnknownFunction(name, "t") for name in ("x", "y", "r", "phi", "a", "b", "theta"))
mu = UnknownFunction("mu", "t")
G = Num("9.81")


def same(f, g):
    """Are these two formulas equal?"""
    f, g = formula(f), formula(g)
    assert list(f.vars) == list(g.vars), f"{f} and {g}"
    left = _tidy(f.tree - g.tree, len(f.vars))
    assert left.op == "c" and not left.args[0], f"{f} is not {g}"


def shows(thing, text):
    assert repr(thing) == text, repr(thing)


def pendulum(t, m, l, g):
    return m * l**2 * D(theta)(t)**2 / 2 + m * g * l * cos(theta(t))


def planet(t, m, k):
    return m * (D(r)(t)**2 + r(t)**2 * D(phi)(t)**2) / 2 + k / r(t)


def double(t, g):
    return D(a)(t)**2 + D(b)(t)**2 / 2 + D(a)(t) * D(b)(t) * cos(a(t) - b(t)) + 2*g*cos(a(t)) + g*cos(b(t))


def field(t, m, B):
    """A charge in a magnetic field."""
    return m * (D(x)(t)**2 + D(y)(t)**2) / 2 + B * (x(t) * D(y)(t) - y(t) * D(x)(t)) / 2


# lagrangian.py

def test_equations_of_motion():
    p = Lagrangian(pendulum)
    same(p.equations(), euler_lagrange(pendulum))
    same(p.accelerations()["theta"], lambda t, m, l, g: -g * sin(theta(t)) / l)
    found = Lagrangian(planet).accelerations()
    same(found["r"], lambda t, m, k: r(t) * D(phi)(t)**2 - k / (m * r(t)**2))
    same(found["phi"], lambda t, m, k: -2 * D(r)(t) * D(phi)(t) / r(t))
    found = Lagrangian(field).accelerations()
    same(found["x"], lambda t, m, B: B * D(y)(t) / m)
    same(found["y"], lambda t, m, B: -B * D(x)(t) / m)
    fast = Lagrangian(lambda t, m, c: -m * c**2 * sqrt(1 - D(x)(t)**2 / c**2) - m * x(t))       # relativity
    same(fast.accelerations()["x"], lambda t, m, c: -(1 - D(x)(t)**2 / c**2) * sqrt(1 - D(x)(t)**2 / c**2))
    same(fast.energy(), lambda t, m, c: m * c**2 / sqrt(1 - D(x)(t)**2 / c**2) + m * x(t))


def test_double_pendulum_formula():
    """The accelerations must solve the equations, which are linear in them."""
    system = Lagrangian(double)
    A, B = (system.accelerations()[name] for name in "ab")
    values = dict(a=lambda t: t**2, b=lambda t: 1 - 3 * t)
    t, g = Num("0.7"), Num(2)
    A, B = A.replace(**values)(t, g), B.replace(**values)(t, g)
    u, v, p, q = t**2, 1 - 3 * t, 2 * t, Num(-3)
    close(2 * A + B * cos(u - v), -q**2 * sin(u - v) - 2 * g * sin(u))
    close(A * cos(u - v) + B, p**2 * sin(u - v) - g * sin(v))


def test_momenta_and_energy():
    p = Lagrangian(planet)
    same(p.momenta()["phi"], lambda t, m, k: m * r(t)**2 * D(phi)(t))
    same(p.energy(), lambda t, m, k: m * (D(r)(t)**2 + r(t)**2 * D(phi)(t)**2) / 2 - k / r(t))
    assert p.cyclic() == ["phi"] and p.names == ["r", "phi"] and p.constants == ["m", "k"]
    assert len(p.conserved()) == 2
    assert Lagrangian(field).cyclic() == []
    same(p.mass_matrix()[1][1], lambda t, m, k: m * r(t)**2)
    same(p.reduced("phi").accelerations()["r"],
         lambda t, m, k, p_phi: p_phi**2 / (m**2 * r(t)**3) - k / (m * r(t)**2))
    raises(ValueError, p.reduced, "r")
    raises(ValueError, p.reduced, "z")


def test_from_positions():
    shaken = Lagrangian.from_positions([("m", lambda t, l, A, w: [l*sin(a(t)), A*cos(w*t) - l*cos(a(t))])],
                                       V=lambda t, m, g, l, A, w: m*g*(A*cos(w*t) - l*cos(a(t))))
    same(shaken.accelerations()["a"],
         lambda t, l, A, w, m, g: sin(a(t)) * (A * w**2 * cos(w * t) - g) / l)
    two = Lagrangian.from_positions([(1, lambda t: [sin(a(t)), -cos(a(t))]),
                                     (1, lambda t: [sin(a(t)) + sin(b(t)), -cos(a(t)) - cos(b(t))])],
                                    V=lambda t, g: -2*g*cos(a(t)) - g*cos(b(t)))
    same(two.L, double)
    raises(ValueError, Lagrangian.from_positions, [])
    raises(TypeError, Lagrangian.from_positions, [(1, 2)])


def test_constraints():
    rod = Lagrangian(lambda t, m, g: m * (D(x)(t)**2 + D(y)(t)**2) / 2 - m * g * y(t),
                     zero=lambda t: x(t)**2 + y(t)**2 - 1)
    assert list(rod.equations()) == ["x", "y", "mu"]
    values = {"m": 2, "g": G}
    motion = rod.solve([1, 0], constants=values)
    angle = Lagrangian(lambda t: D(theta)(t)**2 / 2 + G * cos(theta(t))).solve(pi() / 2)
    close(motion(1), [sin(angle(1)), -cos(angle(1))], 14)
    speed = angle["theta'"](1)
    close(motion.value(lambda t: 2 * mu(t))(1), -2 * (speed**2 + G * cos(angle(1))), 13)       # the rod pulls
    raises(ValueError, rod.solve, [1, 1], 0, values)
    raises(ValueError, rod.solve, [1, 0], [1, 0], values)
    raises(ValueError, rod.hamiltonian)
    raises(ValueError, rod.conserved)


def test_rolling():
    disk = Lagrangian(lambda t, m, R, g, s: m*D(x)(t)**2/2 + m*R**2*D(theta)(t)**2/4 + m*g*s*x(t),
                      rolling=lambda t, R: D(x)(t) - R*D(theta)(t))
    same(disk.accelerations()["x"], lambda t, m, R, g, s: 2 * g * s / 3)
    same(disk.multipliers()["mu"], lambda t, m, R, g, s: -m * g * s / 3)
    ends = disk.solve([0, 0], 0, {"m": 1, "R": "10 cm", "g": "9.81 m/s^2", "s": 0.5})(2)
    close(ends, [Num("6.54"), Num("65.4")], 13)
    raises(ValueError, Lagrangian, pendulum, rolling=lambda t: theta(t))


def test_friction_and_forces():
    spring = Lagrangian(lambda t, k, c: D(x)(t)**2/2 - k*x(t)**2/2, friction=lambda t, c: c*D(x)(t)**2/2,
                        forces={"x": lambda t: cos(t)})
    motion = spring.solve(1, 0, {"k": 1, "c": 2})           # x'' + 2 x' + x = cos(t), so x = exp(-t)*(1 + t/2) + sin(t)/2
    close(motion(3), exp(-3) * (1 + Num(3) / 2) + sin(3) / 2, 14)
    raises(ValueError, Lagrangian, pendulum, forces={"z": lambda t: t})
    raises(TypeError, Lagrangian, pendulum, forces=3)


def test_motions():
    close(Lagrangian(pendulum).solve("90 deg", constants={"m": 1, "l": 2, "g": G})(1), Num("-0.49918778479"), 11)
    motion = Lagrangian(double).solve({"a": pi() / 2, "b": 0}, constants={"g": G})
    close(motion(2), [Num("0.82972122"), Num("-1.21300219")], 8)
    close(motion.energy(2), -G, 13)
    assert motion.names == ["a", "b", "a'", "b'"]
    close(motion["a"](2), motion(2)[0])
    close(motion.value(lambda t: D(a, 2)(t))(0), -2 * G / 2, 13)
    raises(KeyError, motion.__getitem__, "c")
    raises(ValueError, Lagrangian(double).solve, [1, 2])
    raises(ValueError, Lagrangian(double).solve, [1], 0, {"g": 1})
    raises(ValueError, Lagrangian(double).solve, [1, 2], 0, {"g": 1, "h": 2})
    raises(TypeError, Lagrangian(double).solve, [1, 2], 0, 3)
    # A kilogram on a spring, with units
    spring = Lagrangian(lambda t, m, k: m*D(x)(t)**2/2 - k*x(t)**2/2)
    close(spring.solve("10 cm", constants={"m": "250 g", "k": "4 N/m"})(1), cos(4) / 10, 14)


def test_small_oscillations():
    values = Lagrangian(double).small_oscillations(constants={"g": 1})
    close([w for w, _ in values], [sqrt(2 - sqrt(2)), sqrt(2 + sqrt(2))], 40)
    close(values[0][1], [1 / sqrt(2), 1], 40)
    close(values[1][1], [-1 / sqrt(2), 1], 40)
    up = Lagrangian(pendulum).small_oscillations(pi(), {"m": 1, "l": 1, "g": 4})
    close(up[0][0], Num("2i"), 40)
    free = Lagrangian(lambda t: (D(x)(t)**2 + D(y)(t)**2 - (x(t) - y(t))**2) / 2).small_oscillations()
    close([w for w, _ in free], [0, sqrt(2)], 40)
    raises(ValueError, Lagrangian(pendulum).small_oscillations, 1, {"m": 1, "l": 1, "g": 4})
    raises(ValueError, Lagrangian(field).small_oscillations, 0, {"m": 1, "B": 4})


def test_wrong_lagrangians():
    raises(ValueError, Lagrangian, lambda t: t)
    raises(TypeError, Lagrangian, 3)
    raises(ValueError, Lagrangian(lambda t: D(x)(t) * y(t)).accelerations)
    u = UnknownFunction("u", "x, t")
    raises(ValueError, Lagrangian, lambda x, t: partial(u, "t")(x, t)**2)
    raises(ValueError, Lagrangian(lambda t: D(x)(t)**4).hamiltonian)


# hamiltonian.py

def test_to_and_from():
    H = Lagrangian(planet).hamiltonian()
    assert H.coordinates == ["r", "phi"] and H.momenta == ["p_r", "p_phi"]
    same(H.H, lambda r, phi, p_r, p_phi, m, k: p_r**2 / (2*m) + p_phi**2 / (2*m*r**2) - k / r)
    for L in (planet, pendulum, field, double):
        same(Lagrangian(L).hamiltonian().lagrangian().L, L)
    timed = Lagrangian(lambda t, w: D(x)(t)**2 / 2 - x(t) * cos(w * t)).hamiltonian()
    same(timed.H, lambda x, p_x, t, w: p_x**2 / 2 + x * cos(w * t))
    same(timed.lagrangian().L, lambda t, w: D(x)(t)**2 / 2 - x(t) * cos(w * t))
    V = UnknownFunction("V", "x")
    any_V = Lagrangian(lambda t, m: m * D(x)(t)**2 / 2 - V(x(t))).hamiltonian()
    same(any_V.equations()["p_x"], lambda x, p_x, m: -D(V)(x))


def test_brackets():
    f, g, h = (lambda q, p: q**2 * p), (lambda q, p: sin(q) + p**3), (lambda q, p: exp(q * p))
    same(poisson_bracket(f, g), lambda q, p: 2*q*p * 3*p**2 - q**2 * cos(q))
    total = [poisson_bracket(u, poisson_bracket(v, w)) for u, v, w in ((f, g, h), (g, h, f), (h, f, g))]
    same(lambda q, p: total[0](q, p) + total[1](q, p) + total[2](q, p), lambda q, p: 0)       # Jacobi's identity
    same(poisson_bracket(lambda a, b: a, lambda a, b: b**2, pairs="a b"), lambda a, b: 2 * b)
    raises(ValueError, poisson_bracket, lambda a, b: a, lambda a, b: b)
    raises(ValueError, poisson_bracket, lambda a, b: a, lambda a, b: b, "a c")
    raises(ValueError, poisson_bracket, lambda a, b: a, lambda a, b: b, "a a")


def test_conserved():
    kepler = Hamiltonian(lambda x, y, z, px, py, pz: (px**2 + py**2 + pz**2) / 2 - 1 / sqrt(x**2 + y**2 + z**2))
    assert kepler.is_conserved(lambda x, y, px, py: x*py - y*px)
    assert kepler.is_conserved(lambda x, y, z, px, py, pz: py*(x*py - y*px) - pz*(z*px - x*pz) - x/sqrt(x**2 + y**2 + z**2))
    assert not kepler.is_conserved(lambda px: px)
    falling = Hamiltonian(lambda x, p, t: p**2 / 2 + x * t, pairs="x p")
    assert falling.is_conserved(lambda p, t: p + t**2 / 2) and not falling.is_conserved(falling.H)
    raises(ValueError, kepler.rate, lambda w: w)


def test_canonical():
    assert is_canonical(q=lambda Q, P: -P, p=lambda Q, P: Q)
    assert not is_canonical(q=lambda Q, P: P, p=lambda Q, P: Q)
    turn = dict(x=lambda r, a, p_r, p_a: r*cos(a), y=lambda r, a, p_r, p_a: r*sin(a),
                px=lambda r, a, p_r, p_a: p_r*cos(a) - p_a*sin(a)/r, py=lambda r, a, p_r, p_a: p_r*sin(a) + p_a*cos(a)/r)
    assert is_canonical(**turn)
    free = Hamiltonian(lambda x, y, px, py: (px**2 + py**2) / 2).changed(**turn)
    same(free.H, lambda r, a, p_r, p_a: p_r**2 / 2 + p_a**2 / (2 * r**2))
    spring = Hamiltonian(lambda q, p, w: p**2 / 2 + w**2 * q**2 / 2)
    raises(ValueError, spring.changed, q=lambda Q, P: 2 * Q, p=lambda Q, P: P)
    raises(ValueError, spring.changed, q=lambda Q, P: Q)


def test_hamilton_jacobi():
    fall = Hamiltonian(lambda x, p_x, m, g: p_x**2 / (2 * m) + m * g * x).hamilton_jacobi()
    E = Num(3)
    answer = formula(lambda x, t: fall(x, t, 1, 1)).replace(S=lambda x, t: -(2 * (E - x))**Num("1.5") / 3 - E * t)
    close(answer(Num("0.5"), 2), 0)


def test_hamiltonian_motions():
    star = Hamiltonian(lambda x, y, px, py: (px**2 + py**2 + x**2 + y**2) / 2 + x**2 * y - y**3 / 3)
    motion = star.solve([0, "0.1"], {"px": "0.3", "py": 0})
    close(motion(10), [Num("-0.06382113"), Num("-0.13044303")], 8)
    close(motion.energy(10), motion.energy(0), 14)
    assert motion.names == ["x", "y", "px", "py"]
    pushed = Hamiltonian(lambda q, p, t: p**2 / 2 - q * t)
    close(pushed.solve(0, 0)(2), Num(8) / 6, 14)


def test_action_and_period():
    swing = Hamiltonian(lambda q, p, m, l, g: p**2 / (2*m*l**2) - m*g*l*cos(q))
    values = {"m": 1, "l": 1, "g": 1}
    for top in (Num("0.1"), Num(1), Num(3)):
        close(swing.period(-cos(top), values), 4 * ellipk(sin(top / 2)**2), 14)
    spring = Hamiltonian(lambda q, p, w: p**2 / 2 + w**2 * (q - 5)**2 / 2)
    close(spring.period(2, {"w": 3}, inside=5), 2 * pi() / 3, 14)
    close(spring.action(2, {"w": 3}, inside=5, precision=25), Num(2) / 3, 24)
    quartic = Hamiltonian(lambda q, p: p**2 / 2 + q**4)
    h = Num("0.0001")
    slope = (quartic.action(1 + h, precision=25) - quartic.action(1 - h, precision=25)) / (2 * h)
    close(2 * pi() * slope, quartic.period(1), 7)                     # the period is 2 pi dJ/dE
    raises(ArithmeticError, Hamiltonian(lambda q, p: p**2 / 2).period, 1)
    raises(ValueError, Hamiltonian(lambda q, p: p**2 / 2 + q**2).period, -1)
    raises(ValueError, Hamiltonian(lambda q, p: p**4 + q**2).period, 1)


# central_force.py

def test_bound_orbits():
    gravity = CentralForce(lambda r: -2 / r, mass=3)              # a = -k/2E, e**2 = 1 + 2*E*L**2/(m*k**2)
    E, L = Num("-0.5"), Num(2)
    size, e = Num(2), sqrt(1 + 2 * E * L**2 / 12)
    close(gravity.turning_points(E, L), [size * (1 - e), size * (1 + e)], 14)
    close(gravity.radial_period(E, L), 2 * pi() * sqrt(size**3 * 3 / 2), 13)
    close(gravity.apsidal_angle(E, L), pi(), 14)
    close(gravity.circular_orbit(L), L**2 / 6, 14)
    # An extra 1/r**2 only turns the ellipse: the angle is pi/sqrt(1 + 2*m*c/L**2)
    turning = CentralForce(lambda r: -1 / r + Num("0.1") / r**2)
    close(turning.apsidal_angle("-0.3", 1), pi() / sqrt(Num("1.2")), 14)
    close(CentralForce(lambda r: r**2 / 2).radial_period(3, 1), pi(), 14)
    close(CentralForce(ln).apsidal_angle(Num("0.50001"), 1), pi() / sqrt(2), 5)      # nearly round
    assert len(gravity.turning_points(1, 1)) == 1
    raises(ArithmeticError, gravity.radial_period, 1, 1)
    raises(ValueError, gravity.turning_points, -100, 5)
    raises(ArithmeticError, CentralForce(lambda r: -1 / r**3).turning_points, -1, Num("0.1"))
    raises(ValueError, CentralForce, ln, 0)
    raises(TypeError, CentralForce, 3)


def test_scattering():
    for k in (1, -1):
        for E, b in ((1, "0.3"), (2, 1), ("0.1", 4)):
            E, b = Num(E), Num(b)
            angle = CentralForce(lambda r: k / r).scattering_angle(E, b)
            close(angle, 2 * atan(k / (2 * E * b)), 14)
    close(CentralForce(lambda r: 1 / r**2).scattering_angle(2, 1), pi() * (1 - 1 / sqrt(Num("1.5"))), 14)
    assert CentralForce(lambda r: 1 / r).scattering_angle(1, 0) == Num("3.14159265358979")
    ball = CentralForce(lambda r: 1 / r).cross_section(2, "0.4")
    angle = 2 * atan(1 / (4 * Num("0.4")))
    close(ball, 1 / (64 * sin(angle / 2)**4), 5)
    raises(ValueError, CentralForce(lambda r: 1 / r).scattering_angle, -1, 1)
    raises(ArithmeticError, CentralForce(lambda r: -1 / r**3).scattering_angle, 1, Num("0.1"))


# rigid_body.py

def test_euler_angles():
    for order in ("zxz", "zyz", "xyx", "xzx", "yxy", "yzy", "zyx", "xyz", "xzy", "yxz", "yzx", "zxy"):
        for angles in ((1, "0.5", 2), ("-2.5", 1, "-0.3")):
            R = rotation_from_euler(*angles, order=order)
            close(R @ R.T, Matrix.identity(3))
            close(det(R), 1)
            close(euler_angles(R, order), [Num(v) for v in angles], 40)
        for flat in (0, pi() / 2, -pi() / 2, pi()):              # where two axes fall together
            R = rotation_from_euler(1, flat, "0.5", order=order)
            close(rotation_from_euler(*euler_angles(R, order), order=order), R, 20)
    z = rotation_quaternion([0, 0, 1], 1).rotation_matrix()
    close(rotation_from_euler(1, 0, 0), z)
    close(rotation_from_euler("0.4", "0.5", "0.6", "zyx"),
          (rotation_quaternion([0, 0, 1], "0.4") * rotation_quaternion([0, 1, 0], "0.5")
           * rotation_quaternion([1, 0, 0], "0.6")).rotation_matrix())
    raises(ValueError, rotation_from_euler, 1, 2, 3, "zzx")
    raises(ValueError, euler_angles, Matrix([[1, 0, 0], [0, 1, 0], [0, 0, -1]]))
    raises(ValueError, euler_angles, Matrix([[1, 0, 0], [0, 1, 0], [0, 0, 2]]))


def test_shapes():
    """The moments of inertia against integrals over the shapes, with mass 1."""
    def moments(inside, volume):
        """inside(f) is the integral of f(x, y, z) over the shape."""
        squares = [inside(f) / volume for f in (lambda x, y, z: x*x, lambda x, y, z: y*y, lambda x, y, z: z*z)]
        return [sum(squares) - s for s in squares]

    def round_shape(radius, low, high):
        def inside(f):                                        # x**2 and y**2 have the average rho**2/2
            return integral(low, high, lambda z: pi() * radius(z)**2 * (f(0, 0, z) if f(1, 0, 0) == 0 and f(0, 1, 0) == 0
                                                                       else radius(z)**2 / 4))
        return inside
    R, h = Num(2), Num(3)
    ball = round_shape(lambda z: sqrt(4 - z * z), -2, 2)
    close([RigidBody.ball(1, R).moment(k) for k in "xyz"], moments(ball, 4 * pi() * 8 / 3), 13)
    rod = round_shape(lambda z: R, -h / 2, h / 2)
    close([RigidBody.cylinder(1, R, h).moment(k) for k in "xyz"], moments(rod, 12 * pi()), 13)
    cone = round_shape(lambda z: R * (h * 3 / 4 - z) / h, -h / 4, h * 3 / 4)        # around its center of mass
    close([RigidBody.cone(1, R, h).moment(k) for k in "xyz"], moments(cone, 4 * pi()), 13)
    corners = [(1, (i, 2 * j, 3 * k)) for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)]
    cube = RigidBody.of_points(corners)
    close([cube.moment(k) for k in "xyz"], [8 * 13, 8 * 10, 8 * 5])
    # a torus: the integral of rho**3 * height over the ring
    ring = integral(-1, 1, lambda s: (3 + s)**3 * 2 * sqrt(1 - s*s) * 2 * pi()) / (2 * pi()**2 * 3)
    close(RigidBody.torus(1, 3, 1).moment("z"), ring, 13)
    assert RigidBody.shell(3, 2).moment("x") == 8


def test_inertia():
    bent = RigidBody.of_points([(1, (1, 0, 0)), (2, (0, 1, 1)), (3, (-1, 2, 0))])
    axes = bent.principal_axes()
    for moment, axis in axes:
        close(bent.inertia @ axis, axis * moment, 40)
        close(abs(axis), 1)
    close(axes[0][1].dot(axes[1][1]), 0, 40)
    close(sum(m for m, _ in axes), bent.inertia.trace(), 40)
    direct = sum(m * abs(Vector(p).cross(Vector(0, 0, 1)))**2 for m, p in [(1, (1, 0, 0)), (2, (0, 1, 1)), (3, (-1, 2, 0))])
    close(bent.moment("z", through=(0, 0, 5)), direct)
    close(RigidBody.box(12, 1, 2, 3).kinetic_energy([1, 0, 0]), Num("6.5"))
    raises(ValueError, RigidBody, [1, 1, 5])
    raises(ValueError, RigidBody, [[1, 2, 0], [0, 1, 0], [0, 0, 1]])
    raises(ValueError, RigidBody.ball, -1, 2)
    raises(ValueError, RigidBody.of_points, [])
    raises(ValueError, bent.is_stable, "x")


def test_spinning():
    flip = RigidBody([1, 2, 3]).spin([0, 1, "0.001"])
    close(flip.omega(14)[1], Num("-0.3258389670"), 10)
    skew = RigidBody([[3, 1, 0], [1, 4, "0.5"], [0, "0.5", 5]])
    motion = skew.spin([1, 2, "-0.5"])
    close(motion.energy(4), motion.energy(0), 14)
    close(motion.angular_momentum(4), motion.angular_momentum(0), 14)
    R = motion.rotation(4)
    close(R @ R.T, Matrix.identity(3), 13)
    # R' = R [omega]x: the slope of the rotation gives omega back
    h = Num("0.0001")
    slope = (motion.rotation(4 + h) - motion.rotation(4 - h)) / (2 * h)
    turning = (R.T @ slope).entries
    close([turning[2][1], turning[0][2], turning[1][0]], motion.omega(4), 6)
    pushed = RigidBody([2, 2, 4]).spin([0, 0, 0], torque=lambda t, x, y, z: [0, 0, 8 * t])
    close(pushed.omega(3), [0, 0, 9], 14)
    close(pushed.rotation(1), rotation_from_euler(Num(1) / 3, 0, 0), 14)
    raises(ValueError, RigidBody.rod(1, 1).spin, [1, 0, 0])


# analytical.py

def test_equations_from_books():
    def about(name, text, **letters):
        close(physics_equation(name)(**letters) / Quantity(text), 1, 2)
    about("foucault pendulum", "31.8 h", T_day="86164 s", phi="48.85 deg")           # Paris
    about("coriolis deflection", "2.2 cm", Omega="7.292e-5 rad/s", t="4.515 s", phi="0 deg")     # from 100 m
    bend = physics_equation("coulomb scattering")(K=1, E=1, theta="90 deg")
    close(bend.value, Num("0.5"), 40)
    slow, fast = physics_equation("steady precession").solve(
        "Omega", I_3=1, omega_3=100, I_1=2, theta="60 deg", m=1, h=1, g=10)
    for value in (slow.value, fast.value):
        close(100 * value - value**2, 10, 40)


if __name__ == "__main__":
    run(globals())
