"""Checks electromagnetic fields by putting them into Maxwell's equations, and against formulas that
are worked out another way.

Run: python tests/test_electromagnetism.py [names of tests] [--python]
"""

from checks import close, raises, run

from ashmath import *

N = Medium.natural()
HERE = [["0.4", "-0.7", "1.1", "0.3"], [2, 1, "-0.5", "-1.7"]]


# electromagnetism.py

def test_making():
    f = ElectromagneticField(lambda x, y, z: [x, y, z], [0, 0, 1], N)
    assert f.E(1, 2, 3, 9) == Vector(1, 2, 3) and f.B(1, 2, 3, 9) == Vector(0, 0, 1)
    g = ElectromagneticField(VectorField(lambda a, b, c: b, 0, lambda a, b, c: a), 0, N)
    assert repr(g.E) == "lambda a, b, c, t: Vector(b, 0, a)"
    E, B = ElectromagneticField([3, 4, 0], [0, 0, 2]).at(["1 cm", 0, 0], "1 ns")
    assert abs(E) == Quantity("5 V/m") and abs(B) == Quantity("2 T")
    h = 2 * f - g
    assert h.E(1, 2, 3, 0) == Vector(0, 4, 5) and h.B(1, 2, 3, 0) == Vector(0, 0, 2)
    for bad in (lambda: ElectromagneticField([1, 2]), lambda: ElectromagneticField(lambda x: x),
                lambda: f + ElectromagneticField([0, 0, 0]), lambda: Medium(0), lambda: Medium(1, 1, -1)):
        raises(ValueError, bad)
    for bad in (lambda: ElectromagneticField(3), lambda: ElectromagneticField(0, 0, "glass"),
                lambda: ElectromagneticField(lambda x, y, z: x).E(1, 2, 3, 4)):
        raises(TypeError, bad)


def test_potentials_always_obey_two_laws():
    V, A = UnknownFunction("V", "x, y, z, t"), [UnknownFunction(n, "x, y, z, t") for n in ("P", "Q", "R")]
    f = ElectromagneticField.from_potentials(V, lambda x, y, z, t: Vector([a(x, y, z, t) for a in A]), N)
    left = f.maxwell()
    assert repr(left["no poles"]) == "lambda x, y, z, t: 0"
    assert repr(left["faraday"]) == "lambda x, y, z, t: Vector(0, 0, 0)"


def test_which_fields_obey():
    wave = lambda k, w: ElectromagneticField(lambda x, y, z, t: Vector(0, cos(k*x - w*t), 0),
                                             lambda x, y, z, t: Vector(0, 0, k/w * cos(k*x - w*t)), N)
    assert wave(3, 3).obeys_maxwell() and not wave(3, 4).obeys_maxwell()
    glass = Medium("2.25")
    inside = plane_wave([1, 2, 2], [2, -1, 0], frequency="5e14 Hz", medium=glass)
    assert inside.obeys_maxwell()
    assert not ElectromagneticField(inside.E, inside.B).obeys_maxwell()
    # a wire with a current everywhere, and a field that grows with time
    assert ElectromagneticField(0, lambda x, y, z: Vector(-y, x, 0), N).obeys_maxwell(current=[0, 0, 2])
    grows = ElectromagneticField(lambda x, y, z, t: Vector(0, 0, t), 0, N)
    assert grows.obeys_maxwell(current=[0, 0, -1]) and not grows.obeys_maxwell()
    # in a metal, with the current of the conductivity
    copper = Medium(conductivity="6e7 S/m")
    k, w = copper.wave_number("1 MHz"), 2 * pi() * 10**6
    E = lambda x, y, z, t: Vector(exp(-k.imag*z) * cos(k.real*z - w*t), 0, 0)
    B = lambda x, y, z, t: Vector(0, exp(-k.imag*z) * (k.real*cos(k.real*z - w*t) - k.imag*sin(k.real*z - w*t)) / w, 0)
    J = lambda x, y, z, t: E(x, y, z, t) * copper.conductivity
    assert ElectromagneticField(E, B, copper).obeys_maxwell(current=J, where=[[0, 0, "1e-5", "1e-7"]])


def test_maxwell_in_the_list_of_equations():
    eq = physics_equation
    E, B = lambda x, y, z, t: Vector(x * t, 0, y), lambda x, y, z: Vector(-y, x, 0)
    close(eq("maxwell gauss law")(E=E)(1, 2, 3, 5), 5 * Medium().epsilon)
    assert repr(eq("maxwell_faraday_law")(E=E)) == "lambda x, y, z, t: Vector(-1, 0, 0)"
    assert eq("maxwell gauss law for magnetism")(B=B)(1, 2, 3, 4) == 0
    J = eq("maxwell ampere law")(B=B, E=E)(1, 2, 3, 4)
    close(J, Vector(-Medium().epsilon, 0, 2 / vacuum_permeability.value), 30)
    for bad in (lambda: eq("maxwell_gauss_law")(), lambda: eq("maxwell_gauss_law")(B=B),
                lambda: eq("maxwell_gauss_law").solve("E")):
        raises(ValueError, bad)


def test_integrals_of_fields():
    F = lambda x, y, z: Vector(x**2, y*z, x + z)
    faces = [(lambda u, v: [1, u, v], 1), (lambda u, v: [0, u, v], -1), (lambda u, v: [u, 1, v], -1),
             (lambda u, v: [u, 0, v], 1), (lambda u, v: [u, v, 1], 1), (lambda u, v: [u, v, 0], -1)]
    out = sum(sign * flux(F, face, (0, 1), (0, 1)) for face, sign in faces)
    close(out, integral([0]*3, [1]*3, divergence(F), n=3), 8)
    ball = ElectromagneticField(lambda x, y, z: Vector(x, y, z), 0, N)
    close(ball.charge_inside([1, 2, 3], 2).value, 4 * pi() * 8, 8)
    assert field_of_charges([(1, [5, 0, 0])]).charge_inside([0, 0, 0], 1).value == 0
    wire = field_of_wire([(0, 0, "-1e6"), (0, 0, "1e6")], "3 A")
    square = [(1, -1, 0), (1, 1, 0), (-1, 1, 0), (-1, -1, 0), (1, -1, 0)]
    close(wire.current_through(square).value, 3, 8)
    assert abs(wire.current_through(lambda t: Vector(5 + cos(t), sin(t), 0), 0, 2*pi()).value) < Num("1e-6")


def test_energy_and_force():
    f = plane_wave([0, 0, 1], [1, 0, 0], wavelength=1, amplitude=3, medium=N)
    u, S = f.energy_density(), f.poynting()
    # energy that flows away is missing afterwards
    left = lambda *x: divergence(lambda x, y, z: S(x, y, z, Num("0.2")))(*x[:3]) + partial(u, "t")(*x)
    close(left(1, 2, Num("0.3"), Num("0.2")), 0, 40)
    T = f.stress_tensor([0, 0, 0])
    close([T[2][2], T[0][0]], [-9, 0])
    assert f.force(2, [0, 0, 1], [0, 0, 0]).value == Vector(0, 0, 0)       # B cancels E at c


def test_motion():
    q, m, B = elementary_charge.value, proton_mass.value, Num(2)
    v = Num("0.8") * speed_of_light.value
    path = ElectromagneticField(0, [0, 0, B]).motion(q, m, [1, 2, 3], [v, 0, 0], relativistic=True)
    gamma_ = Num(5) / 3
    radius, turn = gamma_ * m * v / (q * B), 2 * pi() * gamma_ * m / (q * B)
    close(path(turn / 2), Vector(1, 2 - 2 * radius, 3), 9)
    close(path(turn), Vector(1, 2, 3), 9)
    # from rest in an electric field: x = c**2/a (sqrt(1 + (a t/c)**2) - 1)
    path = ElectromagneticField([3, 0, 0], 0, N).motion(1, 1, [0, 0, 0], [0, 0, 0], relativistic=True)
    close(path(2)[0], (sqrt(Num(37)) - 1) / 3, 10)
    path = ElectromagneticField([0, 5, 0], [0, 0, 1], N).motion(1, 1, [0, 0, 0], [5, 0, 0])
    close(path(7), Vector(35, 0, 0), 9)                                    # velocity selector
    close(ElectromagneticField(0, 0, N).motion(1, 1, [1, 0, 0], [0, 2, 0])(3), Vector(1, 6, 0), 10)
    raises(ValueError, ElectromagneticField(0, 0).motion, 1, 1, [0, 0, 0], ["3e8 m/s", 0, 0], True)


def test_moving_observers():
    """A charge at rest, seen by someone who moves, is a charge that moves."""
    q, v = Num(3), Num("0.6")
    boosted = field_of_charges([(q, [0, 0, 0])], N).seen_from([-v, 0, 0])
    moving = field_of_moving_charge(q, lambda t: [v * t, 0, 0], N)
    for place in HERE:
        x = [Num(c) for c in place]
        close(boosted.E(*x), moving.E(*x), 40)
        close(boosted.B(*x), moving.B(*x), 40)
    f = ElectromagneticField([1, 2, 3], [3, -1, 1], N)
    g = f.seen_from(["0.3", "0.4", "-0.5"])
    for a, b in zip(f.invariants(), g.invariants()):
        close(a(1, 1, 1, 1), b(1, 1, 1, 1), 40)
    back = g.seen_from(["-0.3", "-0.4", "0.5"])
    close(back.E(0, 0, 0, 0), Vector(1, 2, 3), 40)
    # light looks redder if you run after it
    light = plane_wave([1, 0, 0], [0, 1, 0], wavelength=1, amplitude=1, medium=N).seen_from([v, 0, 0])
    close(light.E(0, 0, 0, 0), Vector(0, Num("0.5"), 0), 40)
    assert light.obeys_maxwell()
    raises(ValueError, f.seen_from, [1, 0, 0])


def test_solving_with_formulas():
    s = solve_maxwell(lambda x, y, z: Vector(sin(2*y) * sin(z), 0, 0), 0, N)
    assert "function" not in repr(s) and s.obeys_maxwell()
    close(s.E(0, 1, 1, 2), Vector(sin(2) * sin(1) * cos(2 * sqrt(5)), 0, 0), 38)
    s = solve_maxwell(lambda x, y, z: Vector(y**4, 0, 0), lambda x, y, z: Vector(0, 0, y**3), N)
    assert s.obeys_maxwell() and s.E(1, 2, 3, 0) == Vector(16, 0, 0)
    k = Num(2) * 10**7
    red = solve_maxwell(lambda x, y, z: Vector(0, cos(k*x), 0),
                        lambda x, y, z: Vector(0, 0, cos(k*x) / speed_of_light.value))
    close(red.E("1e-7", 0, 0, "1e-15")[1], cos(k * (Num("1e-7") - speed_of_light.value * Num("1e-15"))), 35)
    raises(ValueError, solve_maxwell, lambda x, y, z: Vector(x, 0, 0))
    raises(ValueError, solve_maxwell, 0, lambda x, y, z: Vector(x, 0, 0))
    raises(ValueError, solve_maxwell, [1, 0, 0], 0, Medium(conductivity=1))


def test_solving_with_numbers():
    """E = curl of (0, 0, g), where g solves the wave equation and depends only on the distance."""
    ring = lambda x, y, z: Vector(-y, x, 0) * exp(-x**2 - y**2 - z**2)
    light = solve_maxwell(ring, 0, N)

    def g(x, y, z, t):
        r = sqrt(x*x + y*y + z*z)
        return ((r - t) * exp(-(r - t)**2) + (r + t) * exp(-(r + t)**2)) / (4 * r)
    x = [Num(c) for c in ("0.6", "0.8", "0.3", "1.2")]
    close(light.E(*x), Vector(partial(g, 1)(*x), -partial(g, 0)(*x), 0), 7)
    # two waves with different colors, from the start only
    two = lambda x, t: cos(x - t) + cos(2 * (x - t))
    light = solve_maxwell(lambda x, y, z: Vector(0, two(x, 0), 0), lambda x, y, z: Vector(0, 0, two(x, 0)), N)
    close(light.E(1, 0, 0, 2)[1], two(1, 2), 7)
    close(light.B(1, 0, 0, 2)[2], two(1, 2), 7)


def test_medium():
    close(Medium().impedance, "376.730313412", 8)
    assert Medium().speed == speed_of_light.value and Medium(4).index == 2
    about = physics_equation("skin depth")(f="1 kHz", mu_r=1, sigma_c="6e7 S/m")
    close(Medium(conductivity="6e7 S/m").skin_depth("1 kHz") / about, 1, 10)
    raises(ValueError, Medium().skin_depth, "1 kHz")


# sources.py

def test_wires():
    loop = field_of_wire(lambda t: [2 * cos(t), 2 * sin(t), 0], current=3, charge=5, start=0, end=2*pi(), medium=N)
    for z in (0, 1, Num("-2.5")):
        close(loop.B(0, 0, z, 0), Vector(0, 0, Num(6) / (4 + z * z)**Num("1.5")), 12)    # I a^2/(2 (..)^1.5)
        close(loop.E(0, 0, z, 0), Vector(0, 0, 5 * z / (4 + z * z)**Num("1.5")), 12)
    assert loop.obeys_maxwell(where=[["0.5", "0.2", "0.7"]])
    far = field_of_dipole(magnetic=[0, 0, 12 * pi()], medium=N).B(300, 0, 400, 0)
    close(loop.B(300, 0, 400, 0) / abs(far), far / abs(far), 4)
    line = field_of_wire([(0, 0, "-1e8"), (0, 0, "1e8")], 2, 3, medium=N)
    close(line.B(2, 0, 0, 0), Vector(0, 1 / (2 * pi()), 0), 12)
    close(line.E(2, 0, 0, 0), Vector(3 / (4 * pi()), 0, 0), 12)
    # straight pieces as points and as a function
    a, b = field_of_wire([(0, 0, 0), (1, 2, 3)], 1, 1, medium=N), field_of_wire(
        lambda t: [t, 2*t, 3*t], 1, 1, 0, 1, N)
    close(a.B(1, 0, 0, 0), b.B(1, 0, 0, 0), 12)
    close(a.E(1, 0, 0, 0), b.E(1, 0, 0, 0), 12)
    close(a.E(2, 4, 6, 0), Vector(1, 2, 3) / sqrt(14) * (1 / sqrt(14) - 1 / (2*sqrt(14))) / (4*pi()), 12)
    raises(ValueError, field_of_wire, lambda t: [t, 0, 0], 1)
    raises(ValueError, field_of_wire, [(0, 0, 0)], 1)


def test_charges():
    pair = field_of_charges([(1, [0, 0, "0.001"]), (-1, [0, 0, "-0.001"])], N)
    dipole = field_of_dipole(electric=[0, 0, "0.002"], medium=N)
    a, b = pair.E(1, 1, 1, 0), dipole.E(1, 1, 1, 0)
    close(a / abs(b), b / abs(b), 5)
    V = pair.potentials[0]
    close(-gradient(lambda x, y, z: V(x, y, z, 0))(1, 2, 3), pair.E(1, 2, 3, 0))
    close(abs(field_of_charges([("1 uC", [0, 0, 0])]).at(["10 cm", 0, 0])[0]).value, "898755.17862", 6)


def test_dipoles_that_swing():
    where = [["0.8", "-0.5", "0.9", "0.3"], [3, 4, 5, 6]]
    for kind in ("electric", "magnetic"):
        for m in (N, None):
            f = field_of_dipole(**{kind: [1, 2, 3]}, frequency=1 if m else "3e8 Hz", medium=m)
            assert f.obeys_maxwell(where=where), kind
    # the power through a large sphere is that of the formula
    f = field_of_dipole(electric=[0, 0, 1], frequency=1 / (2*pi()), medium=N)
    S = lambda t: flux(lambda x, y, z: f.poynting()(x, y, z, t),
                       lambda u, v: [9*sin(u)*cos(v), 9*sin(u)*sin(v), 9*cos(u)], (0, pi()), (0, 2*pi()), 8)
    close((S(0) + S(pi() / 2)) / 2, 1 / (12 * pi()), 8)
    raises(ValueError, field_of_dipole)


def test_moving_charges():
    wiggle = field_of_moving_charge(1, lambda t: [sin(t) / 2, cos(t) / 3, t / 4], N)
    assert wiggle.obeys_maxwell(where=[[2, 1, -1, "0.5"]])
    still = field_of_moving_charge(1, lambda t: [0, 0, 0], N)
    close(still.E(1, 2, 3, 4), field_of_charges([(1, [0, 0, 0])], N).E(1, 2, 3, 4))
    # a small slow swing is a dipole
    small = field_of_moving_charge(1, lambda t: [0, 0, cos(t) / 1000], N) - still
    dipole = field_of_dipole(electric=[0, 0, "0.001"], frequency=1 / (2*pi()), medium=N)
    a, b = small.E(3, 1, 1, 2), dipole.E(3, 1, 1, 2)
    close(a / abs(b), b / abs(b), 2)
    raises(ValueError, field_of_moving_charge(1, lambda t: [2 * t, 0, 0], N).E, 5, 0, 1, 0)


def test_plane_waves():
    f = plane_wave([1, 1, 0], [I, -I, 1], frequency="1 GHz", amplitude=2, phase=1)
    assert f.obeys_maxwell()
    turning = plane_wave([0, 0, 1], [1, I, 0], wavelength=1, medium=N)
    for t in ("0.1", "0.7"):
        close(abs(turning.E(0, 0, 0, Num(t))), 1 / sqrt(2))
    for bad in (([1, 0, 0], [1, 0, 0], 1), ([1, 0, 0], [0, 1, 0]), ([0, 0, 0], [0, 1, 0], 1)):
        raises(ValueError, plane_wave, *bad)


# waveguides.py

def test_waveguides():
    pipe = Waveguide(2, 1, N)
    for kind, m, n in (("TE", 1, 0), ("TE", 0, 1), ("TE", 1, 2), ("TM", 1, 1), ("TM", 3, 1)):
        f = pipe.field(3, kind, m, n)
        assert f.obeys_maxwell(where=[["0.3", "0.8", "0.2", "0.1"]]), (kind, m, n)
        for wall in (0, 2):                         # no field along the metal
            E, B = f.E(wall, "0.3", "0.4", "0.5"), f.B(wall, "0.3", "0.4", "0.5")
            close([E[1], E[2], B[0]], [0, 0, 0], 40)
        E, B = f.E("0.3", 1, "0.4", "0.5"), f.B("0.3", 1, "0.4", "0.5")
        close([E[0], E[2], B[1]], [0, 0, 0], 40)
    phase, group = pipe.speeds(3, 1, 1)
    close((phase * group).value, 1)
    close(pipe.impedance(3, "TE", 1, 1).value * pipe.impedance(3, "TM", 1, 1).value, 1)
    close(pipe.wavelength(3, 1, 1).value, phase.value / 3)
    assert len(Waveguide("2 cm", "1 cm").resonances("3 cm", 40)) == 40
    for bad in (lambda: pipe.cutoff(0, 0), lambda: pipe.field(3, "TM", 1, 0), lambda: pipe.field("0.1"),
                lambda: pipe.field(3, "TX", 1, 1), lambda: Waveguide(0, 1)):
        raises(ValueError, bad)


# simulation.py

def test_simulated_light():
    """A pulse in empty space keeps its shape, and one that goes through layers loses what thin_films says."""
    bump = lambda x: exp(-(x - 2)**2 / 0.02)
    c = speed_of_light.value
    run_ = simulate_light(bump, 5, 2 / c, points=500)
    for x in ("3.8", 4, "4.1"):
        close(run_(x, 2 / c), bump(Num(x) - 2), 3)
    layer = simulate_light(bump, 8, 6 / c, lambda x: 4 if x > 5 else 1, points=1600)
    close(layer.energy(0, 5, 6 / c), thin_films(1, 2).R, 3)
    close(layer.energy(5, 8, 6 / c), thin_films(1, 2).T, 2)
    # many waves in something that conducts a little, against the wave number there
    waves = lambda x: bump(x) * sin(40 * x)
    weak = simulate_light(waves, 5, 2 / c, conductivity="0.001", points=1500)
    k = Medium(conductivity="0.001").wave_number(40 * c / (2 * pi()))
    close(weak.energy(0, 5, 2 / c), exp(-4 * k.imag), 3)
    gone = simulate_light(bump, 4, 5 / c, points=400)
    assert gone.energy(0, 4, 5 / c) < Num("1e-20")
    raises(ValueError, simulate_light, bump, 5, 1 / c, "0.5")
    raises(ValueError, simulate_light, lambda x: 0, 5, 1 / c)
    raises(ValueError, run_, 6, 0)


if __name__ == "__main__":
    run(globals())
