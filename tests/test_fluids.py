"""Checks fluid mechanics: the equations against textbook answers, and flows by integrals around them.

Run: python tests/test_fluids.py [names of tests] [--python]
"""

from checks import about, close, method_examples, raises, run

from ashmath import *

eq = physics_equation


# fluid_mechanics.py

def test_pipes_and_channels():
    about(eq("colebrook equation")(Re=100000, roughness=0, D=1), Num("0.01799"))
    about(eq("colebrook equation")(Re=100000, roughness="0.05 mm", D="50 mm"), Num("0.02217"))
    ratio = eq("haaland equation")(Re=100000, roughness="0.05 mm", D="50 mm") / Num("0.02217")
    assert abs(ratio - 1) < 0.02                                    # it is almost the same
    about(eq("darcy weisbach")(f="0.02", L="100 m", D="10 cm", v="2 m/s"), "4.079 m")
    about(eq("pump_power")(rho=1000, Q="0.1 m^3/s", h="20 m", efficiency="0.8").to("kW"), "24.52 kW")
    about(eq("manning equation")(R_h="1 m", S="0.001", n="0.013"), "2.4325 m/s")
    about(eq("critical depth")(q="3 m^2/s"), "0.9717 m")
    about(eq("hydraulic jump")(y_1="0.5 m", Fr=3), "1.886 m")
    depths = eq("specific energy").solve("y", E="2 m", q="3 m^2/s")
    assert len(depths) == 2                                         # a slow and a fast flow
    about(eq("water hammer")(rho=1000, c="1200 m/s", Delta_v="2 m/s").to("MPa"), "2.4 MPa")


def test_air():
    about(eq("barometric formula with a lapse rate")(
        p_0="1 atm", T_0="288.15 K", h="10 km", lapse="6.5 K/km", M="28.9644 g/mol"), "26437 Pa")
    about(eq("pitot tube")(Delta_p="1 kPa", rho="1.225 kg/m^3"), "40.406 m/s")
    about(eq("kutta joukowski")(rho="1.2", v=10, Gamma=5), "60 N/m")
    about(eq("coriolis parameter")(omega="7.2921e-5 rad/s", latitude=45), "1.0313e-4 1/s")
    about(eq("blast wave radius")(xi="1.033", E="8.8e13 J", t="25 ms", rho="1.25 kg/m^3"), "138.9 m")


def test_compressible():
    """Tables for air at Mach 2."""
    air = {"gamma": "1.4"}
    about(eq("nozzle area")(Ma=2, A_star=1, **air), "1.6875 m^2", 5)
    slow, fast = eq("nozzle area").solve("Ma", A=2, A_star=1, **air)
    about(slow, Num("0.30590"))
    about(fast, Num("2.19720"))
    about(eq("isentropic pressure")(Ma=2, p=1, **air), "7.8244 Pa")
    about(eq("critical_pressure")(p_0=1, **air), "0.52828 Pa")
    about(eq("normal shock mach number")(Ma_1=2, **air), Num("0.57735"))
    about(eq("normal shock pressure")(Ma_1=2, p_1=1, **air), "4.5 Pa")
    about(eq("normal shock density")(Ma_1=2, rho_1=1, **air), "2.6667 kg/m^3")
    about(eq("normal shock temperature")(Ma_1=2, T_1=1, **air), "1.6875 K")
    about(eq("normal shock stagnation pressure")(Ma_1=2, p_1=1, **air), "0.72087 Pa")
    weak, strong = eq("oblique shock").solve("beta", Ma_1=2, theta=10, **air)
    about(weak, "39.314 deg")
    about(strong, "83.700 deg")
    about(eq("prandtl meyer")(Ma_1=2, **air), "26.380 deg")
    about(eq("fanno flow")(Ma=2, f=1, D=1, **air), "0.30500 m")
    about(eq("rayleigh flow")(Ma=2, T_star=1, **air), "0.79339 K")
    about(eq("choked flow")(A=1, p_0=100000, T_0=288, M="0.028965", **air), "238.15 kg/s")


# potential_flow.py

def around(flow, center, radius, n=400):
    """Circulation and outflow through a circle, from the velocity alone."""
    turns = outs = Num(0)
    for k in range(n):
        t = 2 * pi() * k / n
        way = Vector(cos(t), sin(t))
        v = flow.velocity(center[0] + radius * way[0], center[1] + radius * way[1])
        turns += v.dot(Vector(-way[1], way[0]))
        outs += v.dot(way)
    return turns * 2 * pi() * radius / n, outs * 2 * pi() * radius / n


def some_flow():
    return (PotentialFlow.uniform(2, 30) + PotentialFlow.source(3, at=(1, 1))
            + PotentialFlow.vortex(-4, at=(-1, 0)) + PotentialFlow.doublet(2, 50, at=(0, -1)))


def test_flows_are_potential_flows():
    x, y = Num("1.7"), Num("-0.6")
    for flow in (some_flow(), some_flow() + PotentialFlow.corner(Num("0.3"), 3),
                 PotentialFlow.cylinder(2, 1, 3), PotentialFlow.vortex(1, at=(0, 2)).with_wall()):
        v = flow.velocity(x, y)
        close(gradient(flow.potential)(x, y), v, 40)
        slope = gradient(flow.stream)(x, y)
        close([slope[1], -slope[0]], v, 40)
        close(divergence(flow.velocity)(x, y), 0, 40)
        close(laplacian(flow.stream)(x, y), 0, 40)
        close(flow.speed(x, y), abs(v), 40)


def test_circulation_and_outflow():
    flow = some_flow()
    turns, outs = around(flow, (0, 0), 6)
    close([turns, outs], [flow.circulation, flow.outflow], 35)
    close([flow.circulation, flow.outflow], [-4, 3], 45)
    raises(ValueError, flow.force, 1)                      # not a closed body
    raises(ValueError, lambda: PotentialFlow.corner(1).pressure_coefficient)
    raises(ValueError, lambda: PotentialFlow.vortex(1).pressure_coefficient)
    raises(ValueError, PotentialFlow.corner, 1, 1.5)


def test_force_from_the_pressure():
    """The pressure on a cylinder, added up around it, gives the lift."""
    flow = PotentialFlow.cylinder(speed=10, radius=2, circulation=-5)
    pressure, n, total = flow.pressure(density="1.2"), 60, Vector(0, 0)
    for k in range(n):
        t = 2 * pi() * k / n
        way = Vector(cos(t), sin(t))
        total = total - way * pressure(2 * way[0], 2 * way[1]) * (4 * pi() / n)
    close(total, [0, 60], 40)
    close(flow.force("1.2"), [0, 60], 45)


def test_images():
    cylinder = (PotentialFlow.uniform(1, 20) + PotentialFlow.source(2, at=(3, 1))
                + PotentialFlow.vortex(5, at=(-2, 2))).around_cylinder(Num("1.5"))
    wall = (PotentialFlow.uniform(1) + PotentialFlow.source(2, at=(3, 1))
            + PotentialFlow.doublet(3, 40, at=(0, 2))).with_wall()
    for t in range(0, 360, 37):
        way = Vector(cos(pi() * t / 180), sin(pi() * t / 180))
        close(cylinder.velocity(way[0] * 1.5, way[1] * 1.5).dot(way), 0)
        close(wall.velocity(t / 50, 0)[1], 0)
    raises(ValueError, PotentialFlow.source(1, at=(1, 0)).around_cylinder, 2)
    raises(ValueError, PotentialFlow.uniform(1, 10).with_wall)


def test_stagnation_points():
    for flow in (some_flow(), PotentialFlow.cylinder(1, 1), PotentialFlow.cylinder(1, 1, -20)):
        found = flow.stagnation_points()
        assert found
        for p in found:
            close(flow.velocity(*p), [0, 0], 40)
    assert PotentialFlow.cylinder(1, 1, -4 * pi()).stagnation_points() == [Vector(0, -1)]
    assert PotentialFlow.uniform(1).stagnation_points() == []
    assert PotentialFlow.corner(1, 3).stagnation_points() == [Vector(0, 0)]


def test_airfoil():
    """The pressure around the wing gives the lift that the circulation says, and no drag."""
    wing, n, attack = JoukowskiAirfoil("0.1", "0.1"), 400, 5
    Num.precision = 20
    try:
        places = [wing.surface(Num(360 * k) / n) for k in range(n)]
        push = Vector(0, 0)
        for k in range(n):
            way = places[(k + 1) % n] - places[k]
            push = push + Vector(-way[1], way[0]) * wing.pressure_coefficient(Num(360 * k + 180) / n, attack)
        turn = pi() * attack / 180
        lift = (push[1] * cos(turn) - push[0] * sin(turn)) / wing.chord
        drag = push[0] * cos(turn) + push[1] * sin(turn)
    finally:
        Num.precision = 50
    about(lift, wing.lift_coefficient(attack), 4)
    assert abs(drag) < 1e-3
    far = wing.velocity(10**6, 10**6, attack)
    close(far, [cos(turn), sin(turn)], 5)
    v = wing.velocity(*(wing.surface(100) * Num("1.0000000001")), attack)
    close(1 - v.dot(v), wing.pressure_coefficient(100, attack), 7)
    raises(ValueError, wing.velocity, 0, "0.2")
    raises(ValueError, JoukowskiAirfoil, -1)
    close(JoukowskiAirfoil(0, 0).lift_coefficient(30), pi())


# viscous_flow.py

def test_navier_stokes():
    def zero(residual, *places):
        for part in residual:
            close(part(*places), 0, 40)
    # a pipe along z, with gravity along it
    zero(navier_stokes_residual(lambda x, y, z: [0, 0, 1 - x**2 - y**2], lambda x, y, z: (5 - 12) * z,
                                density=1, viscosity=3, force=[0, 0, 5]), "0.3", "0.4", 2)
    # a wall that swings under a fluid (Stokes)
    rho, eta, w = Num(2), Num(3), Num(5)
    k = sqrt(w * rho / (2 * eta))
    zero(navier_stokes_residual(lambda x, y, t: [exp(-k * y) * cos(w * t - k * y), 0], 0, rho, eta), 1, "0.5", 2)
    # flows without friction obey it for every viscosity
    flow = PotentialFlow.cylinder(1, 1, 2)
    zero(navier_stokes_residual(flow.velocity, flow.pressure(3), density=3, viscosity=7), 2, "0.5")
    # a flow that gets larger from nothing
    assert navier_stokes_residual(lambda x, y: [x, 0], 0)[-1](1, 2) == 1
    raises(ValueError, navier_stokes_residual, lambda x, y: [x], 0)
    raises(ValueError, navier_stokes_residual, lambda x, y: [x, y], lambda x: x)
    raises(ValueError, navier_stokes_residual, lambda x, y: [x, y], 0, 1, 1, [1])
    raises(TypeError, navier_stokes_residual, 5, 0)


def test_material_derivative():
    f = material_derivative(lambda x, y, t: x * y * t, lambda x, y, t: [y, x + t])
    close(f(2, 3, 5), 2 * 3 + 5 * (3 * 3 + 2 * (2 + 5)))
    close(material_derivative(lambda x, y, t: x * t, lambda x, y: [2, 0])(1, 2, 3), 1 + 2 * 3)


def test_boundary_layer():
    plate = BoundaryLayer()
    # to 50 digits as in the literature (Boyd 1999 and later)
    close(plate.wall_slope, "0.332057336215196298937180062010582966547", 38)
    close(BoundaryLayer(1).wall_slope, "1.2325876568202", 12)          # Hiemenz
    close(BoundaryLayer(Num(1) / 3).wall_slope, "0.7574475", 6)
    close(plate.displacement, "1.7207876573", 9)
    close(plate.momentum, 2 * plate.wall_slope, 45)
    close(plate.velocity(plate.thickness("0.99")), "0.99", 45)
    for flow in (plate, BoundaryLayer(1)):                # what the equation says between the steps
        h, eta = Num(10) ** -12, Num("1.234")
        bend = (flow.shear(eta + h) - flow.shear(eta - h)) / (2 * h)
        m, v = flow.m, flow.velocity(eta)
        close(bend + (m + 1) / 2 * flow.stream(eta) * flow.shear(eta) + m * (1 - v * v), 0, 20)
    assert plate.velocity(0) == 0 and plate.velocity(50) == 1 and plate.shear(50) == 0
    raises(ValueError, BoundaryLayer, -0.05)
    raises(ValueError, plate.velocity, -1)
    raises(ValueError, plate.thickness, 1)


def test_examples_of_methods():
    method_examples(PotentialFlow, JoukowskiAirfoil, BoundaryLayer)


if __name__ == "__main__":
    run(globals())
