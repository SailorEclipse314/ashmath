"""Checks aerodynamics: the standard atmosphere against its tables, shocks against each other and against
tables for air, and wings against flows that are known exactly.

Run: python tests/test_aerodynamics.py [names of tests] [--python]
"""

import cmath
import math

from checks import about, close, method_examples, raises, run

from ashmath import *

eq = physics_equation


# gas_flows.py

def test_standard_air():
    """The tables of the U.S. Standard Atmosphere, 1976."""
    for height, T, p, rho in (("0 m", "288.15 K", "101325 Pa", "1.225 kg/m^3"),
                              ("5 km", "255.68 K", "54048 Pa", "0.73643 kg/m^3"),
                              ("11 km", "216.77 K", "22700 Pa", "0.36480 kg/m^3"),
                              ("20 km", "216.65 K", "5529.3 Pa", "0.088910 kg/m^3"),
                              ("30 km", "226.51 K", "1197.0 Pa", "0.018410 kg/m^3"),
                              ("50 km", "270.65 K", "79.779 Pa", "0.0010269 kg/m^3"),
                              ("-1 km", "294.65 K", "113930 Pa", "1.3470 kg/m^3")):
        air = StandardAir(height)
        about(air.T, T, 5)
        about(air.p, p, 4)
        about(air.rho, rho, 4)
    about(StandardAir().speed_of_sound, "340.29 m/s", 5)
    about(StandardAir().viscosity, "1.7894e-5 Pa s", 5)
    about(StandardAir("80 km").g, "9.564 m/s^2")
    for height in (-3000, 500, 15000, 25000, 40000, 49000, 60000, 80000):       # there and back, in every layer
        air = StandardAir(height)
        close(StandardAir.at_pressure(air.p).height.value, height, 40)
    h = Num("1e-10")                              # the pressure carries the air above
    for height in (3000, 15000, 25000, 60000):
        slope = (StandardAir(height + h).p - StandardAir(height - h).p) / Quantity(2 * h, "m")
        air = StandardAir(height)
        close((slope / (air.rho * air.g)), -1, 25)
    warm = StandardAir(1000, warmer=20)
    assert warm.p == StandardAir(1000).p and warm.T == StandardAir(1000).T + Quantity("20 K")
    raises(ValueError, StandardAir, "90 km")
    raises(ValueError, StandardAir, "5 kg")
    raises(ValueError, StandardAir.at_pressure, "2 bar")


def flows_through(before, after, beta, turn):
    """Mass, momentum and energy must go through a shock unchanged."""
    across = (before.speed.value * sin(beta), after.speed.value * sin(beta - turn))
    along = (before.speed.value * cos(beta), after.speed.value * cos(beta - turn))
    (rho1, p1), (rho2, p2) = ((g.rho.value, g.p.value) for g in (before, after))
    close((along[1] - along[0]) / across[0], 0, 40)
    close(rho2 * across[1] / (rho1 * across[0]), 1, 40)
    close((p2 + rho2 * across[1]**2) / (p1 + rho1 * across[0]**2), 1, 40)
    close(after.T_0.value / before.T_0.value, 1, 40)


def test_shocks():
    for Ma, gamma in ((Num("1.5"), "1.4"), (Num(3), "1.4"), (Num(8), "1.3")):
        flow = GasFlow(Ma, "0.3 bar", "250 K", gamma)
        flows_through(flow, flow.normal_shock(), pi() / 2, 0)
        for strong in (False, True):
            for turn in (Num(2), Num(8)):
                angle = pi() * turn / 180
                beta = flow.shock_angle(turn, strong).to("rad").value
                flows_through(flow, flow.turn(turn, strong), beta, angle)
        most = flow.max_turn.value
        flow.turn(most * Num("0.9999"))
        raises(ValueError, flow.turn, most * Num("1.0001"))
    weak = eq("oblique shock").solve("beta", Ma_1=2, theta=10, gamma="1.4")
    close([GasFlow(2).shock_angle(10, s).value for s in (False, True)], [b.value for b in weak], 40)
    about(GasFlow(2).max_turn, "22.97 deg")
    about(GasFlow(1).mach_angle, "90 deg")
    raises(ValueError, GasFlow(0.5).normal_shock)
    raises(ValueError, GasFlow(2).shock_angle, -5)
    raises(ValueError, GasFlow, -1)
    raises(ValueError, GasFlow, 2, gamma=1)


def test_expansions():
    flow = GasFlow(2)
    wide = flow.turn(-20)
    close(wide.prandtl_meyer_angle.value - flow.prandtl_meyer_angle.value, 20, 40)
    close([wide.p_0.value / flow.p_0.value, wide.T_0.value / flow.T_0.value], [1, 1], 40)
    close(flow.turn(-8).turn(-12).Ma, wide.Ma, 40)
    about(flow.prandtl_meyer_angle, "26.380 deg", 5)
    about(wide.Ma, Num("2.8307"))
    assert flow.turn(-90).Ma > 9
    raises(ValueError, flow.turn, -110)
    assert flow.turn(0).p == flow.p
    tiny = flow.turn("1e-8").p.value - flow.p.value          # small turns do the same both ways
    close(tiny / (flow.p.value - flow.turn("-1e-8").p.value), 1, 6)


def test_nozzles():
    neck = GasFlow(1, "1 bar", "300 K")
    for ratio in (Num("1.2"), 2, 50):
        slow, fast = neck.at_area(ratio, False), neck.at_area(ratio, True)
        assert slow.Ma < 1 < fast.Ma
        for there in (slow, fast):                        # the same mass flows through
            close(there.rho.value * there.speed.value * ratio / (neck.rho.value * neck.speed.value), 1, 40)
            close(there.area_ratio, ratio, 40)
    close(neck.at_area(2, True).at_area(Num("0.5")).Ma, 1, 20)
    raises(ValueError, neck.at_area, "0.9")
    about(neck.to_mach("0.0001").p, neck.p_0, 6)


def test_diamond():
    """Exactly by shocks and expansions, and by the linear theory for small angles."""
    for Ma, attack, half in ((2, "0.01", "0.02"), (3, "0.02", "0.01")):
        found = diamond_airfoil(Ma, attack, half)
        a, w = (pi() * Num(x) / 180 for x in (attack, half))
        close(found["lift"] / eq("supersonic_thin_airfoil_lift")(alpha=attack, Ma_1=Ma), 1, 3)
        close(found["drag"] / eq("supersonic wave drag")(alpha=attack, thickness=tan(w), Ma=Ma), 1, 3)
    plate = diamond_airfoil(3, 5)                          # Anderson's textbook: 0.125 and 0.011
    about(plate["lift"], Num("0.125"), 2)
    close(plate["drag"] / plate["lift"], tan(pi() * 5 / 180), 40)
    close(diamond_airfoil(2, 0, 10)["lift"], 0)
    raises(ValueError, diamond_airfoil, 2, 20, 10)
    raises(ValueError, diamond_airfoil, "0.5", 1)


# wings.py

def test_thin_airfoils():
    curved = ThinAirfoil(lambda x: x*(1 - x)/5)            # a parabola: A_1 = 4 times its height
    close(curved.lift_coefficient(0), 2 * pi() * Num("0.1"), 14)
    close(curved.moment_coefficient, -pi() / 4 * Num("0.2"), 14)
    close([curved.coefficient(n) for n in (1, 2, 3)], [Num("0.2"), 0, 0], 14)
    m, p = Num("0.02"), Num("0.4")                          # NACA 2412 by hand
    t = acos(1 - 2 * p)
    first = lambda t: m/p**2 * ((2*p - 1)*t + sin(t))
    first_1 = lambda t: m/p**2 * ((2*p - 1)*sin(t) + t/2 + sin(2*t)/4)
    scale = p**2 / (1 - p)**2
    a0 = (first(t) + scale * (first(pi()) - first(t))) / pi()
    a1 = 2 * (first_1(t) + scale * (first_1(pi()) - first_1(t))) / pi()
    wing = ThinAirfoil.naca("NACA 2412")
    close(wing.coefficient(1), a1, 13)
    close(wing.zero_lift_angle.to("rad").value, a0 - a1 / 2, 13)
    flap = ThinAirfoil.with_flap(0.75, 10)                  # Glauert's formula
    t = acos(-Num("0.5"))
    close(flap.lift_coefficient(0), 2 * (pi() - t + sin(t)) * pi() / 18, 13)
    close(flap.camber(1), -Num("0.25") * pi() / 18)
    assert ThinAirfoil().moment_coefficient == 0
    raises(ValueError, ThinAirfoil.naca, "23012")
    raises(ValueError, ThinAirfoil, lambda x: x, [2])
    raises(TypeError, ThinAirfoil, 5)


def karman_trefftz(edge, n):
    """Points of an airfoil whose trailing edge has this angle, and its lift coefficient for 5 degrees."""
    k = 2 - math.radians(edge) / math.pi
    center = complex(-0.1, 0.1)
    radius, start = abs(1 - center), math.asin(0.1 / abs(1 - center))
    points = []
    for i in range(n):
        z = center + radius * cmath.exp(1j * (2 * math.pi * i / n - start))
        a, b = (z + 1)**k, (z - 1)**k if i else 0
        w = k * (a + b) / (a - b)
        points.append((w.real, w.imag))
    points.append(points[0])
    chord = max(math.dist(p, points[0]) for p in points)
    return points, 8 * math.pi * radius * math.sin(math.radians(5) + start) / chord


def test_panels():
    """Against exact flows. The error falls with the number of points."""
    for edge in (5, 15):
        errors = []
        for n in (60, 120):
            points, lift = karman_trefftz(edge, n)
            errors.append(abs(float(Airfoil(points).lift_coefficient(5)) / lift - 1))
        assert errors[1] < 0.01 and errors[1] < 0.7 * errors[0], errors
    wing = Airfoil.naca("4415")
    x, y, _, c, s = wing._forces(6)                       # the pressure gives the same lift, and no drag
    close(y * c - x * s, float(wing.lift_coefficient(6)), 2)
    assert abs(x * c + y * s) < 0.004
    close(wing.lift_coefficient(wing.zero_lift_angle), 0, 5)
    same = Airfoil([(3 * p[0] + 1, 3 * p[1]) for p in reversed(wing.points)])      # size and order don't matter
    close(same.lift_coefficient(6), wing.lift_coefficient(6), 4)
    close(same.moment_coefficient(6), wing.moment_coefficient(6), 4)
    thin = Airfoil.naca("2401")
    close(thin.zero_lift_angle.value, ThinAirfoil.naca("2401").zero_lift_angle.value, 1)
    close(thin.moment_coefficient(0), ThinAirfoil.naca("2401").moment_coefficient, 2)
    known = JoukowskiAirfoil("0.1", "0.1")                  # this one ends in a cusp, a little after t = 0
    start = -asin(known.camber / known.radius) * 180 / pi()
    ours = Airfoil([known.surface(start + 3 * k) for k in range(121)])
    assert abs(ours.lift_coefficient(5) / known.lift_coefficient(5) - 1) < 0.035
    raises(ValueError, Airfoil, [known.surface(90 + k * 3) for k in range(121)])
    raises(ValueError, Airfoil, [(0, 0), (1, 1)])
    raises(ValueError, Airfoil, [(k, k * k) for k in range(20)])
    raises(ValueError, Airfoil.naca, "2400")


def test_wings():
    b, S = 10, 14
    best = Wing.elliptic(b, S)
    AR = best.aspect_ratio
    lift = 2 * pi() / (1 + 2 / AR) * pi() * 5 / 180
    close(best.lift_coefficient(5), lift, 40)
    close(best.induced_drag_coefficient(5), lift**2 / (pi() * AR), 40)
    close(best.lift_slope, eq("lift slope of a wing")(a_0=2 * pi(), e_0=1, AR=AR).value, 40)
    close(best._area, 2 * integral(0, b / 2, best._chord), 12)
    close([best.section_lift(y, 5) for y in (0, 2, "4.9")], [lift] * 3, 40)        # the same everywhere
    for wing in (Wing(8, 1), Wing(8, 1, taper="0.4", twist=-3), Wing(8, lambda y: 1 - y / 8)):
        assert 0.9 < wing.efficiency(6) < 1
        S = wing.area.value                                 # the pieces add up to the whole lift
        n, total = 200, 0
        for k in range(n):
            t = pi() * (k + Num(1) / 2) / (2 * n)
            y = 4 * cos(t)
            total += wing.section_lift(y, 6) * wing._chord(y) * 4 * sin(t) * pi() / (2 * n) * 2
        close(total / S, wing.lift_coefficient(6), 4)
        close(wing.lift_coefficient(wing.zero_lift_angle), 0, 40)
    close(Wing(6, 1).induced_drag_coefficient(5), 0.0087, 3)
    bent = Wing.elliptic(b, 14, airfoil=ThinAirfoil.naca("2412"))
    close(bent.zero_lift_angle.value, ThinAirfoil.naca("2412").zero_lift_angle.value, 14)
    plate = Wing.elliptic(b, 14, airfoil=JoukowskiAirfoil(0, 0))
    close(plate.lift_coefficient(5), lift, 40)
    thick = Wing.elliptic(b, 14, airfoil=Airfoil.naca("0012"))
    assert thick.lift_slope > best.lift_slope
    force = best.lift(5, "180 km/h", "1.225 kg/m^3")
    close(force.value, lift * Num("1.225") * 2500 * 14 / 2, 40)
    for bad in ((0, 1), (1, -1), (1, 1, -1)):
        raises(ValueError, Wing, *bad)
    raises(ValueError, best.section_lift, 6, 5)
    raises(ValueError, best.efficiency, 0)


# aerodynamics.py

def test_equations():
    about(eq("stall speed")(W="10 kN", rho="1.225", A="16 m^2", C_Lmax="1.6"), "25.25 m/s")
    about(eq("turn radius")(v="100 m/s", bank=45), "1019.7 m")
    about(eq("load factor in a turn")(bank=60), Num(2))
    polar = eq("best lift to drag ratio")(e_0="0.8", AR=10, C_D0="0.02")
    C_L = eq("best glide lift coefficient")(e_0="0.8", AR=10, C_D0="0.02")
    C_D = eq("drag polar")(e_0="0.8", AR=10, C_D0="0.02", C_L=C_L)
    close(polar, C_L / C_D, 40)
    close(eq("best glide speed")(W=10000, rho=1, A=10, e_0="0.8", AR=10, C_D0="0.02").value,
          eq("lift equals weight")(W=10000, rho=1, A=10, C_L=C_L).value, 40)
    about(eq("breguet range of a jet")(v="250 m/s", L_D=17, use="1.6e-5", m_0=70000, m_1=50000).to("km"), "9113 km")
    about(eq("mean aerodynamic chord")(c_r=2, taper="0.5"), "1.5556 m")
    about(eq("critical pressure coefficient")(Ma="0.6", gamma="1.4"), Num("-1.294"))
    about(eq("sutherlands law")(eta_0="1.716e-5", T="288.15 K", T_0="273.15 K", S="110.4 K"), "1.789e-5 Pa s")
    about(eq("wake vortex strength")(W="700 kN", rho="1.2", v="70 m/s", b="34 m"), "312.1 m^2/s")
    about(eq("hover power")(F="10 kN", rho="1.225", A="50 m^2").to("kW"), "90.35 kW")
    close(eq("helmbold equation")(AR=1).value, 2 * pi() / (2 + sqrt(5)))
    low = eq("karman tsien rule")(C_p0="-0.3", Ma="0.5") / eq("prandtl glauert rule")(C_p0="-0.3", Ma="0.5")
    assert 1 < low < 1.1


def test_examples_of_methods():
    method_examples(StandardAir, GasFlow, ThinAirfoil, Airfoil, Wing)


if __name__ == "__main__":
    run(globals())
