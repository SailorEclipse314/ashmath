"""Checks elasticity: the equations against textbook answers, stresses against their definitions, and beams
against known formulas and the balance of forces.

Run: python tests/test_elasticity.py [names of tests] [--python]
"""

import itertools
import random

from checks import about, close, method_examples, raises, run

from ashmath import *

eq = physics_equation


# elasticity.py

def test_equations():
    about(eq("shear modulus from youngs modulus")(E="200 GPa", nu="0.25").to("GPa"), "80 GPa")
    about(eq("euler buckling")(E="200 GPa", I="1e-6 m^4", K=1, L="3 m").to("kN"), "219.3 kN")
    about(eq("hoop stress")(p="2 MPa", r="0.5 m", h="10 mm").to("MPa"), "100 MPa")
    inside = eq("thick pipe hoop stress")(p="100 MPa", r_1="1 cm", r_2="2 cm", r="1 cm")
    about(inside.to("MPa"), "166.67 MPa")
    about(eq("thick pipe radial stress")(p="100 MPa", r_1="1 cm", r_2="2 cm", r="1 cm").to("MPa"), "-100 MPa")
    about(eq("torsion stress")(T="1 kN m", r="2 cm", J=eq("torsion constant of a shaft")(r="2 cm")).to("MPa"),
          "79.58 MPa")
    about(eq("stress_intensity")(Y=1, sigma="100 MPa", a="1 cm"), "17.72 MPa m^(1/2)")
    about(eq("vickers hardness")(F="98.07 N", theta=136, d="0.1 mm").to("GPa"), "18.19 GPa")
    about(eq("helical spring")(G="80 GPa", d="2 mm", D="20 mm", n=10).to("N/mm"), "2 N/mm")
    ball = {"R_c": "5 mm", "E_c": "115 GPa"}
    a = eq("hertz contact radius")(F="100 N", **ball)
    about(a.to("mm"), "0.14829 mm")
    depth = eq("hertz contact depth")(a=a, R_c="5 mm")
    about(eq("hertz contact force")(depth=depth, **ball), "100 N", 10)
    about(eq("clamped round plate")(p="1 kPa", r="0.5 m", D=eq("plate stiffness")(
        E="70 GPa", h="5 mm", nu="0.22")).to("mm"), "1.274 mm")
    about(eq("beam vibration")(beta=pi(), E="200 GPa", I="1e-8 m^4", mu="1 kg/m", L="1 m"), "70.25 Hz")


# stresses.py

def some_stress(pick):
    a, b, c, d, e, f = (pick.randint(-90, 90) for _ in range(6))
    return Stress([[a, d, e], [d, b, f], [e, f, c]], "MPa")


def test_principal_stresses():
    pick = random.Random(3)
    for _ in range(10):
        s = some_stress(pick)
        values, ways = s.principal, s.principal_directions
        assert values[0] >= values[1] >= values[2]
        for value, way in zip(values, ways):
            close(s.on_plane(way).value, way * value.value, 43)
            close(s.shear_stress(way).value, 0, 20)
        close([v.dot(w) for v, w in itertools.combinations(ways, 2)], [0, 0, 0], 43)
        a, b, c = (x.value for x in values)
        close(s.von_mises.value, sqrt(((a - b)**2 + (b - c)**2 + (c - a)**2) / 2), 43)
        close(s.trace.value, a + b + c, 43)
        # nothing in any other direction is larger
        n = Vector(pick.random() - 0.5, pick.random() - 0.5, pick.random() - 0.5)
        assert c <= s.normal_stress(n).value <= a and s.shear_stress(n) <= s.max_shear
        # turning the axes changes none of this
        turned = s.rotated(pick.randint(0, 360), n)
        close([x.value for x in turned.principal], [a, b, c], 42)
        close((turned.von_mises / s.von_mises), 1, 43)
        close(s.deviator.trace.value, 0, 43)
    equal = Stress([5, 5, 5])
    assert equal.principal_directions == [Vector(1, 0, 0), Vector(0, 1, 0), Vector(0, 0, 1)]
    assert equal.mohr_circles() == [] and equal.von_mises == Quantity("0 Pa")


def test_turned_stress():
    """rotated gives the stress on planes along the new axes, and what the equations say."""
    s = Stress([[80, 30], [30, -20]], "MPa")
    turned = s.rotated(25).matrix
    given = dict(sigma_x="80 MPa", sigma_y="-20 MPa", tau_xy="30 MPa", theta=25)
    close(turned[0, 0], eq("stress_on_a_tilted_plane")(**given).to("MPa").value, 43)
    close(turned[0, 1], eq("shear_stress_on_a_tilted_plane")(**given).to("MPa").value, 43)
    close(turned[0, 0], s.normal_stress((cos(pi() * 25 / 180), sin(pi() * 25 / 180))).value, 43)


def test_making_stresses():
    s = Stress([["50 MPa", 0], [0, "20 MPa"]], "kPa")
    assert s.matrix[0, 0] == 50000 and s == Stress([50, 20, 0], "MPa")
    assert (s + s) / 2 == s and (s - s).von_mises == Quantity("0 kPa") and -s == s * -1
    assert Stress([1, 2, 3], "MPa").pressure == Quantity("-2 MPa")
    for bad in ([[1, 2], [3, 4]], [[1, 2, 3]], [1], [["1 m", 0], [0, 0]]):
        raises(ValueError, Stress, bad)
    raises(ValueError, Stress, [1, 2, 3], "m")
    raises(ValueError, s.safety_factor, "1 MPa", "nobody")
    raises(ValueError, Stress([1, 1, 1]).safety_factor, 5)
    steel = elastic_material("steel")
    close(Stress([125, 0, 0], "MPa").safety_factor(steel), 2)
    raises(ValueError, Stress([125, 0, 0], "MPa").safety_factor, elastic_material("glass"))


def test_strains():
    e = Strain([["0.001", "0.0004"], ["0.0004", "-0.0003"]])
    gauges = [0, 60, 120]
    readings = [e.along((cos(pi() * t / 180), sin(pi() * t / 180))) for t in gauges]
    close(Strain.from_gauges(gauges, readings).matrix, e.matrix)
    raises(ValueError, Strain.from_gauges, [0, 180, 90], readings)
    raises(ValueError, Strain.from_gauges, [0, 90], [1, 2])
    field = strain_field(lambda x, y, z: [x * y / 100, y * z / 100, x**2 / 100])
    x, y, z = Num(2), Num(3), Num(5)
    close(field(x, y, z).matrix * 100, Matrix([[y, x / 2, x], [x / 2, z, y / 2], [x, y / 2, 0]]))
    raises(ValueError, strain_field, lambda x, y: [x, y, x])


def test_elastic_constants():
    """Any two constants give all others."""
    names = ["E", "G", "K", "nu", "lame", "M"]
    steel = ElasticMaterial(E="200 GPa", nu="0.3")
    for a, b in itertools.combinations(names, 2):
        same = ElasticMaterial(**{a: getattr(steel, a), b: getattr(steel, b)})
        for name in names:
            close(getattr(same, name) / getattr(steel, name), 1, 45)
    about(steel.lame.to("GPa"), "115.385 GPa", 5)
    for bad in ({"E": 1}, {"E": 1, "nu": "0.5"}, {"E": 1, "nu": -1}, {"E": 1, "G": "0.1"}, {"E": 1, "G": 1, "K": 1},
                {"E": "5 m", "nu": 0}):
        raises(ValueError, ElasticMaterial, **bad)
    raises(TypeError, ElasticMaterial, E=1, mu=1)


def test_hookes_law():
    pick = random.Random(8)
    steel = ElasticMaterial(E="200 GPa", nu="0.3", density=7850, expansion="12e-6 1/K")
    for _ in range(5):
        s = some_stress(pick)
        e = steel.strain(s, heating=30)
        close(steel.stress(e, heating=30).to("MPa").matrix, s.matrix, 40)
        by_hand = eq("hookes law in 3d")(sigma_x=s.principal[0], sigma_y=s.principal[1], sigma_z=s.principal[2],
                                         E=steel.E, nu=steel.nu, alpha=steel.expansion, Delta_T=30)
        close(e.principal[0], by_hand, 43)
    close(steel.s_wave_speed / eq("elastic s wave speed")(G_s=steel.G, rho=7850), 1)
    close(steel.p_wave_speed / eq("elastic p wave speed")(G_s=steel.G, K=steel.K, rho=7850), 1)
    raises(ValueError, lambda: ElasticMaterial(E=1, nu=0).s_wave_speed)
    raises(ValueError, ElasticMaterial(E=1, nu=0).strain, [1, 0, 0], 5)


def test_materials():
    for name in elastic_materials():
        m = elastic_material(name)
        assert m.name == name and m.s_wave_speed < m.p_wave_speed and m.expansion.value > 0
        if m.yield_strength:
            assert m.yield_strength < m.tensile_strength
    assert elastic_material("Aluminium").name == "aluminum 6061-T6"
    raises(ValueError, elastic_material, "cheese")
    raises(ValueError, elastic_material, "ti")


# beams.py

E, I_ = Num(200) * 10**9, Num("8e-6")


def test_known_beams():
    """Against the formulas that every handbook has."""
    L, F, w = Num(4), Num(3000), Num(700)
    ends, first, both = {0: "pin", 4: "roller"}, {0: "fixed"}, {0: "fixed", 4: "fixed"}
    for supports, load, name, at in [
            (first, "F", "cantilever with end load", 4), (first, "w", "cantilever with uniform load", 4),
            (ends, "F", "simple beam with center load", 2), (ends, "w", "simple beam with uniform load", 2),
            (both, "F", "fixed beam with center load", 2), (both, "w", "fixed beam with uniform load", 2)]:
        beam = Beam(L, supports, E=E, I=I_)
        beam = beam.load(F, at=at) if load == "F" else beam.distributed_load(w)
        right = eq(name)(**{load: F if load == "F" else w}, L=L, E=E, I=I_).value
        close(-beam.deflection(at).value, right, 45)
        place, size = beam.max_deflection
        close([place.value, -size.value], [at, right], 40)
    held = Beam(L, {0: "fixed", L: "pin"}).distributed_load(w)
    close(held.reactions[L][0].value, 3 * w * L / 8, 43)
    close([x.value for x in held.max_moment], [0, -w * L**2 / 8], 43)
    three = Beam(L, [(0, "pin"), (2, "pin"), (4, "pin")]).distributed_load(w)
    close(three.reactions[2][0].value, 5 * w * L / 8, 43)
    turned = Beam(L, first, E=E, I=I_).moment_load(500, at=L)       # counterclockwise lifts the end
    close(turned.deflection(L).value, eq("cantilever with end moment")(M=500, L=L, E=E, I=I_).value, 45)
    close(turned.moment(1).value, 500)


def test_beams_balance():
    """Random beams: forces and moments cancel, supports don't move, and each diagram is the derivative
    of the next."""
    pick = random.Random(4)
    for _ in range(12):
        L = Num(pick.randint(3, 9))
        places = sorted(pick.sample(range(0, int(L) + 1), pick.randint(2, 3)))
        supports = {x: pick.choice(["pin", "fixed"]) for x in places}
        F, a, w1, w2, M = pick.randint(-9, 9), pick.randint(0, int(L)), pick.randint(-9, 9), pick.randint(-9, 9), 7
        b, c = sorted(pick.sample(range(0, int(L) + 1), 2))
        beam = (Beam(L, supports, E=1, I=1).load(F, at=a).moment_load(M, at=1)
                .distributed_load(w1, b, c, end_load=w2))
        total = Num(w1 + w2) * (c - b) / 2
        turn = Num(b) * total + Num(c - b)**2 * (w1 + 2 * w2) / 6        # of the spread load around 0
        up = sum(f.value for f, m in beam.reactions.values())
        close(up, F + total, 42)
        turns = sum(at * f.value + m.value for at, (f, m) in beam.reactions.items())
        close(turns + M, F * a + turn, 42)
        for x, kind in supports.items():
            close(beam.deflection(x).value, 0, 40)
            if kind == "fixed":
                close(beam.slope(x).value, 0, 40)
        x, h = Num(pick.randint(0, int(L) - 1)) + Num("0.37"), Num(10)**-15
        for upper, lower in [("deflection", "slope"), ("slope", "moment"), ("moment", "shear")]:
            f, g = beam.curve(upper), beam.curve(lower)
            close((f(x + h) - f(x - h)) / (2 * h), g(x), 25)
        for what, (place, size) in [("moment", beam.max_moment), ("shear", beam.max_shear),
                                    ("deflection", beam.max_deflection)]:
            f = beam.curve(what)
            assert all(abs(f(L * k / 97)) <= abs(size.value) * (1 + Num(10)**-30) for k in range(97)), what


def test_wrong_beams():
    for bad in ({0: "pin"}, {}, {5: "pin", 0: "pin"}, {0: "glue"}, [(0, "pin"), ("0 m", "pin")]):
        raises(ValueError, Beam, 4, bad)
    raises(ValueError, Beam, 0, {0: "fixed"})
    beam = Beam(4, {0: "fixed"})
    raises(ValueError, beam.load, 5, 6)
    raises(ValueError, beam.load, "5 kg", 1)
    raises(ValueError, beam.distributed_load, 5, 3, 3)
    raises(ValueError, beam.load(5, 1).deflection, 1)
    raises(ValueError, beam.curve, "color")
    assert beam.moment(1) == Quantity("0 N m") and beam.max_moment[1] == Quantity("0 N m")
    assert Beam(2, {0: "fixed"}, E=elastic_material("steel"), I=1).load(6, 1)._E == E


def test_examples_of_methods():
    method_examples(Stress, Strain, ElasticMaterial, Beam)


if __name__ == "__main__":
    run(globals())
