"""Checks waves on strings, water and drums, and sound, against formulas and the tables of standards.

Run: python tests/test_waves.py [names of tests] [--python]
"""

from checks import close, raises, run

from ashmath import *


# wave_motion.py

def test_traveling_waves():
    u = traveling_waves(lambda x: exp(-x**2), lambda x: x * cos(x), 3)
    close(partial(u, "t", "t")(1, 2), 9 * partial(u, "x", "x")(1, 2), 40)
    close([u(1, 0), partial(u, "t")(1, 0)], [exp(-1), cos(1)], 40)
    # a start without a formula for its integral
    push = lambda x: exp(-x**2) * sin(x**3)
    v = traveling_waves(0, push)
    close(v(1, 2), integral(-1, 3, push) / 2, 12)
    assert v(1, 0) == 0
    assert traveling_waves(2, 3)(5, 7) == 23
    raises(ValueError, traveling_waves, cos, 0, 0)


def test_dispersion():
    sea = DispersionRelation.water()
    k = Num("0.3")
    close(sea.group_velocity(k).value, sea.phase_velocity(k).value / 2)
    shallow = DispersionRelation.water(1).phase_velocity("0.0001")
    close(shallow.value, sqrt(standard_gravity.value), 7)
    ripples = DispersionRelation.water(None, "0.0728", "1000 kg/m^3")
    slowest = minimize(lambda x: ripples(x) / x, 370).value               # 23 cm/s, a known value
    assert Num("0.230") < slowest < Num("0.233")
    metal = DispersionRelation.plasma("1 GHz")
    close((metal.phase_velocity(50) * metal.group_velocity(50)).value / speed_of_light.value**2, 1)
    chain = DispersionRelation.atoms(10, 2, "0.5")
    close(chain(2 * pi()), 2 * sqrt(5))
    assert abs(chain.group_velocity(2 * pi()).value) < Num("1e-45")
    matter = DispersionRelation.matter(electron_mass)
    close(matter.spreading(7).value * electron_mass.value / reduced_planck_constant.value, 1)
    close(sea.wave_number("1 Hz").value, 4 * pi()**2 / standard_gravity.value, 40)
    raises(ValueError, metal.wave_number, "0.9 GHz")
    raises(ValueError, sea.phase_velocity, 0)
    raises(TypeError, DispersionRelation, 3)


def test_packets():
    """For omega = k**2 the packet solves i u' = -u'' exactly. Its real part here, against the integral."""
    group = DispersionRelation(lambda k: k**2).packet(3, "1.5")
    s, x, t = Num("1.5"), Num(4), Num("0.6")
    exact = integral(-7, 13, lambda k: exp(-(k - 3)**2 * s**2 / 2) * cos(k * x - k**2 * t)) * s / sqrt(2 * pi())
    close(group(x, t), exact, 12)


def test_drums():
    drum = Drum(1, 2 * pi())
    for (lines, circles), zero in {(0, 1): "2.4048255577", (1, 1): "3.8317059702", (0, 2): "5.5200781103",
                                   (2, 1): "5.1356223018", (5, 3): "15.7001740797", (0, 5): "14.9309177085"}.items():
        close(drum.frequency(lines, circles).value, zero, 9)
        close(drum.shape(lines, circles)(1, Num("0.3"), Num("0.1")), 0, 40)
    order = [(lines, circles) for _, lines, circles in drum.modes(8)]
    assert order == [(0, 1), (1, 1), (2, 1), (0, 2), (3, 1), (1, 2), (4, 1), (2, 2)]
    assert len(drum.modes(1)) == 1
    raises(ValueError, drum.frequency, 0, 0)
    f = physics_equation("circular drum frequency")(T_l="9 N/m", sigma_m="1 kg/m^2", r="1 m")
    close(f.value, Drum(1, 3).frequency(0, 1).value, 14)


# acoustics.py

def test_levels():
    close(add_sound_levels(70, 70, 70), 70 + 10 * log(Num(3)))
    # the table of IEC 61672, which rounds to a tenth
    for f, right in ((31.5, -39.4), (63, -26.2), (125, -16.1), (250, -8.6), (500, -3.2), (1000, 0), (2000, 1.2),
                     (4000, 1.0), (8000, -1.1), (16000, -6.6)):
        assert abs(a_weighting(f) - Num(right)) < Num("0.16"), f
    raises(ValueError, add_sound_levels)


def test_notes():
    assert note_frequency("A3") == Quantity("220 Hz") and note_frequency("a4", 442) == Quantity("442 Hz")
    assert note_frequency("C#5") == note_frequency("Db5") and note_frequency("B#3") == note_frequency("C4")
    close(note_frequency("E2").value, "82.4068892282", 9)
    for note in ("A4", "C4", "G#7", "D-1", "B0"):
        name, cents = nearest_note(note_frequency(note))
        assert name == note and abs(cents) < Num("1e-40")
    raises(ValueError, note_frequency, "H4")
    raises(ValueError, nearest_note, 0)


def test_rooms():
    room = Room(5, 4, 3, 340)
    close(room.frequency(1, 0, 0).value, 34)
    p = room.shape(1, 2, 1)
    x = [Num(c) for c in ("0.7", "1.1", "0.4")]
    close(-laplacian(p)(*x) / p(*x), (2 * pi() * room.frequency(1, 2, 1).value / 340)**2, 40)
    found = room.modes(30)
    assert len(found) == 30 and found == sorted(found, key=lambda f: f[0].value)
    everything = sorted(room.frequency(l, m, n).value for l in range(9) for m in range(9) for n in range(9))[1:31]
    close([f.value for f, _ in found], everything)
    sabine = physics_equation("sabines formula")(V=room.volume, v=340, A=room.wall_area * Num("0.2"))
    close(room.reverberation_time(0.2).value, sabine.value)
    eyring = physics_equation("eyrings formula")(V=room.volume, v=340, S=room.wall_area, alpha="0.2")
    close(room.reverberation_time(0.2, "eyring").value, eyring.value)
    assert room.reverberation_time(1, "eyring").value == 0
    raises(ValueError, room.reverberation_time, 0)
    raises(ValueError, room.reverberation_time, 2)


def test_walls():
    for layers in ([], [(2000, 3000, 0.1)], [(2000, 3000, 0.1), (1.2, 340, 0.05), (700, 1200, 0.02)]):
        back, through, _ = sound_through_layers(layers, 700)
        close(back + through, 1, 40)
    water, air = ("998 kg/m^3", "1482 m/s"), ("1.204 kg/m^3", "343.2 m/s")
    back, through, lost = sound_through_layers([], 1000, air, water)
    eq = physics_equation("sound transmission")
    z = [Quantity(a) * Quantity(b) for a, b in (air, water)]
    close(through, eq(Z_1=z[0], Z_2=z[1]))
    assert 29 < lost < 30
    law = physics_equation("mass law of walls")(f=500, m_A=23, rho="1.204", v="343.2")
    close(sound_through_layers([("2300", "3200", "0.01")], 500)[2], law, 1)


def test_air():
    """The table of ISO 9613-1 for 10 degC and 70 %, in dB for each km."""
    for k, right in ((-3, "0.411"), (-2, "1.04"), (-1, "1.93"), (0, "3.66"), (1, "9.66"), (2, "32.8"), (3, "117")):
        ours = 1000 * air_absorption(1000 * Num(10)**(Num(3 * k) / 10), "10 degC", "70 %")
        assert abs(ours / Num(right) - 1) < Num("0.006"), (k, ours)
    raises(ValueError, air_absorption, 1000, "10 degC", 120)


def test_equations():
    eq = physics_equation
    def about(q, text, digits=3):
        right = Quantity(text)
        assert abs(q / right - 1) < Num(10)**(1 - digits), f"{q} is not {text}"
    about(eq("shallow water wave speed")(h="4000 m"), "198 m/s")
    k = eq("water wave dispersion").solve("k", omega=2, gamma=0, rho=1000, h=100)[0]
    about(k, "0.408 rad/m")
    about(eq("sound pressure level")(p="1 Pa", p_0="20 uPa"), "94.0")
    about(eq("helmholtz resonator")(v=343, A="3 cm^2", V="0.75 L", L="5 cm"), "154 Hz")
    about(eq("schroeder frequency")(T_60="0.5", V_n=Num(1) / 50), "200")
    about(eq("equal tempered note")(f_0=440, n=-9), "261.63 Hz", 5)
    about(eq("sound pressure and displacement")(p="28 Pa", rho="1.21 kg/m^3", v="343 m/s", omega=2*pi()*1000), "1.07e-5 m")


if __name__ == "__main__":
    run(globals())
