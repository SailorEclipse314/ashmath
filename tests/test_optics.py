"""Checks lenses, films, polarized light, diffraction, laser beams and nonlinear optics against
textbook values and against the same thing worked out another way.

Run: python tests/test_optics.py [names of tests] [--python]
"""

import random

from checks import close, raises, run

from ashmath import *


# glasses.py

def test_indices():
    """The indices for yellow light in tables."""
    for name, o, e in [("air", "1.00028", None), ("water", "1.3334", None), ("fused silica", "1.4585", None),
                       ("BK7", "1.5168", None), ("SF11", "1.7847", None), ("CaF2", "1.4338", None),
                       ("MgF2", "1.3777", "1.3896"), ("sapphire", "1.7682", "1.7601"), ("diamond", "2.4175", None),
                       ("quartz", "1.5442", "1.5533"), ("calcite", "1.6584", "1.4864"),
                       ("BBO", "1.6704", "1.5516"), ("KDP", "1.5095", "1.4684"), ("LiNbO3", "2.3007", "2.2140")]:
        m = OpticalMaterial(name)
        assert abs(m.index("587.6 nm") - Num(o)) < Num("0.0006"), (name, m.index("587.6 nm"))
        assert m.has_two_rays == (e is not None)
        if e:
            assert abs(m.index("587.6 nm", "e") - Num(e)) < Num("0.0012"), (name, m.index("587.6 nm", "e"))
            close(m.index("600 nm", "e", 0), m.index("600 nm"))
    assert set(optical_materials()) == {OpticalMaterial(n.upper()).name for n in optical_materials()}
    close(OpticalMaterial("SF11").abbe_number(), "25.68", 1)
    glass = OpticalMaterial("bk7")
    n = lambda w: glass.index(w)
    w, h = Num("8e-7"), Num("1e-15")
    close(glass.group_index(w), n(w) - w * (n(w + h) - n(w - h)) / (2 * h), 12)
    for bad in (lambda: OpticalMaterial("cheese"), lambda: glass.index("5 um"), lambda: glass.index("600 nm", "e"),
                lambda: glass.index("600 nm", "x"), lambda: glass.index("600 kg")):
        raises(ValueError, bad)


# optics.py

def test_lenses():
    lens = physics_equation("thin lens equation")
    for d in ("30 cm", "7 cm", "1 m"):
        place, size = OpticalSystem().lens("10 cm").image(d)
        close(place.value, lens(f="10 cm", d_o=d).value)
        close(size, -place.value / Quantity(d).to("m").value)
    system = OpticalSystem().space("0.3").surface("0.1", "1.5").space("0.02").surface("-0.2", 1).space("0.1")
    close(det(system.matrix), 1)
    thin = OpticalSystem().surface("0.1", "1.5").surface("-0.2", 1)
    close(thin.focal_length.value, physics_equation("lensmakers equation")(n="1.5", R_1="0.1", R_2="-0.2").value)
    # rays from one point of the object meet in the image
    place, size = system.image(1)
    whole = OpticalSystem().space(1).then(system).space(place)
    ends = [whole.trace("0.01", a)[-1][1] for a in (-1, 0, 2)]
    close(ends, [size / 100] * 3)
    ball = OpticalSystem().surface("0.01", "1.5").space("0.02").surface("-0.01", 1)
    close(ball.back_focal_distance.value, "0.005")
    close(ball.front_focal_distance.value, "0.005")
    assert OpticalSystem().lens(1).image(inf) == (Quantity("1 m"), 0)
    telescope = OpticalSystem().lens(1).space("1.1").lens("0.1")
    raises(ValueError, lambda: telescope.focal_length)
    close(telescope.matrix[1][1], -10)
    raises(ValueError, OpticalSystem().lens(1).image, 1)
    raises(ValueError, OpticalSystem().lens, 0)
    raises(ValueError, OpticalSystem().then, OpticalSystem(2))
    for d, stable in (("0.7", True), ("1.99", True), ("2.01", False)):         # two mirrors with R = 1
        assert OpticalSystem().space(d).mirror(1).space(d).mirror(1).is_stable == stable


def test_refraction():
    a = Num("0.7")
    through, back = refract([sin(a), 0, -cos(a)], [0, 0, 5], 1, "1.5")
    close(through[0], sin(a) / Num("1.5"))
    close(back, Vector(sin(a), 0, cos(a)), 43)
    close(refract([sin(a), 0, -cos(a)], [0, 0, -5], 1, "1.5")[0], through, 43)
    raises(ValueError, refract, [0, 0], [0, 1], 1, 2)


def test_films():
    a, n = Num("0.8"), Num("1.7")
    b = asin(sin(a) / n)
    f = thin_films(1, n, angle=Quantity(a, "rad"))
    close(f.r_s, (cos(a) - n * cos(b)) / (cos(a) + n * cos(b)))
    close(f.r_p, (n * cos(a) - cos(b)) / (n * cos(a) + cos(b)))
    close(f.t_s, 2 * cos(a) / (cos(a) + n * cos(b)))
    close(f.t_p, 2 * cos(a) / (n * cos(a) + cos(b)))
    pick = random.Random(4)
    for _ in range(20):
        r = lambda low, high: Num(str(round(pick.uniform(low, high), 4)))
        layers = [(r(1.1, 3), f"{r(20, 900)} nm") for _ in range(pick.randint(0, 5))]
        end, angle = r(1.1, 3), r(0, 80)
        f = thin_films(1, end, layers, "500 nm", angle)
        close([f.R_s + f.T_s, f.R_p + f.T_p, f.A], [1, 1, 0], 40)
        # the way back lets the same part through
        out = Quantity(asin(sin(Quantity(angle, "deg")) / end), "rad")
        g = thin_films(end, 1, layers[::-1], "500 nm", out)
        close([g.T_s, g.T_p], [f.T_s, f.T_p], 38)
    # light that is caught in glass, and a thin gap that lets some through
    assert thin_films(1.5, 1, angle=60).R == 1 and thin_films(1.5, 1, angle=60).T == 0
    gap = thin_films(1.5, 1.5, [(1, "100 nm")], "600 nm", 60)
    assert 0 < gap.T < 1
    close(gap.R + gap.T, 1, 40)
    silver = thin_films(1, 1.5, [(0.05 + 3.9j, "50 nm")], "600 nm")
    assert 0.9 < silver.R < 1 and silver.A > 0
    etalon = physics_equation("fabry perot transmission")
    d = Num("1.234e-6")
    close(thin_films(1, 1, [(2, d)], "500 nm").T,
          etalon(R=thin_films(1, 2).R, delta=Quantity(8 * pi() * d / Num("5e-7"), "rad")), 40)
    for bad in (lambda: thin_films(1, 2, angle=90), lambda: thin_films(1, 2, [(1, "1 nm")]), lambda: thin_films(1, 0)):
        raises(ValueError, bad)


def test_polarization():
    light = PolarizedLight.linear(20)
    for a in (0, 33, 110):
        close(light.polarizer(a).brightness, cos(Quantity(a - 20, "deg"))**2, 40)
    right, left = PolarizedLight.circular(), PolarizedLight.circular("left")
    assert right.stokes() == Vector(1, 0, 0, 1) and left.ellipse()[1] == -1
    turned = right.wave_plate(180, 17)                      # a half wave plate turns right into left
    assert turned.stokes() == Vector(1, 0, 0, -1)
    s = PolarizedLight(1, 2 + 3j).stokes()
    close(s[0]**2, s[1]**2 + s[2]**2 + s[3]**2, 40)
    close(light.rotate(50).ellipse()[0].value, 70, 40)
    # with the axes along x and y, the ellipse is known
    turn, shape = PolarizedLight(2, -I).ellipse()
    assert turn.value == 0 and shape == Num("0.5")
    raises(ValueError, PolarizedLight.circular, "up")
    raises(ValueError, PolarizedLight(0, 0).ellipse)


def test_diffraction():
    # one slit, by adding up the waves
    w, a, at = Num("5e-7"), Num("2e-6"), Quantity("8 deg")
    k = 2 * pi() / w * sin(at)
    field = integral(-a/2, a/2, lambda x: cos(k * x)) / a
    close(slit_pattern(w, a)(at), field**2, 13)
    grid = slit_pattern(w, a, "5 um", 5)
    close(grid(at), field**2 * abs(sum(exp(I * k * n * Num("5e-6")) for n in range(5)) / 5)**2, 13)
    assert grid(0) == 1 and slit_pattern(w, 0, w, 3)(90) == 1
    # one angle further than the first dark ring, by adding up strips of the hole
    d = Num("1e-5")
    k = 2 * pi() / w * sin(Quantity("4 deg"))
    field = integral(0, pi(), lambda u: sin(u)**2 * cos(k * d / 2 * cos(u))) * 2 / pi()
    close(airy_pattern(w, d)("4 deg"), field**2, 12)
    # a slit is near an edge on both sides if it is wide, and far away it gives slit_pattern
    edge, slit = fresnel_pattern(w, 1, left=0), fresnel_pattern(w, 1, 0, "0.1")
    close(slit("0.0005"), edge("0.0005"), 1)
    far = fresnel_pattern(w, 1000, "-0.001", "0.001")
    close(far("0.1") / far(0), slit_pattern(w, "0.002")(Quantity(Num("1e-4"), "rad")), 3)
    raises(ValueError, slit_pattern, w, a, None, 2)
    raises(ValueError, fresnel_pattern, w, 1)


def test_laser_beams():
    beam = GaussianBeam("1 um", "1 mm", 2)
    close(beam.radius(2 + beam.rayleigh_range.value).value, sqrt(2) / 1000)
    power = integral(0, inf, lambda r: 2 * pi() * r * beam.intensity(5)(r, 7), precision=10)
    close(power, 5, 9)
    # through empty space nothing changes but where z = 0 is
    later = beam.through(OpticalSystem().space(5))
    close([later.waist.value, later.place.value], ["0.001", -3])
    # and a lens focuses to wavelength*f/(pi w), for a beam that is thin compared to its Rayleigh range
    spot = GaussianBeam("1 um", "5 mm").through(OpticalSystem().lens("0.1"))
    close(spot.waist.value * 10**6, Num("0.1") / (pi() * Num("0.005")), 5)
    inside = GaussianBeam("1 um", "10 um").through(OpticalSystem().surface(inf, 2))
    assert inside.index == 2
    close(inside.waist.value, "1e-5")
    # curved mirrors with the shape of the wave send it back into itself
    r = beam.curvature(5)
    round_ = beam.through(OpticalSystem().space(5).mirror(r))
    close([round_.waist.value, round_.place.value], ["0.001", 3], 40)
    raises(ValueError, inside.through, OpticalSystem())


# nonlinear_optics.py

def test_phase_matching():
    """Angles from the data sheets of the crystals."""
    for name, w, second, kind, angle in [("BBO", "1064 nm", None, 1, "22.8"), ("BBO", "1064 nm", None, 2, "32.7"),
                                         ("KDP", "1064 nm", None, 1, "41.2"), ("KDP", "1064 nm", None, 2, "59.1"),
                                         ("BBO", "532 nm", None, 1, "47.6"), ("BBO", "1064 nm", "532 nm", 1, "31.3")]:
        found = phase_matching(name, w, second, kind)
        assert abs(found["angle"].value - Num(angle)) < Num("0.15"), (name, kind, found["angle"])
        n1, n2, n3 = found["indices"]
        w1, w2 = (Quantity(x or w).to("m").value for x in (w, second))
        close(n3 / found["wavelength"].value * w1, n1 + n2 * w1 / w2, 40)
    for bad in (("BK7", "1 um"), ("quartz", "1 um"), ("BBO", "400 nm", "600 nm", 3)):
        raises(ValueError, phase_matching, *bad)


def test_second_harmonic():
    """Against the equations of the two waves, solved step by step."""
    args = dict(length="5 mm", wavelength="1 um", d_eff="2 pm/V", index="1.6", index_2="1.62")
    weak = second_harmonic("1 kW/cm^2", **args)
    rate = physics_equation("second harmonic efficiency")(I="1 kW/cm^2", L="5 mm", wavelength="1 um", d="2 pm/V", n="1.6")
    close(weak / (rate * Num("1.6") / Num("1.62")), 1, 5)
    for out in (0, 300, 2000):
        G = sqrt(second_harmonic("1 mW/m^2", **args) * 10**15)          # the rate for 1e12 W/m^2
        s = Num(out) * Num("0.005")
        # u' = -G v conj(u) e, v' = G u^2 conj(e)
        def change(z, a, b, c, d):
            u, v, e = Num(a) + I*b, Num(c) + I*d, exp(I * s * z)
            p, q = -G * v * conjugate(u) * e, G * u * u / e
            return Vector(p.real, p.imag, q.real, q.imag)
        end = solve_ode(change, 0, [1, 0, 0, 0], precision=10, method="extrapolation")(1)
        close(second_harmonic("1e12 W/m^2", mismatch=out, **args), end[2]**2 + end[3]**2, 8)
    assert second_harmonic(0, **args) == 0


def test_wave_mixing():
    w1, w2 = Num("8e-7"), Num("1.2e-6")
    mix = wave_mixing(["1e13", "2e13", "1e12"], [w1, w2], [1.6, 1.6, 1.65], "2 pm/V", "4 mm", 500, 30)
    w3 = 1 / (1 / w1 + 1 / w2)
    a, b = mix(0), mix("4 mm")
    close(a / 10**13, Vector(1, 2, "0.1"), 9)
    close(sum(b) / sum(a), 1, 8)                                        # energy stays, and photons
    close((b[0] - a[0]) * w1 / 10**6, (b[1] - a[1]) * w2 / 10**6, 5)
    close((b[0] - a[0]) * w1 / 10**6, -(b[2] - a[2]) * w3 / 10**6, 5)
    # a strong pump: the signal grows with cosh^2
    pump = Num("1e13")
    mix = wave_mixing([1, 0, pump], [w1, w2], [1.6, 1.6, 1.6], "2 pm/V", "5 mm", precision=18)
    rate = sqrt(8 * pi()**2 * Num("2e-12")**2 * pump / (Medium().epsilon * speed_of_light.value * Num("1.6")**3 * w1 * w2))
    close(mix("5 mm")[0], cosh(rate * Num("0.005"))**2, 6)
    raises(ValueError, wave_mixing, [0, 0, 0], [w1, w2], [1, 1, 1], 1, 1)


def test_fiber():
    bell = lambda t: exp(-t**2 / 2)
    spread = fiber_pulse(bell, 1, 1, 2, 0, window=40)                   # width sqrt(1 + 4)
    close(spread.peak_power.value, 1 / sqrt(5), 10)
    close(spread.duration, 2 * sqrt(5 * ln(2)), 3)
    close(spread.energy.value, sqrt(pi()), 10)
    close(fiber_pulse(bell, 1, 1, 2, 0, loss=3, window=40).energy.value, sqrt(pi()) * exp(-3), 10)
    still = fiber_pulse(bell, 1, 1, 0, 5)
    close(still.peak_power.value, 1, 10)                                # only new colors
    assert sum(b for f, b in still.spectrum if abs(f) > 0.5) > 20 * sum(
        b for f, b in fiber_pulse(bell, 0).spectrum if abs(f) > 0.5)
    # a soliton of order 2 has its first shape again after pi/2, and 4 times the peak halfway
    two = lambda t: 2 / cosh(t)
    close(fiber_pulse(two, pi() / 2, 1, -1, 1, steps=2000, points=256).peak_power.value, 4, 2)
    close(fiber_pulse(two, pi() / 4, 1, -1, 1, steps=2000, points=256).peak_power.value, 16, 2)
    # red light is behind where red is slower: a ramp in the phase moves the pulse
    moved = fiber_pulse(lambda t: bell(t) * exp(-I * t), 1, 1, 3, 0, window=40)
    top = max(zip(moved.powers, moved.times))[1]
    close(top, 3, 1)
    raises(ValueError, fiber_pulse, bell, 1, points=500)


# light_and_sound.py

def test_equations():
    eq = physics_equation
    def about(q, text, digits=3):
        assert abs(q / Quantity(text) - 1) < Num(10)**(1 - digits), f"{q} is not {text}"
    about(eq("larmor formula")(q=elementary_charge, a="1e20 m/s^2"), "5.71e-14 W")
    about(eq("plasma frequency")(n_e="1e18 1/m^3"), "5.64e10 rad/s")
    about(eq("coaxial cable impedance")(epsilon_r="2.25", a="0.45 mm", b="1.5 mm"), "48.1 ohm")
    about(eq("impedance of a medium")(mu_r=1, epsilon_r=1), "376.7 ohm", 4)
    about(eq("fiber v number")(a="4.1 um", wavelength="1.55 um", NA="0.12"), "1.994", 4)
    about(eq("critical power of self focusing")(wavelength="800 nm", n="1.45", n_2="2.7e-20 m^2/W").to("MW"), "2.42 MW")
    about(eq("raman shift")(wavelength="532 nm", nu="520 1/cm").to("nm"), "547.1 nm", 4)
    about(eq("grating resolving power")(wavelength="589.3 nm", Delta_wavelength="0.6 nm", m=1), "982", 3)
    about(eq("sum frequency")(wavelength_1="1064 nm", wavelength_2="532 nm").to("nm"), "354.67 nm", 5)


if __name__ == "__main__":
    run(globals())
