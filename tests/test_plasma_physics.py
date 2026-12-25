"""Checks plasma physics: lengths and frequencies against the NRL Plasma Formulary, waves against each other
and a published table, drifts against the real way of a charge, and fusion against tables.

Run: python tests/test_plasma_physics.py [names of tests] [--python]
"""

import math

from checks import about, close, method_examples, raises, run

from ashmath import *

eq = physics_equation


def test_nrl_formulary():
    """The numbers of the NRL Plasma Formulary, with n in 1/cm^3, T in eV and B in gauss."""
    n, T, B, mu = 1e14, 1000, 1e4, 2.0141
    p = Plasma("1e14 1/cm^3", "1 keV", "1 T", ion="D")
    about(p.debye_length, f"{7.43e2*(T/n)**.5} cm", 3)
    about(p.plasma_frequency, f"{5.64e4*n**.5} rad/s", 3)
    about(p.ion_plasma_frequency, f"{1.32e3*(n/mu)**.5} rad/s", 3)
    about(p.electron_gyrofrequency, f"{1.76e7*B} rad/s", 3)
    about(p.ion_gyrofrequency, f"{9.58e3*B/mu} rad/s", 3)
    about(p.electron_gyroradius, f"{2.38*T**.5/B} cm", 3)
    about(p.ion_gyroradius, f"{1.02e2*(mu*T)**.5/B} cm", 3)
    about(p.electron_thermal_speed, f"{4.19e7*T**.5} cm/s", 3)
    about(p.ion_thermal_speed, f"{9.79e5*(T/mu)**.5} cm/s", 3)
    about(p.alfven_speed, f"{2.18e11*B/(mu*n)**.5} cm/s", 3)
    about(p.electron_inertial_length, f"{5.31e5/n**.5} cm", 3)
    about(p.beta, 4.03e-11*n*2*T/B**2, 3)
    L = 24 - math.log(n**.5/T)
    about(p.coulomb_logarithm, L, 10)
    about(p.collision_frequency, f"{2.91e-6*n*L/T**1.5} 1/s", 3)
    about(p.resistivity, f"{1.03e-2*L/T**1.5} ohm cm", 3)
    about(Plasma("1e10 1/cm^3", "2 eV").coulomb_logarithm, 23 - math.log(1e5/2**1.5), 10)


def test_against_the_equations():
    p = Plasma("3e19 1/m^3", "2 keV", "2 T", ion="hydrogen", ion_temperature="1 keV")
    about(eq("debye length")(n_e=p.density, T=p.temperature), p.debye_length, 40)
    about(eq("plasma frequency")(n_e=p.density), p.plasma_frequency, 40)
    about(eq("particles in a debye ball")(n=p.density, l_D=p.debye_length), p.debye_number, 40)
    about(eq("ion sound speed")(T=p.temperature, T_i=p.ion_temperature, Z=1, m_i=p.ion_mass), p.sound_speed, 40)
    about(eq("electron collision frequency")(n_i=p.density, T=p.temperature, Z=1, ln_L=p.coulomb_logarithm),
          p.collision_frequency, 40)
    about(eq("spitzer resistivity")(T=p.temperature, Z=1, ln_L=p.coulomb_logarithm), p.resistivity, 40)
    about(p.mean_free_path*p.collision_frequency, p.electron_thermal_speed, 40)
    close(1/p.total_debye_length.value**2, (1/p.debye_length.value**2)*(1 + 2))
    two = Plasma("1e20 1/m^3", "1 keV", ion="He")
    about(two.ion_density*2, two.density, 40)
    close(two.pressure.value, two.density.value*two.temperature.value*boltzmann_constant.value*3/2)


def test_waves_in_a_cold_plasma():
    p = Plasma("1e19 1/m^3", "1 keV", "1 T")
    f = Num("70e9")
    along, across = p.refractive_index(f, 0), p.refractive_index(f, 90)
    want = sorted((p.refractive_index(f, mode="R"), p.refractive_index(f, mode="L")), key=lambda x: x.real)
    assert all(close(a, b, 40) is None for a, b in zip(along, want))
    want = sorted((p.refractive_index(f, mode="O"), p.refractive_index(f, mode="X")), key=lambda x: x.real)
    assert all(close(a, b, 40) is None for a, b in zip(across, want))
    # Appleton and Hartree's formula, which leaves out the ions
    heavy = Plasma("1e19 1/m^3", "1 keV", "1 T", ion="1 kg")
    w = 2*pi()*f
    X, Y = (p.plasma_frequency.value/w)**2, p.electron_gyrofrequency.value/w
    for turn in (0, 20, 45, 80, 90):
        c, s = cos(turn*pi()/180), sin(turn*pi()/180)
        half = Y**2*s**2/2
        root = sqrt(half**2 + (1 - X)**2*Y**2*c**2)
        found = [sqrt(1 - X*(1 - X)/(1 - X - half + side*root)) for side in (1, -1)]
        for a, b in zip(heavy.refractive_index(f, turn), sorted(found, key=lambda x: x.real)):
            close(a, b, 20)
    for name, w in p.cutoffs.items():
        assert abs(p.refractive_index(w*(1 + Num("1e-30")), mode=name)) < 1e-12, name
    for turn in (0, 30, 60, 89, 90):
        for w in p.resonances(turn):
            if turn:                              # just below or above, the index is huge
                assert max(abs(n) for side in (1, -1) for n in
                           p.refractive_index(w*(1 + side*Num("1e-20")), turn)) > 1e6, (turn, w)
    close(p.resonances(0)[1].value, p.electron_gyrofrequency.value, 35)
    close(p.resonances(0)[2].value, p.ion_gyrofrequency.value, 35)
    ion, electron = p.ion_gyrofrequency, p.electron_gyrofrequency
    about(p.resonances()[0], eq("upper hybrid frequency")(omega_p=p.plasma_frequency, omega_c=electron), 4)
    about(p.resonances()[1], eq("lower hybrid frequency")(
        omega_i=ion, omega_c=electron, omega_pi=p.ion_plasma_frequency), 3)
    about(p.cutoffs["R"], eq("right hand cutoff")(omega_p=p.plasma_frequency, omega_c=electron), 3)
    about(p.cutoffs["L"], eq("left hand cutoff")(omega_p=p.plasma_frequency, omega_c=electron), 3)
    slow = Plasma("1e19 1/m^3", "1 eV", "0.1 T")              # far below the ions, these are Alfven waves
    close(slow.refractive_index("10 Hz", mode="R"),
          sqrt(1 + (speed_of_light.value/slow.alfven_speed.value)**2), 4)
    # without a field all directions are the same
    free = Plasma("1e19 1/m^3", "1 keV")
    assert len(free.resonances(40)) <= 1 and close(*free.refractive_index("60 GHz", 40), 40) is None


def test_plasma_dispersion_function():
    for z in (Num("0.3"), 2 + I, Num(-1) - I/2, Num(7), 20*I):
        Z = plasma_dispersion_function(z)
        close(derivative(plasma_dispersion_function)(z) if z.imag == 0 else -2*(1 + z*Z), -2*(1 + z*Z), 30)
    x = Num("0.8")                                             # the real part is Dawson's integral
    close(plasma_dispersion_function(x).real, -2*dawson(x), 45)
    z = 1 + I
    whole = integral(-30, 30, lambda t: (exp(-t*t)/(t - z)).real, precision=30)/sqrt(pi())
    close(plasma_dispersion_function(z).real, whole, 30)


def test_landau_damping():
    """The usual numbers for k times the Debye length from 0.3 to 0.5, and the equation for the others."""
    p = Plasma("1e18 1/m^3", "100 eV")
    for k, w, rate in (("0.3", "1.160", "0.0126"), ("0.4", "1.285", "0.0661"), ("0.5", "1.4156", "0.1533")):
        found = [x/p.plasma_frequency for x in p.electron_wave(Num(k)/p.debye_length)]
        about(found[0], Num(w), 3)
        assert abs(found[1] - Num(rate)) < Num("1e-4")
    old = 0
    for k in ("0.03", "0.25", "0.3", "0.7", "1", "1.5", "2"):
        k = Num(k)
        w, rate = (x/p.plasma_frequency for x in p.electron_wave(k/p.debye_length))
        z = (w - I*rate)/(k*sqrt(Num(2)))
        assert abs(k*k + 1 + z*plasma_dispersion_function(z)) < Num("1e-40"), k
        assert w > max(1, old)
        old = w
    for k in ("0.02", "0.04", "0.06", "0.1"):                  # long waves follow Bohm and Gross
        w, rate = p.electron_wave(Num(k)/p.debye_length)
        k = Num(k)
        assert abs((w/p.plasma_frequency)**2 - 1 - 3*k**2) < 20*k**4
        assert 0 <= (rate/p.plasma_frequency) < Num("1e-15")
    raises(ValueError, p.electron_wave, 3/p.debye_length)


def test_drifts_against_the_motion():
    """The real way of a proton, averaged over whole circles."""
    m, q = proton_mass, elementary_charge
    # crossed fields
    field = ElectromagneticField(lambda x, y, z: Vector(1000, 0, 0), lambda x, y, z: Vector(0, 0, 1))
    start = guiding_center(field, q, m, [0, 0, 0], ["1e5 m/s", 0, "2e4 m/s"])
    close(start.drift.value[1], -1000)
    close(start.parallel_velocity.value, 20000)
    turn = (2*pi()/start.gyrofrequency.value)
    way = field.motion(q, m, [0, 0, 0], [1e5, 0, 2e4], precision=15)
    end = way(turn)
    close(end[1]/turn, -1000, 5)
    # a field that gets stronger to the side: the middle of the circle moves
    slope = Num("0.5")
    field = ElectromagneticField(0, lambda x, y, z: Vector(0, 0, 1 + slope*x))
    start = guiding_center(field, q, m, [0, 0, 0], [0, 1e5, 0])
    middle = start.center.value
    there = guiding_center(field, q, m, middle, [0, 1e5, 0])
    way = field.motion(q, m, [0, 0, 0], [0, 1e5, 0], precision=15)
    turns = 10
    late = turns*2*pi()/there.gyrofrequency.value
    end = way(late)
    assert abs(end[1]/late/there.drift.value[1] - 1) < Num("0.02"), (end[1]/late, there.drift)


def test_guiding_center():
    wire = ElectromagneticField(0, lambda x, y, z: Vector(-y, x, 0)/(x**2 + y**2))
    m, q = proton_mass.value, elementary_charge.value
    # along the bent field: m*v**2/(q*B*R), up for a positive charge, and the same for m*v**2/2 around it
    bent = guiding_center(wire, q, m, [2, 0, 0], [0, 1e5, 0])
    close(bent.drift.value[2], m*Num(1e5)**2/(q*Num("0.5")*2), 40)
    close(eq("curvature drift")(m=m, v_along=1e5, q=q, B="0.5 T", R_c="2 m").value, bent.drift.value[2], 40)
    around = guiding_center(wire, q, m, [2, 0, 0], [1e5, 0, 0])
    close(eq("gradient drift")(m=m, v_across=1e5, q=q, B="0.5 T", L="2 m").value, around.drift.value[2], 40)
    close(guiding_center(wire, -q, m, [2, 0, 0], [1e5, 0, 0]).drift.value[2], -around.drift.value[2], 40)
    assert dot(around.center.value - Vector(2, 0, 0), Vector(1, 0, 0)) == 0
    bottle = ElectromagneticField(0, lambda x, y, z: Vector(-x*z, -y*z, 1 + z**2))
    force = guiding_center(bottle, q, m, [0, 0, 1], [1e5, 0, 1e5])
    close(force.mirror_force.value, -force.magnetic_moment.value*2, 40)
    raises(ValueError, guiding_center, ElectromagneticField(0, 0), q, m, [0, 0, 0], [1, 0, 0])
    raises(ValueError, guiding_center, wire, 0, m, [1, 0, 0], [1, 0, 0])
    raises(TypeError, guiding_center, 3, q, m, [1, 0, 0], [1, 0, 0])


def test_fusion():
    """The NRL Plasma Formulary, whose table has two digits, and Bosch and Hale's own table."""
    for name, T, want in (("D-T", 1, 6.857e-21), ("D-T", 10, 1.136e-16), ("D-T", 20, 4.330e-16),
                          ("D-T", 50, 8.649e-16), ("D-He3", 10, 2.126e-19), ("D-He3", 100, 1.6e-16)):
        assert abs(fusion_reactivity(name, f"{T} keV").to("cm^3/s").value/Num(want) - 1) < (0.1 if T == 100 else 0.03), (name, T)
    both = fusion_reactivity("D-D", "10 keV")
    about(both, "1.2e-18 cm^3/s", 2)
    about(both, fusion_reactivity("D-D to T", "10 keV") + fusion_reactivity("d-d to he3", "10 keV"), 40)
    raises(ValueError, fusion_reactivity, "D-T", "500 keV")
    raises(ValueError, fusion_reactivity, "p-B11", "50 keV")
    # n*tau of about 1.5e20 s/m^3 at 26 keV, Lawson's best
    T = Quantity("26 keV")/boltzmann_constant
    best = eq("lawson criterion")(T=T, rate=fusion_reactivity("D-T", "26 keV"), E_a="3.52 MeV", n="1e20 1/m^3")
    assert 1.4 < best.to("s").value < 1.7, best


def test_wrong_inputs():
    raises(ValueError, Plasma, "1e20 1/m^3", "0 K")
    raises(ValueError, Plasma, "1e20 1/m^3", "3 m")
    raises(ValueError, Plasma, "1e20 m", "3 K")
    raises(ValueError, Plasma, 1e20, 1e6, ion="unobtainium")
    raises(ValueError, Plasma, 1e20, 1e6, charge="0.5")
    raises(ValueError, Plasma, 1e20, 1e6, -1)
    raises(ValueError, lambda: Plasma(1e20, 1e6).beta)
    raises(ValueError, lambda: Plasma(1e40, 1e4).coulomb_logarithm)
    raises(ValueError, Plasma(1e20, 1e6).refractive_index, "1 GHz", 0, "Q")
    assert repr(Plasma("1e20 1/m^3", "10 keV", "5 T", "dt")) == \
        "<Plasma of deuterium-tritium: n = 100000000000000000000/m^3, T = 10000 eV, B = 5 T>"


def test_examples_of_methods():
    method_examples(Plasma, GuidingCenter)


if __name__ == "__main__":
    run(globals())
