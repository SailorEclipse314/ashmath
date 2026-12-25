"""Checks units against their definitions, and the equations of physics by solving each of them for
every letter and against worked examples from textbooks.

Run: python tests/test_physics.py [names of tests] [--python]
"""

import random
from fractions import Fraction

from checks import close, raises, run

from ashmath import *
from ashmath.physics import formulas
from ashmath.physics.equations import _ALL, CONSTANTS, _Law
from ashmath.physics.unit_table import PREFIXES, UNITS, find, read, write

EQUATIONS = [e for e in _ALL.values() if not isinstance(e, _Law)]


def about(ours, text, digits=3):
    """ours must be this quantity, to a few digits like a textbook gives."""
    right = Quantity(text)
    assert isinstance(ours, Quantity) or not right.unit, f"{ours!r} has no unit"
    ratio = ours / right
    assert abs(ratio - 1) < Num(10) ** (1 - digits), f"{ours} is not {text}"


# quantities.py and unit_table.py

def test_reading_units():
    for text, meaning in [
            ("kg m/s^2", "kg m/s^2"), ("kg*m/s**2", "kg m/s^2"), ("m s^-1", "m/s"), ("m/s/s", "m/s^2"),
            ("J/(kg K)", "J/(kg K)"), ("J / kg / K", "J/(kg K)"), ("m²", "m^2"), ("s⁻¹", "1/s"),
            ("N·m", "N m"), ("kilometers", "km"), ("metres", "m"), ("feet", "ft"), ("µm", "um"),
            ("Ω", "ohm"), ("kΩ", "kohm"), ("1/s", "1/s"), ("m^(1/2)", "m^(1/2)"), ("°C", "degC"),
            ("(m/s)^2", "m^2/s^2"), ("hours", "h"), ("", ""), ("m/m", ""), ("light_year", "ly")]:
        assert write(read(text)) == meaning, f"{text}: {write(read(text))}"
    for bad in ["J/kg K", "blah", "m^", "m/", "(m", "m)", "m^x", "3 m", "kkg", "m m2", "/s", "m^(1/0)"]:
        raises(ValueError, read, bad)


def test_every_unit_is_its_own():
    """No unit with a prefix may look like another unit, and all sizes must work."""
    for symbol, unit in UNITS.items():
        assert find(symbol)[1] is unit
        for name in unit.names:
            if " " not in name:
                assert find(name)[1] is unit, name
        assert Quantity(1, symbol).si().unit is not None
    assert find("min")[2] == "min" and find("cd")[2] == "cd" and find("Pa")[2] == "Pa"
    assert find("mm")[0] == -3 and find("MeV")[0] == 6 and len(PREFIXES) == 24


def test_sizes():
    for a, b in [("1 mi", "5280 ft"), ("1 yd", "36 in"), ("1 lb", "16 oz"), ("1 gal", "231 in^3"),
                 ("1 gal", "4 qt"), ("1 qt", "2 pint"), ("1 pint", "16 floz"), ("1 acre", "43560 ft^2"),
                 ("1 kWh", "3.6 MJ"), ("1 atm", "760 torr"), ("1 knot", "1 nmi/h"), ("1 L", "1 dm^3"),
                 ("1 slug", "1 lbf s^2/ft"), ("1 psi", "1 lbf/in^2"), ("1 hp", "550 ft lbf/s"),
                 ("1 T", "10000 gauss"), ("1 Ah", "3600 C"), ("1 rev", "360 deg"),
                 ("60 rpm", "1 rev/s"), ("1 deg", "60 arcmin"), ("1 arcmin", "60 arcsec"),
                 ("1 V", "1 W/A"), ("1 F", "1 A s/V"), ("1 H", "1 ohm s"), ("1 T", "1 kg/(A s^2)"),
                 ("1 Wb", "1 T m^2"), ("1 S", "1 1/ohm"), ("1 Sv", "100 rem"), ("1 t", "1000 kg"),
                 ("1 cal", "4.184 J"), ("1 eV/c^2", "1.602176634e-19 J/c^2")]:
        ours, right = Quantity(a), Quantity(b)
        close((ours / right), 1, 14)
    close(Quantity("1 u").to("MeV/c^2").value, "931.49410372", 7)
    close(Quantity("1 pc").to("ly").value, "3.26156", 5)


def test_temperatures():
    assert Quantity("20 degC").to("K") == Quantity("293.15 K")
    assert str(Quantity("212 degF").to("degC")) == "100 degC"
    assert str(Quantity("0 K").to("degF")) == "-459.67 degF"
    assert str(Quantity("-40 degC").to("degF")) == "-40 degF"
    assert repr(Quantity("30 degC") - Quantity("20 degC")) == "Quantity('10 K')"
    assert repr(Quantity("20 degC") + Quantity("5 K")) == "Quantity('25 degC')"
    assert repr(Quantity("5 K") + Quantity("20 degC")) == "Quantity('25 degC')"
    assert repr(Quantity("20 degC") - Quantity("5 K")) == "Quantity('15 degC')"
    raises(ValueError, lambda: Quantity("20 degC") + Quantity("5 degC"))
    close((Quantity("20 degC") / Quantity("10 degC")), Num("293.15") / Num("283.15"))
    assert Quantity("1 J/(kg degC)") == Quantity("1 J/(kg K)")
    assert Quantity("0 degC") > Quantity("0 degF")


def test_making():
    assert Quantity("5 m") == Quantity(5, "m") == Quantity("5", "m") == Quantity(Quantity("500 cm"), "m")
    assert str(Quantity("5 km", "m")) == "5000 m"
    assert Quantity("6.02 x 10^23 1/mol") == Quantity("6.02e23 mol^-1")
    assert Quantity("1e3m") == Quantity("1 km")
    assert Quantity("-.5 V").value == Num("-0.5") and Quantity("7").unit == ""
    impedance = Quantity("(3+4i) ohm")
    assert abs(impedance) == Quantity("5 ohm") and eval(repr(impedance)) == impedance
    for constant in physical_constants():
        q = Quantity(constant)
        assert q.value == constant.value and q == constant(), constant
        if constant.name not in ("proton_electron_ratio",) and constant.unit:
            assert q.unit
    for bad in ["", "m", "5 blah", "five m"]:
        raises(ValueError, Quantity, bad)
    raises(ValueError, Quantity, "5 m", "s")
    raises(TypeError, Quantity, None)


def test_arithmetic():
    a, b = Quantity("3 m"), Quantity("50 cm")
    assert repr(a + b) == "Quantity('3.5 m')" and repr(b + a) == "Quantity('350 cm')"
    assert repr(a - b) == "Quantity('2.5 m')" and repr(-a) == "Quantity('-3 m')"
    assert repr(a * b) == "Quantity('1.5 m^2')" and a / b == 6 and isinstance(a / b, Num)
    assert 2 * a == a * 2 == a * Num(2) == Num(2) * a == Quantity("6 m")
    assert repr(6 / a) == "Quantity('2 1/m')" and repr(Num(6) / a) == "Quantity('2 1/m')"
    assert Quantity("50 Hz") * Quantity("2 s") == 100
    assert a**2 == Quantity("9 m^2") and a**0 == 1 and repr(a**-1) == \
        "Quantity('0.33333333333333333333333333333333333333333333333333 1/m')"
    assert sqrt(Quantity("9 m^2")) == a == Quantity("9 m^2") ** 0.5 == Quantity("9 m^2") ** Fraction(1, 2)
    assert root(Quantity("27 m^3"), 3) == a
    assert abs(Quantity("-3 m")) == a and +a is a and bool(a) and not Quantity("0 m")
    assert sum([a, b, b]) == Quantity("4 m")
    assert a * speed_of_light == Quantity("899377374 m^2/s")
    for wrong in (lambda: a + Quantity("1 s"), lambda: a + 1, lambda: a < Quantity("1 kg"),
                  lambda: a.to("kg"), lambda: 1 - a):
        raises(ValueError, wrong)
    for wrong in (lambda: a + "1 m", lambda: a ** a, lambda: sin(a), lambda: float(a), lambda: exp(a)):
        raises(TypeError, wrong)
    assert a != Quantity("3 s") and a != 3 and Quantity("1 km") == Quantity("1000 m")
    assert len({Quantity("1 km"), Quantity("1000 m"), Quantity("1 kg")}) == 2
    assert a > b and a >= b and b < a and b <= a and a > 0
    assert f"{a / 7:.3f}" == "0.429 m" and f"{Quantity('1234.5 m'):.2}" == "1200 m" and f"{a}" == "3 m"
    assert Quantity("2 N").dimension == "mass length/time^2"


def test_angles_and_plain_numbers():
    close(sin(Quantity("30 deg")), "0.5")
    close(cos(Quantity("60 deg")), "0.5")
    close(tan(Quantity(pi() / 4, "rad")), 1)
    assert Quantity("180 deg") == pi() and float(Quantity("50 %")) == 0.5
    assert exp(Quantity("0")) == 1 and log(Quantity("100")) == 2
    close(Quantity("1 rev").to("rad").value, 2 * pi())


def test_vectors_and_intervals():
    force = Quantity([3, 4], "N")
    assert abs(force) == Quantity("5 N") and force[0] == Quantity("3 N") and len(force) == 2
    assert [str(x) for x in force] == ["3 N", "4 N"]
    assert force.dot(Quantity([1, 1], "m")).to("J") == Quantity("7 J")
    assert (force / Quantity("2 kg")).si().value == Vector(1.5, 2)
    assert force + force == 2 * force == Vector(2, 2).parts[0] * force
    assert Vector(1, 2) * Quantity("3 m") == Quantity([3, 6], "m") == Quantity("3 m") * Vector(1, 2)
    assert Vector(2, 4) / Quantity("2 s") == Quantity([1, 2], "1/s")
    raises(TypeError, lambda: force * force)
    g = Quantity(Interval("9.7", "9.9"), "m/s^2")
    fall = g * Quantity("2 s") ** 2 / 2
    assert fall.unit == "m" and Num("19.6") in fall.value
    assert 5 * force == Quantity([15, 20], "N")


def test_precision():
    third = Quantity("1 m") / 3
    assert len(str(third.value)) == 52
    Num.precision = 100
    try:
        assert len(str((Quantity("1 m") / 3).value)) == 102
        assert Quantity("180 deg").to("rad").value == pi()
    finally:
        Num.precision = 50


# equations.py

def test_units_of_every_equation():
    for e in EQUATIONS:
        e._check_units()
        assert e.about.endswith(".") and all(e.letters.values()), e.name
    for letter, (value, unit) in CONSTANTS.items():
        if hasattr(value, "unit"):
            assert Quantity(value) == Quantity(value(), unit), letter


def some_values(e, pick):
    """Values for every letter that go together, or None. The first letter is worked out."""
    values = {}
    for letter in [*e._letters, *e._constants]:
        x = e._letters.get(letter)
        start, end = (x.low, x.high) if x and x.high is not None else (Num(0), Num(3))
        values[letter] = start + (end - start) * pick.randint(500, 9500) / 10000
        if x and x.low is None and pick.random() < 0.4:
            values[letter] = -values[letter]
    unknown = pick.choice(list(e._letters))
    del values[unknown]
    found = e.solve(unknown, **values)
    if not found or not found[0]:
        return None
    return {**values, unknown: found[0]}


def test_solving_for_every_letter():
    """From values that go together, leave out one letter at a time and get it back."""
    repeating = {"traveling_wave", "harmonic_position", "harmonic_velocity", "generator_emf"}
    flat = {"oscillator_average_energy", "ising_chain_free_energy"}      # few digits left if k_B is 1
    count = 0
    for e in EQUATIONS:
        if not e._letters:
            continue
        pick = random.Random(e.name)                 # so that new equations don't change the others
        values = next(v for v in (some_values(e, pick) for _ in range(200)) if v)
        for letter, right in values.items():
            others = {n: v for n, v in values.items() if n != letter}
            found = e.solve(letter, **others)
            assert found, f"{e.name}: no {letter}"
            right = right.value if isinstance(right, Quantity) else right
            gaps = [abs((x.value if isinstance(x, Quantity) else x) - right) for x in found]
            assert e.name in repeating or \
                min(gaps) < Num("1e-3" if e.name in flat else "1e-25"), f"{e.name}: {letter}"
            count += 1
    assert count > 3500, count


def test_turned_around():
    """The formulas from rearrange give what solve gives."""
    names = {"pi": pi, "sqrt": sqrt, "root": root, "exp": exp, "ln": ln, "asin": asin, "acos": acos,
             "atan": atan, "sin": sin, "cos": cos, "tan": tan, "log": log, "abs": abs, "sinh": sinh, "cosh": cosh, "tanh": tanh,
             "asinh": asinh, "acosh": acosh, "atanh": atanh}
    for e in EQUATIONS:
        if not e._letters:
            continue
        pick = random.Random(e.name)                 # so that new equations don't change the others
        values = next(v for v in (some_values(e, pick) for _ in range(200)) if v)
        plain = {n: e._in_si(n, v) for n, v in values.items()}
        for letter in e._letters:
            try:
                text = e.rearrange(letter)
            except ValueError as error:
                assert "times" in str(error)
                continue
            x = eval(text.split(" = ")[1], {**names, **plain})
            left, right = (formulas.value(side, {**plain, letter: x}) for side in (e._left, e._right))
            close(left, right, 13)                 # 1/3 in the text is a float


def test_mechanics():
    eq = physics_equation
    about(eq("free fall speed")(h="20 m"), "19.8 m/s")
    about(eq("projectile range")(v_0="30 m/s", theta=45, g="9.8 m/s^2"), "91.8 m")
    angles = eq("projectile range").solve("theta", R="50 m", v_0="30 m/s")
    assert len(angles) == 2
    close(angles[0].value + angles[1].value, 90)
    about(eq("atwood machine acceleration")(m_1="2 kg", m_2="3 kg"), "1.96 m/s^2")
    about(eq("terminal speed")(m="70 kg", C_D=1, rho="1.21 kg/m^3", A="0.7 m^2"), "40.3 m/s")
    about(eq("sliding down a slope").solve("theta", a="0 m/s^2", mu_k="0.5")[0], "26.57 deg", 4)
    about(eq("law of gravitation")(m_1=earth_mass, m_2="70 kg", r=earth_radius), "686 N")
    about(eq("escape speed")(M=earth_mass, R=earth_radius).to("km/s"), "11.2 km/s")
    about(eq("orbital period")(M=solar_mass, r="1 au").to("yr"), "1.000 yr", 4)
    about(eq("keplers third law")(M=earth_mass, T="23.934 h").to("km"), "42164 km", 4)
    about(eq("surface gravity")(M="7.342e22 kg", R="1737 km"), "1.62 m/s^2")
    about(eq("rocket equation")(v_ex="3 km/s", m_0="10 t", m_f="2 t"), "4828 m/s", 4)
    u = [eq(f"elastic_collision_{n}_velocity")(m_1=1, m_2=3, v_1=4, v_2=0) for n in ("first", "second")]
    assert [str(x) for x in u] == ["-2 m/s", "2 m/s"]
    about(eq("rolling down a slope")(theta=30, I="0.4 kg m^2", M="1 kg", R="1 m", g="9.8 m/s^2"),
          "3.5 m/s^2")
    assert [str(x) for x in eq("velocity from displacement").solve("v", v_0=0, a=2, Delta_x=9)] \
        == ["6 m/s", "-6 m/s"]


def test_matter():
    eq = physics_equation
    about(eq("pressure at a depth")(p_0="1 atm", rho="1000 kg/m^3", h="10 m"), "1.994e5 Pa", 4)
    about(eq("buoyant force")(rho="1 g/cm^3", V="2 L"), "19.6 N")
    about(eq("torricellis law")(h="5 m"), "9.90 m/s")
    about(eq("bernoullis equation")(p_1="3 atm", rho="1000 kg/m^3", v_1="2 m/s", v_2="4 m/s", h_1=0,
                                    h_2=0).to("kPa"), "297.98 kPa", 4)
    about(eq("pendulum period")(L="1 m"), "2.006 s", 4)
    about(eq("spring period")(m="0.5 kg", k="200 N/m"), "0.314 s")
    about(eq("string fundamental frequency")(F_T="80 N", mu="0.5 g/m", L="65 cm"), "307.7 Hz", 4)
    about(eq("speed of sound in an ideal gas")(gamma="1.4", T="20 degC", M="28.96 g/mol"), "343 m/s")
    about(eq("sound level")(I="1e-6 W/m^2", I_0="1e-12 W/m^2"), "60 dB")
    about(eq("doppler effect")(f_s="440 Hz", v="343 m/s", v_o=0, v_s="30 m/s"), "482 Hz")


def test_heat():
    eq = physics_equation
    about(eq("specific heat")(m="1 kg", c="4186 J/(kg K)", Delta_T="80 degC").to("kJ"), "334.9 kJ", 4)
    about(eq("mixing temperature")(m_1="1 kg", c_1=4186, T_1="20 degC", m_2="1 kg", c_2=4186,
                                   T_2="80 degC"), "323.15 K", 5)
    about(eq("ideal gas law")(p="1 atm", n="1 mol", T="0 degC").to("L"), "22.414 L", 5)
    about(eq("stefan boltzmann law")(P=solar_luminosity, epsilon=1,
                                     A=4 * pi() * Quantity(solar_radius) ** 2), "5772 K", 4)
    about(eq("carnot efficiency")(T_cold="300 K", T_hot="600 K"), "50 %")
    about(eq("rms_speed_from_molar_mass")(T="300 K", M="28 g/mol"), "517 m/s")
    volumes = eq("van der waals equation").solve("V", p="10 atm", n="1 mol", T="300 K",
                                                 a="0.3640 Pa m^6/mol^2", b="4.267e-5 m^3/mol")
    about(volumes[0].to("L"), "2.359 L", 3)
    assert eq("fahrenheit to celsius")(T_F=212) == 100
    about(eq("adiabatic pressure")(p_1="1 atm", V_1="1 L", V_2="0.5 L", gamma="1.4").to("atm"),
          "2.639 atm", 4)
    about(eq("adiabatic pressure")(p_1="1 atm", V_1="1 L", V_2="0.5 L", p_2="2.639 atm"), "1.4", 4)


def test_electricity():
    eq = physics_equation
    about(eq("coulombs law")(q_1="1 uC", q_2="-1 uC", r="10 cm"), "-0.8988 N", 4)
    about(eq("resistors in parallel")(R_1="6 ohm", R_2="3 ohm"), "2 ohm")
    about(eq("parallel plate capacitor")(kappa=1, A="1 cm^2", d="1 mm").to("pF"), "0.885 pF")
    about(eq("electric energy")(P="100 W", t="24 h").to("kWh"), "2.4 kWh")
    about(eq("magnetic field of a wire")(I="10 A", r="5 cm"), "4.00e-5 T")
    about(eq("cyclotron radius")(m=proton_mass, v="1e6 m/s", q=elementary_charge, B="1 T"), "1.044 cm", 4)
    about(eq("lc frequency")(L="1 mH", C="1 uF").to("kHz"), "5.033 kHz", 4)
    about(eq("acceleration through a voltage")(q=elementary_charge, V="100 V", m=electron_mass),
          "5.93e6 m/s")
    about(eq("faradays law")(N=100, Delta_Phi="0.02 Wb", Delta_t="0.1 s"), "-20 V")
    about(eq("impedance")(R="3 ohm", X_L="8 ohm", X_C="4 ohm"), "5 ohm")
    assert repr(eq("thin lens")(f="10 cm", d_o="5 cm").to("cm")) == "Quantity('-10 cm')"


def test_modern():
    eq = physics_equation
    about(eq("snells law")(n_1=1, theta_1=30, n_2="1.5"), "19.47 deg", 4)
    raises(ValueError, eq("snells law"), n_1="1.5", theta_1=60, n_2=1)          # it can't get out
    about(eq("double slit position")(m=1, wavelength="633 nm", L="2 m", d="0.1 mm"), "12.66 mm", 4)
    about(eq("light_speed_from_fields").solve("c")[0], "299792458 m/s", 9)
    about(eq("time dilation")(t_0="1 s", v="0.6 c"), "1.25 s")
    about(eq("lorentz factor")(gamma=2).to("c"), "0.8660 c", 4)
    about(eq("relativistic momentum")(m=proton_mass, p="1 GeV/c").to("c"), "0.7293 c", 3)
    fast = eq("relativistic momentum")(m=electron_mass, p="50 GeV/c").to("c")   # very near c
    close((1 - fast.value) * 10**11, "5.2224", 4)
    about(eq("velocity addition")(u_1="0.5 c", v="0.5 c").to("c"), "0.8 c")
    about(eq("photon energy from wavelength")(wavelength="500 nm").to("eV"), "2.4797 eV", 4)
    about(eq("photoelectric effect")(f="1e15 Hz", phi="2.3 eV").to("eV"), "1.836 eV", 3)
    about(eq("wiens law")(T=solar_temperature).to("nm"), "502 nm")
    about(eq("compton scattering")(theta=90).to("pm"), "2.426 pm", 4)
    about(eq("hydrogen energy levels")(Z=1, n=1).to("eV"), "-13.606 eV", 5)
    about(eq("rydberg formula")(Z=1, n_1=2, n_2=3).to("nm"), "656.1 nm", 4)
    about(eq("de broglie wavelength from speed")(m=electron_mass, v="1e6 m/s").to("nm"), "0.7274 nm", 4)
    about(eq("particle in a box")(n=1, m=electron_mass, L="1 nm").to("eV"), "0.376 eV")
    about(eq("mass defect")(Z=2, N_n=2, M=alpha_particle_mass).to("MeV/c^2"), "28.296 MeV/c^2", 5)
    about(eq("half_life")(half_life="5730 yr").to("1/yr"), "1.2097e-4 1/yr", 4)
    about(eq("decay with half life")(N="0.25", N_0=1, half_life="5730 yr").to("yr"), "11460 yr", 5)
    wavelengths = eq("plancks law").solve("wavelength", B="1e13 W/m^3", T="5000 K")
    assert len(wavelengths) == 2 and wavelengths[0] < wavelengths[1]


def test_using_equations():
    kinetic = physics_equation("kinetic energy")
    assert kinetic(m=2, v=3) == kinetic(m="2000 g", v=Quantity("10.8 km/h")) == Quantity("9 J")
    assert kinetic(m="0.1", v=1) == Quantity("0.05 J")
    assert physics_equation("weight")(m="10 kg", g="1.62 m/s^2") == Quantity("16.2 N")
    about(physics_equation("pendulum period").solve("g", T="2 s", L="1 m")[0], "9.8696 m/s^2", 5)
    for bad in (lambda: kinetic(m=2), lambda: kinetic(m=2, v=3, K=9), lambda: kinetic(m=2, v="3 kg"),
                lambda: kinetic(m=2, q=1), lambda: kinetic(m=-2, K=9), lambda: kinetic.solve("v", v=1, m=2),
                lambda: kinetic.solve("v", m=2), lambda: kinetic.rearrange("x"),
                lambda: kinetic(m=0, K=9), lambda: physics_equation("nothing at all"),
                lambda: physics_equation("projectile"), lambda: physics_equations(topic="cooking"),
                lambda: physics_equation("gausss law")(), lambda: physics_equation("maxwell_gauss_law")()):
        raises(ValueError, bad)
    assert kinetic.solve("v", m=2, K=-9) == []


def test_finding():
    assert physics_equation("Newton's second law").name == "newtons_second_law"
    assert physics_equation("ohm").formula == "V = I*R"
    assert all(e.topic == "circuits" for e in physics_equations(topic="circuits"))
    assert physics_equation("weight") in physics_equations(letters=["g", "m"])
    assert physics_equation("free fall speed") in physics_equations("falling rest")
    assert physics_equations("xyzzy") == []
    laws = physics_equations("maxwell's equations")
    assert len(laws) == 4 and "curl" in str(laws[3])


def test_your_own_equation():
    e = PhysicsEquation("P = I**2*R", {"P": "W: power", "I": "A signed: current", "R": "ohm: resistance"})
    assert e.solve("I", P=8, R=2) == [Quantity("2 A"), Quantity("-2 A")]
    volume = PhysicsEquation("V = 4*pi*r**3/3 + b*r**2", {"V": "L: volume", "r": "cm: radius", "b": "cm: extra"})
    r = volume(V="1 L", b="1 cm")
    close(4 * pi() * r.value ** 3 / 3 + r.value ** 2, 1000, 40)
    for bad in [("P = I*R", {"P": "W", "I": "A", "R": "ohm"}), ("P = q", {"P": "W"}), ("P + q", {}),
                ("P = I", {"P": "W", "I": "W", "x": "m"}), ("P = I.real", {"P": "W", "I": "W"}),
                ("P = = I", {"P": "W"}), ("P = I(", {"P": "W"}), ("P = open(I)", {"P": "W", "I": "W"})]:
        raises(ValueError, PhysicsEquation, *bad)


if __name__ == "__main__":
    run(globals())
