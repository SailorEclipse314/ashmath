"""Checks the mathematical constants against published digits and their definitions,
and the physical ones against each other.

Run: python tests/test_constants.py [names of tests] [--python]
"""

from checks import close, raises, run

import ashmath
from ashmath import *
from ashmath.constants import mathematical

DIGITS = {                       # as published, mostly in the OEIS
    golden_ratio: "1.61803398874989484820458683436563811772030917980576",
    silver_ratio: "2.41421356237309504880168872420969807856967187537694",
    plastic_ratio: "1.32471795724474602596090885447809734073440405690173",
    lemniscate_constant: "2.62205755429211981046483958989111941368275495143162",
    gauss_constant: "0.83462684167407318628142973279904680899399301349034",
    omega_constant: "0.56714329040978387299996866221035554975381578718651",
    feigenbaum_delta: "4.66920160910299067185320382046620161725818557747576",
    feigenbaum_alpha: "2.50290787509589282228390287321821578638127137672714",
    khinchin_constant: "2.68545200106530644530971483548179569382038229399446",
    levy_constant: "3.27582291872181115978768188245384386360847552598237",
    glaisher_constant: "1.28242712910062263687534256886979172776768892732500",
    soldner_constant: "1.45136923488338105028396848589202744949303228364801",
    meissel_mertens_constant: "0.26149721284764278375542683860869585905156664826119",
    twin_prime_constant: "0.66016181584686957392781211001455577843262336028473",
    artin_constant: "0.37395581361920228805472805434641641511162924860615",
    mills_constant: "1.30637788386308069046861449260260571291678458515671",
    landau_ramanujan_constant: "0.76422365358922066299069873125009232811679054139340",
    sierpinski_constant: "2.58498175957925321706589358738317116008805165185263",
    gompertz_constant: "0.59634736232319407434107849936927937607417786015254",
    catalan_constant: "0.91596559417721901505460351493238411077414937428167",
    apery_constant: "1.20205690315959428539973816151144999076498629234049",
    golomb_dickman_constant: "0.62432998854355087099293638310083724417964262018052",
    fransen_robinson_constant: "2.80777024202851936522150118655777293230808592093019",
    erdos_borwein_constant: "1.60669515241529176378330152319092458048057967150575",
    reciprocal_fibonacci_constant: "3.35988566624317755317201130291892717968890513373196",
    dottie_number: "0.73908513321516064165531208767387340401341175890075",
    laplace_limit: "0.66274341934918158097474209710925290705623354911502",
    gelfond_constant: "23.1406926327792690057290863679485473802661062426002",
    gelfond_schneider_constant: "2.66514414269022518865029724987313984827421131371465",
    parabolic_constant: "2.29558714939263807403429804918949038759783220363858",
    square_ice_constant: "1.53960071783900203869106341467188654839360467005366",
    madelung_constant: "1.74756459463318219063621203554439740348516143662474",
}


# mathematical.py

def test_digits():
    for constant, digits in DIGITS.items():
        close(constant(), digits, 48)
    assert len(DIGITS) + 3 == len(mathematical.__all__)            # the next test has 3
    close(euler_gamma(), "0.57721566490153286060651209008240243104215933593992", 48)


def test_known_by_their_digits():
    assert str(liouville_constant()) == "0.110001000000000000000001"
    assert str(champernowne_constant()).startswith("0.1234567891011121314151617181920212223")
    assert str(copeland_erdos_constant()).startswith("0.23571113171923293137414347535961677173")


def test_more_digits():
    """The first digits must not change when more are asked for, or fewer."""
    slow = ("feigenbaum_delta", "feigenbaum_alpha", "golomb_dickman_constant")
    for name in mathematical.__all__:
        constant = getattr(ashmath, name)
        short = constant()
        Num.precision = 60 if name in slow else 100
        try:
            long = constant()
            assert len(str(long)) > 55 or name == "liouville_constant"
            Num.precision = 20
            assert len(str(constant())) <= 23
        finally:
            Num.precision = 50
        close(short, long, 48)
        assert constant() == short


def test_right_to_the_last_digit():
    """The sums over the primes enlarge rounding errors, more so with more digits."""
    for constant in (twin_prime_constant, artin_constant):
        Num.precision = 100
        short = constant()
        Num.precision = 120
        close(short, constant(), 99)
        Num.precision = 50


def test_definitions():
    x = golden_ratio()
    close(x * x, x + 1)
    x = plastic_ratio()
    close(x**3, x + 1)
    close([lemniscate_constant(), gauss_constant()], [pi() / agm(1, sqrt(2)), 1 / agm(1, sqrt(2))])
    x = omega_constant()
    close(x * exp(x), 1)
    close(li(soldner_constant()), 0)
    x = dottie_number()
    close(cos(x), x)
    x = laplace_limit()
    close(x * exp(sqrt(1 + x * x)), 1 + sqrt(1 + x * x))
    close(gompertz_constant(), -e() * ei(-1))
    close(ln(glaisher_constant()), Num(1) / 12 - derivative(zeta)(-1), 40)
    close(sum(Num(1) / fibonacci(n) for n in range(1, 260)), reciprocal_fibonacci_constant())
    close(sum(Num(1) / (2**n - 1) for n in range(1, 170)), erdos_borwein_constant())


def test_primes_in_constants():
    Num.precision = 80
    a = mills_constant()
    for n, p in enumerate((2, 11, 1361, 2521008887, 16022236204009818131831320183), 1):
        assert floor(a ** 3**n) == p and isprime(p)
    Num.precision = 50
    # the first primes give a few digits
    twin, artin, mertens = Num(1), Num(1), -ln(ln(20000))
    for p in sieve(20000):
        twin *= 1 - Num(1) / (p - 1) ** 2 if p > 2 else 1
        artin *= 1 - Num(1) / (p * (p - 1))
        mertens += Num(1) / p
    close([twin, artin], [twin_prime_constant(), artin_constant()], 5)
    close(mertens, meissel_mertens_constant(), 3)


def test_feigenbaum_by_doubling():
    """delta from r*x*(1 - x) itself: where 1/2 comes back after 1, 2, 4, 8, ... steps."""
    def back(r, steps):                                  # x - 1/2 there, and its slope by r
        x, slope = 0.5, 0.0
        for _ in range(steps):
            x, slope = r * x * (1 - x), x * (1 - x) + r * (1 - 2 * x) * slope
        return x - 0.5, slope
    found = [2.0, 1 + 5**0.5]
    delta = 4.7
    for k in range(2, 9):
        r = found[-1] + (found[-1] - found[-2]) / delta
        for _ in range(20):
            gap, slope = back(r, 2**k)
            r -= gap / slope
        found.append(r)
        delta = (found[-2] - found[-3]) / (found[-1] - found[-2])
    close(delta, feigenbaum_delta(), 4)


def test_in_formulas():
    assert str(formula(lambda x: golden_ratio() * x)) == "lambda x: (x + x*sqrt(5))/2"
    mathematical._kept.clear()                           # worked out while a formula is read
    f = derivative(lambda x: omega_constant() * x**2 + khinchin_constant() * feigenbaum_alpha())
    close(f(3), 6 * omega_constant())
    close(khinchin_constant(), DIGITS[khinchin_constant], 48)
    assert derivative(lambda t: speed_of_light() * t**2)(1) == Quantity(2 * 299792458, "m/s")
    close(derivative(lambda t: speed_of_light.value * t**2)(1), 2 * 299792458)
    close(integral(0, 1, lambda x: omega_constant() * x), omega_constant() / 2, 14)


def test_in_proofs():
    root, = proven_roots(lambda x: x**2 - x - 1 + 0 * golden_ratio(), 0, 5).proven
    assert golden_ratio() in root
    root, = proven_roots(lambda x: x - reduced_planck_constant.value, -1, 1).proven
    assert reduced_planck_constant.value in root
    raises(TypeError, proven_roots, lambda x: x - khinchin_constant(), 2, 3)


# physical.py

def agree(a, b, uncertainty):
    """Two values that should be the same, as far as they are known."""
    assert abs(a - b) <= 2 * abs(uncertainty), f"{a} is not {b}"


def test_exact_physical():
    """The digits NIST gives for those that are worked out."""
    for constant, digits in (
            (reduced_planck_constant, "1.054571817e-34"), (gas_constant, "8.314462618"),
            (faraday_constant, "96485.33212"), (stefan_boltzmann_constant, "5.670374419e-8"),
            (first_radiation_constant, "3.741771852e-16"),
            (second_radiation_constant, "1.438776877e-2"),
            (wien_wavelength_constant, "2.897771955e-3"),
            (wien_frequency_constant, "5.878925757e10"),
            (magnetic_flux_quantum, "2.067833848e-15"), (conductance_quantum, "7.748091729e-5"),
            (josephson_constant, "483597.8484e9"), (von_klitzing_constant, "25812.80745"),
            (molar_volume, "22.41396954e-3"), (loschmidt_constant, "2.686780111e25")):
        assert constant.is_exact and not constant.uncertainty()
        assert 0 <= constant.value / Num(digits) - 1 < Num("1e-8"), constant
    assert light_year() == speed_of_light() * Quantity("365.25 day")
    close(parsec() / light_year(), "3.2615637771674333", 15)
    old = reduced_planck_constant()
    Num.precision = 80
    try:
        assert len(str(reduced_planck_constant.value)) > 80
    finally:
        Num.precision = 50
    assert reduced_planck_constant() == old


def test_measured_physical():
    """Known equations between them, which a typing error in a number or a unit would break."""
    c, h, hbar, q = speed_of_light(), planck_constant(), reduced_planck_constant(), elementary_charge()
    alpha, m, G = fine_structure_constant(), electron_mass(), gravitational_constant()
    k, eps, mu = boltzmann_constant(), vacuum_permittivity(), vacuum_permeability()

    def same(constant, value, off="1e-9"):
        """off is how well the value is known, for its size."""
        agree(constant(), value, constant.uncertainty() + abs(value) * Num(off))
        assert not constant.unit or Quantity(1, constant.unit).si().unit == value.si().unit

    same(vacuum_permittivity, q**2 / (2 * alpha * h * c))
    same(vacuum_permeability, 1 / (eps * c**2))
    same(vacuum_impedance, mu * c)
    same(rydberg_constant, alpha**2 * m * c / (2 * h))
    same(bohr_radius, hbar / (m * c * alpha))
    same(hartree_energy, alpha**2 * m * c**2)
    same(electron_radius, alpha**2 * bohr_radius())
    same(thomson_cross_section, 8 * pi() / 3 * electron_radius() ** 2)
    same(circulation_quantum, h / (2 * m))
    same(bohr_magneton, q * hbar / (2 * m))
    same(nuclear_magneton, q * hbar / (2 * proton_mass()))
    same(electron_charge_to_mass, -q / m)
    same(proton_charge_to_mass, q / proton_mass())
    same(molar_mass_constant, avogadro_constant() * atomic_mass())
    for ratio, top, bottom in ((proton_electron_ratio, proton_mass, electron_mass),
                               (neutron_electron_ratio, neutron_mass, electron_mass),
                               (muon_electron_ratio, muon_mass, electron_mass),
                               (neutron_proton_ratio, neutron_mass, proton_mass)):
        same(ratio, top() / bottom(), "3e-8")
    for length, mass, off in ((compton_wavelength, electron_mass, "1e-9"),
                              (muon_compton_wavelength, muon_mass, "3e-8"),
                              (tau_compton_wavelength, tau_mass, "7e-5"),
                              (proton_compton_wavelength, proton_mass, "1e-9"),
                              (neutron_compton_wavelength, neutron_mass, "1e-9")):
        same(length, h / (mass() * c), off)

    # magnetic moments: g factor times spin times the magneton
    same(electron_magnetic_moment, electron_g_factor() * bohr_magneton() / 2)
    same(muon_magnetic_moment, muon_g_factor() * q * hbar / (4 * muon_mass()), "3e-8")
    same(proton_magnetic_moment, proton_g_factor() * nuclear_magneton() / 2)
    same(neutron_magnetic_moment, neutron_g_factor() * nuclear_magneton() / 2, "3e-7")
    same(deuteron_magnetic_moment, Num("0.8574382335") * nuclear_magneton(), "3e-9")
    same(triton_magnetic_moment, Num("5.957924930") * nuclear_magneton() / 2, "3e-9")
    same(helion_magnetic_moment, Num("-4.2552506995") * nuclear_magneton() / 2, "1e-9")
    same(electron_moment_anomaly, -electron_g_factor() / 2 - 1)
    same(muon_moment_anomaly, -muon_g_factor() / 2 - 1, "4e-7")
    for ratio, moment in ((electron_gyromagnetic_ratio, electron_magnetic_moment),
                          (proton_gyromagnetic_ratio, proton_magnetic_moment),
                          (neutron_gyromagnetic_ratio, neutron_magnetic_moment)):
        same(ratio, 2 * abs(moment()) / hbar, "3e-7")

    same(planck_length, sqrt(hbar * G / c**3), "2e-5")
    same(planck_mass, sqrt(hbar * c / G), "2e-5")
    same(planck_time, sqrt(hbar * G / c**5), "2e-5")
    same(planck_temperature, sqrt(hbar * c**5 / G) / k, "2e-5")

    # nuclei weigh less than their parts, by 2.2, 8.5, 7.7 and 28.3 MeV
    for nucleus, protons, neutrons, mev in ((deuteron_mass, 1, 1, 2.2246), (triton_mass, 1, 2, 8.4818),
                                            (helion_mass, 2, 1, 7.7180), (alpha_particle_mass, 2, 2, 28.2957)):
        gone = protons * proton_mass + neutrons * neutron_mass - nucleus
        close(gone.to("MeV/c^2").value, mev, 3)
    close(tau_mass.to("MeV/c^2").value, "1776.86", 4)
    close(1 - (w_boson_mass() / z_boson_mass()) ** 2, weak_mixing_angle(), 2)
    close(w_boson_mass.to("GeV/c^2").value, "80.3625")
    close(fermi_constant.to("1/GeV^2").value, "1.1663787e-5", 20)


def test_astronomy():
    G, au = gravitational_constant(), astronomical_unit()
    close(sqrt(4 * pi() ** 2 * au**3 / (G * solar_mass())).to("day").value, "365.26", 4)       # Kepler
    close((G * earth_mass() / earth_radius() ** 2).to("m/s^2").value, "9.80", 2)
    close(solar_temperature.value, ((solar_luminosity() / (4 * pi() * solar_radius() ** 2
                                                           * stefan_boltzmann_constant())) ** 0.25).value, 3)
    close([solar_mass / earth_mass, solar_mass / jupiter_mass], ["332946", "1047.57"], 4)
    close((1 / hubble_constant).to("Gyr").value, "14.5", 2)
    close(hubble_constant.to("km/(s Mpc)").value, "67.4")
    close((wien_wavelength_constant / sky_temperature).to("mm").value, "1.063", 3)


def test_with_units():
    """Constants work in calculations like the quantities that they are."""
    c = speed_of_light
    assert repr(c()) == "Quantity('299792458 m/s')" and c.value == 299792458 and isinstance(c.value, Num)
    assert isinstance(fine_structure_constant(), Num) and 2 * proton_electron_ratio == 2 * proton_electron_ratio()
    second = Quantity("1 s")
    for ours, right in ((2 * c, 2 * c()), (c * 2, 2 * c()), (c * second, c() * second), (second * c, c() * second),
                        (pi() * c, pi() * c()), (c / 2, c() / 2), (2 / c, 2 / c()), (c / second, c() / second),
                        (c**2, c()**2), (-c, -c()), (+c, c()), (abs(electron_magnetic_moment), -electron_magnetic_moment()),
                        (c + c, 2 * c()), (c - c / 2, c() / 2), (Quantity("0 m/s") + c, c()), (Quantity("0 m/s") - c, -c()),
                        (2**fine_structure_constant, 2**fine_structure_constant()),
                        (Num(1) + fine_structure_constant, 1 + fine_structure_constant())):
        assert ours == right and type(ours) is type(right), f"{ours} is not {right}"
    assert electron_mass < proton_mass and proton_mass > electron_mass() and proton_mass >= Quantity("1 mg") * 0
    assert proton_mass <= neutron_mass and Quantity("1 kg") > electron_mass and c() == c and c == c()
    assert gas_constant() == avogadro_constant * boltzmann_constant and len({c, c, gas_constant}) == 2
    raises(ValueError, lambda: c + electron_mass)
    raises(ValueError, lambda: c < electron_mass)
    raises(ValueError, c.to, "kg")
    raises(ValueError, fine_structure_constant.to, "m")
    assert electron_mass.uncertainty().unit == "kg" and c.uncertainty() == Quantity("0 m/s")
    close(integral(0, Quantity("2 s"), lambda t: c() * t).value, 2 * 299792458)


def test_how_they_look():
    assert repr(speed_of_light) == "<speed_of_light: 299792458 m/s, exactly>"
    assert repr(electron_mass) == "<electron_mass: 9.1093837139e-31 +- 2.8e-40 kg>"
    assert repr(electron_g_factor) == "<electron_g_factor: -2.00231930436092 +- 3.6e-13>"
    assert repr(w_boson_mass) == "<w_boson_mass: 1.43259e-25 +- 1.4e-29 kg>"
    assert planck_constant.symbol == "h" and electron_mass.unit == "kg"
    assert electron_mass.uncertainty() == Quantity("2.8e-40 kg") and not electron_mass.is_exact
    assert electron_mass in physical_constants("electron_mass")
    assert len(physical_constants("magnetic moment")) >= 7 and physical_constants("xyz") == []
    for constant in physical_constants():
        assert getattr(ashmath, constant.name) is constant and constant.name in ashmath.__all__
        value, off = constant(), constant.uncertainty()
        assert isinstance(value, Quantity if constant.unit else Num) and value and 0 <= off < abs(value) / 100
        assert constant.value == (value.value if constant.unit else value) and isinstance(constant.value, Num)
        assert not constant.unit or value.unit == constant.unit
        assert repr(constant).startswith(f"<{constant.name}: ") and constant.about.endswith(".")


if __name__ == "__main__":
    run(globals())
