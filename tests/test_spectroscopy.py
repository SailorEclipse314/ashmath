"""Atomic and molecular spectroscopy against measured lines, sum rules and other ways to get the same number.

Run it with: python tests/test_spectroscopy.py
"""

import sys

from checks import close, method_examples, raises, run

from ashmath import (allowed_transition, broken_rules, DiatomicMolecule, doppler_width, einstein_coefficients, exp, franck_condon_factors, HydrogenAtom, hydrogen_lifetime,
                     hydrogen_oscillator_strength, hydrogen_spectrum, infrared_spectrum, LineSpectrum, Molecule, natural_width, Num, oscillator_strength, pi, Quantity,
                     raman_spectrum, rotation_from_lines, rotational_spectrum, SpectralLine, sqrt, vibrational_spectrum, voigt_profile, voigt_width)

PYTHON = "--python" in sys.argv


def near(found, expected, part):
    assert abs(found / Num(expected) - 1) < part, f"{found} isn't near {expected}"


def test_shapes():
    # The Voigt curve against its integral: many narrow Lorentz curves under a bell curve.
    g, c = Num("1.3"), Num("0.7")
    s = g / Num("2.3548200450309493820231386529194")
    for x in (0, Num("0.8"), 4):
        h = Num("0.02")
        total = sum(exp(-(k * h) ** 2 / (2 * s * s)) * c / 2 / pi() / ((x - k * h) ** 2 + c * c / 4) for k in range(-300, 301)) * h / (s * sqrt(2 * pi()))
        close(voigt_profile(x, g, c), total, 9)
    for g, c in ((1, 0), (0, 1), (1, Num("0.001")), (2, 5)):
        w = voigt_width(g, c)
        close(voigt_profile(w / 2 + 3, g, c, 3) * 2, voigt_profile(0, g, c), 8)
    near(voigt_width(1, 1), "1.6376", 3e-4)
    raises(ValueError, lambda: voigt_profile(0, 0, 0))
    close(natural_width(1).value, 1 / (2 * pi()), 40)
    # A wavelength and a frequency get the same part.
    close(doppler_width(500, "Hg", 400) / 500, doppler_width(Quantity(600, "THz"), "Hg", 400).value / 600, 40)
    line = SpectralLine(20000)
    close(line.wavelength.value, 500, 40)
    near(line.frequency.value, "5.99584916e14", 1e-12)


def test_rules():
    for a, b, kind, allowed in (("2P3/2o", "2S1/2", "E1", True), ("3P0o", "1S0", "E1", False), ("2D5/2", "2P1/2o", "E1", False), ("1S0", "1S0", "M1", False),
                                ("3P2", "3P1", "M1", True), ("2D3/2", "2S1/2", "E2", True), ("2P1/2o", "2P1/2o", "E2", False), ("3Po", "3S", "E1", True)):
        assert allowed_transition(a, b, kind) is allowed is allowed_transition(b, a, kind), (a, b, kind, broken_rules(a, b, kind))
    raises(ValueError, lambda: broken_rules("2S1/2", "2P1/2", "E3"))


def test_hydrogen():
    # Thomas, Reiche and Kuhn: lines and free electrons add up to 1. The lines of 1s alone to 0.5650.
    bound = sum(hydrogen_oscillator_strength("1s", (n, 1)) for n in range(2, 60))
    near(bound + Num("1.5627") / (2 * 59.5 ** 2), "0.565004", 1e-5)
    # The published means for whole shells: 0.6407 for H-alpha.
    alpha = sum((2 * l + 1) * hydrogen_oscillator_strength((2, l), (3, k)) for l in (0, 1) for k in (l - 1, l + 1) if k >= 0) / 4
    near(alpha, "0.6407", 1e-4)
    for up, down in ((("3", 2), (2, 1)), ((4, 0), (3, 1)), ((5, 1), (1, 0))):
        up, down = (int(up[0]), up[1]), (int(down[0]), down[1])
        assert hydrogen_oscillator_strength(up, down) < 0 < hydrogen_oscillator_strength(down, up)
        close(hydrogen_oscillator_strength(up, down) * (2 * up[1] + 1), -hydrogen_oscillator_strength(down, up) * (2 * down[1] + 1), 40)
    near(1 / hydrogen_lifetime("3d").to("s").value, HydrogenAtom().decay_rate((3, 2)).value, 1e-4)
    near(hydrogen_lifetime("2p", 2).value, hydrogen_lifetime("2p").value / 16, 1e-12)
    raises(ValueError, lambda: hydrogen_lifetime("2s"))
    # Measured, in vacuum, in nm. And two ways to the strength of a line.
    lines = hydrogen_spectrum()
    for label, nm in (("2-1", "121.567"), ("3-2", "656.46"), ("4-2", "486.27"), ("4-3", "1875.6")):
        near(lines[label].wavelength.value, nm, 3e-5)
    near(lines["3-2"].strength, "4.4101e7", 1e-3)
    near(hydrogen_spectrum(mass=Num("2.01355"))["2-1"].position - lines["2-1"].position, "22.4", 1e-2)
    f = oscillator_strength(lines["2-1"].wavelength, lines["2-1"].strength, 2, 8)
    near(f, "0.4162", 2e-3)
    found = einstein_coefficients(lines["2-1"].wavelength, f, 2, 8)
    near(found["A"].value, lines["2-1"].strength, 1e-20)


def test_gases():
    co = DiatomicMolecule("CO")
    lines = rotational_spectrum(co)
    near(lines["J=0"].position, "3.84503346", 1e-5)
    B, D = rotation_from_lines([line.position for line in lines.lines[:6]], int(lines.lines[0].label[2:]))
    near(B, co.rotational_constant(), 1e-9)
    near(D, 4 * co.Be ** 3 / co.we ** 2, 1e-6)
    near(Num("16.857629") / co.reduced_mass / B, Num("1.13089") ** 2, 1e-4)                                # the mean distance in the lowest level
    for name in ("N2", "benzene", "methane", "CO2"):
        raises(ValueError, lambda: rotational_spectrum(name))
    raises(ValueError, lambda: rotational_spectrum("water"))
    near(rotational_spectrum("ammonia")["J=1"].position, 4 * Molecule("ammonia").rotor().constants[0], 1e-10)
    # Measured lines of HCl (35) in 1/cm, and its band as if it were warm: the strongest line moves out.
    band = vibrational_spectrum("HCl")
    for label, x in (("P(3)", "2821.56"), ("P(1)", "2865.10"), ("R(0)", "2906.24"), ("R(4)", "2981.00")):
        near(band[label].position, x, 4e-4)
    assert int(vibrational_spectrum("HCl", 2000).strongest()[0].label[2:-1]) > int(band.strongest()[0].label[2:-1])
    near(vibrational_spectrum("HCl", end=2)["R(0)"].position, "5688.0", 1e-3)
    # Raman: the nuclei of hydrogen make the odd lines three times as strong, those of heavy hydrogen half.
    cold = raman_spectrum("H2", 100000, least=0)
    warm = raman_spectrum("D2", 100000, least=0)
    near(cold["S(11)"].strength / cold["S(10)"].strength, 3, 0.15)
    near(warm["S(11)"].strength / warm["S(10)"].strength, "0.5", 0.15)
    near(raman_spectrum("H2")["S(1)"].position, "587.03", 2e-3)


def test_jumps():
    ground = DiatomicMolecule("O2").morse()
    other = DiatomicMolecule(("O", "O"), "709.31", "10.65", "0.8190").morse()               # the state B of oxygen, whose bond is much longer
    factors = franck_condon_factors(ground, other)
    assert sum(factors) < 1 and factors[0] < Num("1e-6") and factors.index(max(factors)) > 10
    near_by = franck_condon_factors(DiatomicMolecule("N2").morse(), DiatomicMolecule(("N", "N"), "2207.0", "16.1", "1.9319").morse())     # N2+
    close(sum(near_by), 1, 8)
    assert near_by[0] > Num("0.9")                                                # measured: 0.92
    raises(ValueError, lambda: franck_condon_factors(ground, DiatomicMolecule("N2").morse()))


def test_infrared():
    modes = Molecule("CO2").vibrations({("C", "O"): 1550}, {("O", "C", "O"): "0.78"})
    light, scattered = infrared_spectrum(modes), infrared_spectrum(modes, raman=True)
    assert len(light) == 2 and len(scattered) == 1
    assert not {line.label for line in light} & {line.label for line in scattered}
    strong = infrared_spectrum(modes, {"C": 1, "O": "-0.5"})
    twice = infrared_spectrum(modes, {"C": 2, "O": -1})
    for a, b in zip(strong.strengths, twice.strengths):
        near(b, 4 * a, 1e-7)
    # All strengths together only depend on the masses: sum(q^2/m).
    near(sum(strong.strengths), 3 * Num("974.88") * (1 / Num(12) + Num("0.5") / Num("15.9949146")), 1e-5)
    assert len(LineSpectrum([(1, 1), (5, 2)]).between(0, 2)) == 1


def test_methods():
    method_examples(SpectralLine, LineSpectrum)


if __name__ == "__main__":
    run(globals())
