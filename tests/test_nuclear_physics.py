"""Nuclear physics against measured numbers, formulas, and other ways to get the same number.

Run it with: python tests/test_nuclear_physics.py
"""

from checks import close, method_examples, raises, run

from ashmath import (alpha_half_life, BetaDecay, breit_wigner_cross_section, cos, decay_age, DecayChain, exp, fusion_rate, gamma_decay_rate, integral, klein_nishina_cross_section,
                     LiquidDrop, ln, mott_cross_section, NuclearReaction, Nuclide, Num, pi, Quantity, rutherford_cross_section, sin, stopping_power)
from ashmath.nuclear_physics.decays import barrier_action
from ashmath.nuclear_physics.units import coulomb, electron, hbar_c


def near(found, right, part):
    found = Num(found.value) if isinstance(found, Quantity) else Num(found)
    assert abs(found - Num(right)) <= Num(part) * abs(Num(right)), f"{found} is not close to {right}"


def test_names():
    for name in ("U-238", "238U", "u238", "uranium-238", "Uranium 238", Nuclide(92, 238)):
        assert Nuclide(name) == Nuclide("U-238")
    assert (Nuclide("n").Z, Nuclide("t").A, Nuclide("alpha").symbol, str(Nuclide("n"))) == (0, 3, "He", "n")
    assert Nuclide("p") == Nuclide("H-1") and len({Nuclide("d"), Nuclide("H-2")}) == 1
    for bad in ("Xy-5", "U", "He-1", "", "5"):
        raises(ValueError, Nuclide, bad)
    raises(ValueError, Nuclide, 5, 4)


def test_masses():
    """Measured binding energies (AME 2020), and nuclei against the measured masses of the particles."""
    for name, each in (("d", "1.112283"), ("alpha", "7.073916"), ("C-12", "7.680145"), ("O-16", "7.976207"), ("Fe-56", "8.790356"), ("Pb-208", "7.867453"), ("U-238", "7.570126")):
        x = Nuclide(name)
        near(x.binding_energy() / x.A, each, "2e-6")
    for name, mass in (("d", "2.013553212544"), ("t", "3.01550071597"), ("helion", "3.014932246932"), ("alpha", "4.001506179129"), ("p", "1.0072764665789")):
        near(Nuclide(name).nuclear_mass, mass, "3e-10")
    near(Nuclide("t").decay_energy("beta-"), "0.018592", "1e-4")
    near(Nuclide("alpha").separation_energy("n"), "20.5776", "1e-4")
    unknown = Nuclide(120, 300)
    assert not unknown.measured
    near(unknown.binding_energy(), LiquidDrop().binding_energy(120, 300).value, "1e-9")
    raises(ValueError, Nuclide("p").after, "alpha")
    raises(ValueError, Nuclide("C-12").decay_energy, "gold")


def test_table():
    """The table against the masses of the elements (IUPAC), and with itself: every decay that was seen sets energy free."""
    for element, mass in (("Mg", "24.305"), ("Cl", "35.45"), ("Fe", "55.845"), ("Sn", "118.710"), ("W", "183.84"), ("Pb", "207.2"), ("U", "238.02891")):
        found = [x for x in Nuclide.known(element) if x.abundance]
        near(sum(x.abundance for x in found), 1, "1e-3")
        near(sum(x.abundance * x.mass.value for x in found), mass, "1e-3")
    everything = Nuclide.known()
    assert len(everything) == 3558 and sum(x.stable for x in everything) > 240
    for x in everything:
        assert sum((f for f in x.decays.values() if f), Num(0)) < 1 + Num(10) ** -9, x
        for mode, fraction in x.decays.items():
            if fraction and mode in ("alpha", "beta-", "capture", "2beta-", "C-14"):
                assert x.decay_energy(mode).value > 0, (x, mode)
    assert Nuclide("99mTc") == Nuclide("Tc-99m1") == Nuclide("technetium-99m") and Nuclide("23na") == Nuclide("Na-23")
    assert str(Nuclide("Hf-178m2")) == "Hf-178n" and Nuclide("Hf-178m2").spin_parity == "16+"
    near(Nuclide("Hf-178m2").decay_energy("gamma"), "2.44609", "1e-9")
    assert Nuclide("Ta-180m").stable and not Nuclide("Ta-180").stable and Nuclide(120, 300).half_life is None and not Nuclide(120, 300).stable
    assert "capture" in Nuclide("Fe-55").decays and "beta+" in Nuclide("Na-22").decays
    assert Nuclide("Br-87").after("beta-n") == Nuclide("Kr-86") and Nuclide("Ra-223").after("C-14") == Nuclide("Pb-209")
    near(Nuclide("Ra-223").decay_energy("C-14"), "31.83", "1e-3")
    near(Nuclide("Ne-17").decay_energy("beta+palpha"), (Nuclide("Ne-17")._excess() - sum(Nuclide(x)._excess() for x in ("C-12", "p", "alpha")) - 2 * electron()), "1e-9")
    near(Nuclide("Co-60").activity("1 g").to("TBq"), "41.8", "0.01")
    near(Nuclide("Co-60").activity("1 mol"), Nuclide("Co-60").activity(Quantity(Nuclide("Co-60").mass.value, "g")).value, "1e-9")
    assert Nuclide("Pb-208").activity("1 g").value == 0
    raises(ValueError, Nuclide(120, 300).activity, "1 g")
    raises(ValueError, Nuclide("C-14").activity, 5)
    raises(ValueError, Nuclide("C-14").activity, "5 m")
    raises(ValueError, Nuclide("C-14").after, "fission")
    raises(ValueError, Nuclide("C-14").separation_energy, "beta-")
    raises(ValueError, Nuclide, "C-14m")


def test_looked_up_chains():
    """The four families end where they should, and old ore is in balance."""
    for first, last in (("U-238", "Pb-206"), ("U-235", "Pb-207"), ("Th-232", "Pb-208"), ("Np-237", "Tl-205")):
        chain = DecayChain(first)
        assert chain.names[0] == first and last in chain.names and chain.half_life(last) is None
    old = DecayChain("U-238").activity({"U-238": Num(10) ** 24}, "100 Myr")
    for name in ("Th-234", "U-234", "Ra-226", "Rn-222", "Po-210"):
        near(old[name], old["U-238"].value, "1e-3")
    assert "Pu-238" in DecayChain("U-238", 0).names and "Pu-238" not in DecayChain("U-238").names
    assert DecayChain(Nuclide("Br-87")).names[0] == "Br-87" and "Kr-86" in DecayChain("Br-87").names
    assert DecayChain("Pb-208").names == ["Pb-208"]
    raises(ValueError, DecayChain, Nuclide(120, 300))
    near(BetaDecay("n").log_ft(), BetaDecay("n").log_ft(Nuclide("n").half_life), "1e-9")
    raises(ValueError, BetaDecay(5, 1).log_ft)


def test_liquid_drop():
    drop = LiquidDrop(15, 18, "0.7", 23, 12)
    near(drop.binding_energy(20, 40), 15 * 40 - 18 * Num(40) ** (Num(2) / 3) - Num("0.7") * 380 / Num(40).root(3) + 12 / Num(40).sqrt(), "1e-10")
    # a fit to the masses of a drop gives the drop back: here through nuclides that were never measured
    A = 135
    best = drop.most_stable(A)
    weight = [drop.binding_energy(Z, A).value + Num("0.78235") * Z for Z in (best - 1, best, best + 1)]
    assert weight[1] > weight[0] and weight[1] > weight[2]
    fitted = LiquidDrop.fit()
    for name in ("Ni-58", "Mo-98", "Au-197", "U-238"):
        x = Nuclide(name)
        near(fitted.binding_energy(x.Z, x.A), x.binding_energy().value, "0.01")
    raises(ValueError, LiquidDrop.fit, ["d", "t"])


def test_chains():
    """Against the formulas for two and three steps, also with equal half-lives, and nothing gets lost."""
    a, b = ln(Num(2)) / 5, ln(Num(2)) / 2
    chain = DecayChain({"A": (5, "B"), "B": (2, "C")})
    found = chain.amounts({"A": 10}, 4)
    x, y = 10 * exp(-4 * a), 10 * a / (b - a) * (exp(-4 * a) - exp(-4 * b))
    close([found["A"], found["B"], found["C"]], [x, y, 10 - x - y], 13)
    same = DecayChain({"A": (1, "B"), "B": (1, "C"), "C": (1, "D")}).amounts({"A": 1}, 3)
    t = 3 * ln(Num(2))
    close([same["B"], same["C"]], [t * exp(-t), t ** 2 / 2 * exp(-t)], 13)
    branches = DecayChain({"A": ("2 h", {"B": "0.3", "C": "0.7"}), "B": ("1 h", "D"), "C": ("3 h", "D")})
    close(sum(branches.amounts({"A": 5, "C": 1}, "7 h").values(), Num(0)), 6, 13)
    # 25 steps with half-lives from microseconds to billions of years: in the end all decay equally often
    halves = [Num(10) ** 17] + [Num(10) ** (k % 13 - 6) for k in range(24)]
    long = DecayChain({f"x{k}": (half, f"x{k + 1}") for k, half in enumerate(halves)})
    rates = [q.value for name, q in long.activity({"x0": Num(10) ** 24}, Num(10) ** 12).items() if name != "x25"]
    for r in rates:
        near(r, rates[0], "1e-4")
    early = long.amounts({"x0": Num(10) ** 24}, Num("1e-3"))
    near(early["x1"], 10, "1e-5")
    raises(ValueError, DecayChain, {"A": (1, "B"), "B": (1, "A")})
    raises(ValueError, DecayChain, {"A": (1, {"B": "0.8", "C": "0.3"})})
    raises(ValueError, chain.amounts, {"Z": 1}, 1)
    near(decay_age(100, 3), 200, "1e-12")
    raises(ValueError, decay_age, 100, 1, 2)


def test_alpha():
    """Tunneling against an integral, and measured half-lives to about a power of ten. Po-210 has a full shell of neutrons, so it lives longer."""
    a = barrier_action(Num(250), Num(3700), Num(5), Num(9))
    whole = integral(9, 50, lambda r: (2 * 3700 * (250 / r - 5)).sqrt(), precision=12) / hbar_c()
    close(a, whole, 8)
    bent = barrier_action(Num(250), Num(3700), Num(5), Num(9), 2)
    assert a < bent < 2 * a
    for name, energy, measured in (("U-238", "4.270", "1.41e17"), ("Ra-226", "4.871", "5.05e10"), ("Po-212", "8.954", "2.94e-7"), ("Po-210", "5.407", "1.2e7"), ("Th-232", "4.082", "4.4e17")):
        for method in ("tunneling", "viola-seaborg"):
            assert abs(ln(alpha_half_life(name, energy, method=method).value / Num(measured))) < ln(Num(200 if name == "Po-210" else 10)), f"{name} by {method}"
    assert alpha_half_life("U-238", -1) is None
    raises(ValueError, alpha_half_life, "U-238", 4, 0, "magic")


def test_beta():
    """Without charge the integral has a formula. With it there are published values."""
    plain = BetaDecay(0, 2)
    W = 2 / electron() + 1
    p = (W * W - 1).sqrt()
    close(plain.phase_space() / (p * (2 * W ** 4 - 9 * W ** 2 - 8) / 60 + W * ln(W + p) / 4), 1, 9)
    near(BetaDecay("n").phase_space(), "1.69", "0.005")
    near(BetaDecay("t").log_ft("12.32 yr"), "3.05", "0.005")
    near(BetaDecay(7, "1.8095", "beta+").phase_space(), "42.8", "0.01")          # oxygen-14
    for decay in (BetaDecay("n"), BetaDecay(83, "1.16"), BetaDecay(28, 2, "beta+")):
        E = decay.energy.value
        total = sum(decay.spectrum(E * (k + Num(1) / 2) / 400) for k in range(400)) * E / 400
        near(total, 1, "2e-3")
    assert BetaDecay(50, 1).mean_energy().value < BetaDecay(50, 1, "beta+").mean_energy().value
    raises(ValueError, BetaDecay, "He-4")
    raises(ValueError, BetaDecay, 20)


def test_gamma():
    """The formulas of Blatt and Weisskopf with numbers: 1.0e14*A^(2/3)*E^3 and so on."""
    for kind, number, power, root in (("E1", "1.02e14", 3, Num(2) / 3), ("E2", "7.3e7", 5, Num(4) / 3), ("E3", "34", 7, Num(2)), ("M1", "3.15e13", 3, 0), ("M2", "2.2e7", 5, Num(2) / 3)):
        near(gamma_decay_rate(2, kind, 125), Num(number) * Num(2) ** power * Num(125) ** root, "0.03")
    raises(ValueError, gamma_decay_rate, 1, "E0", 100)


def test_reactions():
    fusion = NuclearReaction("d + t -> alpha + n")
    near(fusion.energy(), "17.5893", "1e-5")
    near(NuclearReaction("d + d -> helion + n").energy(), "3.2689", "1e-4")
    near(NuclearReaction("p + p -> d + e+ + nu").energy(), "0.42020", "1e-3")
    near(NuclearReaction("p + n -> d + gamma").energy(), "2.224566", "1e-6")
    near(fusion.gamow_energy().to("keV"), "1182", "0.002")                       # 34.3827^2
    # both products together have all the energy, and turning the reaction around gives it back
    T = Num("0.3")
    alpha = fusion.particle_energy(T, "50 deg").value
    a, b, c, d = (x._bare() for x in fusion.before + fusion.after)
    p, q = (T * (T + 2 * a)).sqrt(), (alpha * (alpha + 2 * c)).sqrt()
    angle = Quantity("50 deg").to("rad").value
    across, along = q * sin(angle), p - q * cos(angle)
    other = (across ** 2 + along ** 2 + d ** 2).sqrt() - d
    close(alpha + other, T + fusion.energy().value, 7)
    for angle in (90, 150, 180):
        assert fusion.particle_energy("0.01", Quantity(angle, "deg"), 1).value < Num("14.1")
    assert NuclearReaction("alpha + d -> alpha + d").particle_energy(1, "100 deg") is None       # the heavy one never comes back
    hard = NuclearReaction("p + t -> n + helion")
    at = hard.threshold().value
    assert hard.particle_energy(at * Num("0.999"), 0) is None and hard.particle_energy(at * Num("1.01"), 0) is not None
    assert hard.particle_energy(at * Num("1.0001"), "90 deg") is None
    near(NuclearReaction("n + p -> n + p").particle_energy(1, "60 deg"), "0.25", "0.01")
    for bad in ("d + t -> alpha", "d + t", "p + n -> d + e+", "d + d -> foo-4"):
        raises(ValueError, NuclearReaction, bad)


def test_cross_sections():
    near(rutherford_cross_section(2, 79, "7.7 MeV", "60 deg"), (Num(158) * coulomb() / (4 * Num("7.7") * Num(1) / 4)) ** 2 / 100, "1e-9")
    # slow electrons follow Rutherford, and at high speeds the spin takes away cos(theta/2)^2
    near(mott_cross_section(20, "0.0001", 1).value / rutherford_cross_section(1, 20, "0.0001", 1).value, 1, "0.002")
    fast = (20 * coulomb() / (2 * 1000 * sin(Num(1) / 2) ** 2)) ** 2 * cos(Num(1) / 2) ** 2 / 100
    near(mott_cross_section(20, 1000, 1), fast, "0.002")
    # Klein and Nishina: all directions together, and Thomson for weak light
    for E in (Num("0.05"), Num(3)):
        whole = integral(0, pi(), lambda t: 2 * pi() * sin(t) * klein_nishina_cross_section(E, t).value, precision=10)
        near(klein_nishina_cross_section(E), whole, "1e-8")
    near(klein_nishina_cross_section("1e-9"), "0.66524587", "1e-6")
    # the peak is 4*pi/k^2 if all comes back out
    k2 = 2 * Nuclide("n")._bare() * 1 / hbar_c() ** 2
    near(breit_wigner_cross_section(1, 1, "0.1"), 4 * pi() / k2 / 100, "1e-9")
    near(breit_wigner_cross_section(1, 1, "0.1", "0.2").value, 4 * pi() / k2 * Num(2) / 9 / 100, "1e-9")
    for E, table in ((200, "4.492"), (100, "7.289"), (10, "45.64")):            # protons in water (PSTAR)
        near(stopping_power("p", E, 10, "18.015", excitation="75 eV"), table, "0.01")
    near(stopping_power("alpha", 40, 10, 18), 4 * stopping_power("p", 10, 10, 18).value, "0.01")
    raises(ValueError, stopping_power, "p", "1 keV", 79, 197)
    raises(ValueError, rutherford_cross_section, 2, 79, 5, 0)


def test_fusion():
    """The Sun against the formula of NACRE, and the D-T fit of Bosch and Hale far from its resonance."""
    T9 = Num("0.0157")
    nacre = Num("4.08e-15") * T9 ** (-Num(2) / 3) * exp(-Num("3.381") / T9.root(3)) * (1 + Num("3.82") * T9) / Num("6.022e23")
    near(fusion_rate("p + p -> d + e+ + nu", T9 * 10 ** 9, lambda E: Num("3.94e-25") * (1 + Num("11.7") * E)), nacre, "0.03")
    near(fusion_rate("p + p -> d + e+ + nu", "1.5 keV", "3.9e-25 MeV b"), fusion_rate("p + p -> d + e+ + nu", "0.0015 MeV", Num("3.9e-25")).value, "1e-9")
    raises(ValueError, fusion_rate, "n + p -> d + gamma", 1e7, 1)


def test_examples():
    method_examples(Nuclide, LiquidDrop, DecayChain, BetaDecay, NuclearReaction)


if __name__ == "__main__":
    run(globals())
