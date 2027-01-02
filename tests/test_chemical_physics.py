"""Chemical physics against formulas, measured numbers, and other ways to get the same number.

Run it with: python tests/test_chemical_physics.py
"""

from checks import close, method_examples, raises, run

from ashmath import (ArrheniusRate, CollinearReaction, collision_rate, diffusion_limited_rate, eckart_tunneling, equilibrium_constant, exp, eyring_rate, leps_surface, ln,
                     marcus_rate, MolecularGas, muller_brown_surface, Num, pi, PotentialSurface, Quantity, ReactionCourse, ReactionNetwork, ReactionPath, RRKMRate,
                     sin, sqrt, TransitionStateRate, wigner_tunneling)

R, K, H, C2 = Num("8.31446261815324"), Num("1.380649e-23"), Num("6.62607015e-34"), Num("1.438776877")


def test_rates():
    rate = ArrheniusRate(Num(10) ** 13, 80)
    close(rate(400) / (Num(10) ** 13 * exp(-80000 / (R * 400))), 1, 9)
    fitted = ArrheniusRate.fit([300, 350, 400, 500], [rate(T) for T in (300, 350, 400, 500)])
    close(fitted.energy.value, 80, 7)
    close(eyring_rate(350, 90).value / (K * 350 / H * exp(-90000 / (R * 350))), 1, 8)
    # Gas: the mean speed times the circle. Nitrogen of one kind at 300 K
    speed = sqrt(8 * K * 300 / (pi() * 14 * Num("1.66053906892e-27")))
    close(collision_rate(300, (28, 28), Num("3.7")).value / (pi() * Num("3.7e-10") ** 2 * speed * 10 ** 6), 1, 8)
    close(diffusion_limited_rate(Num("2e-5"), 5).value / (4 * pi() * Num("2e-5") * Num("5e-8") * Num("6.02214076e20")), 1, 8)
    # Marcus: as fast for E as for 2 - E, and detailed balance
    close(marcus_rate(300, Num("0.001"), 1, Num("-0.7")).value / marcus_rate(300, Num("0.001"), 1, Num("-1.3")).value, 1, 8)
    close(ln(marcus_rate(300, Num("0.001"), 1, Num("-0.2")).value / marcus_rate(300, Num("0.001"), 1, Num("0.2")).value), Num("0.2") * Num("1.602176634e-19") / (K * 300), 7)
    raises(ValueError, ArrheniusRate, -1, 50)


def test_tunneling():
    """A barrier with equal sides has a short formula. Both ways gain the same. In the heat only Wigner's term stays."""
    close(wigner_tunneling(1000, 300), 1 + (C2 * 1000 / 300) ** 2 / 24, 9)
    u, height = C2 * 1000 / 300, Num(40000) / (R * 300)
    a = 2 * pi() * height / u
    d = exp(2 * sqrt(a ** 2 - pi() ** 2 / 4))
    total, n, top = Num(0), 4000, 4                                            # the middle rule
    for k in range(n):
        x = (k + Num(1) / 2) * top / n
        wave = exp(2 * a * sqrt(x))
        through = (wave + 1 / wave - 2) / (wave + 1 / wave + d + 1 / d)
        total += through * exp(height * (1 - x)) * top / n
    close(eckart_tunneling(1000, 40, 40, 300), total * height, 4)
    close(eckart_tunneling(1200, 30, 70, 250), eckart_tunneling(1200, 70, 30, 250), 5)
    close(eckart_tunneling(200, 200, 260, 1000), wigner_tunneling(200, 1000), 3)
    raises(ValueError, eckart_tunneling, 1000, -3, 40, 300)


def test_networks():
    """Chains by their formula, two equal ones that meet, and what has to stay."""
    k = [Num(2), Num(1) / 2]
    end = ReactionNetwork({"A -> B": k[0], "B -> C": k[1]}).solve({"A": 1}, 3)
    a, b = exp(-k[0] * 3), k[0] / (k[1] - k[0]) * (exp(-k[0] * 3) - exp(-k[1] * 3))
    close([end["A"], end["B"], end["C"]], [a, b, 1 - a - b], 8)
    pairs = ReactionNetwork({"2 A -> B": 3}).solve({"A": 2})
    assert isinstance(pairs, ReactionCourse)
    found = pairs(1)
    close(found["A"] + 2 * found["B"], 2, 8)
    close(1 / found["A"] - Num(1) / 2, 6, 8)                                    # d[A]/dt = -2*3*[A]^2
    close(ReactionNetwork({"A -> B": 5}).solve({"A": 1}).half_life("A"), ln(2) / 5, 8)
    balance = ReactionNetwork({"A + B <-> C": (4, 1), "C <-> D": (3, 2)})
    at = balance.equilibrium({"A": 1, "B": 2})
    close([at["C"] / (at["A"] * at["B"]), at["D"] / at["C"], at["A"] + at["C"] + at["D"]], [4, Num(3) / 2, 1], 7)
    assert balance.deficiency() == 0 and balance.is_stable(at)
    # By chance: the mean of many small ones
    counts = [ReactionNetwork({"A -> B": 1}).simulate({"A": 400}, 1, seed=s)[-1][1]["A"] for s in range(20)]
    assert abs(sum(counts) / Num(20) - 400 * exp(-1)) < 10
    raises(ValueError, ReactionNetwork, {"A B": 1})


def test_gases():
    """Measured entropies in J/(mol K) at 298.15 K and 1 bar, and the rules of thermodynamics."""
    def entropy(gas):
        return gas.entropy(Num("298.15")).value
    for gas, known, error in ((MolecularGas([("He", 0, 0, 0)]), "126.15", "0.02"), (MolecularGas("CO2", [667, 667, 1333, 2349]), "213.79", "0.3"),
                              (MolecularGas("water", [1595, 3657, 3756]), "188.84", "0.3"), (MolecularGas("methane", [1306] * 3 + [1534] * 2 + [2917] + [3019] * 3), "186.25", "0.3")):
        assert abs(entropy(gas) - Num(known)) < Num(error), (gas, entropy(gas))
    water, h = MolecularGas("water", [1595, 3657, 3756]), Num("0.01")
    close((water.enthalpy(500 + h).value - water.enthalpy(500 - h).value) / (2 * h) * 1000, water.heat_capacity(500).value, 4)
    close(water.gibbs_energy(500).value, water.enthalpy(500).value - 500 * water.entropy(500).value / 1000, 6)
    close(water.entropy(500, 1).value - water.entropy(500, 2).value, R * ln(2), 6)
    raises(ValueError, equilibrium_constant, MolecularGas([("H", 0, 0, 0)]), water, 500)


def test_transition_states():
    """A rate that is made of partition functions, and RRKM at high pressure, are the same. Both ways divided are the equilibrium."""
    here, top, T = [500, 800, 1000, 1200, 1500, 3000], [400, 900, 1100, 1400, 2900], 900
    Q, S = Num(1), Num(1)
    for f in here:
        Q /= 1 - exp(-C2 * f / T)
    for f in top:
        S /= 1 - exp(-C2 * f / T)
    close(RRKMRate(here, top, 150).thermal(T).value / (K * T / H * S / Q * exp(-150000 / (R * T))), 1, 2)
    h, d = [MolecularGas([(s, 0, 0, 0)], multiplicity=2) for s in "HF"]
    hh = MolecularGas([("H", 0, 0, 0), ("H", 0, 0, "0.7414")], [4401])
    hf = MolecularGas([("H", 0, 0, 0), ("F", 0, 0, "0.917")], [4138], Quantity("-133 kJ/mol"))
    top = MolecularGas([("F", 0, 0, 0), ("H", 0, 0, "1.5"), ("H", 0, 0, "2.27")], [-700, 50, 50, 4000], Quantity("6 kJ/mol"), 2)
    one, other = TransitionStateRate([d, hh], top, [h, hf]), TransitionStateRate([h, hf], top, [d, hh])
    close(one(700).value / other(700).value / equilibrium_constant([d, hh], [h, hf], 700), 1, 7)
    raises(ValueError, TransitionStateRate, [h, hh], hh)


def test_surfaces():
    """Known places of Muller and Brown's surface, both ways to find the path, and slopes."""
    surface = muller_brown_surface()
    for start, place, energy in (([-1, 1], ("-0.55822", "1.44173"), "-146.6995"), ([1, 0], ("0.62350", "0.02804"), "-108.1667"), ([0, "0.4"], ("-0.05001", "0.46669"), "-80.7678")):
        found = surface.minimum(start)
        close(found, [Num(c) for c in place], 4)
        close(surface(found), Num(energy), 5)
    for start, place, energy in ((["-0.8", "0.6"], ("-0.82200", "0.62431"), "-40.6648"), (["0.2", "0.3"], ("0.21249", "0.29299"), "-72.2489")):
        top = surface.saddle(start)
        close(top, [Num(c) for c in place], 4)
        close(surface(top), Num(energy), 5)
        below, above = surface.curvatures(*top)
        assert below < 0 < above
    path, band = surface.reaction_path(["-0.8", "0.6"]), surface.elastic_band(["-0.05", "0.467"], ["-0.558", "1.442"], images=9)
    assert isinstance(path, ReactionPath) and isinstance(band, ReactionPath)
    close(path.top, band.top, 3)
    close(sorted([path.barrier, path.barrier_back]), sorted([band.barrier, band.barrier_back]), 4)
    x, y, h = Num("0.3"), Num("0.5"), Num("1e-12")
    close(surface.slope(x, y)[0], (surface(x + h, y) - surface(x - h, y)) / (2 * h), 7)

    def steps(x):                                                              # not one formula
        return (x - 1) ** 2 if x > 0 else (x + 1) ** 2
    close(PotentialSurface(steps).minimum([3]), [1], 6)
    raises(ValueError, PotentialSurface, lambda x, y: x + y, [1])
    raises(ArithmeticError, PotentialSurface(lambda x, y: x ** 2 + y ** 2).saddle, [1, 1])


def test_motion():
    """A spring by its formula, and energy that stays."""
    spring = PotentialSurface(lambda x, y: 2 * x ** 2 + y ** 2 / 2, [4, 1])
    close(spring.frequencies(0, 0), [1, 1], 7)
    t, x, v = spring.trajectory([1, 0], [0, 1], 2, Num("0.002"))[-1]
    close([x[1], v[0]], [sin(2), -sin(2)], 5)
    reaction = CollinearReaction(leps_surface(), (1, 1, 1))
    assert 0.25 < float(reaction.zero_point_energy()) < 0.3                    # measured: 0.27 eV
    way = reaction.trajectory(Num("0.5"), step=Num("0.1"))
    assert way[0][1] > way[0][2] and way[-1][1] < way[-1][2] and reaction.reacts(Num("0.5"))        # B goes over
    assert not reaction.reacts(Num("0.05"))


def test_methods():
    method_examples(ArrheniusRate, ReactionNetwork, ReactionCourse, MolecularGas, TransitionStateRate, RRKMRate, PotentialSurface, ReactionPath, CollinearReaction)


if __name__ == "__main__":
    run(globals())
