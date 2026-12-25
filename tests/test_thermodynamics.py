"""Checks potentials, states, cycles, energy levels, quantum gases and the Ising model against exact
answers and textbooks.

Run: python tests/test_thermodynamics.py [names of tests] [--python]
"""

from itertools import combinations, combinations_with_replacement

from checks import close, raises, run

from ashmath import *


def about(ours, text, digits=3):
    ratio = ours / Quantity(text)
    assert abs(ratio - 1) < Num(10) ** (1 - digits), f"{ours} is not {text}"


REAL = van_der_waals_gas(a=3, b=1, R=1)


# potentials.py

def test_potentials_agree():
    """Each potential of the same gas gives the same state."""
    gas = ideal_gas(R=1)
    state = gas.state(T=2, V=3)
    assert repr(gas.p) == "lambda T, V: T/V"
    for kind in "UHFGS":
        for middle in "UHFGS":
            other = gas.to(middle).to(kind)
            assert other.kind == kind
            at = [state[v] for v in other.variables]
            for letter in "TpVSUHFG":
                close(other[letter](*at), state[letter], 40)
            close(other.C_V(*at), 1.5, 40)
            close(other.C_p(*at), 2.5, 40)
            close(other.joule_thomson(*at), 0, 40)
    raises(ValueError, REAL.to, "G")
    raises(ValueError, gas.to, "X")


def test_laws():
    """Relations that hold for anything, at a state of a van der Waals gas."""
    at = Num("2.5"), Num("4.2")
    d = lambda y, x, constant: REAL.derivative(y, x, constant)(*at)      # noqa: E731
    T, V, p, S = (REAL[letter](*at) for letter in "TVpS")
    close(d("T", "V", "S"), -d("p", "S", "V"))                   # Maxwell's relations
    close(d("T", "p", "S"), d("V", "S", "p"))
    close(d("S", "V", "T"), d("p", "T", "V"))
    close(d("S", "p", "T"), -d("V", "T", "p"))
    close(d("U", "S", "V"), T)
    close(d("H", "p", "S"), V)
    close(d("G", "T", "p"), -S)
    close(d("p", "V", "T") * d("V", "T", "p") * d("T", "p", "V"), -1)
    alpha, kappa = REAL.expansion(*at), REAL.compressibility(*at)
    close(REAL.C_p(*at) - REAL.C_V(*at), T * V * alpha ** 2 / kappa)
    close(REAL.adiabatic_compressibility(*at) / kappa, REAL.C_V(*at) / REAL.C_p(*at))
    close(REAL.joule_thomson(*at), V * (T * alpha - 1) / REAL.C_p(*at))
    raises(ValueError, REAL.derivative, "p", "T", "T")
    raises(ValueError, REAL.derivative, "p", "T", "X")


def test_amount():
    gas = van_der_waals_gas(3, 1, n=None, R=1)
    at = 2, 10, Num("1.7")
    close(gas.mu(*at), partial(gas.F, "n")(*at))
    ideal = ideal_gas(n=None, R=1)
    close(ideal.mu(*at) * at[2], ideal.G(*at))                    # G = mu*n
    close(ideal.state(T=2, p=3, n=5).V, Num(10) / 3)
    raises(ValueError, ideal.state, T=2, p=3)
    raises(ValueError, lambda: ideal_gas().mu)


def test_every_pair_gives_the_state():
    for gas, right in [(ideal_gas(R=1), dict(T=2, V=3)), (REAL, dict(T=2, V=30))]:
        right = gas.state(**right)
        for a, b in combinations("TpVSUHFG", 2):
            if gas is not REAL and {a, b} <= {"T", "U", "H"}:
                continue                                          # an ideal gas has U(T)
            found = gas.state(near=right, **{a: right[a], b: right[b]})
            close([found[n] for n in "TVS"], [right[n] for n in "TVS"], 30)
    for bad in (dict(T=1), dict(T=1, V=1, p=1), dict(T=-1, V=1), dict(T="1 kg", V=1), dict(T=1, V=0.5)):
        raises(ValueError, REAL.state, **bad)


def test_states_with_units():
    air = ideal_gas("2 mol", C_V="20.8 J/(mol K)")
    state = air.state(T="0 degC", p="1 atm")
    about(state.V, "44.828 L", 5)
    about(state.U, "11363 J", 4)
    assert not isinstance(air.state(T=300, V=1).p, Quantity)
    assert "T = 273.15 K" in repr(state)
    raises(AttributeError, lambda: state.X)


def test_critical_point_and_coexistence():
    top = REAL.critical_point()
    close([top.T, top.V, top.p], [Num(8) / 9, 3, Num(1) / 9], 40)
    for T in ("0.05", "0.3", "0.8", "0.888"):
        liquid, gas = REAL.coexistence(T)
        assert liquid.V < 3 < gas.V and liquid.p == gas.p
        close(liquid.G, gas.G, 40)
        # equal areas above and below the pressure
        area = ln((gas.V - 1) / (liquid.V - 1)) * Num(T) + 3 / gas.V - 3 / liquid.V
        close(area, gas.p * (gas.V - liquid.V), 40)
    # tables of the van der Waals gas: at 0.9 of T_c, the pressure is 0.6470 of p_c
    close(REAL.coexistence(Num("0.8"))[0].p * 9, "0.6470", 4)
    raises(ValueError, REAL.coexistence, 1)
    raises(ValueError, ideal_gas(R=1).critical_point)
    raises(ValueError, ideal_gas(R=1).to("U").critical_point)
    turned = ThermodynamicPotential(lambda V, T: REAL.F(T, V))
    close(turned.coexistence(0.8)[1].V, REAL.coexistence(0.8)[1].V, 40)


def test_from_equation_of_state():
    same = ThermodynamicPotential.from_equation_of_state(lambda T, V: T / (V - 1) - 3 / V ** 2, 1.5)
    close([same[n](2, 5) for n in "pUSG"], [REAL[n](2, 5) for n in "pUSG"], 40)
    warm = ThermodynamicPotential.from_equation_of_state(lambda T, V: T / V, lambda T: 2 + T / 5)
    close(warm.C_V(3, 1), Num("2.6"))
    raises(ValueError, ThermodynamicPotential.from_equation_of_state, lambda T, V: T / (V - 1 / T), 1)
    raises(ValueError, ThermodynamicPotential.from_equation_of_state, lambda T, x: T, 1)
    raises(ValueError, ThermodynamicPotential, lambda x, y: x)
    raises(TypeError, ThermodynamicPotential, 5)


# engines.py

def test_cycles():
    gas = ideal_gas(R=1)
    for g in (gas, REAL):                                         # Carnot's is the same for all
        carnot = ThermodynamicCycle(g, {"T": 4, "V": 2}, ("T", {"V": 6}), ("S", {"T": 1}),
                                    ("T", {"S": g.state(T=4, V=2).S}), "S")
        close(carnot.efficiency, 0.75, 35)
        close(sum(carnot.heat), sum(carnot.work), 35)
    close(carnot.states[-1].V, 2, 35)
    power = Num(2) / 5
    brayton = ThermodynamicCycle(gas, {"T": 300, "p": 1}, ("S", {"p": 10}), ("p", {"T": 1500}),
                                 ("S", {"p": 1}), "p")
    close(brayton.efficiency, 1 - Num(10) ** -power, 40)
    otto = ThermodynamicCycle(gas, {"T": 300, "V": 8}, ("S", {"V": 1}), ("V", {"T": 3000}),
                              ("S", {"V": 8}), "V")
    close(otto.efficiency, 1 - 1 / Num(8) ** (Num(2) / 3), 40)
    fridge = ThermodynamicCycle(gas, {"T": 4, "V": 1}, ("S", {"T": 1}), ("T", {"V": 24}),
                                ("S", {"T": 4}), "T")
    close(fridge.performance, Num(1) / 3, 40)
    raises(ValueError, lambda: fridge.efficiency)
    raises(ValueError, lambda: otto.performance)


def test_processes():
    gas = ideal_gas("1 mol")
    warm = ThermodynamicCycle(gas, {"T": "300 K", "p": "1 bar"}, ("p", {"T": "400 K"}))
    about(warm.heat[0], "2078.6 J", 5)
    about(warm.work[0], "831.45 J", 5)
    assert not warm.is_closed and warm.names == ["isobaric"]
    raises(ValueError, lambda: warm.efficiency)
    raises(ValueError, ThermodynamicCycle, gas, {"T": 300, "V": 1}, ("V", {"T": 400}), "p")
    raises(ValueError, ThermodynamicCycle, gas, {"T": 300, "V": 1}, ("U", {"T": 400}))
    raises(ValueError, ThermodynamicCycle, gas, {"T": 300, "V": 1}, ("T", {"T": 400}))
    curve = warm.curve("S", "T", points=5)
    assert len(curve) == 6 and curve[0][1] == 300 and curve[-1][1] == 400


# energy_levels.py

def test_levels_with_known_sums():
    b = Num("0.7")
    T, x = 1 / b, exp(-b)
    one = EnergyLevels.oscillator(1)
    close(one.partition_function(T), 1 / (2 * sinh(b / 2)))
    close(one.energy(T), 1 / (2 * tanh(b / 2)))
    close(one.heat_capacity(T), b ** 2 * x / (1 - x) ** 2)
    close(one.free_energy(T), one.energy(T) - T * one.entropy(T))
    three = (1 - x) * (1 - x ** 2) * (1 - x ** 3)                 # partitions into 3 parts
    close(one.particles(3, "bosons").partition_function(T), exp(-b * 3 / 2) / three)
    close(one.particles(3, "fermions").partition_function(T), exp(-b * 9 / 2) / three)
    close(one.particles(3).energy(T), 3 * one.energy(T))
    spin = EnergyLevels.spin(Num(3) / 2, 1)
    close(spin.partition_function(T), sinh(2 * b) / sinh(b / 2))
    close(EnergyLevels.rotor(1).partition_function(1000), "1000.3334000", 6)
    # cold, where only the first step counts
    close(one.heat_capacity("0.02") / (2500 * exp(-50)), 1, 20)
    same = StatisticalSystem.from_partition_function(lambda beta: 1 / (2 * sinh(beta / 2)))
    for name in ("energy", "entropy", "heat_capacity", "energy_spread"):
        close(getattr(same, name)(T), getattr(one, name)(T))


def test_particles_one_by_one():
    """Against all ways to put particles in a few states."""
    levels = EnergyLevels([0, 1, Num("2.5")], [2, 1, 3])
    states = [E for E, g in levels.levels() for _ in range(g)]
    for kind, ways in (("fermions", combinations), ("bosons", combinations_with_replacement)):
        sums = [sum(way, Num(0)) for way in ways(states, 3)]
        z = sum(exp(-E / 2) for E in sums)
        mean = sum(E * exp(-E / 2) for E in sums) / z
        spread = sum((E - mean) ** 2 * exp(-E / 2) for E in sums) / z
        system = levels.particles(3, kind)
        close([system.partition_function(2), system.energy(2), system.heat_capacity(2)],
              [z, mean, spread / 4])
    raises(ValueError, levels.particles, 7, "fermions")
    raises(ValueError, levels.particles, 1, "people")
    raises(ValueError, levels.particles, 0)


def test_levels_and_units():
    both = EnergyLevels(["0 eV", "1 eV"]) + EnergyLevels(["0 J", "1.602176634e-19 J"])
    close((both.energy("1e4 K") / EnergyLevels(["0 eV", "1 eV"]).energy("1e4 K")), 2)
    about(EnergyLevels(["0 meV", "10 meV"]).heat_capacity("40 K"), "3.582e-5 eV/K", 4)
    raises(ValueError, lambda: both + EnergyLevels([0]))
    raises(ValueError, EnergyLevels, ["1 kg"])
    raises(ValueError, EnergyLevels, ["1 J", 2])
    raises(ValueError, EnergyLevels, [1, 2], [1])
    raises(ValueError, EnergyLevels, [])
    raises(ValueError, EnergyLevels([0, 1]).energy, 0)
    raises(ValueError, EnergyLevels(lambda n: 0).energy, 1)       # has no end


def test_grand_canonical():
    one = EnergyLevels.oscillator(1)
    for kind in ("fermions", "bosons", "distinguishable"):
        mu = one.chemical_potential(1, 3, kind)
        close(sum(one.occupations(1, mu, kind, count=250)), 3)
    close(EnergyLevels([0, 1]).chemical_potential(0.1, N=1), 0.5)
    raises(ValueError, one.occupations, 1, 0.5, "bosons")
    raises(ValueError, EnergyLevels([0, 1]).chemical_potential, 1, 2)


# quantum_gases.py

def test_integrals():
    close(fermi_dirac_integral(1, 0), pi() ** 2 / 12)
    close(bose_einstein_integral(3, 0), pi() ** 4 / 90)
    close(fermi_dirac_integral(0.5, 1), integral(0, inf, lambda t: sqrt(t) / (exp(t - 1) + 1))
          / gamma(1.5), 8)
    close(derivative(lambda x: fermi_dirac_integral(2, x))(1), fermi_dirac_integral(1, 1), 40)
    raises(ValueError, bose_einstein_integral, 1, 1)
    raises(ValueError, bose_einstein_integral, 0, 0)
    for n, x in ((3, "0.3"), (1, "-2"), (2, 40), (5, 1)):
        x = Num(x)
        close(debye_function(n, x), n / x ** n * integral(0, x, lambda t: t ** n / (exp(t) - 1)), 11)
    x = Num("0.001")
    close(debye_function(3, x), 1 - 3 * x / 8 + x ** 2 / 20 - x ** 4 / 1680, 20)
    raises(ValueError, debye_function, 0, 1)
    law = physics_equation("debye t3 law")(n=1, T=1, T_D=343)
    close(debye_heat_capacity(1, 343) / law, 1, 40)
    close(debye_heat_capacity(10 ** 6, 343) / physics_equation("dulong petit")(n=1), 1, 7)


def test_fermions():
    copper = QuantumGas("fermions", electron_mass, "8.49e28 1/m^3")
    about(copper.fermi_energy, "7.04 eV")
    law = physics_equation("fermi energy")(m=electron_mass, rho="8.49e28 1/m^3")
    close(copper.fermi_energy / law, 1, 40)
    close(copper.energy("0.001 K") / copper.fermi_energy, 0.6, 12)
    # Sommerfeld: mu = E_F*(1 - pi**2/12*(T/T_F)**2)
    t = Quantity("300 K") / copper.fermi_temperature
    close(1 - copper.chemical_potential("300 K") / copper.fermi_energy, pi() ** 2 / 12 * t ** 2, 9)
    close(copper.entropy("300 K") / copper.heat_capacity("300 K"), 1, 4)
    raises(ValueError, lambda: copper.critical_temperature)
    raises(ValueError, QuantumGas, "quarks", 1, 1)
    raises(ValueError, QuantumGas, "bosons", -1, 1)


def test_bosons():
    gas = QuantumGas("bosons", "87 u", "1e20 1/m^3")
    T_c = gas.critical_temperature
    close(gas.condensate_fraction(T_c / 4), Num(7) / 8, 40)
    assert gas.chemical_potential(T_c / 2) == Quantity("0 J")
    for ratio in ("0.5", "1.001", "10"):                          # C is the slope of the energy
        T, step = T_c * Num(ratio), Num("1e-15")
        slope = (gas.energy(T * (1 + step)) - gas.energy(T * (1 - step))) / (2 * step * T)
        close(slope / gas.heat_capacity(T), 1, 25)
    warm = QuantumGas("bosons", "39.948 u", "2.429e25 1/m^3")       # argon, 298.15 K and 1 bar
    about(warm.entropy("298.15 K") * Quantity(avogadro_constant), "154.8 J/(mol K)", 4)


# ising.py

def test_ising_exactly():
    b = Num("0.4")
    ring = IsingModel(7, J=1, h="0.3")                            # the transfer matrix
    root_ = sqrt(exp(2 * b) * sinh(b * Num("0.3")) ** 2 + exp(-2 * b))
    up = exp(b) * cosh(b * Num("0.3"))
    close(ring.levels().partition_function(1 / b), (up + root_) ** 7 + (up - root_) ** 7)
    square = IsingModel(4, 4).levels().levels()                    # known counts
    assert [(int(E), g) for E, g in square[:4]] == [(-32, 2), (-24, 32), (-20, 64), (-16, 424)]
    assert sum(g for _, g in square) == 2 ** 16
    assert sum(g for _, g in IsingModel(Graph.petersen(), J=-1).levels().levels()) == 1024
    assert IsingModel(Graph.petersen()).levels().levels()[-1][0] == 9     # 12 of 15 edges cut
    double = IsingModel(Graph([("a", "b"), ("a", "b"), ("a", "a")]))       # counts twice, no loop
    assert double.levels().levels() == IsingModel(2, J=2).levels().levels()
    raises(ValueError, IsingModel(5, 5).levels)
    raises(ValueError, IsingModel, 0)
    raises(ValueError, IsingModel, 3, J="1 meV", h=1)


def test_ising_by_chance():
    set_seed(5)
    model = IsingModel(4, 4)
    sample = model.simulate(2.5, sweeps=6000)
    levels = model.levels()
    close(sample.energy, levels.energy(2.5) / 16, 1.3)
    close(sample.magnetization, model.magnetization(2.5), 1.3)
    close(sample.heat_capacity, levels.heat_capacity(2.5) / 16, 1)
    assert len(sample.spins) == 4 and sample.energy_error < 0.02
    units = IsingModel(3, 3, J="1 meV").simulate("30 K", sweeps=50)
    assert units.energy.unit == "meV" and units.susceptibility.unit == "1/meV"


def test_onsager():
    T_c = 2 / ln(1 + sqrt(2))
    close(onsager_energy(T_c), -sqrt(2), 40)
    close(onsager_energy(100, 2) / -2 * 100 / 4, 1, 2)
    close(onsager_energy("0.1"), 8 * exp(-80) - 2)
    # the free energy as an integral, and its slope
    def free(beta):
        k = 2 * sinh(2 * beta) / cosh(2 * beta) ** 2
        return ln(2 * cosh(2 * beta)) + integral(
            0, pi() / 2, lambda t: ln((1 + sqrt(1 - (k * sin(t)) ** 2)) / 2)) / pi()
    step = Num("0.001")
    close((free(Num("0.5") - step) - free(Num("0.5") + step)) / (2 * step), onsager_energy(2), 4)
    raises(ValueError, onsager_energy, 0)


if __name__ == "__main__":
    run(globals())
