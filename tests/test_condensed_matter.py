"""Semiconductors, transport, screening and the quantum Hall effect against limits with formulas, sum rules and measurements.

Run it with: python tests/test_condensed_matter.py
"""

from checks import close, CORE, method_examples, raises, run

from ashmath import (bloch_gruneisen_resistivity, boltzmann_constant, BoltzmannTransport, electron_mass, ElectronGas, elementary_charge, exp, fermi_dirac_integral, hartree_energy, I,
                     LandauLevels, lattice_hall_numbers, lindhard_function, ln, Num, pi, PNJunction, Quantity, reduced_planck_constant, Semiconductor, sin, SommerfeldMetal, sqrt, TightBinding,
                     vacuum_permittivity, von_klitzing_constant)

E, KT = elementary_charge.value, boltzmann_constant.value * 300 / elementary_charge.value


def near(found, right, part):
    found = Num(found.value) if isinstance(found, Quantity) else Num(found)
    right = Num(right.value) if isinstance(right, Quantity) else Num(right)
    assert abs(found - right) <= Num(part) * abs(right), f"{found} is not close to {right}"


def test_semiconductors():
    """Electrons times holes, neutral crystals, and measured numbers."""
    from ashmath.condensed_matter.semiconductors import half_integral
    for x in (-50, -3, 0, 2, 30):
        near(half_integral(float(x)), fermi_dirac_integral("0.5", x), "1e-12")
    silicon = Semiconductor("silicon")
    near(silicon.intrinsic_density(), "1.0e10", "0.1")
    near(Semiconductor("GaAs").intrinsic_density(), "2.1e6", "0.15")
    near(Semiconductor("Ge").intrinsic_density(), "2.3e13", "0.2")
    Nc, Nv = (N.value for N in silicon.effective_densities())
    near(silicon.intrinsic_density(), sqrt(Nc * Nv) * exp(-silicon.gap().value / (2 * KT)), "1e-6")
    for doping in ({"donors": 1e15}, {"acceptors": 1e16}, {"donors": 3e15, "acceptors": 1e15}):
        doped = Semiconductor("Si", **doping)
        n, p = (x.value for x in doped.carriers())
        near(n * p, silicon.intrinsic_density().value ** 2, "0.002")
        near(n - p, doping.get("donors", 0) - doping.get("acceptors", 0), "0.01")
    strong = Semiconductor("GaAs", donors=1e19, donor_energy="0.001")
    assert strong.chemical_potential() > strong.gap()
    # cold: half of the slope is the energy of a donor
    cold = Semiconductor("Si", donors=1e15, donor_energy="0.045")
    (a, _), (b, _) = cold.carriers(25), cold.carriers(20)
    slope = ln(a.value / b.value * (Num(20) / 25) ** Num("0.75")) / (1 / Num(20) - 1 / Num(25)) * boltzmann_constant.value / E
    near(slope, "0.0225", "0.01")
    doped = Semiconductor("Si", donors=1e16, donor_energy="0.045")
    near(doped.hall_coefficient(), -1 / (doped.carriers()[0].value * 10 ** 6 * E), "1e-6")
    near(doped.conductivity(), doped.carriers()[0].value * 100 * E * 1400, "1e-6")
    near(doped.conductivity().value * doped.resistivity().value, 1, "1e-6")
    near(Semiconductor("GaAs").donor()[0], "5.8", "0.15")
    near(Semiconductor("InP").exciton()[0], "5.1", "0.2")
    own = Semiconductor(gap=1, electron_mass=1, hole_mass=1)
    near(own.chemical_potential(), "0.5", "1e-6")
    raises(ValueError, Semiconductor, "Unobtainium")
    raises(ValueError, Semiconductor, gap=1)
    raises(ValueError, own.conductivity)


def test_junctions():
    """The voltage, the field and the charge of a diode belong together."""
    diode = PNJunction("Si", 1e16, 1e15)
    ni = Semiconductor("Si").intrinsic_density().value
    near(diode.built_in_voltage, KT * ln(Num(1e31) / ni ** 2), "0.001")
    for V in (0, -5):
        near(diode.field(V).value * diode.width(V).to("m").value / 2, diode.built_in_voltage.value - V, "1e-6")
        p, n = diode.sides(V)
        near(p * 10, n, "1e-6")
        h = Num("0.001")
        charge = lambda V: E * Num(1e21) * diode.sides(V)[1].to("m").value
        near(diode.capacitance(V), (charge(V - h) - charge(V + h)) / (2 * h), "1e-4")
    near(diode.field(), E * Num(1e21) * diode.sides()[1].to("m").value / (Num("11.7") * vacuum_permittivity.value), "1e-6")
    one, two = diode.current_density("0.5"), diode.current_density("0.56")
    near(two / one, exp(Num("0.06") / KT), "1e-4")
    close(diode.current_density(0).value, 0, 12)
    rows = diode.profile(-1, 50)
    near(rows[0][1] - rows[-1][1], diode.built_in_voltage.value + 1, "1e-6")
    assert len(rows) == 50
    raises(ValueError, PNJunction, "Si", 0, 1e15)
    raises(ValueError, diode.width, 2)


def test_transport():
    """Few electrons are free ones with another mass, and metals obey Wiedemann, Franz and Mott."""
    cubic = TightBinding.neighbors("sc", [-1], a=3)
    metal = BoltzmannTransport(cubic, "0.8", 1e-14)
    near(metal.lorenz_number(100), "2.443e-8", "0.02")
    sigma = metal.conductivity(300)
    near(sigma[2][2], sigma[0][0], "1e-6")
    # the sum over all states of (1/hbar*dE/dk)^2 is known: at high temperature sigma = e^2*time*n*(1 - n/2)/(kT*V)*2*t^2*a^2/hbar^2
    hot = BoltzmannTransport(cubic, "0.8", 1e-14, 8)
    T = Num(10) ** 6
    kT = boltzmann_constant.value * T
    near(hot.conductivity(T)[0][0], E ** 2 * Num("1e-14") * Num("0.8") * Num("0.6") / kT * 2 * (E * Num("3e-10") / reduced_planck_constant.value) ** 2 / Num("2.7e-29"), "0.02")
    flat = TightBinding.neighbors("square", [-1], a=3)
    few = BoltzmannTransport(flat, "0.02", 1e-14)
    mass = flat.effective_mass("G")[0, 0] * electron_mass.value
    near(few.conductivity(50)[0][0], Num("0.02") / Num("9e-20") * E ** 2 * Num("1e-14") / mass, "0.03")
    # Mott: S = -pi^2/3*k^2*T/e*(slope of ln(sigma)), which is 1/E_F in a flat layer
    near(few.seebeck(50), -pi() ** 2 / 3 * boltzmann_constant.value ** 2 * 50 / E / ((few.chemical_potential(50).value + 4) * E), "0.1")
    chain = TightBinding.neighbors("chain", [-1], a=3)
    near(BoltzmannTransport(chain, 1, 1e-14).conductivity(20), 2 * E ** 2 * Num("1e-14") / (pi() * reduced_planck_constant.value) * 2 * E * Num("3e-10") / reduced_planck_constant.value, "0.01")
    longer = BoltzmannTransport(chain, 1, lambda energy: 2e-14).conductivity(20)
    near(longer, 2 * BoltzmannTransport(chain, 1, 1e-14).conductivity(20).value, "1e-6")
    assert BoltzmannTransport(chain, "1.5", 1e-14).seebeck(300).value > 0
    near(BoltzmannTransport(chain, "0.5", 1e-14).lorenz_number(50), "2.443e-8", "0.02")
    raises(ValueError, BoltzmannTransport, chain, 3, 1e-14)
    raises(ValueError, BoltzmannTransport, "Cu", 1, 1e-14)
    rho = lambda T: bloch_gruneisen_resistivity(T, 400, (300, 1e-8)).value
    near(rho(4) / rho(2), 32, "1e-4")
    near(rho(4000) / rho(2000), 2, "0.002")
    near(bloch_gruneisen_resistivity(300, 400, (300, 1e-8), "1e-9"), "1.1e-8", "1e-6")


def test_screening():
    """Lindhard's function as an integral, and sums over all frequencies that charge conservation fixes."""
    # the electrons of a ball answer together: in 1D for each line, in 3D as the mean over slices of the ball
    for x in ("0.3", "1.7"):
        x = Num(x)
        h = Num("1e-6")
        points = [h / 2 + k * (1 - h) / 4000 for k in range(4001)]
        found = sum(k / (2 * x) * ln(abs((x + k) / (x - k))) for k in points if abs(k - x) > Num("1e-9")) / 4000
        near(found, lindhard_function(x), "0.002")
    close(lindhard_function(Num("1e-8")), 1, 15)
    close(lindhard_function(Num("1e8")) * Num("1e16"), Num(1) / 3, 10)
    close(lindhard_function(Num("1e8"), 2) * Num("1e16"), Num(1) / 2, 10)
    gas = ElectronGas("Al")
    k = gas.fermi_wave_number.value
    near(k, SommerfeldMetal("Al").fermi_wave_number, "1e-9")
    plasmon = gas.plasmon_energy().value
    for q in (k / 2, 2 * k):
        near(gas.permittivity(q), 1 + lindhard_function(q / (2 * k)) / (gas.screening_length.value * q) ** 2, "1e-9")
        swing = hartree_energy.to("eV").value * Num("0.529177210544") ** 2
        top = swing * (q * q / 2 + k * q)
        n = 2000
        # the integral of E*Im(epsilon) is pi/2*(the energy of a plasmon)^2
        total = sum(top * j / n * Num(gas._epsilon(float(q), float(top * j / n))[1]) for j in range(1, n)) * top / n
        near(total, pi() / 2 * plasmon ** 2, "1e-3")
        # Kramers and Kronig: the static part from the imaginary one
        total = sum(Num(gas._epsilon(float(q), float(top * (j - 0.5) / n))[1]) / (j - Num("0.5")) for j in range(1, n + 1))
        near(1 + 2 / pi() * total, gas.permittivity(q), "1e-3")
    q, speed = k / 50, SommerfeldMetal("Al").fermi_velocity.value
    spread = Num("0.6") * (speed * q * Num("1e10") * reduced_planck_constant.value / E) ** 2
    near(gas.plasmon_energy(q).value ** 2 - plasmon ** 2, spread, "0.02")
    close(gas.permittivity(q, 1000 * plasmon), 1, 5)
    raises(ValueError, gas.plasmon_energy, 2 * k)
    # the potential, once more with other tools
    r = Num(2)
    rest = lambda q: sin(q * r) / q * (1 / (1 + lindhard_function(q / (2 * k)) / (gas.screening_length.value * q) ** 2) - 1)
    total = sum(w for w in (_simpson(rest, a, b) for a, b in ((Num("1e-9"), k), (k, 2 * k - Num("1e-4")), (2 * k + Num("1e-4"), 4 * k), (4 * k, 12 * k), (12 * k, 40 * k))))
    near(gas.screened_potential(r), hartree_energy.to("eV").value * Num("0.529177210544") / r * (1 + 2 / pi() * total), "0.01")
    near(gas.screened_potential(r, 2), 2 * gas.screened_potential(r).value, "1e-6")


def _simpson(f, a, b, n=200):
    h = (b - a) / n
    return h / 3 * (f(a) + f(b) + 4 * sum(f(a + (2 * k + 1) * h) for k in range(n // 2)) + 2 * sum(f(a + 2 * k * h) for k in range(1, n // 2)))


def test_hall():
    """Steps, levels, and the numbers of a lattice from the states themselves."""
    layer, K = LandauLevels("3e11"), von_klitzing_constant.value
    for B, n in ((6, 2), (3, 4), (2, 6)):
        near(layer.hall_resistance(B), K / n, "1e-6")
        assert layer.resistance_along(B).value < Num("0.01")
    near(layer.energies(5, 2)[0], reduced_planck_constant.value * 5 / (Num("0.067") * electron_mass.value) / 2 * 1000, "1e-6")
    near(layer.degeneracy(4).value * layer.filling(4), "3e11", "1e-8")
    near(LandauLevels("3e11", g=2, width="0.0001").hall_resistance(12), K, "1e-5")
    # a weak field gives the usual straight line on average
    near(LandauLevels("3e11", width="0.003").hall_resistance(1, 50), 1 / (E * Num("3e15")), "0.05")
    graphene = LandauLevels("1e12", velocity=1e6, valleys=2)
    close([K / graphene.hall_resistance(B).value for B in (7, 21)], [6, 2], 5)
    close(K / LandauLevels("-1e12", velocity=1e6, valleys=2).hall_resistance(7).value, -6, 5)
    near(graphene.energies(10, 2)[1], sqrt(2 * E * reduced_planck_constant.value * 10) * 10 ** 6 / E * 1000, "1e-6")
    assert layer.chemical_potential(6) > layer.chemical_potential(8)
    raises(ValueError, LandauLevels, -1)
    for p, q in ((1, 3), (2, 5), (1, 4), (3, 7)):
        numbers = lattice_hall_numbers(p, q)
        assert len(numbers) == q - 1
        for r, t in enumerate(numbers, 1):
            if t is not None:
                assert (r - p * t) % q == 0 and abs(t) * 2 < q
    # with this direction of the field all have the other sign
    close(-_chern(1, 3, 1), lattice_hall_numbers(1, 3)[0], 6)
    close(-_chern(2, 5, 1), lattice_hall_numbers(2, 5)[0], 6)
    close(-_chern(2, 5, 2), lattice_hall_numbers(2, 5)[1], 6)
    raises(ValueError, lattice_hall_numbers, 2, 4)


def _chern(p, q, filled):
    """The Hall number of the lowest bands from how their states turn across the zone (Fukui, Hatsugai and Suzuki, 2005)."""
    from ashmath.core import float_functions as floats
    from ashmath.solid_state_physics.zones import hermitian_states
    jumps = [(k, (k + 1) % q, (1 if k == q - 1 else 0, 0), -1) for k in range(q)] + [(k, k, (0, 1), -exp(2 * pi() * I * p * k / q)) for k in range(q)]
    bands, n = TightBinding([[q, 0], [0, 1]], [(Num(k) / q, 0) for k in range(q)], jumps), 12
    states = {}
    for a in range(n + 1):
        for b in range(n + 1):
            k = [x * a / n + y * b / n for x, y in zip(bands._up[0], bands._up[1])]
            states[a, b] = hermitian_states(bands._matrix(k))[1][:filled]
    # around the zone the states get the phases of the places
    for b in range(n + 1):
        states[n, b] = [[x * complex(floats.cos(2 * floats.pi * j / q), -floats.sin(2 * floats.pi * j / q)) for j, x in enumerate(v)] for v in states[0, b]]
    for a in range(n + 1):
        states[a, n] = states[a, 0]

    def link(u, v):
        M = [[sum(x.conjugate() * y for x, y in zip(s, t)) for t in v] for s in u]
        return M[0][0] if len(M) == 1 else M[0][0] * M[1][1] - M[0][1] * M[1][0]
    total = 0.0
    for a in range(n):
        for b in range(n):
            loop = link(states[a, b], states[a + 1, b]) * link(states[a + 1, b], states[a + 1, b + 1]) * link(states[a + 1, b + 1], states[a, b + 1]) * link(states[a, b + 1], states[a, b])
            total += floats.atan2(loop.imag, loop.real)
    return total / (2 * floats.pi)


def test_examples():
    method_examples(Semiconductor, PNJunction, ElectronGas, LandauLevels, *([BoltzmannTransport] if CORE else []))


if __name__ == "__main__":
    run(globals())
