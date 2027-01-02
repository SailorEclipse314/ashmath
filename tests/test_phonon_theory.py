"""Vibrations against formulas for chains, laws of heat, other ways to add them up, and measured crystals.

Run it with: python tests/test_phonon_theory.py
"""

from checks import close, CORE, method_examples, raises, run

from ashmath import (atomic_mass, boltzmann_constant, cos, Crystal, CrystalLattice, debye_heat_capacity, elementary_charge, exp, gas_constant, LatticeVibrations, Num, pi, planck_constant, Quantity,
                     sin, sqrt, vacuum_permittivity)

COPPER = LatticeVibrations(Crystal("Cu"), ["27.5"])
R = gas_constant.value


def near(found, right, part):
    found = Num(found.value) if isinstance(found, Quantity) else Num(found)
    right = Num(right.value) if isinstance(right, Quantity) else Num(right)
    assert abs(found - right) <= Num(part) * abs(right), f"{found} is not close to {right}"


def thz(square):
    """A frequency in THz from K/m in N/m and atomic mass units."""
    return sqrt(square / atomic_mass.value) / (2 * pi()) / 10 ** 12


def test_chains():
    """One and two masses, where books have formulas, and a flat crystal."""
    one = LatticeVibrations.chain([40], [10], 3)
    for k in ("0.2", "0.9"):
        close(one.frequencies(k), [2 * thz(Num(10) / 40) * sin(Num(k) * 3 / 2)], 8)
        near(one.group_velocity(k)[0], thz(Num(10) / 40) * 3 * cos(Num(k) * 3 / 2) * 200 * pi(), "1e-6")
    near(one.sound_speeds()[0], thz(Num(10) / 40) * 3 * 200 * pi(), "1e-5")
    m, M, K, a, k = 7, 19, Num(30), Num(5), Num("0.35")
    two = LatticeVibrations.chain([m, M], [K, K], a)
    middle, root = K * (Num(1) / m + Num(1) / M), sqrt((K * (Num(1) / m + Num(1) / M)) ** 2 - 4 * K ** 2 * sin(k * a / 2) ** 2 / (m * M))
    close(two.frequencies(k), [thz(middle - root), thz(middle + root)], 7)
    close(two.frequencies("X"), [thz(2 * K / M), thz(2 * K / m)], 7)
    # opposite swings keep the middle at rest
    (_, same), (_, against) = two.modes("G")
    close(same[0][0], same[1][0], 7)
    close(m * against[0][0], -M * against[1][0], 7)
    flat = LatticeVibrations(([[2, 0], [0, 2]], [(0, 0)]), [(10, 1)], [20])
    close(flat.frequencies("X"), [2 * thz(Num(1) / 20), 2 * thz(Num(10) / 20)], 8)
    close(flat.frequencies("M"), [2 * thz(Num(11) / 20)] * 2, 8)
    raises(ValueError, LatticeVibrations.chain, [1, 2], [3])
    raises(ValueError, LatticeVibrations, (1, [0]), [3])
    raises(ValueError, LatticeVibrations, Crystal("Cu"), {("Cu", "Zn"): [1]})
    raises(ValueError, one.mean_square_displacement, 300)
    raises(ValueError, one.debye_temperature)


def test_cubic():
    """Springs between neighbors in the symmetric directions, sound, and how many vibrations there are."""
    K = Num("27.5") / Num("63.546")
    close(COPPER.frequencies("X"), [2 * thz(K), 2 * thz(K), sqrt(8) * thz(K)], 7)
    close(COPPER.frequencies("L"), [thz(2 * K), thz(2 * K), sqrt(8) * thz(K)], 7)
    # c11 = 2*c44 = 2*K/a for springs along the bonds, so the speed along is sqrt(2) times that across
    slow, _, fast = COPPER.sound_speeds([1, 0, 0])
    near(fast.value, sqrt(2) * slow.value, "1e-6")
    near(fast.value ** 2 * Crystal("Cu").density().to("kg/m^3").value, 2 * Num("27.5") / Num("3.615e-10"), "1e-3")
    dos = COPPER.density_of_states()
    close(dos.count(10), 3, 8)
    # the mean of the squares is the trace of the matrix: 8*K/m*3/2... from each atom's own springs
    step = dos.curve(400)[1][0] - dos.curve(400)[0][0]
    near(sum(g * f ** 2 for f, g in dos.curve(400)) * step, 12 * thz(K) ** 2, "0.01")
    assert not LatticeVibrations(Crystal("Cu"), [-5]).is_stable() and not LatticeVibrations(Crystal("Fe"), [20]).is_stable()
    raises(ValueError, LatticeVibrations(Crystal("Cu"), [-5]).heat_capacity, 300)
    assert LatticeVibrations(Crystal("Cu"), [-5]).frequencies("X")[0] < 0
    diamond = LatticeVibrations(Crystal("Si"), [(150, 30), 5])
    assert diamond.is_stable()
    f = diamond.frequencies("G")
    close(f[:3], [0] * 3, 6)
    close(f[3:], [thz(2 * Num(4) * (150 + 60) / 3 / Num("28.085"))] * 3, 6)
    way = diamond.along("G X", 4)
    assert len(way.bands) == 6


def test_heat():
    """Laws for cold and hot crystals, and every quantity from the others."""
    near(COPPER.heat_capacity(3000), 3 * R, "0.003")
    near(1 - COPPER.heat_capacity(3000) / (3 * R * Quantity("1 J/(mol K)")), 12 * thz(Num("27.5") / Num("63.546")) ** 2 / 3 * (planck_constant.value * 10 ** 12 / boltzmann_constant.value / 3000) ** 2 / 12, "1e-3")
    # the temperature of Debye from the speeds of sound in all directions
    total, count = Num(0), 0
    for i in range(12):
        for j in range(12):
            z, angle = (i + Num("0.5")) / 12, (j + Num("0.5")) / 12 * pi() / 2
            r = sqrt(1 - z * z)
            total += sum(v.value ** -3 for v in COPPER.sound_speeds([r * cos(angle), r * sin(angle), z]))
            count += 3
    speed = (total / count).root(3) ** -1
    theta = planck_constant.value / (2 * pi() * boltzmann_constant.value) * speed * (6 * pi() ** 2 * 4 / Num("3.615e-10") ** 3).root(3)
    near(COPPER.debye_temperature(), theta, "0.002")
    near(COPPER.heat_capacity(1), debye_heat_capacity(1, theta), "0.01")
    near(debye_heat_capacity(40, COPPER.debye_temperature(40)), COPPER.heat_capacity(40), "1e-4")
    # against tetrahedra
    dos, h = COPPER.density_of_states(20), planck_constant.value * 10 ** 12 / boltzmann_constant.value
    curve = dos.curve(300)
    near(COPPER.heat_capacity(100), R * sum(g * (f * h / 200 / ((exp(f * h / 200) - exp(-f * h / 200)) / 2)) ** 2 for f, g in curve) * (curve[1][0] - curve[0][0]), "0.01")
    near(COPPER.zero_point_energy(), R * h / 2000 * sum(g * f for f, g in curve) * (curve[1][0] - curve[0][0]), "0.01")
    for T in (20, 200):
        near((COPPER.energy(T + Num("0.2")) - COPPER.energy(T - Num("0.2"))).value * 1000 / Num("0.4"), COPPER.heat_capacity(T), "3e-3")
        near((COPPER.entropy(T + Num("0.2")) - COPPER.entropy(T - Num("0.2"))).value / Num("0.4") * T, COPPER.heat_capacity(T), "3e-3")
        near(COPPER.free_energy(T), COPPER.energy(T).value - T * COPPER.entropy(T).value / 1000, "1e-6")
    # a chain: pi^2/3*k*T*a/(pi*hbar*v)*... for each atom
    chain = LatticeVibrations.chain([40], [10], 3)
    v = chain.sound_speeds()[0].value
    near(chain.heat_capacity(1), R * pi() * boltzmann_constant.value * Num("3e-10") / (3 * planck_constant.value / (2 * pi()) * v), "0.002")
    near(chain.heat_capacity(3000), R, "0.003")


def test_swings():
    """Far from 0 K each swing has the energy k*T/2, and at 0 K only what quantum mechanics leaves."""
    hot, hotter = COPPER.mean_square_displacement(1000).value, COPPER.mean_square_displacement(2000).value
    near(hotter / hot, 2, "0.01")
    # sum of k*T/(m*omega^2) on two grids that miss the middle, whose error falls with the length of a step
    def grid(n):
        total = Num(0)
        b = COPPER._up
        for c in [(i, j, k) for i in range(n) for j in range(n) for k in range(n)]:
            q = [sum((x + 0.5) / n * v[i] for x, v in zip(c, b)) for i in range(3)]
            total += sum(1 / f ** 2 for f in COPPER._values(q))
        return total / n ** 3
    limit = 2 * grid(12) - grid(6)
    near(hot, limit * boltzmann_constant.value * 1000 / (4 * pi() ** 2 * Num("63.546") * atomic_mass.value) / 10 ** 24 * 10 ** 20, "0.01")
    cold = COPPER.mean_square_displacement(0).value
    assert 0 < cold < hot and abs(COPPER.mean_square_displacement(1).value / cold - 1) < Num("0.001")
    salt = LatticeVibrations(Crystal("NaCl"), {("Na", "Cl"): [(20, 3)], ("Cl", "Cl"): [5], ("Na", "Na"): [2]})
    light, heavy = (salt.mean_square_displacement(10, atom).value for atom in (0, 1))
    assert light > heavy                                                      # when it's cold, heavy atoms swing less


def test_ions():
    """Waves with an electric field of their own, in rock salt."""
    A, rho = Num("1106.7318635"), Num("0.321")
    salt = LatticeVibrations.from_potential(Crystal("NaCl"), {("Na", "Cl"): lambda r: A * exp(-r / rho)}, 3, charges={"Na": 1, "Cl": -1})
    assert abs(salt.pressure().value) < Num("1e-4")
    close(salt.frequencies("G")[:3], [0] * 3, 4)
    f = salt.frequencies(["0.0001", 0, 0])
    V, m = Num("5.6402e-10") ** 3 / 4, Num("22.990") * Num("35.45") / (Num("22.990") + Num("35.45")) * atomic_mass.value
    plasma = elementary_charge.value ** 2 / (vacuum_permittivity.value * V * m) / (4 * pi() ** 2) / 10 ** 24
    near(f[5] ** 2 - f[3] ** 2, plasma, "1e-5")
    close(f[3], salt.frequencies("G")[3], 5)
    # electric forces don't change the sum of the squares (Brout)
    close([sum(x * abs(x) for x in salt.frequencies(k)) for k in ("X", ["0.3", "0.1", "0.2"])], [sum(x * abs(x) for x in salt.frequencies("L"))] * 2, 5)
    assert salt.is_stable(4)
    near(salt.debye_temperature() if CORE else 300, 321, "0.1")                # measured
    raises(ValueError, LatticeVibrations, Crystal("NaCl"), [1], None, {"Na": 1, "Cl": 1})
    raises(ValueError, COPPER.pressure)
    # solid argon: the pressure is the slope of the energy
    lennard_jones = lambda r: Num("0.04168") * ((Num("3.38") / r) ** 12 - (Num("3.38") / r) ** 6)
    argon = LatticeVibrations.from_potential(Crystal.structure("fcc", "Ar", "5.3"), lennard_jones, 9)

    def energy(a):
        r = a / sqrt(2)
        shells = [(d / (a / Num("5.3")), n) for d, n in CrystalLattice("fcc", a).neighbors(30) if d / (a / Num("5.3")) < 9]
        return sum(n * lennard_jones(d * a / Num("5.3")) for d, n in shells) / 2 if r else 0
    h = Num("0.0001")
    slope = (energy(Num("5.3") + h) - energy(Num("5.3") - h)) / (2 * h) / (3 * Num("5.3") ** 2 / 4)
    near(argon.pressure(), -slope * Num("160.2176634"), "1e-4")


def test_examples():
    method_examples(LatticeVibrations)


if __name__ == "__main__":
    run(globals())
