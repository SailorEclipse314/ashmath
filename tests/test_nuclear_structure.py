"""Nuclear structure theory against formulas, integrals, and measured levels.

Run it with: python tests/test_nuclear_structure.py
"""

from itertools import combinations

from checks import close, method_examples, raises, run

from ashmath import (InteractingBosonModel, InteractingShells, NilssonModel, NilssonOrbit, NuclearLevel, NuclearShells, Num, pairing_gap, PairingModel, pi, Quantity,
                     RotatingNucleus, sin, sqrt, surface_delta_interaction, triaxial_levels, WoodsSaxonNucleus)
from ashmath.core import float_functions as floats
from ashmath.nuclear_structure.interacting import _clebsch
from ashmath.nuclear_structure.shells import _rule


def near(found, right, part):
    found = Num(found.value) if isinstance(found, Quantity) else Num(found)
    assert abs(found - Num(right)) <= Num(part) * abs(Num(right)), f"{found} is not close to {right}"


def test_filling():
    for name, spin in (("O-15", "1/2-"), ("K-39", "3/2+"), ("Ca-43", "7/2-"), ("Y-89", "1/2-"), ("Nb-93", "9/2+"), ("Bi-209", "9/2-"), ("Pb-209", "9/2+"), ("C-12", "0+")):
        assert NuclearShells(name).spin_parity() == spin, name
    assert NuclearShells("N-14").spin_parity() is None
    close(NuclearShells("O-15").magnetic_moment(), Num("1.91304276") / 3, 7)
    close(NuclearShells("Sc-41").magnetic_moment(), 3 + Num("2.7928473446"), 7)
    raises(ValueError, NuclearShells("O-16").magnetic_moment)


def test_woods_saxon():
    """One orbit by another method, and waves that are normal to each other."""
    nucleus = WoodsSaxonNucleus("Pb-208")
    levels = {name: E for name, E, _ in nucleus.levels("n")}
    # Numerov's method from the middle: the wave must vanish far out at the energy that was found
    for name, E in ((n, levels[n]) for n in ("1s1/2", "3s1/2", "2f7/2", "1i13/2")):
        ends = [_end(nucleus, name, float(E) * (1 + d)) for d in (-1e-4, 1e-4)]
        assert ends[0] * ends[1] < 0, name
    places = [(8 * (1 + x), 8 * w) for x, w in _rule(32)]
    waves = [nucleus.wave(name, "p") for name in ("1s1/2", "2s1/2", "3s1/2")]
    for i, f in enumerate(waves):
        for k, g in enumerate(waves):
            close(sum(w * float(f(r)) * float(g(r)) for r, w in places), i == k, 5)
    inside = sum(4 * floats.pi * r * r * w * float(nucleus.density(r)) for r, w in places)
    near(inside, 208, "1e-4")
    light = WoodsSaxonNucleus("O-16")
    assert [name for name, _, _ in light.levels("n")][:3] == ["1s1/2", "1p3/2", "1p1/2"]
    raises(ValueError, nucleus.wave, "9s1/2")
    raises(ValueError, nucleus.levels, "electrons")


def _end(nucleus, name, E, step=0.01, far=16.0):
    from ashmath.nuclear_structure.orbits import orbit
    _, l, j = orbit(name)
    unit = nucleus._kinetic["n"]

    def g(r):
        return (E - nucleus._potential("n", l, j, r)) / unit - l * (l + 1) / r ** 2
    h = step ** 2 / 12
    k = 20 if l else 1
    before, now = ((k * step) ** (l + 1), ((k + 1) * step) ** (l + 1))
    gb, gn = g(k * step), g((k + 1) * step)
    while (k + 1) * step < far:
        ga = g((k + 2) * step)
        before, now = now, (2 * now * (1 - 5 * h * gn) - before * (1 + h * gb)) / (1 + h * ga)
        gb, gn, k = gn, ga, k + 1
    return now


def test_nilsson():
    """Without spin forces the energies have a formula. Measured spins of long nuclei. Round ones have the magic numbers."""
    e = Num("0.3")
    scale = ((1 + e / 3) ** 2 * (1 - 2 * e / 3)) ** (-Num(1) / 3)
    for orbit in NilssonModel("n", 0, 0).levels(e):
        assert isinstance(orbit, NilssonOrbit)
        close(orbit.energy, scale * (orbit.N + Num("1.5") + e / 3 * (orbit.N - 3 * orbit.n_z)), 8)
    for kind, count, e, name in (("p", 67, "0.28", "7/2-[523]"), ("p", 63, "0.28", "5/2+[413]"), ("n", 103, "0.28", "5/2-[512]"), ("p", 13, "0.3", "5/2+[202]")):
        assert NilssonModel(kind).last_orbit(count, e).name == name
    filled, levels = 0, NilssonModel("n").levels(0)
    gaps = {}
    for a, b in zip(levels, levels[1:]):
        filled += 2
        gaps[filled] = b.energy - a.energy
    for magic in (2, 8, 20, 50, 82, 126):
        assert gaps[magic] > Num("0.13"), magic
    raises(ValueError, NilssonModel, "x")
    raises(ValueError, NilssonModel().levels, 2)


def test_pairing():
    """One level has a formula for both ways. The gap equation must hold, and the exact energy is lower."""
    one = PairingModel([(0, 20)], "0.5", 8)
    close(one.exact_energies(), [-Num("0.5") * 4 * (10 - 4 + 1)], 8)
    close(one.gap, Num("0.5") * 10 * sqrt(Num("0.4") * Num("0.6")), 8)
    levels = [(0, 6), (1, 8), ("1.5", 4), (3, 2)]
    model = PairingModel(levels, "0.4", 10)
    close(sum(room / 2 / q for (_, room), q in zip(levels, model.quasiparticle_energies)) * Num("0.4") / 2, 1, 7)
    close(sum(room * v for (_, room), v in zip(levels, model.occupations)), 10, 7)
    assert model.exact_energies()[0] < model.energy
    weak = PairingModel([(0, 2), (1, 2)], "0.01", 2)
    assert weak.gap == 0 and weak.occupations == [1, 0]
    # two levels with one pair: a 2 x 2 matrix
    low = PairingModel([(0, 2), (1, 2)], "0.5", 2).exact_energies()
    close(low, [Num("0.5") - sqrt(Num("1.25")), Num("0.5") + sqrt(Num("1.25"))], 8)
    assert Num("0.5") < pairing_gap("Sn-120").value < 2
    raises(ValueError, PairingModel, [(0, 3)], 1, 2)


def _spherical(l, m, x):
    """A spherical harmonic at phi = 0, with the signs of Condon and Shortley."""
    a, p, q = abs(m), 1.0, 0.0
    for k in range(1, a + 1):
        p *= -(2 * k - 1) * floats.sqrt(1 - x * x)
    for k in range(a + 1, l + 1):
        p, q = ((2 * k - 1) * x * p - (k + a - 1) * q) / (k - a), p
    return floats.sqrt((2 * l + 1) / (4 * floats.pi) * floats.factorial(l - a) / floats.factorial(l + a)) * p * ((-1) ** a if m < 0 else 1)


def test_surface_force():
    """Every number of the force against the integral of four spherical harmonics with spins."""
    orbits = ["1d5/2", "2s1/2", "1f7/2"]
    shells = InteractingShells(orbits, [0] * 3, surface_delta_interaction(orbits), 0, 1)
    table, places = shells._pair_force(), shells._places
    harmonics = {(l, m): [_spherical(l, m, x) for x, _ in _rule(32)] for l in range(4) for m in range(-l, l + 1)}
    weights = [w for _, w in _rule(32)]

    def direct(*four):
        four = [places[k] for k in four]
        if four[0][2] != four[2][2] or four[1][2] != four[3][2] or four[0][1] + four[1][1] != four[2][1] + four[3][1]:
            return 0.0
        total = 0.0
        for s in (1, -1):
            for t in (1, -1):
                size, parts = 1.0, []
                for (k, m, _), up in zip(four, (s, t, s, t)):
                    n, l, j = shells._shells[k]
                    size *= _clebsch(2 * l, 1, j, m - up, up) * (-1) ** n
                    parts.append((l, (m - up) // 2))
                if size:
                    total += size * 2 * floats.pi * sum(w * a * b * c * d for w, a, b, c, d in zip(weights, *(harmonics[p] for p in parts)))
        return -4 * floats.pi * total
    for i, j in list(combinations(range(len(places)), 2))[::7]:
        row = {(k, l): v for k, l, v in table.get((i, j), ())}
        for k, l in combinations(range(len(places)), 2):
            assert abs(row.get((k, l), 0.0) - direct(i, j, k, l) + direct(i, j, l, k)) < 1e-10


def test_interacting_shells():
    """Neutrons alone against the pairing model, mirror nuclei, and the right number of levels."""
    pairs = {("1f7/2",) * 4 + (0, 1): -4}                                       # G*(2j + 1)/2 with G = 1
    four = InteractingShells(["1f7/2"], [0], pairs, neutrons=4)
    close(four.ground_state().energy, PairingModel([(0, 8)], 1, 4).exact_energies()[0], 8)
    assert isinstance(four.ground_state(), NuclearLevel) and four.ground_state().name == "0+"
    assert sorted(level.J for level in four.levels) == [0, 2, 2, 4, 4, 5, 6, 8]
    orbits = ["1d5/2", "2s1/2"]
    force = surface_delta_interaction(orbits, 1, "1.3")
    one, other = (InteractingShells(orbits, [0, "0.8"], force, *count) for count in ((1, 2), (2, 1)))
    close([level.energy for level in one.levels], [level.energy for level in other.levels], 8)
    assert [(x.name, x.T) for x in one.levels[:5]] == [(x.name, x.T) for x in other.levels[:5]]
    # three neutrons are the levels with T = 3/2 among those of two neutrons and a proton
    high = [x.energy for x in one.levels if x.T == Num("1.5")]
    close(high, [x.energy for x in InteractingShells(orbits, [0, "0.8"], force, 0, 3).levels], 7)
    close(sum(p + n for p, n in one.occupations().values()), 3, 8)
    # a force with the two orbits of a pair swapped: each swap gives the sign -(-1)^(j1 + j2 + J + 1 + T)
    def swapped(key, v):
        a, b, c, d, J, T = key
        return ((b, a, c, d, J, T), -v * (-1) ** ({"1d5/2": 5, "2s1/2": 1}[a] // 2 + {"1d5/2": 5, "2s1/2": 1}[b] // 2 + 1 + J + 1 + T)) if a != b else (key, v)
    turned = InteractingShells(orbits, [0, "0.8"], dict(swapped(*item) for item in force.items()), 1, 2)
    close([level.energy for level in turned.levels], [level.energy for level in one.levels], 8)
    raises(ValueError, InteractingShells, ["1f7/2"], [0], {("1f7/2",) * 4 + (1, 1): 1}, 0, 2)
    raises(ValueError, InteractingShells, ["1f8/2"], [0], {}, 0, 2)
    raises(ValueError, InteractingShells, ["1f7/2"], [0], {}, 0, 9)


def test_rotation():
    band = RotatingNucleus("Ho-165", "0.3", "7/2", "94.7 keV")
    near(band.energy("11/2") / band.energy("9/2"), Num(20) / 9, "1e-9")
    near(RotatingNucleus("Er-166", "0.34", first_energy="80.6 keV").energy(4).value, Num("0.0806") * 20 / 6, "1e-9")
    even = RotatingNucleus("Dy-162", "0.3")
    # B(E2) of 2 -> 0 is Q^2/(16*pi), and the spectroscopic moment is -2/7 of Q
    Q = even.quadrupole_moment().value * 100
    near(even.transition_strength(2, 0), Q ** 2 / (16 * pi()), "1e-9")
    near(even.spectroscopic_moment(2).value * 100, -2 * Q / 7, "1e-9")
    near(even.rigidity(), 1, "1e-12")
    raises(ValueError, even.energy, 3)
    for gamma in ("10 deg", "22 deg", "30 deg"):                                 # Davydov and Filippov's formula for the two with J = 2
        g = Quantity(gamma).to("rad").value
        root = sqrt(1 - Num(8) / 9 * sin(3 * g) ** 2)
        second = [E for E, J, k in triaxial_levels(gamma, 2) if (J, k) == (2, 2)][0]
        close(second, (1 + root) / (1 - root), 8)
    raises(ValueError, triaxial_levels, 0)


def test_bosons():
    """The three cases with formulas: energies and B(E2)."""
    swings = InteractingBosonModel(5, pair_energy=1)
    assert [E for E, _, _ in swings.levels(6)] == [0, 1, 2, 2, 2, 3] and {L for E, L, _ in swings.levels() if E == 2} == {0, 2, 4}
    close(swings.transition_strength(4, 2), 2 * (5 - 1), 7)
    turns, N = InteractingBosonModel(5, quadrupole=-1, chi=-sqrt(7) / 2), 5
    for L in (2, 4, 6):
        close(turns.energy(L), Num(3) / 8 * L * (L + 1), 7)
    close(turns.energy(0, 2), Num(3) * (2 * N - 1), 7)                           # (10, 0) and (6, 2)
    close(turns.transition_strength(2, 0), Num(N * (2 * N + 3)) / 5, 7)
    soft = InteractingBosonModel(5, quadrupole=-1)
    close([soft.energy(2), soft.energy(4), soft.energy(6)], [4, 10, 18], 7)
    close(soft.transition_strength(2, 0), Num(N * (N + 4)) / 5, 7)
    close(soft.transition_strength((2, 2), 0), 0, 7)
    between = InteractingBosonModel(4, "0.5", "-0.02", "-1.1", "0.01")
    close(between.transition_strength(0, (2, 2)), 5 * between.transition_strength((2, 2), 0), 7)
    raises(ValueError, InteractingBosonModel, 17)
    raises(ValueError, between.transition_strength, 3, 2)


def test_examples():
    method_examples(NuclearShells, WoodsSaxonNucleus, NilssonModel, PairingModel, InteractingShells, RotatingNucleus, InteractingBosonModel)


if __name__ == "__main__":
    run(globals())
