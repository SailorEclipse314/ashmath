"""Bands against formulas, other methods, and published gaps and masses.

Run it with: python tests/test_band_theory.py
"""

from checks import close, CORE, method_examples, raises, run

from ashmath import (BandGap, BandStructure, cos, Crystal, CrystalLattice, DensityOfStates, ellipk, exp, hartree_energy, I, KronigPenney, Matrix, Num, pi, PlaneWaveBands, Quantity, sin,
                     SommerfeldMetal, sqrt, TightBinding, ZonePath)

SWING = hartree_energy.to("eV").value * Num("0.529177210544") ** 2           # hbar^2/m in eV*angstrom^2
PLACES = [(Num("0.3"), Num("-0.7"), Num("1.1")), (Num("1.9"), Num("0.4"), Num("0.2"))]


def near(found, right, part):
    found = Num(found.value) if isinstance(found, Quantity) else Num(found)
    assert abs(found - Num(right)) <= Num(part) * abs(Num(right)), f"{found} is not close to {right}"


def test_simple_lattices():
    """The energies of one orbital on each lattice, as in every book."""
    formulas = {"sc": lambda x, y, z: -2 * (cos(x) + cos(y) + cos(z)), "bcc": lambda x, y, z: -8 * cos(x / 2) * cos(y / 2) * cos(z / 2),
                "fcc": lambda x, y, z: -4 * (cos(x / 2) * cos(y / 2) + cos(y / 2) * cos(z / 2) + cos(z / 2) * cos(x / 2)),
                "square": lambda x, y: -2 * (cos(x) + cos(y)), "triangular": lambda x, y: -2 * cos(x) - 4 * cos(x / 2) * cos(sqrt(3) / 2 * y), "chain": lambda x: -2 * cos(x)}
    for name, f in formulas.items():
        bands = TightBinding.neighbors(name, [-1])
        for k in PLACES:
            k = k[:bands.dimension]
            close(bands.energies(k), [f(*k)], 9)
        # the curvature at the bottom is t*a^2 times the sum over neighbors
        mass = bands.effective_mass("G")
        mass = mass[0, 0] if isinstance(mass, Matrix) else mass
        near(mass, SWING / (4 if name == "triangular" else 2) * (Num(4) / 3 if name == "triangular" else 1), "1e-4")
    graphene = TightBinding.neighbors("honeycomb", [-1])
    for x, y in ((Num("0.3"), Num("0.8")), (Num("2"), Num("-1"))):
        r = sqrt(3 + 2 * cos(x) + 4 * cos(x / 2) * cos(sqrt(3) / 2 * y))
        close(graphene.energies([x, y]), [-r, r], 9)
    close(graphene.energies("K"), [0, 0], 9)
    close(TightBinding.neighbors("kagome", [-1]).energies([Num("0.4"), Num("0.9")])[2], 2, 9)
    close(TightBinding.neighbors("lieb", [-1]).energies([Num("0.4"), Num("0.9")])[1], 0, 9)
    diamond, fcc = TightBinding.neighbors("diamond", [-1]), TightBinding.neighbors("fcc", [1])
    for k in PLACES:                                                          # E^2 = 4 + the sum over the 12 neighbors of fcc
        close(diamond.energies(k)[1] ** 2, 4 + fcc.energies(k)[0], 8)
    # a second shell
    bands = TightBinding.neighbors("square", ["-1", "0.3"])
    x, y = PLACES[0][:2]
    close(bands.energies([x, y]), [-2 * (cos(x) + cos(y)) + Num("1.2") * cos(x) * cos(y)], 9)
    close(bands.band_range(), [Num("-2.8"), Num("5.2")], 8)
    raises(ValueError, TightBinding.neighbors, "cube", [-1])
    raises(ValueError, TightBinding, 1, [0], [(0, 0, 1, -1), (0, 0, -1, -1)])
    raises(ValueError, TightBinding, 1, [0], [(0, 0, 0, -1)])
    raises(ValueError, TightBinding, 1, [0], [(0, 1, 0, -1)])
    raises(ValueError, bands.energies, "Q")
    raises(ValueError, bands.energies, [1])


def test_density_of_states():
    """Exact ones in one and two directions, the number of states, and sums of squares of the energies."""
    dos = TightBinding.neighbors("chain", [-1]).density_of_states()
    assert isinstance(dos, DensityOfStates)
    for E in ("-1.5", "0.2", "1.7"):
        near(dos(E), 2 / (pi() * sqrt(4 - Num(E) ** 2)), "0.01")
    dos = TightBinding.neighbors("square", [-1]).density_of_states()
    for E in ("-3", "-1", "2"):
        near(dos(E), ellipk(1 - (Num(E) / 4) ** 2) / pi() ** 2, "0.01")
    close(dos.count("-0.0001") + dos.count("0.0001"), 2, 6)
    near(TightBinding.neighbors("sc", [-1]).density_of_states(24)(0), 2 * Num("0.142743"), "0.01")
    for name, count in (("sc", 6), ("bcc", 8), ("fcc", 12), ("honeycomb", 3)):
        bands = TightBinding.neighbors(name, [-1])
        dos, n = bands.density_of_states(), 2 if name == "honeycomb" else 1
        curve = dos.curve(400)
        step = curve[1][0] - curve[0][0]
        close(dos.count(100), 2 * n, 8)
        near(sum(g for _, g in curve) * step, 2 * n, "0.01")
        near(sum(g * E ** 2 for E, g in curve) * step, 2 * n * count, "0.04")
    # symmetry makes it faster, but must not change anything
    bands = TightBinding.neighbors("fcc", [-1])
    usual = bands.density_of_states(6)
    other = TightBinding.neighbors("fcc", [-1])
    other._known = [([[1, 0, 0], [0, 1, 0], [0, 0, 1]], [[1.0, 0, 0], [0, 1.0, 0], [0, 0, 1.0]])]
    close([usual(E) for E in (-5, -1, 2)], [other.density_of_states(6)(E) for E in (-5, -1, 2)], 5)
    flat = TightBinding.neighbors("kagome", [-1]).density_of_states()
    close(flat.count("2.01") - flat.count("1.9999"), 2, 2)
    raises(ValueError, bands.fermi_energy, 3)


def test_orbitals():
    """s, p and d orbitals: the table of Slater and Koster, and the symmetry of a cube."""
    bonds = {("X", "X"): {"ss sigma": "-1.1", "sp sigma": "1.3", "pp sigma": "1.7", "pp pi": "-0.4"}}
    model = TightBinding.slater_koster(Crystal.structure("sc", "X", 1), {"X": {"s": -3, "p": 2}}, bonds)
    x, y, z = PLACES[0]
    H = model.hamiltonian([x, y, z])
    close(H[0, 0], -3 - Num("2.2") * (cos(x) + cos(y) + cos(z)), 9)
    close(H[1, 1], 2 + Num("3.4") * cos(x) - Num("0.8") * (cos(y) + cos(z)), 9)
    close(H[0, 2].imag, Num("2.6") * sin(y), 9)
    close(H[1, 2], 0, 9)
    fcc = TightBinding.slater_koster(Crystal.structure("fcc", "X", 2), {"X": {"s": -3, "p": 2}}, bonds)
    H = fcc.hamiltonian([x, y, z])
    close(H[1, 2], -2 * (Num("1.7") + Num("0.4")) * sin(x) * sin(y), 9)
    close(H[0, 1].imag, 2 * sqrt(2) * Num("1.3") * sin(x) * (cos(y) + cos(z)), 9)
    # d orbitals: turned waves have the same energies, also in directions that no table has
    bonds = {("X", "X"): {"ss sigma": -1, "sp sigma": "1.3", "sd sigma": "-0.9", "pp sigma": "1.7", "pp pi": "-0.4", "pd sigma": "-0.8", "pd pi": "0.3", "dd sigma": "-0.6", "dd pi": "0.4",
                          "dd delta": "-0.1"}}
    for kind in ("bcc", "fcc", "diamond"):
        model = TightBinding.slater_koster(Crystal.structure(kind, "X", 2), {"X": {"s": -3, "p": 2, "d": 1}}, bonds)
        right = model.energies([x, y, z])
        for k in ([y, z, x], [-x, y, -z], [y, x, z]):
            close(model.energies(k), right, 8)
    d = TightBinding.slater_koster(Crystal("Cu"), {"Cu": {"d": 0}}, {("Cu", "Cu"): {"dd sigma": 1, "dd pi": "0.1", "dd delta": "0.01"}}).hamiltonian("G")
    close(d[0, 0], Num("3.45"), 8)                                            # 3*sigma + 4*pi + 5*delta
    close([d[3, 3], d[4, 4]], [Num("2.145")] * 2, 8)                          # 3/2*sigma + 6*pi + 9/2*delta
    # two elements, each way around
    one = TightBinding.slater_koster(Crystal("GaAs"), {"Ga": {"s": 1, "p": 2}, "As": {"s": 3, "p": 4}}, {("Ga", "As"): {"ss sigma": -1, "sp sigma": 2, "ps sigma": 3}})
    two = TightBinding.slater_koster(Crystal("GaAs"), {"Ga": {"s": 1, "p": 2}, "As": {"s": 3, "p": 4}}, {("As", "Ga"): {"ss sigma": -1, "sp sigma": 3, "ps sigma": 2}})
    close(one.energies([x, y, z]), two.energies([x, y, z]), 9)
    raises(ValueError, TightBinding.slater_koster, Crystal("Cu"), {"Cu": {"s": 0}}, {("Cu", "Cu"): {"sp delta": 1}})


def test_semiconductors():
    """The gaps of Vogl, Hjalmarson and Dow, and of Cohen and Bergstresser."""
    for name, size, direct in (("Si", "1.17", False), ("Ge", "0.76", False), ("GaAs", "1.55", True)) if CORE else (("GaAs", "1.55", True),):
        gap = TightBinding.material(name).gap(8)
        assert isinstance(gap, BandGap) and gap.direct == direct
        near(gap.size, size, "0.01")
        close(gap.top, 0, 4)
        assert gap.optical >= gap.size - Num("1e-8")
    if CORE:
        silicon = PlaneWaveBands.material("Si")
        gap = silicon.gap(8)
        assert not gap.direct and Num("0.6") < gap.size < Num("1.2")
        mass = silicon.effective_mass(gap.bottom_wave, 4)
        sides = sorted(mass[i, i] for i in range(3))
        near(sides[2], "0.916", "0.06")                                       # measured
        near(sides[0], "0.19", "0.06")
        for name in ("GaAs", "InSb"):
            assert PlaneWaveBands.material(name).gap(8).direct, name
    E = PlaneWaveBands.material("Ge").energies("G")
    close(E[1:4], [E[1]] * 3, 8)
    close(sum(abs(c) ** 2 for c in TightBinding.material("Ge").states([1, "0.2", "0.3"])[0][1]), 1, 9)
    raises(ValueError, TightBinding.material, "Cu")
    raises(ValueError, TightBinding.material("Si").gap, 7)
    raises(ValueError, TightBinding.material("Si").effective_mass, "G", 3)


def test_plane_waves():
    """Free electrons, weak potentials, and the same barriers in three ways."""
    lattice = CrystalLattice("fcc", 4)
    free = PlaneWaveBands(lattice, bands=5)
    k = [Num("0.2"), Num("0.3"), Num("-0.1")]
    close(free.energies(k)[0], SWING / 2 * Num("0.14"), 8)
    close(free.effective_mass(k)[1, 1], 1, 5)
    near(free.velocity(k)[0], Num("0.2") * SWING * Quantity("1 eV angstrom").to("J m").value / Num("1.054571817e-34"), "1e-6")
    # the Fermi energy of Sommerfeld for two electrons in each cell
    metal = SommerfeldMetal(Quantity(2 / lattice.volume, "1/angstrom^3"))
    if CORE:
        near(free.fermi_energy(2), metal.fermi_energy.value, "0.02")
    for V in ("0.1", "0.4"):
        bands = PlaneWaveBands(lattice, {(1, 1, 1): V}, bands=2)
        E = bands.energies("L")
        near(E[1] - E[0], 2 * Num(V), "0.03")
    row = KronigPenney(10, 2, 3, bands=3)
    waves = PlaneWaveBands(10, lambda n: Num("0.6") if n == 0 else 3 * sin(pi() * n / 5) / (pi() * n), bands=3, cutoff=800)
    for k in (0, "0.1", "0.3"):
        for a, b in zip(row.energies([k]), waves.energies([k])):
            near(a, b, "1e-4")
    for n in range(3):
        for E in row.band_range(n):
            close(abs(row.discriminant(E)), 1, 6)
    close([row.discriminant(E) for E in row.energies(["0.17"])], [cos(Num("1.7"))] * 3, 8)
    wells = KronigPenney(6, 2, -5, bands=3)
    close([wells.discriminant(E) for E in wells.energies(["0.17"])], [cos(Num("1.02"))] * 3, 8)
    close(KronigPenney(5, 1, "1e-9", bands=2).energies(["0.3"])[0], SWING / 2 * Num("0.09"), 8)
    raises(ValueError, KronigPenney, 1, 2, 3)
    raises(ValueError, PlaneWaveBands, lattice, None, 500)


def test_masses_and_gaps():
    """A chain with two bonds, where everything has a formula, and bands that overlap."""
    t, s, a = Num("-2.9"), Num("-2.1"), Num("2.46")
    chain = TightBinding(a, [0, "0.5"], [(0, 1, 0, t), (0, 1, -1, s)])
    gap = chain.gap(2)
    close([gap.size, gap.optical], [Num("1.6")] * 2, 8)
    near(chain.effective_mass("X", 1), SWING * abs(t - s) / (abs(t * s) * a ** 2), "1e-4")
    near(chain.effective_mass("X", 0), -SWING * abs(t - s) / (abs(t * s) * a ** 2), "1e-4")
    k = Num("0.5")
    slope = -t * s * a * sin(k * a) / sqrt(t * t + s * s + 2 * t * s * cos(k * a))
    near(chain.velocity(k, 1)[0], slope * Num("1.602176634e-19") * Num("1e-10") / Num("1.054571817e-34"), "1e-6")
    values, slopes = chain._slopes([float(k), 0.0, 0.0])
    close([slopes[1][0], slopes[0][0]], [slope, -slope], 8)
    # two bands that overlap, in different places
    metal = TightBinding(1, [0, 0], [(0, 0, 1, 1), (1, 1, 1, 1)], [0, 3])
    assert not metal.gap(2).size and metal.gap(2).top > metal.gap(2).bottom
    # an indirect gap
    gap = TightBinding(1, [0, 0], [(0, 0, 1, -1), (1, 1, 1, -1)], [0, 5]).gap(2)
    assert not gap.direct
    close([gap.size, gap.top_wave[0], gap.bottom_wave[0]], [1, pi(), 0], 6)
    close(chain.fermi_energy(2), 0, 6)
    raises(ValueError, TightBinding.neighbors("kagome", [-1]).effective_mass, [1, "0.5"], 2, [1, 0])


def test_own_matrices():
    """Any matrix, complex jumps, and ways through the zone."""
    bands = BandStructure(1, lambda k: 2 * cos(k))
    close(bands.energies(1), [2 * cos(Num(1))], 9)
    raises(ValueError, BandStructure, 1, lambda k: [[0, 1], [2, 0]])
    # a flux through a ring moves the bottom of the band
    chain = TightBinding(1, [0], [(0, 0, 1, -exp(I * Num("0.5")))])
    close(chain.energies(1), [-2 * cos(Num("1.5"))], 9)
    close(chain.band_range(), [-2, 2], 8)
    # Haldane's model breaks the symmetry between k and -k, and has a gap of 6*sqrt(3)*t2
    a = [(1, 0), (0, 1), (-1, -1)]
    jumps = [(0, 1, c, -1) for c in ((0, 0), (0, 1), (-1, 0))] + [(0, 0, c, I / 10) for c in a] + [(1, 1, c, -I / 10) for c in a]
    haldane = TightBinding([[1, 0], [Num(-1) / 2, sqrt(3) / 2]], [(Num(1) / 3, Num(2) / 3), (Num(2) / 3, Num(1) / 3)], jumps)
    close(haldane.gap(2).size, 6 * sqrt(3) / 10, 6)
    way = bands.along(None, 10)
    assert isinstance(way, ZonePath) and len(way.bands) == 1 and len(way.bands[0]) == 11
    copper = TightBinding.neighbors("fcc", [-1]).along()
    assert [name for _, name in copper.ticks] == ["L", "G", "X", "U|K", "G"]
    assert copper.bands[0].count(None) == 1
    close(copper.bands[0][-1][1], -12, 9)
    if CORE:
        copper.plot(title="bands")
    raises(ValueError, bands.along, "G")
    raises(ValueError, TightBinding([[1, 0], ["0.3", "1.2"]], [(0, 0)], [(0, 0, (1, 0), 1)]).along)
    assert "K" in TightBinding.neighbors("honeycomb", [1]).special_points
    for kind, c in (("hexagonal", 2), ("tetragonal", 2)):
        TightBinding.neighbors(CrystalLattice(kind, 1, None, c), [1]).along(None, 2)


def test_examples():
    method_examples(ZonePath, DensityOfStates, *([TightBinding, PlaneWaveBands, KronigPenney] if CORE else []))


if __name__ == "__main__":
    run(globals())
