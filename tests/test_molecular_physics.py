"""Molecular physics against measured numbers, exact energies and other ways to get the same number.

Run it with: python tests/test_molecular_physics.py
"""

import sys

from checks import close, method_examples, raises, run

from ashmath import (cos, DiatomicMolecule, DiatomicOrbitals, Graph, HuckelMolecule, HydrogenMoleculeIon, Molecule, MolecularVibrations, MorsePotential, Num,
                     pi, PointGroup, RigidRotor, SchrodingerOperator, sqrt)

PYTHON = "--python" in sys.argv               # then fewer of the slow ones


def near(found, expected, part):
    assert abs(found / Num(expected) - 1) < part, f"{found} isn't near {expected}"


def test_shapes():
    groups = {"water": "C2v", "ammonia": "C3v", "methane": "Td", "CO2": "D*h", "benzene": "D6h", "ethylene": "D2h", "SF6": "Oh"}
    for name, group in groups.items():
        m = Molecule(name)
        assert m.point_group.name == group, (name, m.point_group.name)
    # Each group: the squares of the sizes of its representations add up to its order, and its rows are orthogonal.
    for name in ("water", "ammonia", "methane", "SF6", "ethylene"):
        group = Molecule(name).point_group
        rows = [group.characters(label) for label in group.labels()]
        for i, a in enumerate(rows):
            for j, b in enumerate(rows):
                close(sum(x * y for x, y in zip(a, b)) / group.order, int(i == j), 7)
    water = Molecule("water")
    close(water.angle(1, 0, 2), Num("104.45"), 2)


def test_vibrations():
    """Two atoms and a spring: the formula. Isotopes: the rule of Teller and Redlich."""
    hcl = DiatomicMolecule("HCl")
    k = hcl.force_constant().value
    two = Molecule([("H", 0, 0, 0), ("Cl", 0, 0, "1.2746")]).vibrations({("H", "Cl"): k})
    near(two.frequencies[0], hcl.we, 1e-7)
    spring, bend = {("O", "H"): 766}, {("H", "O", "H"): "0.645"}
    light = Molecule("water")
    heavy = Molecule([("D" if s == "H" else s, *p) for s, p in zip(light.symbols, light.places)])
    a, b = light.vibrations(spring, bend), heavy.vibrations({("O", "D"): 766}, {("D", "O", "D"): "0.645"})
    ratio = Num(1)
    for x, y in zip(b.frequencies, a.frequencies):
        ratio *= x / y
    mh, md, mo = Num("1.0078250319"), Num("2.01410177784"), Num("15.9949146196")
    turning = Num(1)
    for x, y in zip(light.rotational_constants("1/cm"), heavy.rotational_constants("1/cm")):
        turning *= sqrt(x.value / y.value)
    expected = (mh / md) ** 3 * ((2 * md + mo) / (2 * mh + mo)) ** (Num(3) / 2) * turning
    near(ratio, expected, 1e-6)
    for modes in (a, Molecule("CO2").vibrations({("C", "O"): 1550}, {("O", "C", "O"): "0.78"})):
        total = modes.zero_point_energy().value
        near(total, sum(modes.frequencies) / 2 / Num("8065.543937"), 1e-8)
    assert sorted(a.symmetries) == ["A1", "A1", "B1"] and all(a.infrared) and all(a.raman)
    methane = Molecule("methane").vibrations({("C", "H"): 500}, {("H", "C", "H"): "0.5"})
    assert sorted(methane.symmetries) == sorted(["A1", "E", "E"] + ["T2"] * 6)
    assert [s == "T2" for s in methane.symmetries] == methane.infrared and all(methane.raman)
    raises(ValueError, lambda: light.vibrations({("O", "C"): 1}))


def test_rotation():
    # The levels for J = 1 are sums of two constants, and the sum of all for one J is known.
    A, B, C = 9, 5, 2
    top = RigidRotor(A, B, C)
    assert sorted(E for E, _, _ in top.levels(1)) == [B + C, A + C, A + B]
    for J in range(5):
        close(sum(E for E, _, _ in top.levels(J)), Num(J * (J + 1) * (2 * J + 1) * (A + B + C)) / 3, 10)
    # A small change from a symmetric top changes little.
    for (E, _, _), (F, _, _) in zip(RigidRotor(5, 2, 2).levels(1), RigidRotor(5, "2.000001", 2).levels(1)):
        close(E, F, 5)
    # Warm gases behave as in classical physics.
    T, c = 300, Num("1.438776877")
    near(RigidRotor(1, symmetry_number=2).partition_function(T), T / c / 2, 2e-3)
    near(RigidRotor(1, "0.8", "0.5").partition_function(T), sqrt(pi() * (T / c) ** 3 / (Num("0.4"))), 5e-3)
    raises(ValueError, lambda: RigidRotor(1, 2))


def test_two_atoms():
    for name, length in (("H2", "0.74144"), ("CO", "1.128323"), ("N2", "1.097685"), ("HI", "1.60916"), ("O2", "1.20752"), ("I2", "2.6663")):
        near(DiatomicMolecule(name).bond_length().value, length, 2e-4)
    near(DiatomicMolecule("CO").energy(1) - DiatomicMolecule("CO").energy(0), "2143.27", 1e-4)
    near(DiatomicMolecule("H2").energy(1) - DiatomicMolecule("H2").energy(0), "4161.17", 1e-3)
    near(DiatomicMolecule("H2").isotope("D", "D").we, "3115.5", 2e-3)
    raises(ValueError, lambda: DiatomicMolecule("XY"))


def test_morse():
    """The levels by formula against a solver that only knows the potential."""
    morse = MorsePotential(1000, 1, 2, 1)
    unit = morse._unit
    found = SchrodingerOperator(lambda r: morse(r) / unit, "(0, inf)").eigenvalues(1 if PYTHON else 3)
    for v, E in enumerate(found):
        close(E * unit, morse.energy(v), 4 if PYTHON else 6)
    h2 = DiatomicMolecule("H2").morse()
    for v in (0, 3):
        psi = h2.state(v)
        close(psi.probability(None), 1, 8)
        close(psi.mean_position(), h2.mean_distance(v), 7)
    raises(ValueError, lambda: h2.energy(h2.count))
    raises(ValueError, lambda: MorsePotential("0.001", 1, 1, 1))


def test_one_electron():
    """Against tables of the exact energies (Madsen and Peek, 1971, and newer)."""
    ion = HydrogenMoleculeIon(2)
    close(ion.energy(), Num("-0.6026342144949"), 9)
    for state, E in (((0, 1, 0), "-0.6675343922"), ((1, 0, 0), "-0.4287718199"), ((0, 0, 1), "-0.3608648753"), ((2, 0, 0), "-0.2127326818")):
        close(ion.electronic_energy(*state), Num(E), 9)
    # The nuclei together are an ion of helium, and far apart a hydrogen atom and a proton, whose field polarizes it.
    near(HydrogenMoleculeIon("0.01").electronic_energy(), -2, 1e-3)
    R = Num(20)
    close(HydrogenMoleculeIon(R).energy(), Num("-0.5") - Num(9) / 4 / R ** 4, 6)
    # With the charges 2 and 1 far apart: the electron is at the larger one.
    near(HydrogenMoleculeIon(30, (2, 1)).electronic_energy(), -2 - 1 / Num(30), 1e-5)
    best = HydrogenMoleculeIon.equilibrium()
    close(best.distance, Num("1.9971933"), 6)
    raises(ArithmeticError, lambda: HydrogenMoleculeIon.equilibrium((2, 2)))


def test_huckel():
    # Rings have 2*cos(2*pi*k/n) and chains 2*cos(pi*k/(n + 1)): sums of sines and cosines.
    for n in (3, 5, 8):
        ring = HuckelMolecule([(k, (k + 1) % n) for k in range(n)])
        chain = HuckelMolecule([(k, k + 1) for k in range(n - 1)])
        for found, expected in ((ring, [2 * cos(2 * pi() * k / n) for k in range(n)]), (chain, [2 * cos(pi() * k / (n + 1)) for k in range(1, n + 1)])):
            for a, b in zip(found.energies, sorted(expected, reverse=True)):
                close(a, b, 12)
            close(sum(found.charge(k) for k in found.atoms), n, 12)
            close(2 * sum(found.bond_order(a, b) for a, b in found._pairs), found.total_energy(), 11)
    close(HuckelMolecule("naphthalene").total_energy(), Num("13.68323850593"), 9)
    assert HuckelMolecule(Graph.cycle(6)).energies == HuckelMolecule("benzene").energies
    # A heavier atom draws the electrons.
    pyridine = HuckelMolecule([(k, (k + 1) % 6) for k in range(6)], sites={0: "0.5"})
    assert pyridine.charge(0) > 1 > pyridine.charge(1)
    raises(ValueError, lambda: HuckelMolecule("caffeine"))


def test_orbitals():
    table = {"H2": (1, 0, "1Sigma+g"), "He2": (0, 0, "1Sigma+g"), "B2": (1, 2, "3Sigma-g"), "C2": (2, 0, "1Sigma+g"), "N2": (3, 0, "1Sigma+g"),
             "N2+": ("2.5", 1, "2Sigma+g"), "O2+": ("2.5", 1, "2Pig"), "O2": (2, 2, "3Sigma-g"), "F2": (1, 0, "1Sigma+g"), "NO": ("2.5", 1, "2Pi")}
    for name, (order, alone, term) in table.items():
        m = DiatomicOrbitals(name)
        assert (m.bond_order, m.unpaired, m.term) == (Num(order), alone, term), name
    for bad in ("O3", "FeO", "HF", "Ne2-"):
        raises(ValueError, lambda: DiatomicOrbitals(bad))


def test_methods():
    method_examples(Molecule, PointGroup, MolecularVibrations, RigidRotor, DiatomicMolecule, MorsePotential, HydrogenMoleculeIon, HuckelMolecule, DiatomicOrbitals)


if __name__ == "__main__":
    run(globals())
