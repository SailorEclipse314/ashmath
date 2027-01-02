"""Molecular quantum chemistry against PySCF, exact energies, and other ways to get the same number.

Run it with: python tests/test_molecular_quantum_chemistry.py
"""

import sys

from checks import close, method_examples, raises, run

from ashmath import (ConfigurationInteraction, exp, GaussianBasis, KohnSham, MolecularHartreeFock, Molecule, MollerPlesset, Num, pi, Quantity, sqrt)

PYTHON = "--python" in sys.argv               # then fewer of the slow ones
OXYGEN = [("O", 0, 0, 0), ("O", 0, 0, "1.2075")]


def hydrogen(distance):
    return [("H", 0, 0, 0), ("H", 0, 0, distance)]


def test_integrals():
    """Round Gaussians have short formulas, and turning or moving a molecule changes nothing."""
    a, b = Num("0.8"), Num("1.7")
    R = Num("0.9") / Num("0.529177210544")
    basis = GaussianBasis([("H", 0, 0, 0), ("He", 0, 0, "0.9")], {"H": [("s", [a], [1])], "He": [("s", [b], [1])]})
    S = (2 * sqrt(a * b) / (a + b)) ** Num("1.5") * exp(-a * b / (a + b) * R ** 2)
    close(basis.overlap()[0, 1], S, 9)
    close(basis.kinetic()[0, 1], a * b / (a + b) * (3 - 2 * a * b / (a + b) * R ** 2) * S, 9)
    close(basis.kinetic()[1, 1], 3 * b / 2, 9)
    close(basis.repulsion(0, 0, 0, 0), 2 * sqrt(a / pi()), 9)
    for n in ("6-31G*", "cc-pVDZ") + (() if PYTHON else ("cc-pVTZ", "6-311G**", "aug-cc-pVDZ")):
        S = GaussianBasis("water", n).overlap()
        for i in range(S.shape[0]):
            close(S[i, i], 1, 7)
    places = Molecule("water").places
    c, s = Num("0.6"), Num("0.8")
    turned = [(n, c * x - s * y + 1, c * (s * x + c * y) - s * z, s * (s * x + c * y) + c * z - 2) for n, (x, y, z) in zip("OHH", places)]
    close(MolecularHartreeFock(turned, "6-31G*").energy, MolecularHartreeFock("water", "6-31G*").energy, 8)


def test_basis_sets():
    assert GaussianBasis("water", "cc-pVDZ").size == 24 and GaussianBasis("water", "6-31G*").size == 19
    assert "STO-3G" in GaussianBasis.known()
    raises(ValueError, GaussianBasis, "water", "no such set")
    raises(ValueError, MolecularHartreeFock, "water", multiplicity=2)
    raises(ValueError, MolecularHartreeFock, "water", charge=10)


def test_hartree_fock():
    """Energies and dipoles in atomic units from PySCF 2.15, and the exact limit of one electron."""
    cases = [("water", "STO-3G", {}, "-74.9631198617"), ("water", "6-31G*", {}, "-76.0104769352"), ("water", "STO-3G", {"charge": 1}, "-74.6561112133"),
             ("ammonia", "3-21G", {}, "-55.8704603375"), ("HCN", "6-31G", {}, "-92.8279779223")]
    if not PYTHON:
        cases += [("water", "cc-pVDZ", {}, "-76.0267414245"), ("water", "6-311G**", {}, "-76.0463641095"), ("water", "cc-pVTZ", {}, "-76.0570820240"),
                  (OXYGEN, "6-31G", {"multiplicity": 3}, "-149.5455745334")]
    for molecule, basis, options, energy in cases:
        close(MolecularHartreeFock(molecule, basis, **options).energy, Num(energy), 8)
    water = MolecularHartreeFock("water", "6-31G*")
    close(water.dipole_moment()[2], Num("2.22708715"), 4)
    close(MolecularHartreeFock("CO2").dipole_moment(), [0, 0, 0], 6)
    atom = MolecularHartreeFock([("H", 0, 0, 0)], "6-311G**")
    assert -Num("0.5") < atom.energy < -Num("0.4998")
    # One electron and two protons: below this basis set lies the exact energy
    ion = MolecularHartreeFock(hydrogen("1.0583544"), "6-311G**" if PYTHON else "cc-pVTZ", charge=1)
    assert -Num("0.60263421") < ion.energy < -Num("0.6005")
    # Far apart, two kinds of orbitals give two atoms
    far = MolecularHartreeFock(hydrogen(6), "6-31G", unrestricted=True)
    alone = MolecularHartreeFock([("H", 0, 0, 0)], "6-31G")
    close(far.energy, 2 * alone.energy, 5)
    close(far.spin_squared(), 1, 4)


def test_forces():
    """The forces are the slopes of the energy, and they and their turning add up to nothing."""
    bohr, h = Num("0.529177210544"), Num("0.001")

    def bent(x, kind=MolecularHartreeFock, **options):
        return kind([("O", 0, 0, 0), ("H", 0, "0.8", "0.6"), ("H", 0, "-0.8", x)], **options)
    for kind, options in [(MolecularHartreeFock, {"basis": "6-31G*"}), (MolecularHartreeFock, {"basis": "6-31G", "charge": 1}), (KohnSham, {"functional": "PBE", "grid": (30, 110) if PYTHON else (75, 302)})]:
        slope = (bent(Num("0.5") + h, kind, **options).energy - bent(Num("0.5") - h, kind, **options).energy) / (2 * h) * bohr
        forces = bent(Num("0.5"), kind, **options).forces()
        digits = 5 if kind is MolecularHartreeFock else 2 if PYTHON else 3
        close(forces[2][2], -slope, digits)
        close([sum(f[k] for f in forces) for k in range(3)], [0, 0, 0], digits)


def test_shapes():
    """Shapes and vibrations of Hartree-Fock with 3-21G, from PySCF and published tables."""
    water = MolecularHartreeFock("water", "3-21G").optimized()
    close([water.molecule.distance(0, 1), water.molecule.angle(1, 0, 2)], [Num("0.9667"), Num("107.68")], 3)
    modes = water.vibrations()
    close(modes.frequencies, [1799, 3812, 3946], 2)
    assert modes.symmetries == ["A1", "A1", "B1"] and len(modes.intensities) == 3
    if not PYTHON:
        # H jumps around CN: the way over the barrier is the only imaginary one
        top = MolecularHartreeFock([("H", "1.1", "0.3", 0), ("C", 0, 0, 0), ("N", 0, "1.18", 0)], "3-21G").optimized(saddle=True)
        found = top.vibrations().frequencies
        assert found[0] < -500 and all(f > 0 for f in found[1:]), found
        assert top.energy > MolecularHartreeFock("HCN", "3-21G").optimized().energy


def test_density():
    """The density holds all electrons, and Kato's rule gives its slope at a nucleus in a large basis only roughly."""
    water = MolecularHartreeFock("water", "6-31G")
    close(sum(water.charges()), 0, 7)
    close(sum(water.charges("lowdin")), 0, 7)
    assert water.density((0, 0, 0)) > 250 and water.orbital_symmetries()[:5] == ["A1", "A1", "B1", "A1", "B2"]
    close(water.density((0, 0, "0.4")), 2 * sum(water.orbital(k)(0, 0, Num("0.4")) ** 2 for k in range(5)), 7)
    oxygen = MolecularHartreeFock(OXYGEN, multiplicity=3)
    assert oxygen.spin_density(("0.5", 0, 0)) > 0


def test_density_functionals():
    """Against PySCF with a much finer grid. An own functional gives the same as a named one."""
    known = {"LDA": "-75.8444257", "PBE": "-76.3218872", "BLYP": "-76.3877369", "PBE0": "-76.3255966", "B3LYP": "-76.4087554"}
    for name in (["B3LYP"] if PYTHON else known):
        found = KohnSham("water", name, "6-31G*", grid=(40, 110) if PYTHON else (75, 302))
        assert abs(found.energy - Num(known[name])) < Num("0.0003" if PYTHON else "0.000005"), (name, found.energy)
    third = Num(1) / 3

    def exchange(a, b):
        return -Num(3) / 4 * (6 / pi()) ** third * (a ** (4 * third) + b ** (4 * third))
    grid = (30, 110)
    one = KohnSham([("He", 0, 0, 0)], exchange, "6-31G", grid=grid)
    full = KohnSham([("He", 0, 0, 0)], lambda a, b: 0 * a, "6-31G", exchange=1, grid=grid)          # only exact exchange: Hartree-Fock
    close(full.energy, MolecularHartreeFock([("He", 0, 0, 0)], "6-31G").energy, 7)
    assert one.energy > full.energy                                                               # local exchange is too weak
    raises(ValueError, KohnSham, "water", "no such one")


def test_perturbation():
    for basis, energy in (("STO-3G", "-74.9987210974"), ("6-31G*", "-76.1990513330")) + (() if PYTHON else (("cc-pVDZ", "-76.2307909746"),)):
        close(MollerPlesset("water", basis=basis).energy, Num(energy), 7)


def test_configuration_interaction():
    """All configurations: against PySCF, and for two electrons against the exact energy of hydrogen."""
    close(ConfigurationInteraction("water", states=2 if PYTHON else 4).energies, [Num(E) for E in ("-75.0127593132", "-74.6153666859", "-74.5556831210", "-74.5117380445")[:2 if PYTHON else 4]], 7)
    if not PYTHON:
        ion = ConfigurationInteraction(MolecularHartreeFock("water", charge=1))
        close(ion.energy, Num("-74.6952493804"), 7)
        near = ConfigurationInteraction(hydrogen("0.7414"), basis="cc-pVTZ").energy
        assert Num("-1.17448") < near < Num("-1.172"), near
    far = ConfigurationInteraction(hydrogen(8), basis="6-31G")
    close(far.energy, 2 * MolecularHartreeFock([("H", 0, 0, 0)], "6-31G").energy, 6)
    close(sum(far.natural_occupations()), 2, 7)
    # Two electrons: singles and doubles are already everything
    close(ConfigurationInteraction(hydrogen(1), 2, basis="6-31G").energy, ConfigurationInteraction(hydrogen(1), basis="6-31G").energy, 8)
    few, full = ConfigurationInteraction("water", 2), ConfigurationInteraction("water")
    assert full.energy < few.energy < MolecularHartreeFock("water").energy
    assert abs(few.energy + few.davidson_correction() - full.energy) < abs(few.energy - full.energy)


def test_methods():
    method_examples(GaussianBasis, MolecularHartreeFock, KohnSham, MollerPlesset, ConfigurationInteraction)
    assert isinstance(MolecularHartreeFock("water").ionization_energy(), Quantity)


if __name__ == "__main__":
    run(globals())
