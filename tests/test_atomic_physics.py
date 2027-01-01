"""Atomic physics against measured numbers, published tables and other ways to get the same number.

Run it with: python tests/test_atomic_physics.py
"""

import sys

from checks import close, method_examples, raises, run

from ashmath import (Atom, clebsch_gordan, CoupledLevels, dirac_energy, ElectronConfiguration, fine_structure_shift, HartreeFock, HydrogenAtom,
                     hydrogen_hyperfine, lamb_shift, lande_g, Num, RydbergAtom, slater_screening, sqrt, stark_energy, stark_matrix, TermSymbol)

PYTHON = "--python" in sys.argv               # then fewer of the slow ones


def near(found, expected, part):
    assert abs(found / Num(expected) - 1) < part, f"{found} isn't near {expected}"


def test_atoms():
    grounds = {"H": "2S1/2", "B": "2P1/2o", "C": "3P0", "N": "4S3/2o", "O": "3P2", "Ti": "3F2", "V": "4F3/2", "Cr": "7S3", "Mn": "6S5/2", "Fe": "5D4", "Co": "4F9/2",
               "Ni": "3F4", "Cu": "2S1/2", "Br": "2P3/2o", "Ag": "2S1/2", "Gd": "9D2o", "Au": "2S1/2", "Hg": "1S0", "Pd": "1S0"}
    for name, term in grounds.items():
        assert str(Atom(name).ground_level()) == term, (name, Atom(name).ground_level())
    assert Atom("Fe3+").electrons == 23 and str(Atom("Fe3+").ground_level()) == "6S5/2"
    for symbol in ("Xx", 200):
        raises(ValueError, lambda: Atom(symbol))


def test_terms():
    def all_terms(text):
        return {str(t) for t in ElectronConfiguration(text).terms()}
    assert all_terms("2p2") == {"1S", "3P", "1D"}
    assert all_terms("3d2") == {"1S", "3P", "1D", "3F", "1G"}
    # Holes have the same terms as electrons, and the states always add up.
    assert all_terms("3d8") == all_terms("3d2")
    for text in ("2p3", "3d5", "4f3", "2p1 3d1", "2p2 3s1"):
        c = ElectronConfiguration(text)
        assert sum(t.degeneracy * count for t, count in c.terms().items()) == c.degeneracy(), text
    for text in ("2P5/2", "3J", "2S3/2", "P"):
        raises(ValueError, lambda: TermSymbol(text))


def test_lande():
    """g is the mean of L + 2S along J, here from Clebsch and Gordan's numbers."""
    for J, L, S in (("1.5", 1, "0.5"), ("0.5", 1, "0.5"), (2, 1, 1), ("2.5", 2, "0.5")):
        J, L, S = Num(J), Num(L), Num(S)
        total, m = Num(0), -S
        while m <= S:
            if abs(J - m) <= L:
                total += clebsch_gordan(L, S, J, J - m, m, J) ** 2 * (J + m)
            m += 1
        close(lande_g(J, L, S), total / J, 40)


def test_fine_structure():
    # Dirac's levels with the same n and j are equal, and the shift is their first step.
    for n, l, j in ((1, "s", "1/2"), (2, "p", "3/2"), (3, "d", "5/2")):
        exact = dirac_energy(n, j) - HydrogenAtom().energy(n)
        near(fine_structure_shift(n, l, j)["total"], exact, 1e-4)
    shift = (lamb_shift(2, "s", "1/2") - lamb_shift(2, "p", "1/2")).to("MHz").value
    near(shift, "1057.845", 1e-3)
    near(hydrogen_hyperfine().to("MHz").value, "1420.405751768", 1e-4)


def test_coupled():
    # The clock states of caesium and the formula of Breit and Rabi.
    atom = CoupledLevels("1/2", "7/2", "2298.1579425", g_J="2.00254", g_I="-0.00039885395")
    close(atom.splitting(3, 4).value, Num("9192.63177"), 12)
    gap, field = Num("9192.63177"), Num("0.1")
    x = Num("13996.24493") * field * (Num("2.00254") + Num("0.00039885395")) / gap
    levels = {(s.F, s.m): s.energy.value for s in atom.in_field(field)}
    for m in (0, 2, -3):
        found = levels[4, m] - levels[3, m]
        near(found, gap * sqrt(1 + 4 * m * x / 8 + x * x), 1e-6)
    close(sum(s.energy.value for s in atom.in_field(field)), 0, 8)
    close(atom.g_factor(4), (Num("2.00254") - Num("0.00039885395") * 7) / 8, 9)
    raises(ValueError, lambda: CoupledLevels("1/3", 1, 1))


def test_stark():
    # The formula with two orders against the matrix of many shells.
    field = Num("2e-5")
    for n1, n2 in ((1, 0), (0, 1)):
        exact = min(stark_matrix(range(1, 9) if not PYTHON else range(1, 7), 0, field), key=lambda E: abs(E - stark_energy(n1, n2, 0, field)))
        close(exact, stark_energy(n1, n2, 0, field), 8)
    close(stark_energy(0, 0, 0, field), Num(-1) / 2 - Num(9) / 4 * field ** 2, 18)


def test_rydberg():
    atom = RydbergAtom("Na")
    near(atom.wavelength((3, "s"), (20, "p")).to("nm").value, "242.9", 3e-3)
    for l in range(4, 7):
        close(RydbergAtom("Rb").defect(30, l), 0, 1)
    near(RydbergAtom("H").energy(10, 0).value, "-0.13598287", 1e-5)
    raises(ValueError, lambda: RydbergAtom("Rb").energy(4, "s"))
    raises(ValueError, lambda: RydbergAtom("Fe"))


def test_hartree_fock():
    """Against Bunge, Barrientos and Bunge (1993)."""
    table = {"He": "-2.861679996", "Be": "-14.573023168"}
    if not PYTHON:
        table.update({"Li": "-7.432726931", "C": "-37.68861896", "N": "-54.40093421", "O": "-74.80939847", "Ne": "-128.5470981", "Ar": "-526.8175128", "Cr": "-1043.356376",
                      "Cu": "-1638.963742", "Kr": "-2752.054977", "Xe": "-7232.138364"})
    for name, energy in table.items():
        atom = HartreeFock(name)
        close(atom.energy, Num(energy), 6 if name not in ("Xe", "Kr") else 5)
        # The virial theorem: the energy is minus the kinetic one.
        near(-atom.kinetic_energy(), atom.energy, 1e-5)
    close(HartreeFock("He").orbital_energies["1s"], Num("-0.917955563"), 6)
    close(HartreeFock("He").mean_radius("1s"), Num("0.927273404"), 6)
    # One electron is exact.
    close(HartreeFock("He+").energy, -2, 8)
    close(slater_screening("N", "2p"), Num("3.9"), 12)
    raises(ValueError, lambda: HartreeFock("He", term="best"))


def test_methods():
    method_examples(Atom, ElectronConfiguration, TermSymbol, CoupledLevels, RydbergAtom, HartreeFock)


if __name__ == "__main__":
    run(globals())
