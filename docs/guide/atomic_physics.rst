Atomic physics
==============

.. currentmodule:: ashmath

Which electrons an atom has and how they are coupled, what relativity and the nucleus change, what fields do to the levels, and the method of Hartree and Fock for the energy
of any atom. Hydrogen without spin is in :doc:`quantum_mechanics`, and the light of atoms in :doc:`spectroscopy`.

Atoms and their terms
---------------------

An `Atom` knows its electrons, also as an ion. Hund's rules pick the ground level:

>>> iron = Atom("Fe")
>>> print(iron.configuration)
[Ar] 3d6 4s2
>>> iron.ground_level(), Atom("Fe3+").ground_level()
(TermSymbol('5D4'), TermSymbol('6S5/2'))

The electrons of an open shell can be coupled in several ways. Each way is a term, such as 3P: twice the spin plus 1, and a letter for the orbital angular momentum. With J,
the total angular momentum, it's a level:

>>> carbon = ElectronConfiguration("1s2 2s2 2p2")
>>> carbon.terms(), carbon.degeneracy()
({TermSymbol('3P'): 1, TermSymbol('1D'): 1, TermSymbol('1S'): 1}, 15)
>>> level = TermSymbol("2P3/2")
>>> level.S, level.L, level.J, level.degeneracy
(0.5, 1, 1.5, 4)
>>> round(level.lande_g(), 6)                                # how strongly it splits in a magnetic field
1.333333

The numbers behind this are `clebsch_gordan`, `wigner_3j`, `wigner_6j` and `wigner_9j`, which are exact. :doc:`representation_theory` has more about them.

Fine and hyperfine structure
----------------------------

Relativity splits the levels of hydrogen a little. `dirac_energy` is exact for a nucleus that only is a point, and `fine_structure_shift` says where it comes from, in hartrees:

>>> parts = fine_structure_shift(2, "p", "3/2")
>>> [f"{name}: {float(part):.3e}" for name, part in parts.items()]
['speed: -9.707e-07', 'spin: 5.547e-07', 'contact: 0.000e+00', 'total: -4.160e-07']
>>> dirac_energy(2, "1/2") < dirac_energy(2, "3/2")
True

Dirac gives 2s1/2 and 2p1/2 the same energy. They aren't the same, because the electron also pushes the field of light around (Lamb's shift). And the magnet in the nucleus
splits the ground state, which makes the radio waves of hydrogen in space with a wavelength of 21 cm:

>>> round((lamb_shift(2, "s", "1/2") - lamb_shift(2, "p", "1/2")).to("MHz").value)           # measured: 1057.8
1058
>>> round(hydrogen_hyperfine().to("MHz").value, 1)                                           # measured: 1420.4
1420.5

Magnetic fields
---------------

`CoupledLevels` has two angular momenta that are coupled, such as the electrons (J) and the nucleus (I), in any magnetic field. In a weak one each level splits evenly
(Zeeman), and in a strong one the two turn on their own (Paschen and Back). These are the two lowest levels of rubidium, with energies in MHz:

>>> rubidium = CoupledLevels("1/2", "3/2", 3417.34130545, g_J=2.00233113, g_I="-0.0009951414")
>>> round(rubidium.splitting(1, 2).value, 3)
6834.683
>>> states = rubidium.in_field("500 gauss")
>>> [(s.F, s.m, round(s.energy.value, 1)) for s in states]
[(1, 1, -4671.5), (1, 0, -4342.8), (1, -1, -3980), (2, -2, 1863.4), (2, -1, 2272.7), (2, 0, 2634.2), (2, 1, 2961.4), (2, 2, 3262.6)]

``CoupledLevels.fine_structure`` does the same for the spin and the orbit.

Electric fields
---------------

`stark_energy` is the shift of hydrogen in an electric field, in atomic units, and `stark_matrix` gets it from a matrix, also for several shells at once. The shell n = 2 moves in
proportion to the field, and the ground state only with its square:

>>> [round(E, 6) for E in stark_matrix([2], 0, "1e-4")]
[-0.1253, -0.1247]
>>> stark_energy(0, 0, 0, "1e-3") + 1/Num(2)
-0.00000225

Large atoms
-----------

If one electron is far out, the atom is nearly hydrogen. `RydbergAtom` has the measured differences, the quantum defects, for lithium to caesium:

>>> atom = RydbergAtom("Rb")
>>> round(atom.defect(50, "s"), 4), round(atom.radius(50, "s"))                 # the radius in Bohr radii
(3.1313, 3295)
>>> round(atom.wavelength((5, "s"), (50, "p")).to("nm").value, 2)
297.25

Hartree and Fock
----------------

`HartreeFock` lets each electron move in the mean field of the others until nothing changes any more. It works for every atom, and needs about a second for a light and 15 seconds for
a heavy one:

>>> neon = HartreeFock("Ne")
>>> round(neon.energy, 5)                                                   # in hartrees. Measured: -128.94
-128.5471
>>> {shell: round(E, 4) for shell, E in neon.orbital_energies.items()}
{'1s': -32.7724, '2s': -1.9304, '2p': -0.8504}
>>> round(neon.ionization_energy().value, 2)                              # in eV. Measured: 21.56
23.14
>>> round(neon.mean_radius("2p"), 4), round(neon.density(1), 4)
(0.9653, 0.4616)

What to watch out for
---------------------

- `HartreeFock` has about 9 digits, but the method itself is off by about 1% of the energy for light atoms, since electrons avoid each other more than a mean field
  knows. It also has no relativity, which matters from about 30 protons on. Ionization energies are off by about 10%.
- Hund's rules, which `Atom` uses, are right for nearly all ground states. ``ground_level`` was compared with the measured ones for the elements where the shells fill in an
  odd order, such as chromium and copper.
- `lamb_shift` has the largest part of the effect. It's right to about 1 in 1000.
- `RydbergAtom` is for large n. Below n = 8 it's less exact, except for the ground state, which is measured.
- g_I has the sign of g_J here, as in most tables for alkali atoms.
