Molecular quantum chemistry
===========================

.. currentmodule:: ashmath

The electrons of molecules from first principles: energies, shapes, vibrations and excited states, with nothing measured except the masses and charges of the particles. For
single atoms see `HartreeFock` in :doc:`atomic_physics`. Places are in angstrom and energies in hartrees, which are 27.2 eV or 2625.5 kJ/mol.

Hartree and Fock
----------------

Each electron moves in the field of the nuclei and the mean field of all the others. `MolecularHartreeFock` takes the name of a molecule, a `Molecule`, or a list of atoms with
their places:

>>> water = MolecularHartreeFock("water", "6-31G*")
>>> round(water.energy, 6)
-76.010477
>>> [round(E, 3) for E in water.orbital_energies[:5]], water.orbital_symmetries()[:5]
([-20.561, -1.341, -0.706, -0.571, -0.498], ['A1', 'A1', 'B1', 'A1', 'B2'])
>>> round(water.ionization_energy().value, 1), round(water.gap(), 2)              # in eV, and in hartrees
(13.5, 0.71)

The dipole moment is in debye. The charges of the atoms are only one way to share the electrons:

>>> [round(c, 2) for c in water.dipole_moment()], [round(q, 2) for q in water.charges()]
([0, 0, 2.23], [-0.87, 0.43, 0.43])
>>> round(MolecularHartreeFock("HCN").bond_order(1, 2), 1)
3

``density(place)``, ``orbital(k)`` and ``potential(place)`` are functions in space. With electrons that are alone, the two spins get their own orbitals. Oxygen has two of them:

>>> oxygen = MolecularHartreeFock([("O", 0, 0, 0), ("O", 0, 0, 1.2075)], "6-31G*", multiplicity=3)
>>> round(oxygen.energy, 4), round(oxygen.spin_squared(), 2)
(-149.6148, 2.03)

Basis sets
----------

Orbitals are made of Gaussians at the atoms, because their integrals have formulas. A larger basis set is better and slower. The ones that are here go up to argon:

>>> GaussianBasis.known()
['STO-3G', '3-21G', '6-31G', '6-31G*', '6-31G**', '6-311G**', 'cc-pVDZ', 'aug-cc-pVDZ', 'cc-pVTZ']
>>> for name in ("STO-3G", "6-31G*", "cc-pVTZ"):
...     print(name, GaussianBasis("water", name).size, round(MolecularHartreeFock("water", name).energy, 4))
STO-3G 7 -74.9631
6-31G* 19 -76.0105
cc-pVTZ 58 -76.0571

`GaussianBasis` also takes your own exponents, and gives the integrals themselves:

>>> basis = GaussianBasis([("H", 0, 0, 0), ("H", 0, 0, 0.74)], {"H": [("s", [0.5], [1])]})
>>> round(basis.overlap()[0, 1], 6), round(basis.repulsion(0, 0, 1, 1), 6)
(0.613314, 0.599262)

Shapes and vibrations
---------------------

The forces on the nuclei are exact slopes of the energy. ``optimized`` follows them to the best shape, and ``vibrations`` says how the molecule swings there:

>>> best = MolecularHartreeFock("water", "3-21G").optimized()
>>> round(best.molecule.distance(0, 1), 3), round(best.molecule.angle(1, 0, 2), 1)
(0.967, 107.7)
>>> modes = best.vibrations()
>>> [round(f) for f in modes.frequencies], modes.symmetries
([1799, 3812, 3946], ['A1', 'A1', 'B1'])

With ``saddle=True`` it looks for a transition state instead, the pass between two molecules. Here the hydrogen of HCN goes around to the other end:

>>> top = MolecularHartreeFock([("H", 1.1, 0.3, 0), ("C", 0, 0, 0), ("N", 0, 1.18, 0)], "3-21G").optimized(saddle=True)
>>> start = MolecularHartreeFock("HCN", "3-21G").optimized()
>>> round((top.energy - start.energy) * 2625.5)                                    # the barrier in kJ/mol
284
>>> [round(f) for f in top.vibrations().frequencies]                               # below 0: imaginary, over the barrier
[-1216, 2127, 2452]

:doc:`chemical_physics` makes reaction rates from them.

Density functionals
-------------------

Hartree and Fock miss that electrons avoid each other one by one. `KohnSham` takes that from the density, and costs about as much:

>>> KohnSham.functionals()
['LDA', 'BLYP', 'PBE', 'B3LYP', 'PBE0']
>>> for name in ("LDA", "PBE", "B3LYP"):
...     print(name, round(KohnSham("water", name, "6-31G*").energy, 4))
LDA -75.8444
PBE -76.3219
B3LYP -76.4088

A functional is a function of the densities of the two spins, or of five numbers with the slopes as well, so you can write your own. Its slopes are worked out from the formula:

>>> third = Num(1) / 3
>>> def exchange(a, b):
...     return -Num(3)/4 * (6/pi())**third * (a**(4*third) + b**(4*third))
>>> round(KohnSham("water", exchange, "6-31G*").energy, 4)
-75.1804

Correlation without guesses
---------------------------

`MollerPlesset` adds the first correction to Hartree-Fock, and `ConfigurationInteraction` mixes all the ways to put the electrons into the orbitals. With all of them the answer is exact
within the basis set. Water has 441 in the smallest one:

>>> round(MollerPlesset("water", basis="6-31G*").energy, 4)
-76.1991
>>> full = ConfigurationInteraction("water")
>>> full.count, round(full.energy, 6), round(ConfigurationInteraction("water", 2).energy, 6)      # only one or two electrons moved
(441, -75.012759, -75.012051)

It also finds excited states. For hydrogen, two electrons, this comes close to the exact energy -1.174475:

>>> h2 = ConfigurationInteraction([("H", 0, 0, 0), ("H", 0, 0, 0.7414)], states=3, basis="cc-pVTZ")
>>> round(h2.energy, 4), [round(E.value, 1) for E in h2.excitation_energies()]
(-1.1723, [10.7, 13.5])

Where a bond breaks, one configuration isn't enough. Here two weigh the same, and each atom keeps one electron:

>>> far = ConfigurationInteraction([("H", 0, 0, 0), ("H", 0, 0, 4)])
>>> [(round(w, 2), text) for w, text in far.configurations()], [round(n, 2) for n in far.natural_occupations()]
([(0.5, '20'), (0.5, '02')], [1.01, 0.99])

What to watch out for
---------------------

- Compare energies only with the same method and basis set. The total energy is never right to the last digits, but differences are much better.
- Hartree-Fock vibrations are about 10% too high. Without diffuse functions ("aug-cc-pVDZ") ions with an extra electron come out badly.
- Pulled apart, a molecule needs ``unrestricted=True``, or ConfigurationInteraction.
- None of the functionals knows the weak attraction between molecules that don't share electrons.
- The number of configurations explodes: 441 for water in STO-3G, 245,025 in 6-31G with ``frozen=1``. Above that use ``excitations=2``.
- These numbers are floats with about 9 digits, however large the precision is. Nuclei stand still, and there is no relativity.
- Without the C++ core this is slow. Then stay with small basis sets and give `KohnSham` a smaller grid, such as ``grid=(30, 110)``.
