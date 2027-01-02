Molecular physics
=================

.. currentmodule:: ashmath

The shape of a molecule and its symmetry, how it turns and swings, and where its electrons are. The lines that one sees from this are in :doc:`spectroscopy`.

Shapes
------

A `Molecule` is a list of atoms with their places in angstrom, or one that is known by its name:

>>> water = Molecule("water")
>>> round(water.distance(0, 1), 4), round(water.angle(1, 0, 2), 2)
(0.9584, 104.45)
>>> [round(c.value, 2) for c in water.rotational_constants("1/cm")]
[27.32, 14.57, 9.5]
>>> Molecule([("C", 0, 0, 0), ("O", 0, 0, 1.128)]).mass
27.99491461926

Symmetry
--------

All rotations and mirrorings that put each atom on one of the same kind are its point group. The `PointGroup` is found from the places, with its table of characters:

>>> ammonia = Molecule("ammonia").point_group
>>> ammonia.name, ammonia.order, ammonia.labels()
('C3v', 6, ['A1', 'A2', 'E'])
>>> {label: [round(x) for x in ammonia.characters(label)] for label in ammonia.labels()}
{'A1': [1, 1, 1, 1, 1, 1], 'A2': [1, -1, -1, 1, 1, -1], 'E': [2, 0, 0, -1, -1, 0]}
>>> [Molecule(name).point_group.name for name in ("methane", "benzene", "SF6", "CO2")]
['Td', 'D6h', 'Oh', 'D*h']

Vibrations
----------

Give each bond a stiffness in N/m and each angle one in 1e-18 J, and ``vibrations`` finds how the atoms swing, with the wave numbers in 1/cm, and which of them one can see:

>>> modes = water.vibrations({("O", "H"): 766}, {("H", "O", "H"): 0.645})
>>> [round(f) for f in modes.frequencies], modes.symmetries              # measured: 1595, 3657, 3756
([1594, 3677, 3730], ['A1', 'A1', 'B1'])
>>> carbon_dioxide = Molecule("CO2").vibrations({("C", "O"): 1550}, {("O", "C", "O"): 0.78})
>>> [(round(f), symmetry) for f, symmetry in zip(carbon_dioxide.frequencies, carbon_dioxide.symmetries)]
[(672, 'Piu'), (672, 'Piu'), (1282, 'Sigmag+'), (2455, 'Sigmau+')]
>>> carbon_dioxide.infrared, carbon_dioxide.raman
([True, True, False, True], [False, False, True, False])

Turning
-------

`RigidRotor` has the levels of any stiff molecule, also if all three constants are different. Each is (energy in 1/cm, number of states, name):

>>> [(round(E, 2), count, name) for E, count, name in water.rotor().levels(1)]
[(24.08, 3, (1, 0, 1)), (36.83, 3, (1, 1, 1)), (41.9, 3, (1, 1, 0))]
>>> round(water.rotor().partition_function(300), 2)
44.04

Two atoms
---------

`DiatomicMolecule` has the measured constants of 14 molecules, and takes yours for others. Vibration and rotation go together:

>>> co = DiatomicMolecule("CO")
>>> co.energy(1) - co.energy(0), co.energy(0, 1) - co.energy(0)
(2143.23696, 3.8450328499977834273521875472048027264353324503)
>>> round(co.bond_length().value, 4), round(co.force_constant().value), round(co.dissociation_energy().value, 3)
(1.1283, 1902, 11.092)
>>> DiatomicMolecule("HCl").isotope("D", "Cl").we                         # the same spring with a heavier atom
2145.11564

A real bond isn't a spring: it breaks. In Morse's potential the levels get closer and end:

>>> morse = DiatomicMolecule("H2").morse()
>>> morse.count, [round(E) for E in morse.levels(4)]
(17, [2169, 6317, 10213, 13855])
>>> round(morse.mean_distance(0), 4), round(morse.mean_distance(5), 4)
(0.7641, 1.044)
>>> round(morse.state(1).probability(None), 8)                          # a WaveFunction
1

Electrons
---------

One electron and two nuclei is the only molecule that can be solved exactly. `HydrogenMoleculeIon` does, with energies in hartrees and distances in Bohr radii:

>>> ion = HydrogenMoleculeIon.equilibrium()
>>> ion.distance, ion.energy()
(1.997193, -0.6026346191)
>>> round((-0.5 - ion.energy()) * 27.2114, 3)                             # the energy to take it apart, in eV
2.793

For two light atoms, `DiatomicOrbitals` fills the orbitals one after another. That explains why oxygen is drawn to a magnet, and why there is no He2:

>>> for name in ("H2", "He2", "N2", "O2", "F2"):
...     m = DiatomicOrbitals(name)
...     print(name, m.bond_order, m.unpaired, m.term)
H2 1 0 1Sigma+g
He2 0 0 1Sigma+g
N2 3 0 1Sigma+g
O2 2 2 3Sigma-g
F2 1 0 1Sigma+g

In flat molecules with double bonds some electrons belong to all atoms. Huckel's method only needs to know who is next to whom:

>>> benzene = HuckelMolecule("benzene")
>>> benzene.energies, benzene.delocalization_energy(), benzene.is_aromatic()
([2, 1, 1, -1, -1, -2], 2, True)
>>> naphthalene = HuckelMolecule("naphthalene")
>>> round(naphthalene.gap(), 4), round(naphthalene.bond_order(0, 1), 4)
(1.2361, 0.5547)

What to watch out for
---------------------

- ``vibrations`` only has springs for bonds and angles, without mixed terms, so the wave numbers are a few percent off. The symmetries are exact.
- `RigidRotor` is stiff. A real molecule is pulled apart a bit when it turns fast. `DiatomicMolecule` has that.
- `DiatomicMolecule` is good for the lower levels: for carbon monoxide to about 0.1 in 2143 1/cm.
- `HydrogenMoleculeIon` keeps the nuclei at rest (Born and Oppenheimer), and has no spin and no relativity.
- `HuckelMolecule` and `DiatomicOrbitals` say how things are ordered, not how large energies are. beta is about -2.5 eV.
- Energies of molecules with many electrons from first principles are in :doc:`molecular_quantum_chemistry`.
