Nuclear structure theory
========================

.. currentmodule:: ashmath

Why some nuclei are round and others long, what gives them their spins, and how they turn and swing. Masses and decays are in :doc:`nuclear_physics`.

Shells
------

Protons and neutrons fill orbits, like electrons in an atom. `NuclearShells` only needs their order:

>>> nucleus = NuclearShells("O-17")
>>> nucleus.neutrons, nucleus.spin_parity(), round(nucleus.magnetic_moment(), 3)
({'1s1/2': 2, '1p3/2': 4, '1p1/2': 2, '1d5/2': 1}, '5/2+', -1.913)
>>> NuclearShells("Pb-208").is_magic()
('protons', 'neutrons')

`WoodsSaxonNucleus` works the energies out. The large gaps are at the magic numbers:

>>> lead = WoodsSaxonNucleus("Pb-208")
>>> [(name, round(E, 2)) for name, E, count in lead.levels("n")[-9:-5]]
[('2f5/2', -7.93), ('3p1/2', -7.18), ('2g9/2', -3.62), ('1i11/2', -2.88)]
>>> [count for count, size in lead.gaps("n")]
[2, 8, 20, 50, 82, 126]
>>> f"{lead.radius('p'):.3}", round(lead.density(0), 2), round(lead.density(7), 2)
('5.49 fm', 0.15, 0.06)

Nuclei that aren't round
------------------------

Far from the magic numbers many nuclei are long. In `NilssonModel` the deformation splits each orbit, and the names say where a level ends up in a very long nucleus:

>>> model = NilssonModel("p")
>>> [(orbit.name, round(orbit.energy, 3)) for orbit in model.levels(0.25, 2)[4:8]]
[('1/2+[220]', 3.085), ('3/2+[211]', 3.266), ('5/2+[202]', 3.482), ('1/2+[211]', 3.536)]
>>> model.last_orbit(67, 0.28).name                                              # holmium-165 has the spin 7/2
'7/2-[523]'

Pairs
-----

Equal particles like to move in pairs. `PairingModel` does this as in a superconductor, and also exactly:

>>> tin = PairingModel([(0, 6), ("0.22", 8), ("1.9", 2), ("2.2", 4), ("2.8", 12)], "0.187", 10)
>>> round(tin.gap, 3), round(tin.energy, 3), round(tin.exact_energies()[0], 3)
(0.978, -2.447, -3.084)

The levels of a `WoodsSaxonNucleus` need only ``[(E, count) for name, E, count in ...]``. `pairing_gap` gets the gap from masses.

Forces between the outer particles
----------------------------------

`InteractingShells` puts protons and neutrons on orbits outside of a closed core in all possible ways, and lets any force act between two of them. `surface_delta_interaction` is a simple
one. This is neon-20, with two protons and two neutrons outside of oxygen-16:

>>> orbits = ["1d5/2", "2s1/2", "1d3/2"]
>>> neon = InteractingShells(orbits, ["-4.15", "-3.28", "0.93"], surface_delta_interaction(orbits), 2, 2)
>>> neon.levels[:3]
[NuclearLevel('0+', T=0, -35.614), NuclearLevel('2+', T=0, -33.882), NuclearLevel('4+', T=0, -30.668)]

The levels 0+, 2+, 4+ are those of a nucleus that turns, and nobody put that in. Forces from a table work too: a dictionary with the keys (a, b, c, d, J, T).

Nuclei that turn and swing
--------------------------

`RotatingNucleus` has the band of a deformed nucleus, and how strongly it shines. `triaxial_levels` is for three different axes:

>>> erbium = RotatingNucleus("Er-166", 0.34, first_energy="80.6 keV")
>>> [(J, round(E.to("keV").value)) for J, E in erbium.levels(5)]                 # measured: 0, 81, 265, 545, 911
[('0', 0), ('2', 81), ('4', 269), ('6', 564), ('8', 967)]
>>> round(erbium.rigidity(), 2), f"{erbium.quadrupole_moment():.2}"
(0.49, '8.5 b')
>>> [(round(E, 2), J) for E, J, k in triaxial_levels("25 deg", 4)]
[(0, 0), (1, 2), (2.41, 2), (2.84, 4), (3.41, 3), (5.51, 4), (8.69, 4)]

In the `InteractingBosonModel` the pairs are bosons with the spin 0 or 2. Three choices have names, and everything between them works too:

>>> swings = InteractingBosonModel(6, pair_energy=1)
>>> turns = InteractingBosonModel(6, quadrupole=-1, chi=-sqrt(7)/2)
>>> soft = InteractingBosonModel(6, quadrupole=-1)
>>> [round(model.ratio(), 3) for model in (swings, turns, soft)]
[2, 3.333, 2.5]
>>> round(InteractingBosonModel(6, 1, "-0.03", "-1").ratio(), 3)
2.16

What to watch out for
---------------------

- Orbits count n from 1 for each l: 1f7/2 is the lowest f orbit. Some books start at 0.
- Parameters such as depths and strengths come from fits to many nuclei. Expect levels to be off by some tenths of an MeV.
- `NilssonModel` leaves out shapes with four bumps and the mixing of shells, so orbits that lie close together can come in the wrong order.
- `InteractingShells` grows quickly: with ``most`` you can allow more than 1500 ways, but the time grows with the third power.
- B(E2) of the `InteractingBosonModel` is for the charge 1. Multiply by the square of a charge that fits one measured value.
