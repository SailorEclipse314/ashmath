Phonon theory
=============

.. currentmodule:: ashmath

The atoms of a crystal swing around their places, and the quanta of these waves are phonons. They are sound, and most of the heat of a solid. Frequencies are in THz, springs in N/m, masses in atomic mass
units, and lengths in angstrom.

Springs
-------

`LatticeVibrations` needs a crystal and how stiff the springs to the closest neighbors, the next ones and so on are. One number is enough for copper:

>>> copper = LatticeVibrations(Crystal("Cu"), [27.5])
>>> [round(f, 2) for f in copper.frequencies("X")]                               # measured: 5.1 and 7.3
[5.14, 5.14, 7.27]
>>> [f"{v.to('km/s'):.2}" for v in copper.sound_speeds([1, 0, 0])]
['2.9 km/s', '2.9 km/s', '4.1 km/s']

A spring can also be a pair: how stiff it is along the bond, and across. Some crystals fall apart without that, and then a frequency is imaginary, which shows as a number below 0:

>>> LatticeVibrations(Crystal("Si"), [150]).is_stable(), LatticeVibrations(Crystal("Si"), [(150, 30)]).is_stable()
(False, True)

With more atoms in a cell there are also vibrations in which they swing against each other:

>>> chain = LatticeVibrations.chain([1, 2], [10, 10])
>>> [round(f, 2) for f in chain.frequencies("X")]
[12.35, 17.47]
>>> [[round(u[0], 3) for u in swings] for _, swings in chain.modes("G")]
[[0.707, 0.707], [0.894, -0.447]]

``along`` gives the frequencies along the usual way through the Brillouin zone, and its ``plot()`` draws them. ``density_of_states`` counts them.

Heat
----

Everything that follows from the frequencies is there, for a mole of atoms:

>>> [f"{copper.heat_capacity(T):.3}" for T in (10, 50, 300)]
['0.0416 J/(mol K)', '6.03 J/(mol K)', '23.6 J/(mol K)']
>>> f"{copper.entropy(298.15):.3}", f"{copper.zero_point_energy():.3}"              # the entropy is measured as 33.2
('32.4 J/(mol K)', '2.97 kJ/mol')

Debye's model replaces all that by one temperature. Here you can see how good it is, as the temperature would have to be the same everywhere:

>>> [f"{copper.debye_temperature(T):.3}" for T in (5, 30, 300)]
['364 K', '321 K', '318 K']

Atoms also swing at absolute zero:

>>> [round(copper.mean_square_displacement(T).value, 4) for T in (0, 300)]            # in angstrom^2
[0.0054, 0.0196]

Potentials and ions
-------------------

``from_potential`` gets the springs from a potential between each two atoms. Solid argon:

>>> lennard_jones = lambda r: 4*Num("0.01042")*((Num("3.38")/r)**12 - (Num("3.38")/r)**6)
>>> argon = LatticeVibrations.from_potential(Crystal.structure("fcc", "Ar", "5.311"), lennard_jones, 9)
>>> [round(f, 2) for f in argon.frequencies("X")]
[1.22, 1.22, 1.76]

With charges the electric forces between all ions are added up in Ewald's way. Then long waves along their direction are faster than those across, which is why salt reflects infrared light:

>>> repel = lambda r: 1107*exp(-r/Num("0.321"))
>>> salt = LatticeVibrations.from_potential(Crystal("NaCl"), {("Na", "Cl"): repel}, 3, charges={"Na": 1, "Cl": -1})
>>> [round(f, 1) for f in salt.frequencies([0.001, 0, 0])[3:]]
[4.6, 4.6, 9.6]

What to watch out for
---------------------

- Forces are straight, so a crystal doesn't expand with heat here, and phonons don't hit each other.
- ``pressure()`` tells whether the size of the crystal fits to the potential. If it's far from 0, the frequencies are those of a squeezed or stretched crystal.
- Springs only along the bonds leave simple cubic, bcc and diamond crystals without shape. Add more shells, or springs across.
- Ions here are hard balls. Real ones have electrons that follow the field, which brings the upper frequency of salt down to 7.9 THz.
- In metals the electrons take up heat too, which counts below about 10 K. See `SommerfeldMetal`.
