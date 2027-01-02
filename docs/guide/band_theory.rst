Band theory
===========

.. currentmodule:: ashmath

The energies that electrons can have in a crystal. They come in bands with gaps between them, and that decides whether it's a metal, a semiconductor or an insulator. Energies are in eV, lengths in
angstrom and wave vectors in 1/angstrom. Crystals themselves are in :doc:`solid_state_physics`, and what one can do with the bands in :doc:`condensed_matter`.

Electrons that jump
-------------------

`TightBinding` starts from atoms. With one orbital on each of them you only need the energy of a jump to the closest neighbors, the next ones, and so on:

>>> graphene = TightBinding.neighbors("honeycomb", ["-2.7"], a="2.46")
>>> graphene.energies("G"), graphene.energies("K")
([-8.1, 8.1], [0, 0])
>>> graphene.gap(2)                                                              # two electrons for each cell
<BandGap: none, a metal>

It knows chains, squares, triangles, kagome and the cubic lattices, and takes any `Crystal`. Or you list the jumps yourself, as (from, to, cell, energy). A chain with strong and weak bonds has a gap:

>>> chain = TightBinding("2.46", [0, 0.5], [(0, 1, 0, -2.9), (0, 1, -1, -2.1)])
>>> chain.gap(2), round(chain.effective_mass("X", 1), 4)
(<BandGap: 1.6, direct>, 0.1654)

``TightBinding.slater_koster`` has s, p and d orbitals, which point somewhere. Four crystals are ready:

>>> silicon = TightBinding.material("Si")
>>> gap = silicon.gap(8)
>>> gap, round(gap.optical, 2)                                                   # light needs more than the gap, as the edges are in different places
(<BandGap: 1.1713, indirect>, 3.08)
>>> TightBinding.material("GaAs").gap(8)
<BandGap: 1.55, direct>

Nearly free electrons
---------------------

`PlaneWaveBands` starts from free electrons and adds a weak potential. Each part of the potential opens a gap twice as large as itself:

>>> weak = PlaneWaveBands(2, {1: "0.5"}, bands=3)
>>> round(weak.gap(2).size, 3)
1

With three numbers it describes silicon, as Cohen and Bergstresser found in 1966. There are 14 crystals:

>>> better = PlaneWaveBands.material("Si")
>>> [round(better.effective_mass([0.988, 0, 0], 4)[k, k], 2) for k in range(2)]           # along and across a valley. Measured: 0.92 and 0.19
[0.87, 0.18]

`KronigPenney` is a row of square barriers, solved exactly. For other potentials in one direction there is `hill_bands`:

>>> row = KronigPenney(10, 2, 3, bands=3)
>>> [[round(E, 3) for E in row.band_range(n)] for n in range(3)]
[[0.299, 0.408], [1.168, 1.625], [2.558, 3.639]]

Your own matrix
---------------

`BandStructure` takes a function that gives a Hermitian matrix for each wave vector, and has all the methods of the others:

>>> bands = BandStructure(1, lambda k: [[cos(k), 0.3], [0.3, -cos(k)]])
>>> bands.gap(2)
<BandGap: 0.6, direct>

What follows from bands
-----------------------

Points of the Brillouin zone have names, and ``along`` follows the usual way between them. Its ``plot()`` makes the picture that is in books:

>>> way = silicon.along()
>>> [name for _, name in way.ticks], len(way.bands)
(['L', 'G', 'X', 'U|K', 'G'], 10)

``density_of_states`` counts the states at each energy. It has the sharp corners of van Hove:

>>> square = TightBinding.neighbors("square", [-1])
>>> dos = square.density_of_states()
>>> round(dos(-2), 3), dos.count(0)
(0.219, 1)
>>> round(square.fermi_energy("0.5"), 3)
-1.438

And each state has a velocity, in m/s, and an effective mass:

>>> round(graphene.velocity([0.86, 1.475], 1)[0] / 1000)
878
>>> silicon.effective_mass("G", 3, [1, 0, 0]) < 0                                # at the top of a band: a hole
True

What to watch out for
---------------------

- The fits for tight binding are made for gaps and filled bands. Their masses can be far off.
- Where bands touch, a mass depends on the direction, so you must give one.
- ``gap`` finds edges step by step from the best points of a grid. If a band has a very narrow valley, raise ``points``.
- Spin isn't felt in the ready crystals. That shifts the top of the filled bands by 0.1 eV and more in heavy ones.
- Electrons here don't feel each other. Some crystals that should be metals aren't because of that, such as NiO.
