Chemical physics
================

.. currentmodule:: ashmath

How fast reactions go, and why: barriers, transition states, many reactions at the same time, and the energy surfaces that atoms move on. Energies are in kJ/mol unless you give a
unit. Energies, heat and entropy in general are in :doc:`thermodynamics`, and the molecules themselves in :doc:`molecular_quantum_chemistry`.

Rates and temperature
---------------------

Most reactions follow the law of Arrhenius. `ArrheniusRate` also finds it from measured rates:

>>> rate = ArrheniusRate(1e13, 100)
>>> round(rate(310) / rate(300), 2)                                                # ten degrees more
3.64
>>> ArrheniusRate.fit([300, 320, 350], [rate(300), rate(320), rate(350)]).energy
Quantity('100 kJ/mol')

`eyring_rate` starts from the height of the barrier, `collision_rate` and `diffusion_limited_rate` say how often molecules meet in a gas and in a liquid, and `marcus_rate` is for
electrons that jump. There more energy can make it slower:

>>> round(eyring_rate(298.15, 80).value, 3)                                        # each second
0.06
>>> round(diffusion_limited_rate(2e-5, 5).value / 1e9, 1)                          # in 10^9 L/(mol s)
7.6
>>> [round(marcus_rate(300, 0.001, 1, -E).value / 1e9, 2) for E in (0.5, 1, 1.5)]
[1.49, 16.75, 1.49]

Light atoms also go through the barrier. The wave number is the imaginary one at its top:

>>> round(wigner_tunneling(1000, 300), 2), round(eckart_tunneling(1000, 40, 40, 300), 2)
(1.96, 3)

Many reactions at once
----------------------

`ReactionNetwork` takes reactions as you write them, each with its rate. An arrow in both directions needs two:

>>> chain = ReactionNetwork({"A -> B": 2, "B -> C": 1})
>>> course = chain.solve({"A": 1})
>>> {name: round(c, 4) for name, c in course(1).items()}
{'A': 0.1353, 'B': 0.4651, 'C': 0.3996}
>>> round(course.half_life("A"), 4)
0.3466
>>> dimers = ReactionNetwork({"2 NO2 <-> N2O4": (3, 1)})
>>> {name: round(c, 4) for name, c in dimers.equilibrium({"NO2": 1}).items()}, dimers.conserved()
({'NO2': 0.3333, 'N2O4': 0.3333}, [{'NO2': 1, 'N2O4': 2}])

It also knows if a balance holds. In the Brusselator it doesn't, so the amounts go around forever, and ``simulate`` follows single molecules by chance:

>>> brusselator = ReactionNetwork({"0 -> X": 1, "2 X + Y -> 3 X": 1, "X -> Y": 3, "X -> 0": 1})
>>> brusselator.is_stable({"X": 1, "Y": 3}), brusselator.deficiency()
(False, 1)

Gases and balances
------------------

`MolecularGas` counts the levels of a molecule, and gets its entropy and heat from them. The numbers are wave numbers of its vibrations in 1/cm:

>>> water = MolecularGas("water", [1595, 3657, 3756])
>>> round(water.entropy(298.15).value, 1), round(water.heat_capacity(298.15).value, 1)        # measured: 188.8 and 33.6
(188.7, 33.5)
>>> atom = MolecularGas([("H", 0, 0, 0)], multiplicity=2)
>>> molecule = MolecularGas([("H", 0, 0, 0), ("H", 0, 0, 0.7414)], [4401], energy=Quantity("-458.3 kJ/mol"))
>>> round(equilibrium_constant({molecule: 1}, {atom: 2}, 3000), 3)                # some of it falls apart
0.028

It takes the result of `MolecularHartreeFock` or `KohnSham` too, with its vibrations.

Transition states
-----------------

`TransitionStateRate` needs the molecules at the start and at the top of the barrier. This is H + H2, with measured numbers. Heavy hydrogen is slower, since its quanta are smaller at
the start:

>>> h, h2 = atom, MolecularGas([("H", 0, 0, 0), ("H", 0, 0, 0.7414)], [4401])
>>> top = MolecularGas([("H", 0, 0, -0.93), ("H", 0, 0, 0), ("H", 0, 0, 0.93)], [-1510, 910, 910, 2060], Quantity("40.2 kJ/mol"), 2)
>>> rate = TransitionStateRate([h, h2], top, [h, h2], tunneling="eckart")
>>> rate.barrier(), rate(1000).unit
(Quantity('37.0837279651 kJ/mol'), 'cm^3/s')
>>> round(rate(1000).value * 1e12, 2), round(rate.transmission(300), 1)
(1.15, 12.6)

For a molecule with a given energy, `RRKMRate` counts in how many ways enough of it can be at the right place.

Potential surfaces
------------------

`PotentialSurface` is an energy as a function of any coordinates. It finds valleys, passes, and the paths between them:

>>> surface = muller_brown_surface()
>>> valley, top = surface.minimum([-0.5, 1.5]), surface.saddle([-0.8, 0.6])
>>> [round(c, 3) for c in valley], [round(c, 3) for c in top], round(surface(top) - surface(valley), 2)
([-0.558, 1.442], [-0.822, 0.624], 106.03)
>>> path = surface.reaction_path([-0.8, 0.6])
>>> round(path.barrier, 2), round(path.barrier_back, 2)
(106.03, 40.1)

If you only know the two valleys, an elastic band between them finds the pass:

>>> band = surface.elastic_band(valley, [-0.05, 0.467])
>>> [round(c, 3) for c in band.top]
[-0.822, 0.624]

Atoms can also roll over it. `leps_surface` is for three atoms on a line, and `CollinearReaction` shoots one of them at the other two:

>>> reaction = CollinearReaction(leps_surface(), (1.008, 1.008, 1.008))
>>> [reaction.probability(E, 20) for E in (0.1, 0.3, 0.5)]                         # energies in eV
[0, 1, 0.8]

What to watch out for
---------------------

- A rate depends on the barrier exponentially: 6 kJ/mol more make it ten times slower at 300 K. Barriers from Hartree-Fock are often 40 kJ/mol too high.
- `TransitionStateRate` assumes that nothing comes back, so it's a bit too fast, and that vibrations are springs.
- The rates of a `ReactionNetwork` are for concentrations by the law of mass action: for ``2 A -> B`` with the rate k, A goes down with ``2*k*[A]**2``.
- `CollinearReaction` moves atoms like balls. Real hydrogen also goes through the barrier, and at higher energies the line is no longer the only way.
- A saddle depends on where the search starts. Look at ``curvatures``: exactly one must be below 0.
