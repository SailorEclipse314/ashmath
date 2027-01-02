Condensed matter physics
========================

.. currentmodule:: ashmath

What electrons do in solids: semiconductors and diodes, currents from bands, how a metal hides a charge, and the quantum Hall effect. It builds on :doc:`band_theory` and :doc:`phonon_theory`.

Semiconductors
--------------

`Semiconductor` knows eight crystals, and takes your own numbers. A few foreign atoms change everything:

>>> pure, doped = Semiconductor("Si"), Semiconductor("Si", donors="1e16", donor_energy="0.045")
>>> f"{pure.intrinsic_density(300):.2}", f"{pure.resistivity(300).to('kohm m'):.2}", f"{doped.resistivity(300).to('ohm m'):.2}"
('11000000000 1/cm^3', '3.2 kohm m', '0.0045 ohm m')
>>> [f"{doped.chemical_potential(T):.3}" for T in (50, 300, 600)]                     # from the donors to the middle of the gap
['1.13 eV', '0.919 eV', '0.574 eV']

Plain densities are for each cm^3, as usual for semiconductors. An electron at a donor, and an electron with a hole, are like large hydrogen atoms:

>>> [f"{x:.2}" for x in Semiconductor("GaAs").exciton()]
['4.4 meV', '13 nm']

`PNJunction` puts two sides together:

>>> diode = PNJunction("Si", "1e17", "1e16")
>>> f"{diode.built_in_voltage:.3}", f"{diode.width():.3}"
('0.771 V', '0.331 um')
>>> round(diode.current_density("0.6") / diode.current_density("0.54"), 1)           # 60 mV more, ten times the current
10.2

Currents from bands
-------------------

`BoltzmannTransport` takes any `BandStructure`, the number of electrons, and how long they fly until they hit something:

>>> metal = BoltzmannTransport(TightBinding.neighbors("sc", [-1], a=3), "0.8", "10 fs")
>>> f"{metal.conductivity(300)[0][0]:.3}", f"{metal.seebeck(300).to('uV/K'):.2}"
('8000000 S/m', '-0.6 uV/K')
>>> f"{metal.lorenz_number(300).to('nW ohm/K^2'):.3}"                              # the law of Wiedemann and Franz
'24.4 nW ohm/K^2'

What they hit in a pure metal are phonons, and `bloch_gruneisen_resistivity` says how often:

>>> [f"{bloch_gruneisen_resistivity(T, 343, (273, 15.4e-9)).to('nohm m'):.3}" for T in (20, 100, 300)]      # copper
['0.00707 nohm m', '3.41 nohm m', '17.2 nohm m']

Screening
---------

Free electrons gather around a charge and hide it. `ElectronGas` has the permittivity for each wave, by Lindhard's formula:

>>> aluminium = ElectronGas("Al")
>>> f"{aluminium.screening_length:.3}", f"{aluminium.plasmon_energy():.3}"
('0.487 angstrom', '15.8 eV')
>>> [round(aluminium.permittivity(q), 2) for q in (1, 2, 4)]
[5.09, 1.93, 1.08]

Not quite: ripples stay, because there are no short waves among the electrons. Friedel found them:

>>> [f"{ElectronGas('Cu').screened_potential(r).to('mV'):.3}" for r in (1, 3, "3.8")]
['2360 mV', '19.9 mV', '-6.07 mV']

The quantum Hall effect
-----------------------

In a flat layer and a strong magnetic field, the resistance across the current has steps. They are the same for every sample, and have defined the ohm since 1990:

>>> layer = LandauLevels("3e11")
>>> [f"{layer.hall_resistance(B):.8}" for B in (3, 6)]
['6453.2019 ohm', '12906.404 ohm']
>>> graphene = LandauLevels("1e12", velocity=1e6, valleys=2)                          # 2, 6, 10, ... instead of 2, 4, 6, ...
>>> [round(von_klitzing_constant / graphene.hall_resistance(B)) for B in (21, 7)]
[2, 6]

If the field is so strong that it feels the lattice, the whole numbers go up and down. They belong to the gaps of Hofstadter's butterfly:

>>> lattice_hall_numbers(2, 5)
[-2, 1, -1, 2]

What to watch out for
---------------------

- Masses, mobilities and gaps of semiconductors are measured ones, and books differ by some percent. The density of charges in a pure crystal reacts strongly to them.
- Mobilities don't fall with doping here. Above about 1e17 atoms for each cm^3 the real ones do.
- Boltzmann's equation needs the time between two hits from you. Nothing here works it out.
- The electrons of `ElectronGas` only feel the mean field of the others, and those of `LandauLevels` don't feel each other at all. So there is no fractional Hall effect.
- For a few electrons that do feel each other, see :doc:`many_body`.
