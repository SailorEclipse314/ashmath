Nuclear physics
===============

.. currentmodule:: ashmath

Nuclides and their masses, radioactive decay, and nuclei that hit each other. Energies are in MeV and lengths in fm unless you give a unit. What goes on inside a nucleus is in
:doc:`nuclear_structure`, and hot gases that fuse are in :doc:`plasma_physics`.

Nuclides
--------

`Nuclide` takes a name as you would write it, and looks up what was measured. The table is NUBASE2020, with 3558 nuclides and their isomers:

>>> iron = Nuclide("Fe-56")
>>> iron.Z, iron.N, iron.mass
(26, 30, Quantity('55.934935537 u'))
>>> f"{iron.binding_energy() / 56:.5}", f"{iron.separation_energy('n'):.3}"
('8.7904 MeV', '11.2 MeV')
>>> Nuclide("helium-4") == Nuclide("alpha")
True
>>> potassium = Nuclide("K-40")
>>> potassium.half_life, potassium.decays, potassium.spin_parity, potassium.abundance
(Quantity('1.248 Gyr'), {'beta-': 0.8928, 'beta+': 0.1072}, '4-', 0.000117)
>>> f"{potassium.activity('1 g').to('kBq'):.3}"
'265 kBq'
>>> [str(x) for x in Nuclide.known("lead") if x.stable]
['Pb-204', 'Pb-206', 'Pb-207', 'Pb-208']

The isomers have an m or n at the end, and sit above the ground state:

>>> Nuclide("Tc-99m").half_life, f"{Nuclide('Tc-99m').decay_energy('gamma').to('keV'):.4}"
(Quantity('6.0066 h'), '142.7 keV')

`LiquidDrop` explains the masses with five numbers, and gives those of nuclides that aren't in the table. ``fit`` finds the numbers again, from 2500 measured masses:

>>> drop = LiquidDrop()
>>> f"{drop.binding_energy(92, 238):.5}", f"{Nuclide('U-238').binding_energy():.5}"
('1814.7 MeV', '1801.7 MeV')
>>> [drop.most_stable(A) for A in (16, 56, 208)]
[8, 26, 84]
>>> fitted = LiquidDrop.fit()
>>> [round(x, 2) for x in (fitted.volume, fitted.surface, fitted.coulomb, fitted.asymmetry, fitted.pairing)]
[15.41, 16.86, 0.7, 22.5, 12.03]

Decay
-----

`DecayChain` solves nuclei that decay into others that decay too, with all branches. Give it a name, and it looks up everything that comes after it:

>>> radium = DecayChain("Ra-226")
>>> f"{radium.activity({'Ra-226': '1e20'}, '30 d')['Rn-222'].to('GBq'):.3}"          # the radon gas that has come out of 40 mg
'1.37 GBq'

Or write the chain yourself, here because a part of the molybdenum ends in an isomer. Times can have any unit:

>>> chain = DecayChain({"Mo-99": ("65.9 h", {"Tc-99m": "0.875", "Tc-99": "0.125"}), "Tc-99m": ("6.01 h", "Tc-99")})
>>> activity = chain.activity({"Mo-99": 1e15}, "24 h")
>>> [f"{activity[name].to('GBq'):.3}" for name in ("Mo-99", "Tc-99m")]
['2.27 GBq', '2.01 GBq']

`decay_age` turns it around and says how old something is:

>>> round(decay_age(5700, 0.7/0.3))                                              # wood with 30 % of its carbon-14
9901
>>> f"{decay_age('4.463 Gyr', 0.5):.4}"                                          # a rock with 1 lead for 2 uranium
'2.611 Gyr'

Alpha particles tunnel out of the nucleus, so a little more energy makes an enormous difference:

>>> [round(ln(alpha_half_life("U-238", E).to("yr").value) / ln(10)) for E in (4, 5, 6)]      # powers of ten, in years
[12, 4, -2]

>>> f"{alpha_half_life('Ra-226').to('yr'):.2}", Nuclide("Ra-226").half_life        # the estimate, and what was measured
('1000 yr', Quantity('1.6 kyr'))

`BetaDecay` has the spectrum of the electrons, and `gamma_decay_rate` estimates how long a nucleus waits before it sends out light:

>>> tritium = BetaDecay("t")
>>> f"{tritium.energy.to('keV'):.4}", f"{tritium.mean_energy().to('keV'):.3}", round(tritium.log_ft(), 2)
('18.59 keV', '5.7 keV', 3.05)
>>> [f"{(ln(2) / gamma_decay_rate('0.1427 MeV', kind, 99)):.2}" for kind in ("M1", "M4")]     # the second is one way that technetium-99m has
['7.6e-12 s', '880000000 s']

Reactions
---------

`NuclearReaction` is written with spaces around each +. It checks that nothing gets lost:

>>> fusion = NuclearReaction("d + t -> alpha + n")
>>> f"{fusion.energy():.4}", f"{fusion.coulomb_barrier():.2}"
('17.59 MeV', '0.44 MeV')
>>> f"{fusion.particle_energy('100 keV', '0 deg', 1):.4}"                        # a neutron that flies forward
'14.76 MeV'
>>> f"{NuclearReaction('p + t -> n + helion').threshold():.4}"
'1.019 MeV'

`fusion_rate` is how often nuclei fuse in a hot gas. In the Sun only the fastest protons get through the wall, at the peak of Gamow:

>>> sun = NuclearReaction("p + p -> d + e+ + nu")
>>> [f"{E.to('keV'):.2}" for E in sun.gamow_peak(15.7e6)]
['6.1 keV', '6.6 keV']
>>> f"{(1 / (fusion_rate(sun, 15.7e6, 4.01e-25) * Quantity('3.1e25 1/cm^3'))).to('Gyr'):.2}"
'6.9 Gyr'

Cross sections
--------------

`rutherford_cross_section` is for charged nuclei, `mott_cross_section` for fast electrons, `klein_nishina_cross_section` for gamma rays, and `breit_wigner_cross_section` for a resonance:

>>> f"{rutherford_cross_section('alpha', 'Au-197', 5, '90 deg'):.3}"
'5.18 b'
>>> f"{klein_nishina_cross_section('511 keV'):.3}"
'0.287 b'
>>> f"{breit_wigner_cross_section('0.0253 eV', '0.084 eV', '0.0132 eV', '0.0937 eV', spin_factor=0.625).to('Mb'):.2}"       # xenon-135
'3.2 Mb'

For neutrons that hit a nucleus, `RadialPotential` in :doc:`quantum_mechanics` works out the cross section of any potential. `stopping_power` says how quickly protons lose their energy in
matter:

>>> [f"{stopping_power('p', E, 10, 18.015, excitation='75 eV'):.3}" for E in (200, 20)]         # in water
['4.49 MeV/cm', '26.1 MeV/cm']

What to watch out for
---------------------

- Look at ``measured`` before you trust a mass. If it's False, the mass is what the neighbors suggest. Nuclides that aren't in the table get the estimate of a `LiquidDrop`,
  which can be wrong by several MeV.
- A half-life of None means that it isn't known, or that the nuclide is ``stable``.
- "beta+" in ``decays`` also counts the electrons that are captured.
- Chains that are looked up go through ground states only. The table doesn't say how often a decay ends in an isomer.
- The mass of a `Nuclide` is that of the whole atom. ``nuclear_mass`` is without electrons.
- `alpha_half_life` and `gamma_decay_rate` are estimates: expect the right power of ten within two or so.
- Cross sections are seen from the center of mass, and angles without a unit are in radians.
- Plain numbers for a temperature are kelvins. Write "10 keV" for an energy.
