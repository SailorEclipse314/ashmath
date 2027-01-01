Atomic and molecular spectroscopy
=================================

.. currentmodule:: ashmath

Which lines there are, how strong and how wide they are, and the spectra of hydrogen and of molecules. The levels behind them are in :doc:`atomic_physics` and
:doc:`molecular_physics`. Positions are wave numbers in 1/cm, the number of waves in a centimeter.

Which lines there are
---------------------

Light only connects some levels. `allowed_transition` knows the rules, and `broken_rules` says which ones forbid it. An "o" means odd parity:

>>> allowed_transition("2P3/2o", "2S1/2")                                  # the yellow line of sodium
True
>>> broken_rules("3P1o", "1S0")                                            # mercury at 253.7 nm: weak, since it's heavy
['S must stay the same']
>>> broken_rules("1S0", "1D2"), broken_rules("1S0", "1D2", "E2")           # the green northern lights
(['J can change by at most 1', 'L can change by at most 1'], [])

How strong they are
-------------------

For hydrogen the strengths are exact. For others, `oscillator_strength` and `einstein_coefficients` turn what was measured into each other:

>>> round(hydrogen_oscillator_strength("1s", "2p"), 6), round(hydrogen_lifetime("2p").value, 3)
(0.416197, 1.595)
>>> round(oscillator_strength(589.158, 61540000, 2, 4), 4)                 # sodium, with 2 and 4 states
0.6405
>>> round(einstein_coefficients(589.158, 0.6405, 2, 4)["A"].value / 10**7, 3)
6.154

Hydrogen
--------

`hydrogen_spectrum` gives a `LineSpectrum`, a list of lines that also draws the curve. These are the ones that one can see:

>>> balmer = hydrogen_spectrum(2)
>>> for line in balmer.lines[:4]:
...     print(line.label, round(line.wavelength.value, 2), "nm")
3-2 656.47 nm
4-2 486.27 nm
5-2 434.17 nm
6-2 410.29 nm
>>> balmer.strongest()[0].label, len(balmer.between(15000, 24000))
('3-2', 3)

How wide they are
-----------------

A state that lives shortly has a wide line, and atoms that fly around make it wider. Both together make the Voigt profile:

>>> natural = natural_width(Quantity(16.25, "ns")).to("MHz")
>>> doppler = doppler_width(Quantity(508.8, "THz"), "Na", 400).to("MHz")
>>> round(natural.value, 2), round(doppler.value), round(voigt_width(doppler.value, natural.value))
(9.79, 1520, 1525)
>>> round(voigt_profile(0, doppler.value, natural.value) * 1000, 4)
0.6143
>>> round(LineSpectrum([(0, 1), (3, 2)]).at(3, gauss=1, lorentz=0.2), 6)            # several lines together
1.575851

Molecules that turn and swing
-----------------------------

`rotational_spectrum` is in the microwaves, and `vibrational_spectrum` in the infrared with a line for each rotation. The strengths are for a gas at a temperature:

>>> [round(x, 2) for x in rotational_spectrum("CO").positions[:4]]
[3.85, 7.69, 11.53, 15.38]
>>> band = vibrational_spectrum("HCl")
>>> [(line.label, round(line.position, 1), round(line.strength, 2)) for line in band.between(2820, 2950)]
[('P(3)', 2820.9, 0.71), ('P(2)', 2843, 0.64), ('P(1)', 2864.4, 0.4), ('R(0)', 2905.6, 0.45), ('R(1)', 2925.2, 0.81), ('R(2)', 2944.2, 1)]
>>> vibrational_spectrum("HCl", 1000).strongest()[0].label                        # hot gas turns faster
'R(5)'

The other way round, the lines give the distance of the atoms:

>>> B, D = rotation_from_lines([3.84503, 7.68992, 11.53451, 15.37867])
>>> round(DiatomicMolecule(("C", "O"), we=2169.8, Be=B).bond_length().value, 3)
1.131

Two equal atoms have no dipole and no such lines, but `raman_spectrum` sees them. There the spins of the nuclei decide: nitrogen has strong and weak lines by turns, and oxygen
only every other one:

>>> [(line.label, round(line.strength, 2)) for line in raman_spectrum("N2").between(50, 80)]
[('S(5)', 0.49), ('S(6)', 1), ('S(7)', 0.5), ('S(8)', 0.95)]
>>> [line.label for line in raman_spectrum("O2").between(0, 50)]
['S(1)', 'S(3)', 'S(5)', 'S(7)']

More atoms, and electrons
-------------------------

`infrared_spectrum` takes the vibrations of a larger molecule. With a charge for each atom it also says how strong the lines are:

>>> modes = Molecule("CO2").vibrations({("C", "O"): 1550}, {("O", "C", "O"): 0.78})
>>> [(round(line.position), line.label) for line in infrared_spectrum(modes)]
[(672, 'Piu'), (2455, 'Sigmau+')]
>>> [(round(line.position), line.label) for line in infrared_spectrum(modes, raman=True)]
[(1282, 'Sigmag+')]

If light lifts an electron, the bond suddenly has another length, and the molecule starts to swing. `franck_condon_factors` says how likely each vibration is:

>>> ground = DiatomicMolecule("N2").morse()
>>> excited = DiatomicMolecule(("N", "N"), 1733.39, 14.122, 1.63745).morse()
>>> [round(p, 3) for p in franck_condon_factors(ground, excited, count=6)]
[0.062, 0.149, 0.196, 0.19, 0.151, 0.105]

What to watch out for
---------------------

- Wavelengths are in vacuum. In air they are about 1 in 3600 shorter: H-alpha is at 656.47 nm here and at 656.28 nm in air.
- The rules for S and L hold for light atoms. In heavy ones lines that break them are weak, but there.
- `hydrogen_spectrum` has no fine structure. See `dirac_energy`.
- `rotational_spectrum` is for linear molecules and symmetric tops. Water isn't one: ``Molecule("water").rotor().levels(J)`` has its levels, but not its lines.
- Lines of molecules come from a few constants: those of HCl are off by about 0.7 in 2900 1/cm.
- The strengths of a spectrum are compared with its strongest line, except for hydrogen, where they are rates in 1/s.
