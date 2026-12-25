Plasma physics
==============

.. currentmodule:: ashmath

Gases so hot that their atoms lose electrons: how far charges are felt in them, which waves go through, how charges drift in
magnetic fields, and how fast nuclei fuse. The equations have the topics "plasmas", "plasma waves", "particle drifts" and
"fusion".

>>> f"{physics_equation('loss cone')(B='1 T', B_m='5 T'):.4}"
'26.57 deg'

A plasma
--------

Give a `Plasma` its electrons per volume and its temperature, maybe as an energy, and a magnetic field:

>>> tokamak = Plasma("1e20 1/m^3", "10 keV", "5 T", ion="deuterium-tritium")
>>> f"{tokamak.debye_length.to('um'):.4}, {tokamak.beta:.3}, {tokamak.coulomb_logarithm:.3}"
'74.34 um, 0.0322, 17.1'
>>> f"{tokamak.alfven_speed.to('km/s'):.4}, {tokamak.collision_frequency.to('kHz'):.3}"
'6902 km/s, 4.97 kHz'

It has thermal speeds, gyroradii, plasma and cyclotron frequencies, the pressure, the mean free path and the resistivity.

Waves
-----

``.refractive_index`` is that of a cold plasma, for any direction to the magnetic field. Where it is imaginary, the wave can't
go. ``.cutoffs`` and ``.resonances()`` are the frequencies where waves turn back or are taken up:

>>> plasma = Plasma("1e19 1/m^3", "1 keV", "1 T")
>>> f"{plasma.refractive_index('60 GHz', mode='X'):.4}"
'0.8299'
>>> [f"{n:.4}" for n in plasma.refractive_index("60 GHz", direction=30)]
['0.7743', '0.9146']

Waves of the electrons fade although nothing collides, which is called Landau damping. ``.electron_wave`` gives the frequency
and how fast the wave fades. It uses `plasma_dispersion_function`:

>>> w, rate = plasma.electron_wave(0.5/plasma.debye_length)
>>> f"{w/plasma.plasma_frequency:.5}, {rate/plasma.plasma_frequency:.4}"
'1.4157, 0.1534'

Drifts
------

A charge circles around the magnetic field, and its circles drift to the side. `guiding_center` works that out for any
`ElectromagneticField`, here the one around a wire:

>>> wire = ElectromagneticField(0, lambda x, y, z: Vector(-y, x, 0)/(x**2 + y**2))
>>> proton = guiding_center(wire, elementary_charge, proton_mass, [1, 0, 0], ["1e5 m/s", "1e5 m/s", 0])
>>> f"{proton.gyroradius.to('mm'):.4}, {proton.drift.value[2]:.4}"
'1.044 mm, 156.6'

The way without this approximation is `ElectromagneticField.motion`.

Fusion
------

`fusion_reactivity` is how fast nuclei fuse at a temperature. With it, Lawson's criterion says how long a plasma must keep its
heat:

>>> rate = fusion_reactivity("D-T", "15 keV")
>>> T = Quantity("15 keV")/boltzmann_constant
>>> tau = physics_equation("lawson criterion")(n="1e20 1/m^3", T=T, rate=rate, E_a="3.52 MeV")
>>> f"{tau.to('s'):.3}"
'1.87 s'

What to watch out for
---------------------

- Frequencies are angular ones, in rad/s. Only ``.refractive_index`` takes Hz for a plain number.
- A thermal speed here is sqrt(k_B*T/m). Some books have a 2 under the root.
- A temperature can be an energy in `Plasma` and `fusion_reactivity`, but in the equations it is in K.
- The waves of ``.refractive_index`` are those of a cold plasma, without collisions.
- `Plasma` leaves out relativity, which matters for electrons above about 50 keV.
- For a plasma as a fluid, see :doc:`magnetohydrodynamics`.
