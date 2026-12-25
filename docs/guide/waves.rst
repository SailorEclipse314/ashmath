Waves and acoustics
===================

.. currentmodule:: ashmath

Waves on strings, water and drums, and sound in rooms, walls and air. For waves in other shapes and with other ends, see
`solve_pde` on the page :doc:`differential_equations`, and for light :doc:`electromagnetism` and :doc:`optics`.

Waves on a string
-----------------

`traveling_waves` gives the height of a long string from its start:

>>> u = traveling_waves(lambda x: exp(-x**2), speed=3)
>>> u
lambda x, t: (exp(-(x - 3*t)**2) + exp(-(x + 3*t)**2))/2

Speeds that depend on the wavelength
------------------------------------

On water, long waves are faster than short ones. A `DispersionRelation` gives the speed of the crests and that of a group of waves:

>>> sea = DispersionRelation.water()
>>> k = 2*pi()/100                                     # waves of 100 m
>>> f"{sea.phase_velocity(k):.4}, {sea.group_velocity(k):.4}"
'12.49 m/s, 6.247 m/s'

There are also ones for shallow water and ripples, plasmas, rows of atoms and quantum particles, and you can give your own function.
``.packet(k, width)`` is a group of waves that moves and spreads, to plot.

Drums and rooms
---------------

>>> drum = Drum("20 cm", "100 m/s")
>>> [(f"{f:.4}", lines, circles) for f, lines, circles in drum.modes(3)]
[('191.4 Hz', 0, 1), ('304.9 Hz', 1, 1), ('408.7 Hz', 2, 1)]
>>> room = Room("5 m", "4 m", "2.5 m")
>>> [f"{f:.3}" for f, numbers in room.modes(3)]
['34.3 Hz', '42.9 Hz', '54.9 Hz']
>>> f"{room.reverberation_time(0.1):.3}"
'0.947 s'

Sound
-----

>>> f"{add_sound_levels(60, 60):.4}"                   # two machines with 60 dB
'63.01'
>>> f"{a_weighting('50 Hz'):.3}"                       # deep notes seem quieter
'-30.3'
>>> nearest_note("262 Hz")[0], note_frequency("A5")
('C4', Quantity('880 Hz'))

10 cm of concrete, and the high notes that 1 km of air takes away:

>>> back, through, loss = sound_through_layers([("2300 kg/m^3", "3200 m/s", "10 cm")], "500 Hz")
>>> f"{loss:.3} dB"
'58.8 dB'
>>> f"{1000 * air_absorption('8 kHz', '10 degC', 70):.3} dB"
'118 dB'

``physics_equations(topic="acoustics")`` and ``topic="wave motion"`` list more equations, which :doc:`physics` shows how to use.

What to watch out for
---------------------

- k is 2 pi divided by the wavelength, and omega is 2 pi times the frequency.
- `sound_through_layers` is for sound that comes straight at a wall that doesn't bend. Real walls stop less.
- ``.packet`` leaves out all but the first two derivatives of omega, so the group should be longer than a few waves.
