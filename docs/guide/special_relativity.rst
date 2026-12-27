Special relativity
==================

.. currentmodule:: ashmath

Time, length and energy for things that are nearly as fast as light. The equations have the topics "relativity",
"spacetime", "light from moving things", "fast particles" and "relativistic rockets":

>>> f"{physics_equation('time dilation')(t_0='1 yr', v='0.99 c').to('yr'):.4}"
'7.089 yr'
>>> [e.name for e in physics_equations(topic="light from moving things")][:4]
['relativistic_doppler_effect_at_an_angle', 'transverse_doppler_effect', 'redshift', 'redshift_from_speed']

You can write speeds as parts of c, like ``"0.6 c"`` or only ``"0.6"``.

Events and moving clocks
------------------------

A `FourVector` has a time and a place. Everyone agrees on its interval, however fast they move:

>>> event = FourVector(5, 3, 0, 0)
>>> event.interval, event.kind
(Num('-16'), 'timelike')
>>> there = event.seen_from("0.6")
>>> there, there.interval
(FourVector(4, 0, 0, 0), Num('-16'))

So on a ship with 0.6 c both ends of the trip are at the same place, and its clock shows 4 and not 5.

`lorentz_boost` is the change of coordinates itself, and `lorentz_rotation` turns without moving. Multiply them to do one
after the other. ``.fields`` says what happens to electric and magnetic fields:

>>> boost = lorentz_boost("0.6")
>>> (boost * boost).velocity[0]
Num('0.88235294117647058823529411764705882352941176470588')
>>> boost.fields([1, 1, 0], [0, 0, 0])
(Vector(1, 1.25, 0), Vector(0, 0, -0.75))

Velocities don't just add up, and two boosts in different directions also turn things:

>>> add_velocities("0.9 c", "0.9 c")
Quantity(Vector(0.99447513812154696132596685082872928176795580110497, 0, 0), 'c')
>>> f"{wigner_rotation(['0.6', 0, 0], [0, '0.6', 0]):.4}"
'12.68 deg'

The page about :doc:`matrix groups <matrix_groups>` has random Lorentz transformations, and writes them as 2 x 2 matrices.

Particles
---------

The energy and the momentum of a particle are a four-vector too. Here an electron and a positron meet, each with a momentum
of 1 GeV/c, and the energy that is there for new particles comes out:

>>> electron = FourVector.particle(electron_mass, momentum=["1 GeV/c", 0, 0])
>>> positron = FourVector.particle(electron_mass, momentum=["-1 GeV/c", 0, 0])
>>> f"{invariant_mass(electron, positron).to('GeV/c^2'):.6}"
'2 GeV/c^2'

To make an antiproton, a proton must hit another one that is at rest with much more energy than the two new masses have:

>>> p = proton_mass
>>> f"{threshold_energy(p, p, [p, p, p, p]).to('GeV'):.4}"
'5.63 GeV'

`two_body_decay` gives the four-vectors of what a particle falls apart into, `center_of_mass` the frame where the momenta add
up to 0, and `mandelstam` the numbers s, t and u of a collision.

Ways through spacetime
----------------------

A `WorldLine` is anything that moves. The time on its clock is ``.proper_time``, and ``.proper_acceleration`` is what it
feels. This is the twin who flies in a circle at 0.8 c and comes back younger:

>>> twin = WorldLine(lambda t: [cos(0.8*t), sin(0.8*t)])
>>> twin.proper_time(0, 10), f"{twin.proper_acceleration(3):.4}"
(Num('6'), '1.778')

A `RelativisticRocket` pushes as hard all the time. With the acceleration of gravity on earth, the nearest star is not far
away for those on board:

>>> trip = RelativisticRocket().trip("4.24 ly")
>>> f"{trip['on board'].to('yr'):.3}, {trip['on earth'].to('yr'):.3}, {trip['top speed'].to('c'):.3}"
'3.54 yr, 5.87 yr, 0.95 c'

What to watch out for
---------------------

- All metrics in ashmath have the signs -, +, +, +. So the interval is below 0 between two events that something slower
  than light can both be at. Some books use the other signs.
- Plain numbers are in units where c = 1. For a `WorldLine`, take years and light-years, or seconds and light-seconds.
- ``event.seen_from(v)`` and ``lorentz_boost(v)`` give what someone sees who moves with v. The thing itself seems to move the
  other way.
- With gravity, see :doc:`general_relativity`.
- To watch clocks and lengths change, see `RelativitySimulation` in :doc:`simulations`.
