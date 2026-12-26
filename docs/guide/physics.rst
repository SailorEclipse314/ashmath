Physics
=======

.. currentmodule:: ashmath

ashmath has numbers with units, and hundreds of equations. Those of a first college course are here: motion, forces, energy, momentum, rotation,
gravity, materials, fluids, oscillations, waves, sound, heat, gases, thermodynamics, electricity, circuits, magnetism,
light, relativity, quantum physics and nuclei. It also has many from beyond it, about analytical mechanics, orbits,
thermodynamics, statistical mechanics, electromagnetism, optics, waves and acoustics, fluids, aerodynamics, elasticity and materials,
continuum mechanics, plasmas, magnetohydrodynamics, black holes and cosmology. :doc:`All equations <../reference/physics_equations>` lists them.

Some topics have their own pages, which show what ashmath can do with more than single equations:
:doc:`analytical_mechanics`, :doc:`celestial_mechanics`, :doc:`electromagnetism`,
:doc:`optics`, :doc:`waves`, :doc:`thermodynamics`, :doc:`fluids`, :doc:`aerodynamics`,
:doc:`elasticity`, :doc:`continuum_mechanics`, :doc:`plasma_physics`, :doc:`magnetohydrodynamics`,
:doc:`special_relativity` and :doc:`general_relativity`.

:doc:`simulations` shows planets, pendulums, springs, balls and tops that move in your browser.

Numbers with units
------------------

A `Quantity` is a number with a unit. Write both as text, and convert with ``.to``:

>>> Quantity("90 km/h").to("m/s")
Quantity('25 m/s')
>>> Quantity("1 kWh").to("MJ")
Quantity('3.6 MJ')

The units take part in the calculation, and what doesn't fit together is an error:

>>> distance = Quantity("90 km/h") * Quantity("20 min")
>>> distance
Quantity('30 km')
>>> distance / Quantity("2 h")
Quantity('15 km/h')
>>> distance + Quantity("5 s")
Traceback (most recent call last):
    ...
ValueError: can't add s to km: one is a time and the other a length

``.si()`` gives the SI unit, and an f-string rounds:

>>> force = Quantity("70 kg") * Quantity("9.81 m/s^2")
>>> force.si()
Quantity('686.7 N')
>>> f"{Quantity('100 m') / Quantity('9.58 s'):.4}"
'10.44 m/s'

Write units like ``kg m/s^2`` or ``J/(kg K)``. Metric units take prefixes: km, mA, GHz, uF. Capitals matter, as mW is a
milliwatt and MW a megawatt. `units` lists what there is:

>>> units("volume")["gal"]
'US gallon, 0.003785411784 m^3'

Temperatures in degC and degF don't start at absolute zero, so ``20 degC`` means 293.15 K. The difference of two
temperatures is in kelvins:

>>> Quantity("68 degF").to("degC")
Quantity('20 degC')
>>> Quantity("30 degC") - Quantity("20 degC")
Quantity('10 K')

The physical constants work too, and so do vectors:

>>> f"{(electron_mass * speed_of_light**2).to('keV'):.6}"
'510.999 keV'
>>> Quantity([3, 4], "N").dot(Quantity([10, 0], "m")).to("J")
Quantity('30 J')

Equations
---------

`physics_equation` gets an equation by its name. Print it to see what its letters mean:

>>> kinetic = physics_equation("kinetic energy")
>>> print(kinetic)
kinetic_energy: K = m*v**2/2
The energy of something because it moves.
  K  J    kinetic energy
  m  kg   mass
  v  m/s  speed

Leave out any one letter, and it is worked out:

>>> kinetic(m="1200 kg", v="25 m/s").to("kJ")
Quantity('375 kJ')
>>> kinetic(K="375 kJ", m="1200 kg")
Quantity('25 m/s')
>>> kinetic.rearrange("v")
'v = sqrt(2*K/m)'

A plain number is taken in the unit that ``print`` shows, such as degrees for the angle of a throw. Constants such as g fill
themselves in, but you can give another value. Here is the same throw on Earth and on the Moon:

>>> throw = physics_equation("projectile range")
>>> f"{throw(v_0=20, theta=45):.4}"
'40.79 m'
>>> f"{throw(v_0=20, theta=45, g='1.62 m/s^2'):.4}"
'246.9 m'

Often there is more than one answer. Calling gives the smallest positive one, and ``.solve`` gives all. With this speed, a
low throw and a high one both land 30 m away:

>>> [f"{angle:.4}" for angle in throw.solve("theta", R="30 m", v_0="20 m/s")]
['23.67 deg', '66.33 deg']

``.solve`` works for constants too:

>>> f"{physics_equation('pendulum period').solve('g', T='2.007 s', L='1 m')[0]:.3}"
'9.8 m/s^2'

Finding an equation
-------------------

Search by words, by topic, or by the letters you have:

>>> physics_equations("lens power")
[<lens_power: P = 1/f>]
>>> [e.name for e in physics_equations(topic="motion", letters=["v", "a", "Delta_x"])]
['velocity_from_displacement']

Problems with several steps
---------------------------

Answers go straight into the next equation. A ball rolls off a table that is 1.2 m high, at 3 m/s. Where does it land?

>>> time = physics_equation("free fall distance")(h="1.2 m")
>>> f"{physics_equation('average speed')(v='3 m/s', t=time):.3}"
'1.48 m'

What is the resistance of 6 and 3 ohms side by side, and what current does a 12 V battery send through it?

>>> R = physics_equation("resistors in parallel")(R_1="6 ohm", R_2="3 ohm")
>>> physics_equation("ohms law")(V="12 V", R=R)
Quantity('6 A')

Your own equations
------------------

Give the formula, and for each letter its unit and what it is. ashmath checks that the units of both sides agree:

>>> pace = PhysicsEquation("d = v*t", {"d": "km: distance", "v": "km/h: speed", "t": "min: time"})
>>> pace(d=42, v=12)
Quantity('210 min')
>>> PhysicsEquation("d = v/t", {"d": "m", "v": "m/s", "t": "s"})
Traceback (most recent call last):
    ...
ValueError: the sides of 'd = v/t' have different units

Unknowns are taken to be 0 or more, and angles to be from 0 to 180 degrees. Write ``"m/s signed: velocity"`` for one that
can be negative, and ``"deg 0 to 90: angle"`` for other limits.

With calculus
-------------

Some laws are about functions. They are in the list to look up, but have no letters to solve for. Only Maxwell's equations take
fields as functions, see :doc:`electromagnetism`:

>>> physics_equation("velocity definition")
<velocity_definition: v = derivative(x)(t)>

Derivatives and integrals take numbers with units and give the right unit back. Here is a stone that is thrown up at
20 m/s, with its velocity and its acceleration after 3 s:

>>> g, v0 = Quantity("9.8 m/s^2"), Quantity("20 m/s")
>>> height = lambda t: v0*t - g*t**2/2
>>> derivative(height)(Quantity("3 s"))
Quantity('-9.4 m/s')
>>> derivative(height, 2)(Quantity("3 s"))
Quantity('-9.8 m/s^2')

The work of a spring that is pressed 10 cm, and the work against gravity to lift 1 kg from the ground to infinitely far
away:

>>> integral(0, Quantity("10 cm"), lambda x: Quantity("200 N/m")*x).to("J")
Quantity('1 J')
>>> weight = lambda r: Quantity("3.986e14 N m^2")/r**2
>>> f"{integral(Quantity('6371 km'), inf, weight).to('MJ'):.4}"
'62.56 MJ'

Without limits you get a formula, also with units in it:

>>> integral(lambda t: Quantity("9.8 m/s^2")*t)
lambda t: Quantity('9.8 m/s^2')*t**2/2

Vectors work too. A position gives a velocity:

>>> position = lambda t: Vector(Quantity("3 m/s")*t, v0*t - g*t**2/2)
>>> derivative(position)(Quantity("1 s"))
Quantity(Vector(3, 10.2), 'm/s')

`partial`, `gradient` and double integrals take units as well. Units that don't fit raise an error:

>>> integral(0, Quantity("3 s"), lambda t: v0 + t)
Traceback (most recent call last):
    ...
ValueError: can't add s to m/s: one is a time and the other a speed

If one limit has a unit, the other needs one too, except 0, inf and -inf. From 0 to inf, write ``Quantity("0 s")`` for the
0, so that ashmath knows the unit. Temperatures count in kelvins and angles in radians.

What to watch out for
---------------------

- Plots, `find_root`, matrices and differential equations need plain numbers. Use ``.value`` there.
- Measured constants are only known to some digits. The answers show all digits of the calculation, so round them.
- These equations have the usual limits of a first course: no air for throws, small swings for pendulums, ideal gases.
- ``W`` is the work that a gas does, so the first law is ``Delta_U = Q - W``. Some books, mostly in chemistry, use the
  other sign.
- An equation that has the unknown more than once is solved with numbers. For one that isn't of degree 1 or 2, ashmath
  searches from 1e-45 to 1e55 in the unit's SI size, and two answers that are very close together can be missed.
