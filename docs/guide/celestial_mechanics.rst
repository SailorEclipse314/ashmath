Celestial mechanics
===================

.. currentmodule:: ashmath

Orbits of planets, moons and spacecraft: where something is, how to get from one place to another, and what happens with three
or more bodies.

Orbits
------

An `Orbit` needs its size, and what it goes around. That can be a name, like "earth", or a mass. The answers have units:

>>> station = Orbit("6790 km", inclination="51.6 deg", around="earth")
>>> f"{station.period.to('min'):.4}"
'92.8 min'
>>> f"{station.speed(0).to('km/s'):.4}"
'7.662 km/s'

The eccentricity e says how stretched it is. For Halley's comet, t = 0 is when it is closest to the sun:

>>> halley = Orbit("17.834 au", e=0.96714, around="sun")
>>> f"{halley.closest.to('au'):.3}, {halley.farthest.to('au'):.4}, {halley.period.to('yr'):.4}"
'0.586 au, 35.08 au, 75.31 yr'
>>> f"{halley.distance('10 yr').to('au'):.4}"
'21.42 au'

An e of 1 is a parabola and more than 1 a hyperbola, for something that never comes back. Give the closest distance then:

>>> Orbit(closest="0.25 au", e=1.2, around="sun").kind
'hyperbola'

If you know where something is and how fast it moves, `Orbit.from_state` finds the orbit:

>>> orbit = Orbit.from_state(["7000 km", 0, 0], [0, "7 km/s", "3 km/s"], around="earth")
>>> f"{orbit.e:.4}, {orbit.inclination:.4}"
'0.01856, 23.2 deg'

To work without units, give a plain number for the gravitational constant times the mass. Then angles are in radians:

>>> Orbit(1, e=0.5, around=1).position(1)
Vector(-0.42796724556111355126132191066359945169612899562511, 0.86377570104510367238242642978170791630079068903883, 0)

`solve_kepler` solves Kepler's equation alone.

The planets
-----------

`celestial_body` knows the sun, the planets, Pluto and the large moons:

>>> mars = celestial_body("mars")
>>> f"{mars.gravity:.3}, {mars.escape_speed.to('km/s'):.3}"
'3.73 m/s^2, 5.03 km/s'
>>> f"{celestial_body('earth').synchronous_radius.to('km'):.5}"
'42164 km'

For the years 1800 to 2050 it also knows where the planets are. In August 2003, Mars was closer than it had been for 60,000
years:

>>> f"{mars.distance_to('earth', '2003-08-27').to('au'):.4}"
'0.373 au'

Getting there
-------------

`hohmann_transfer` goes from one round orbit to another with the least fuel, and `bi_elliptic_transfer` takes a detour that
can be cheaper for very large ones:

>>> way = hohmann_transfer("6678 km", "42164 km", around="earth")
>>> f"{way.total.to('km/s'):.4}, {way.time.to('h'):.3}"
'3.893 km/s, 5.28 h'

To be at a place at a certain time, use `Orbit.through`. From the Earth to Mars, from November 2026 to September 2027:

>>> start, end = celestial_body("earth"), celestial_body("mars")
>>> days = Quantity(julian_date("2027-09-01") - julian_date("2026-11-05"), "day")
>>> trip = Orbit.through(start.position("2026-11-05"), end.position("2027-09-01"), days, around="sun")
>>> f"{abs(trip.velocity(0) - start.orbit_on('2026-11-05').velocity(0)).to('km/s'):.3}"
'3.09 km/s'

That is the speed that the spacecraft must still have after it has left the Earth.

Three bodies and more
---------------------

There is no formula for the motion of three bodies. If one of them is very light, use `RestrictedThreeBody`. It has the five
Lagrange points, where a spacecraft can stay in place next to the Earth and the Moon:

>>> system = RestrictedThreeBody("earth", "moon")
>>> [f"{name}: {place[0]:.4f}, {place[1]:.4f}" for name, place in system.lagrange_points().items()]
['L1: 0.8369, 0.0000', 'L2: 1.1557, 0.0000', 'L3: -1.0051, 0.0000', 'L4: 0.4878, 0.8660', 'L5: 0.4878, -0.8660']
>>> system.is_stable("L1"), system.is_stable("L4")
(False, True)

Its unit of length is the distance between the two, and its axes turn with them. ``solve`` gives the path of the third body, and
``jacobi`` what stays the same.

`NBodySystem` takes any number of bodies:

>>> stars = NBodySystem([3, 4, 5], [(1, 3), (-2, -1), (1, -1)], [(0, 0), (0, 0), (0, 0)])
>>> stars.positions(1)[0]
Vector(0.949550134839484, 2.77323169494556)
>>> stars.energy(0), stars.energy(1)
(Num('-12.8166666666667'), Num('-12.8166666666667'))

Equations
---------

The topics "orbits", "spaceflight" and "tides and perturbations" of `physics_equations` have more, to solve for any letter. How
often are the Earth and Mars close to each other?

>>> f"{physics_equation('synodic period')(T_1='365.26 day', T_2='686.98 day').to('day'):.4}"
'780 day'

What to watch out for
---------------------

- Radii are from the center, not from the ground: add the radius of the planet to the height.
- An `Orbit` has only one center, and no air, no flattened planets and no other bodies.
- The places of the planets come from a simple formula of the Jet Propulsion Laboratory. Seen from the sun, they are right to
  about 0.02 degrees, or 0.2 for Jupiter and Saturn. That isn't enough to fly there.
- For moons, only the size and shape of the orbit is there, not the direction.
- With many bodies, the digits get lost quickly when two of them come close. ashmath then works with more digits, which takes
  longer.
