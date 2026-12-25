Simulations
===========

.. currentmodule:: ashmath

A simulation runs in your browser. You can pause it, start it again, move its sliders, and take things with the mouse
to drag or throw them:

.. code-block:: python

   GravitySimulation.solar_system("2026-12-25").show()
   PendulumSimulation([120, 90]).show()
   CollisionSimulation.pile().show()

These are the ones there are so far:

================================ =================================================================
`GravitySimulation`              bodies that attract each other: orbits, planets, stars, galaxies
`PendulumSimulation`             a pendulum, or several that hang from each other
`SpringSimulation`               bodies that are joined by springs: weights, ropes, jelly
`CollisionSimulation`            balls that bounce off each other and off walls
`SpinSimulation`                 solid bodies that spin, such as a racket or a top
`ForceSimulation`                bodies under any force that you write down, such as things that are thrown
`Simulation`                     your own rules
================================ =================================================================

They use ordinary floats, with about 16 digits, so that they are fast enough to watch, and small errors grow with time.
`solve_ode`, `Lagrangian` and `NBodySystem` check every digit instead.

What they all can do
--------------------

``show`` opens the page. Without it, ``run`` lets time pass, and you can ask how things are then:

>>> s = GravitySimulation([1, 0], [(0, 0), (1, 0)], [(0, 0), (0, 1)])
>>> s.run(2*pi())
<GravitySimulation: 2 bodies at t = 6.283>
>>> round(s.positions[1][0], 3)
1.0
>>> round(s.time, 3)
6.283

``run`` changes the simulation, and ``start_again`` goes back to the start. Sliders are attributes too. Here gravity becomes twice as
strong:

>>> s.start_again()
<GravitySimulation: 2 bodies at t = 0>
>>> s.strength = 2

The page has one more slider, ``speed``, for how fast time passes. ``pace=`` sets how much time passes in each second when that
is 1.

``chart`` shows numbers next to the simulation while it runs, such as the energy:

.. code-block:: python

   s = PendulumSimulation([120, 90])
   s.chart("energy", "kinetic energy")
   s.show()

``record`` runs it once, and gives a `Plot` with a slider for the time. That plot can go back and forth, and it can be saved as a web page
that works without Python:

.. code-block:: python

   PendulumSimulation([120, 90]).record(20).save("pendulum.html")

The page can also save a video: choose "the simulation" next to "Video of".

Gravity
-------

Without units, the gravitational constant is 1. With units it's the real one, and names stand for the masses of the sun, the planets and
the moon:

>>> s = GravitySimulation(["earth", "moon"], [(0, 0), ("384400 km", 0)], [(0, 0), (0, "1.022 km/s")])
>>> s.run("1 week")
<GravitySimulation: 2 bodies at t = 7 d>

``solar_system`` starts with the planets where they are on a date. ``figure_eight`` has three stars that chase each other, ``cluster`` stars that
fall together, and ``galaxy`` and ``colliding_galaxies`` thousands of stars:

.. code-block:: python

   GravitySimulation.colliding_galaxies(6000).show()

``energy``, ``momentum`` and ``angular_momentum`` should stay the same. How much they change tells you how good the simulation is:

>>> s = GravitySimulation.figure_eight()
>>> before = s.energy()
>>> abs(s.run(20).energy()/before - 1) < 1e-5
True

Pendulums, springs and balls
----------------------------

Two pendulums that hang from each other move chaotically. A hundred of them that start almost the same way show when that begins:

.. code-block:: python

   PendulumSimulation([120, 130], copies=100, apart=0.01).show()

A `SpringSimulation` needs places, and which of them are joined. Here three weights hang from a point that is fixed:

.. code-block:: python

   s = SpringSimulation([(0, 0), (1, 0), (2, 0), (3, 0)], [(0, 1), (1, 2), (2, 3)], fixed=[0],
                        stiffness=200, gravity=9.8, drag=0.2)
   s.show()

A `CollisionSimulation` has balls of any size and mass. Without gravity and with ``bounce=1``, the energy stays the same:

>>> s = CollisionSimulation.scattered(30, radius=0.4)
>>> before = s.energy()
>>> s.run(10)
<CollisionSimulation: 30 balls at t = 10>
>>> abs(s.energy() - before) < 1e-9
True

Your own forces and rules
-------------------------

For a `ForceSimulation` you write a function that gives the force on a body. It has the time first, then the place and the velocity. More inputs
become sliders:

.. code-block:: python

   # A ball on a table where a magnet in the middle attracts it.
   def magnet(t, x, y, vx, vy, pull):
       r = sqrt(x**2 + y**2 + 0.1)
       return [-pull*x/r**3 - 0.05*vx, -pull*y/r**3 - 0.05*vy]

   ForceSimulation(magnet, [(2, 0), (0, 3)], [(0, 0.8), (0.5, 0)], pull=(2, 0, 5)).show()

A `Simulation` can have any numbers that change. The function gives how fast each of them does, and ``names`` names them:

>>> s = Simulation(lambda t, rabbits, foxes, food: [food*rabbits - rabbits*foxes, rabbits*foxes - foxes],
...                [1, 2], food=(1, 0, 3))
>>> s.run(3)
<Simulation: rabbits = 0.6193, foxes = 0.4852 at t = 3>

Usually the page shows a chart of these numbers. With ``draw`` it shows what you want: a function that gives places, which are joined by a line. This
is a weight on a spring:

.. code-block:: python

   s = Simulation(lambda t, x, v, k: [v, -k*x], [1, 0], k=(4, 0, 10),
                  draw=lambda t, x, v, k: [(-3, 0), (x, 0)])
   s.show()
