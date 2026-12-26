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
`HeatSimulation`                 heat that spreads through plates and rods of any material
`GasSimulation`                  gases: pressure, temperature, pistons, mixing and entropy
`RandomWalkSimulation`           walkers that take random steps
`FlowSimulation`                 air that flows around things, wind tunnels, smoke, and liquids that are heated
`WaterSimulation`                water with waves: drops, breaking dams, beaches
`SplashSimulation`               water as many drops that splash
`LightSimulation`                waves of light: lenses, mirrors, slits, glass fibers
`ChargeSimulation`               charges in electric and magnetic fields: traps, cyclotrons, polar lights
`MagnetSimulation`               magnets that turn, attract each other and make chains
`CircuitSimulation`              electric circuits with batteries, lamps, switches, transistors and more
`SolidSimulation`                solids that bend, stay bent, crack and shatter
`ClothSimulation`                cloth that hangs, falls over things, waves in the wind and tears
`AtomSimulation`                 atoms that become a crystal, a liquid or a gas
`SpinSimulation`                 solid bodies that spin, such as a racket or a top
`ForceSimulation`                bodies under any force that you write down, such as things that are thrown
`CustomSimulation`               your own equations of physics, as text, with units, sliders and switches
`Simulation`                     your own rules, as a function in Python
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

Heat
----

A `HeatSimulation` starts with a temperature for each place. In the page you can heat a plate with the mouse, and Shift with the mouse moves the
view:

.. code-block:: python

   HeatSimulation(20, size=(1, 1), material="iron").show()

``put`` changes a part of it. This is a wall of bricks between a warm room and the cold outside, with foam on one side. In the end nearly all of
the difference is in the foam:

>>> wall = HeatSimulation(20, size=0.3, material="brick", edges={"left": 0, "right": 20})
>>> wall.put(lambda x: x < 0.1, material="foam")
<HeatSimulation: rod of 100 cells, 20 to 20 degrees at t = 0 h>
>>> wall.run("300 h")
<HeatSimulation: rod of 100 cells, 0.3 to 20 degrees at t = 300 h>
>>> round(wall.at(0.1))
18

``HeatSimulation.heat_sink()`` has a hot chip under fins of aluminum, and ``HeatSimulation.spots()`` a plate with hot spots.

Gases and entropy
-----------------

A `GasSimulation` has only balls that bounce. Pressure and temperature come out of that. Here ``pressure*volume`` is close to
``n*temperature``, as for an ideal gas. The Boltzmann constant is 1:

>>> s = GasSimulation(200, temperature=2, radius=0.03).run(20)
>>> 0.9 < s.pressure()*s.volume()/(200*2) < 1.1
True

The slider ``width`` moves a wall like a piston, so the gas gets hotter when you squeeze it. ``show_speeds`` compares the speeds with what Maxwell and
Boltzmann expect:

.. code-block:: python

   GasSimulation(400).show_speeds().show()

Two gases mix by themselves, but they don't separate again. That is what the entropy shows, which grows by about ln(2) for each ball:

.. code-block:: python

   GasSimulation.mixing().chart("entropy").show()

``expansion`` is a gas that spreads into an empty box, ``brownian`` has a big ball that small ones push around, and ``atmosphere`` a gas with gravity.

Random walks
------------

In a `RandomWalkSimulation` the average of the square of the distance grows evenly with time:

.. code-block:: python

   RandomWalkSimulation(2000).chart("square distance", "expected").show()
   RandomWalkSimulation(5, step=0.2).show()          # with trails, and steps along the axes

Wind and smoke
--------------

A `FlowSimulation` solves the equations of flowing air in a plane. ``wind_tunnel`` puts something in the wind: a "cylinder", "square", "wing",
"plate" or "car". Draw more walls with the mouse while the wind blows:

.. code-block:: python

   FlowSimulation.wind_tunnel().chart("drag", "lift").show()
   FlowSimulation.wind_tunnel("wing", angle=15, show="speed").show()
   FlowSimulation.wind_tunnel("car", show="smoke").show()

Behind a cylinder, whirls leave above and below in turns. That starts when the Reynolds number is above about 47:

>>> s = FlowSimulation.wind_tunnel(viscosity=0.002)
>>> round(s.reynolds())
95

For your own things, write down where they are. ``at`` gives the velocity at a place, ``drag`` and ``lift`` the force on the things, and ``field`` the
numbers of all cells:

>>> s = FlowSimulation(lambda x, y: abs(x - 1) < 0.1 and y < 0.5, cells=60, viscosity=0.01)
>>> s.run(1)
<FlowSimulation: 60 x 20 cells, up to 2.7 m/s at t = 1 s>
>>> s.at(1, 0.8)[0] > 1.5
True

Smoke goes with the air, and with ``buoyancy`` it rises. ``rising_smoke`` is a room with a hot spot, where the mouse pushes the air. In
``convection`` a liquid is heated from below and starts to roll. ``shear`` has layers that slide over each other, and their edges roll up:

.. code-block:: python

   FlowSimulation.rising_smoke().show()
   FlowSimulation.convection().show()
   FlowSimulation.shear().show()

Real air and water have a very small viscosity, so their smallest whirls are far smaller than the cells here. Take a larger viscosity, with the
same Reynolds number as something small or slow.

Water
-----

A `WaterSimulation` has waves on water that is wide compared with its depth. Press on the water with the mouse to make some. To turn the
view, start beside the water or hold Shift:

.. code-block:: python

   WaterSimulation.drop().show()
   WaterSimulation.dam_break().show()
   WaterSimulation.island().show()

``level`` and ``ground`` can be functions of the place. With one number as its size it's a channel, which is shown from the side. Here a dam breaks
at x = 5. The water there is then 4/9 as deep as it was:

>>> s = WaterSimulation(lambda x: 1 if x < 5 else 0, ground=0, size=10, cells=200)
>>> round(s.run(0.5).at(5), 2)
0.44

``waves=(height, period)`` makes waves on the left side. On a ``beach`` they get slower and steeper, and run up the sand:

.. code-block:: python

   WaterSimulation.beach(height=0.25, period=3).show()

These waves can't fall over. For that there is `SplashSimulation`, where the water is made of drops. Stir them with the mouse, or tilt the box with
its slider:

.. code-block:: python

   SplashSimulation.dam_break().show()
   SplashSimulation.dam_break(3).show()                  # in space
   SplashSimulation.falling().show()
   SplashSimulation([[(0, 1), (0, 1)]], box=[(0, 3), (0, 2)], stickiness=60).show()      # more like honey

It looks right, but isn't exact: its waves lose energy faster than those of real water.

Light
-----

A `LightSimulation` shows light as waves in a plane, 12 um wide and 8 um high unless you say otherwise. Everything that waves do comes out by
itself, such as shadows with soft edges:

.. code-block:: python

   LightSimulation.lens().show()
   LightSimulation.double_slit().show()
   LightSimulation.refraction(40).show()
   LightSimulation.refraction(50, before=1.5, after=1).show()      # all of it is reflected
   LightSimulation.curved_mirror().show()
   LightSimulation.fiber().show()

Draw your own glass with the mouse. With ``mouse="mirror"`` you draw mirrors, ``mouse="erase"`` takes things away, and ``mouse="light"`` moves the lamp.
The slider changes the wavelength:

.. code-block:: python

   LightSimulation(light="beam", mouse="glass").show()

The first input gives the index of refraction at each place, and 0 is a mirror. Light passes 12 um in 40 fs, so times are in fs here:

.. code-block:: python

   # A drop of water with a lamp next to it.
   s = LightSimulation(lambda x, y: 1.33 if (x - 6)**2 + (y - 4)**2 < 4 else 1, light="point", at=(1, 4))
   s.run("60 fs").show()

``brightness`` tells how bright it is somewhere, compared with the light that was sent. A mirror sends light back, so that the waves stand still,
and right at the mirror it stays dark. ``show="brightness"`` shows that everywhere:

.. code-block:: python

   LightSimulation.lens(show="brightness").show()

The electric field points out of the plane here, and each wave must be at least 12 cells long, also inside glass, where waves are shorter. ``cells=`` sets how many there are.

Charges
-------

A `ChargeSimulation` has charges that push and pull each other, in a plane or in space. ``electric`` and ``magnetic`` add fields from outside,
which can be functions of the time and the place. In a magnetic field, a charge goes in circles:

>>> s = ChargeSimulation(1, [(0, 0)], [(1, 0)], magnetic=2)
>>> x, y = s.run(pi()/2).positions[0]             # half a circle
>>> round(y, 3)
-1.0

These are ready to run:

.. code-block:: python

   ChargeSimulation.cyclotron().show()       # faster with each half circle
   ChargeSimulation.spectrometer().show()    # sorts atoms by their mass
   ChargeSimulation.trap().show()            # ions that a changing field holds
   ChargeSimulation.crystal().show()         # charges in a bowl settle in rings
   ChargeSimulation.bottle().show()          # a magnetic field as a bottle
   ChargeSimulation.aurora().show()          # particles that go to the poles of a planet

``potential=True`` colors the plane by the potential. Drag the charges to see how it changes:

.. code-block:: python

   ChargeSimulation([1, -1], [(0, 0), (2, 0)], [(0, 0), (0, 0)], potential=True, drag=1).show()

The charges don't send out light, and they can be faster than light, because nothing here knows how fast that is.

Magnets
-------

The magnets of a `MagnetSimulation` lie on a table. They turn, attract each other, and stick together:

.. code-block:: python

   MagnetSimulation.compasses().show()       # drag the big magnet around
   MagnetSimulation.chain().show()           # magnets that make chains
   MagnetSimulation.pair().show()

A compass turns until it points along the field. Here that goes up:

>>> s = MagnetSimulation([(0, 0)], angles=20, field=(0, 1), drag=1)
>>> round(s.run(60).angles[0], 3)
90.0

Circuits
--------

A `CircuitSimulation` is a list of parts. Each one has its kind, the places of its ends, and its values. Parts that share a place are connected.
Here a capacitor is charged through a resistor:

>>> c = CircuitSimulation([("battery", (0, 0), (0, 2), "9 V"),          # from minus to plus
...                        ("resistor", (0, 2), (2, 2), "1 kohm"),
...                        ("capacitor", (2, 2), (2, 0), "1 uF"),
...                        ("wire", (2, 0), (0, 0))])
>>> c.run("1 ms")
<CircuitSimulation: 3 parts at t = 1 ms>
>>> round(c.voltage("C1"), 2), round(c.current("R1"), 5)
(5.69, 0.00331)

``c.show()`` draws it. Wires are red where the voltage is high, gray at 0 volts and blue below that, and dots move with the current. Click on a
switch to open or close it, and press a button to close it for as long as you hold it:

.. code-block:: python

   CircuitSimulation.lamps().show()          # lamps in series and side by side, with switches
   CircuitSimulation.charging().show()       # a capacitor, and a button that empties it
   CircuitSimulation.resonance().show()      # move the slider to 50 Hz
   CircuitSimulation.rectifier().show()      # from alternating to direct current
   CircuitSimulation.blinker().show()        # two lights in turns
   CircuitSimulation.amplifier().show()      # five times the voltage
   CircuitSimulation.nand().show()           # the part that computers are made of

Give a value a name to get a slider for it. ``chart`` shows voltages and currents beside the circuit:

.. code-block:: python

   c = CircuitSimulation([("source", (0, 0), (0, 2), 10, "f"),         # an alternating voltage
                          ("resistor", (0, 2), (2, 2), "R"),
                          ("inductor", (2, 2), (2, 0), "100 mH"),
                          ("wire", (2, 0), (0, 0))], R=(100, 1, 1000), f=(50, 1, 500))
   c.chart("voltage S1", "voltage L1")
   c.show()

`CircuitSimulation` lists all kinds of parts: also diodes, transistors, operational amplifiers and transformers. Capacitors are empty at the start,
unless you give them a voltage. In a circuit with an amplifier, one place needs a ``ground``.

Solids
------

A `SolidSimulation` is a flat piece of a material: a block, or any shape that a function describes. You say where it's held and where it's pulled. This
strip of rubber is held at the left, and its right end moves away with 2 cm/s:

>>> s = SolidSimulation([(0, 1), (0, 0.2)], material="rubber", points=40, drag=20, fixed=lambda x, y: x < 0.03,
...                     pulled=[(lambda x, y: x > 0.97, (0.02, 0))])
>>> s.run(1)
<SolidSimulation: 395 points, 0 broken bonds at t = 1000 ms>
>>> middle = [p for p, (x, y) in zip(s.stress, s.positions) if 0.4 < x < 0.6]
>>> round(sum(middle)/len(middle)/2e6, 2)             # the stress over the stiffness is how far it is stretched
0.02

Colors show the stress: red where it's pulled, blue where it's pressed. Take it with the mouse to bend it:

.. code-block:: python

   SolidSimulation.beam().show()             # it bends under its own weight
   SolidSimulation.crack().show()            # a plate with a cut that is pulled apart
   SolidSimulation.shatter().show()          # a disk that falls on the floor
   SolidSimulation.crumple().show()          # soft metal that stays out of shape
   SolidSimulation.necking().show()          # a bar that gets thin before it breaks

``yields`` is how far it stretches until it stays longer, and ``breaks`` how far until it breaks. Real metals and stones bend so little that you can't
see it, so ``exaggerate`` shows it many times stronger. ``cut`` makes a cut:

.. code-block:: python

   s = SolidSimulation([(0, 3), (0, 1)], stiffness=1e5, breaks=0.05, fixed=lambda x, y: x < 0.1,
                       pulled=[(lambda x, y: x > 2.9, (0.1, 0))])
   s.cut((1.5, 1.2), (1.5, 0.7))
   s.show()

Cloth
-----

A `ClothSimulation` is a piece of cloth in space. You can pull at it, and drag the balls that it lies on:

.. code-block:: python

   ClothSimulation.flag().show()             # move the slider for the wind
   ClothSimulation.tablecloth().show()       # it falls over a ball
   ClothSimulation.curtain().show()          # drag the ball through it
   ClothSimulation.tearing().show()          # a ball that makes a hole

With ``tears`` the threads tear when they are stretched too far. Your own cloth has a size, and is held where you want:

>>> s = ClothSimulation((2, 1), points=20, fixed="corners", tears=0.2, wind=(0, 3, 0))
>>> s.run(2)
<ClothSimulation: 220 points, 0 torn threads at t = 2>

Atoms
-----

In an `AtomSimulation` atoms attract each other a little. That's enough for them to become a crystal when it's cold, and a liquid or a gas when it's hot:

>>> s = AtomSimulation(200, temperature=0.1)
>>> max(s.neighbors())
6
>>> s.temperature = 0.7                               # what is around them. It melts
>>> s.run(30).order() < 0.5
True

.. code-block:: python

   AtomSimulation.melting().show()           # the temperature hardly rises while it melts
   AtomSimulation.freezing().show()          # colors show which way each crystal is turned
   AtomSimulation.droplets().show()          # a gas that condenses
   AtomSimulation.collision().show()         # two crystals that meet

The numbers have no units. For argon a temperature of 1 is 120 K, and a length of 1 is 0.34 nm.

Your own equations
------------------

With a `CustomSimulation` you write equations as you would on paper, and say what changes and how it starts. ``x'`` is how fast x changes, and
``x''`` how fast that changes. This is a weight on a spring:

>>> s = CustomSimulation(["m*x'' = -k*x + friction"], {"x": "10 cm"}, m="2 kg", c="1 kg/s",
...                      k=("8 N/m", 0, 20),
...                      friction={"none": "0 N", "oil": "-c*x'", "air": "-(2 kg/m)*x'*abs(x')"})
>>> s.run(1)
<CustomSimulation: x = -4.161 cm, x' = -0.1819 m/s at t = 1 s>

- ``m="2 kg"`` is a value.
- ``k=("8 N/m", 0, 20)`` gets a **slider** from 0 to 20 N/m.
- ``friction={...}`` gets a **switch**: a list on the page, where you choose which formula it is. ``wind=True`` makes a box to tick.

You can change all of them from Python as well, and ask for any formula:

>>> s.k = "12 N/m"
>>> s.friction = "oil"
>>> s["m"] = "500 g"
>>> s["m*x'^2/2 + k*x^2/2"]
Quantity('0.0186589095 J')

**Units** are checked before it starts. A mistake in an equation usually shows there:

>>> CustomSimulation(["m*x'' = -k*x^2"], {"x": "10 cm"}, m="2 kg", k="8 N/m")
Traceback (most recent call last):
...
ValueError: x'' must be in m/s^2, but "m*x'' = -k*x^2" gives m^2/s^2

If you use no units at all, nothing is checked.

**The equations of physics** that ashmath knows work by their names, and you can give their letters other names. `physics_equations` finds them.
Here a sky diver falls until the air holds them:

>>> s = CustomSimulation([("newtons second law", {"F_net": "m*g - F_D", "a": "v'"}), "drag force"], {"v": "0 m/s"},
...                      m="80 kg", C_D=1, rho="1.2 kg/m^3", A=("0.7 m^2", 0.1, 30))
>>> s.run(60)
<CustomSimulation: v = 43.22 m/s at t = 60 s>

The equations can be in any order, and nothing needs to be solved for anything. If several unknown things are in several equations, as in a double
pendulum, they are worked out together. A switch can also choose between whole equations:

>>> s = CustomSimulation(["law"], {"n": 100}, law={"grows": "n' = n/2", "with a limit": "n' = n/2*(1 - n/1000)"})
>>> s.law = "with a limit"
>>> s.run(20)
<CustomSimulation: n = 999.6 at t = 20>

**Vectors** are lists. **Several bodies** need ``bodies=``, and then ``_j`` means another body, and ``sum`` adds up all others:

.. code-block:: python

   # Charges that attract or push each other away, in a magnetic field.
   s = CustomSimulation(["m*r'' = sum(k_e*q*q_j*(r - r_j)/abs(r - r_j)^3) + q*[r'_y, -r'_x]*B"],
                        {"r": [["0 nm", "0 nm"], ["1 nm", "0 nm"], ["0 nm", "2 nm"]]}, bodies=3,
                        q=["1.6e-19 C", "-1.6e-19 C", "1.6e-19 C"], m="1.67e-27 kg", k_e="8.99e9 N m^2/C^2",
                        B=("0 T", 0, 1000), pace="50 fs")
   s.show()

**Fields** have a value at each place of a space, such as the temperature of a rod, a wave, or the wave function of an electron. ``laplacian``,
``grad``, ``div``, ``curl`` and ``d(f, x)`` are their derivatives by place:

.. code-block:: python

   s = CustomSimulation(["u'' = c^2*laplacian(u) - friction*u'"], {"u": "exp(-((x - 1 m)^2 + (y - 1 m)^2)/(0.1 m)^2)"},
                        space={"x": ("0 m", "3 m", 60), "y": ("0 m", "2 m", 40)}, c="1 m/s", friction=("0 1/s", 0, 2))
   s.draw("field", "u", colors="coolwarm", limits=[-0.4, 0.4]).show()

   CustomSimulation.tunneling().show()      # quantum mechanics: an electron at a wall

**Events** happen when something gets true, such as a bounce. They set things, or ``"stop"``:

>>> s = CustomSimulation(["h'' = -g"], {"h": "2 m"}, bounce=(0.8, 0, 1), n=0,
...                      events={"h < 0": ["h' = -bounce*h'", "n = n + 1"]})
>>> s.run(3)["n"]
Num('3')

Without more words, the page shows vectors as balls, fields as they are, and other numbers in a chart. ``draw`` makes your own picture, with balls,
lines, springs, arrows and fields. If the place of a ball is part of the state, you can drag it:

.. code-block:: python

   s = CustomSimulation(["L*a'' = -g*sin(a)"], {"a": "60 deg"}, L=("1 m", "0.5 m", "3 m"), g=("9.8 m/s^2", 0, 25))
   s.draw("line", [0, 0], ["L*sin(a)", "-L*cos(a)"]).draw("ball", ["L*sin(a)", "-L*cos(a)"], trail=True)
   s.chart("a").chart("L^2*a'^2/2 - g*L*cos(a)").show()

``print(CustomSimulation.spring().program())`` shows how the ready ones are written, so that you can change them. The others are ``bouncing``,
``three_bodies``, ``tunneling`` and ``heated_rod``.

It has no random numbers, and it can be slow if some of it is much faster than what you want to see.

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
