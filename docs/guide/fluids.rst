Fluid mechanics
===============

.. currentmodule:: ashmath

There are equations with units for fluids at rest, pipes, rivers and gases faster than sound. Other tools work with
whole flows: around cylinders and wings, near a wall, and any flow that you want to check.

Equations
---------

They work like all :doc:`equations of physics <physics>`: leave out one letter, and it is worked out. The topics are
"fluids", "fluids at rest", "ideal flow", "viscous flow", "pipes and pumps", "open channels", "dimensionless numbers" and
"compressible flow". :doc:`The list <../reference/physics_equations>` has all of them.

How much pressure does water lose in a pipe that is 100 m long and 5 cm wide, at 2 m/s? The Reynolds number gives the
friction factor, from an equation that has it on both sides:

>>> Re = physics_equation("reynolds number")(rho=1000, v="2 m/s", D="5 cm", eta="1 mPa s")
>>> Re
100000
>>> f = physics_equation("colebrook equation")(Re=Re, roughness="0.05 mm", D="5 cm")
>>> f"{f:.4}"
'0.02217'
>>> loss = physics_equation("pressure loss in a pipe")(f=f, L="100 m", rho=1000, v="2 m/s", D="5 cm")
>>> f"{loss.to('bar'):.3}"
'0.887 bar'

A nozzle whose end is twice as wide in area as its narrowest place has two flows, one slower and one faster than sound:

>>> nozzle = physics_equation("nozzle area")
>>> [f"{Ma:.4}" for Ma in nozzle.solve("Ma", A=2, A_star=1, gamma="1.4")]
['0.3059', '2.197']

And a wedge of 10 degrees at Mach 2 has a weak and a strong shock:

>>> shock = physics_equation("oblique shock")
>>> [f"{beta:.4}" for beta in shock.solve("beta", Ma_1=2, theta=10, gamma="1.4")]
['39.31 deg', '83.7 deg']

Flows without friction
----------------------

Away from walls, water and slow air flow almost as if they had no friction. A `PotentialFlow` is such a flow in the plane.
Make simple ones and add them up: ``uniform``, ``source``, ``vortex``, ``doublet``, ``corner`` and ``cylinder``.

>>> flow = PotentialFlow.cylinder(speed=1, radius=1)
>>> flow.velocity
lambda x, y: Vector(y**2/(x**2 + y**2)**2 - x**2/(x**2 + y**2)**2 + 1, -2*x*y/(x**2 + y**2)**2)
>>> flow.velocity(0, 1)
Vector(2, 0)
>>> flow.stagnation_points()
[Vector(-1, 0), Vector(1, 0)]

At the top of the cylinder the fluid is twice as fast as far away, and it stops in front and behind. ``.stream`` is constant
along the paths of the fluid, and ``.potential``, ``.speed``, ``.pressure`` and ``.pressure_coefficient`` are functions too:

>>> flow.stream
lambda x, y: y - y/(x**2 + y**2)
>>> flow.pressure_coefficient(0, 1)
-3

A cylinder that spins is lifted, as a ball with spin is:

>>> PotentialFlow.cylinder(speed=10, radius=1, circulation=-5).force(density="1.2")
Vector(0, 60)

``with_wall`` puts a wall below a flow, and ``around_cylinder`` a cylinder into it. These use plain numbers, so stay in SI
units. Plot them with ``p.flow(flow.velocity)`` or ``p.heatmap(flow.pressure_coefficient)``.

Wings
-----

A `JoukowskiAirfoil` is a wing whose flow is known exactly:

>>> wing = JoukowskiAirfoil(thickness=0.1, camber=0.1)
>>> [f"{wing.lift_coefficient(angle):.3}" for angle in (0, 5, 10)]
['0.623', '1.22', '1.8']

``.surface(t)`` is its shape, ``.velocity(x, y, attack)`` the flow around it, and ``.pressure_coefficient(t, attack)`` the
pressure on it. The :doc:`gallery <../gallery>` has a picture.

Near a wall
-----------

At a wall every real fluid stands still. The thin layer in which it gets faster is a `BoundaryLayer`:

>>> plate = BoundaryLayer()
>>> f"{plate.wall_slope:.10}"
'0.3320573362'
>>> f"{plate.velocity(2):.4}"
'0.6298'

The 2 is a distance without units, ``eta = y*sqrt(U/(nu*x))``. ``BoundaryLayer(m)`` is for a speed outside that grows like
``x**m``, such as 1 for a flow that hits a wall.

Checking a flow
---------------

`navier_stokes_residual` puts a flow into the Navier-Stokes equations and gives what is left, one function for each
direction and one for the volume. If all are 0, it is a solution. Here is the flow between two plates:

>>> navier_stokes_residual(lambda x, y: [y*(1 - y), 0], pressure=lambda x, y: -2*x)
[lambda x, y: 0, lambda x, y: 0, lambda x, y: 0]

If the flow changes with time, let ``t`` be the last variable. `material_derivative` is how fast something changes for a bit
of fluid that moves along, and `curl` and `divergence` work on every flow:

>>> material_derivative(lambda x, y, t: x*t, lambda x, y: [2, 0])
lambda x, y, t: x + 2*t

Airplanes, shock waves and the air at each height are in :doc:`aerodynamics`, and fluids that conduct in
:doc:`magnetohydrodynamics`.

What to watch out for
---------------------

- A flow without friction has no drag, and it doesn't know that real flows leave the back of a cylinder or a steep wing.
- Circulation is positive counterclockwise. In a stream to the right, lift up needs a negative one.
- The Darcy friction factor here is 4 times the Fanning factor of some books.
- The laws such as "navier stokes equations" are in the list only to read. ashmath checks flows but doesn't work out new
  ones in 2D or 3D from them. `solve_pde` can do simpler equations, and `ConservationLaw` has gases with shocks and shallow water.
- In "compressible flow", gamma is from 1 to 2 and the Mach number before a shock from 1 to 50.
