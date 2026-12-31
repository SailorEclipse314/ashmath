Numerical methods for partial differential equations
====================================================

.. currentmodule:: ashmath

`solve_pde` finds many digits, but only on an interval or a rectangle, and only for smooth solutions. This page is for all the rest: heat in a machine part with holes, a drum of any form,
a gas that explodes, the end of a traffic jam. Everything here works with ordinary floats.

.. list-table::
   :header-rows: 1

   * - What you have
     - What to use
   * - something that spreads, bends, swings or is at rest, on any shape in the plane
     - `FiniteElements` on a `TriangleMesh`
   * - something that only moves, and can make shocks: gases, water, traffic
     - `ConservationLaw`
   * - a scheme with finite differences, and the question if it works
     - `DifferenceScheme`

Triangles
---------

First the shape gets filled with triangles. It can be a polygon, a list of corners, a circle, or a function of t from 0 to 1 that goes once around it. ``size`` is how long the edges are,
and ``holes`` are shapes to cut out:

>>> plate = TriangleMesh.of([(0, 0), (4, 0), (4, 2), (0, 2)], size=0.3, holes=[Circle((1, 1), 0.5), Circle((3, 1), 0.5)])
>>> 100 < len(plate.triangles) < 300, plate.smallest_angle() > 20
(True, True)
>>> plate.names
['all', 0, 1, 2, 3, 'hole 1', 'hole 2', 'holes', 'outer']

The names are for the conditions at the edge. Side 0 of a polygon goes from corner 0 to corner 1, and so on. You can give more names with `TriangleMesh.name`:

>>> plate = plate.name("left half", lambda x, y: x < 2)

``size`` can be a function, for small triangles where a lot happens. `TriangleMesh.refine` cuts triangles, all or only some, and new points on a circle lie on the circle.
``Plot().draw(plate)`` shows the triangles.

Problems that don't change
--------------------------

`FiniteElements` has the equation

    -div(conduct grad u) + flow . grad u + absorb u = source

and you only give the parts that you need. This is the plate with a hot and a cold hole, and nothing gets out at the outside:

>>> problem = FiniteElements(plate, {"hole 1": 100, "hole 2": 20, "outer": neumann(0)})
>>> u = problem.solve(error=0.01)
>>> round(u(2, 1), 1)
60
>>> round(u.flux("hole 2"))                         # the heat that gets out there
117

Conditions are the same as for `solve_pde`: a number or a function for u itself, `neumann` for du/dn, and `robin` for a mix, such as a wall that loses heat to the air. A more exact name wins over
"outer" and "all". Nothing goes through parts without a condition.

``conduct``, ``flow``, ``absorb`` and ``source`` can be functions of x and y. If the source also takes u, the equation isn't linear anymore, and Newton's method solves it:

>>> u = FiniteElements(TriangleMesh.of(Circle((0, 0), 1)), source=lambda x, y, u: exp(u)).solve()
>>> round(u(0, 0), 4), round(2*ln(8/(4 + 2*sqrt(2))), 4)                      # there is a formula for a disk
(0.3167, 0.3167)

How wrong is it?
----------------

Each solution has an estimate of its error. ``u.error`` is about the slopes, on average, and the values are usually much better. You can also ask for an error. Then `FiniteElements.solve` cuts triangles, but
only where it helps, such as at the inner corner of an L:

>>> L = TriangleMesh.of([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)], size=0.5)
>>> rough = FiniteElements(L, source=1).solve()
>>> fine = FiniteElements(L, source=1).solve(error=0.005)
>>> rough, fine
(<solution on 22 triangles, 61 values, slopes about 14 % wrong>, <solution on 1471 triangles, 3062 values, slopes about 0.38 % wrong>)

If you did the same on three grids yourself, `grid_convergence` tells how fast it gets better and where it goes:

>>> middle = [FiniteElements(TriangleMesh.rectangle(columns=n), source=1, degree=1).solve()(0.5, 0.5) for n in (8, 16, 32)]
>>> c = grid_convergence(middle)
>>> round(c.order, 1), round(c.limit, 4)
(2, 0.0737)

Heat, waves and tones
---------------------

The same problem can change with time. `FiniteElements.heat` starts from a temperature and lets it spread. It chooses its steps itself:

>>> u = problem.heat(20, 10)
>>> [round(u(t, 2, 1)) for t in (0, 0.2, 10)]
[20, 45, 60]

`FiniteElements.waves` makes it swing, and `FiniteElements.vibrations` gives the tones of a drum of this form. For a round one they are zeros of Bessel functions:

>>> drum = FiniteElements(TriangleMesh.of(Circle((0, 0), 1), size=0.2))
>>> tones = drum.vibrations(4)
>>> [round(sqrt(k), 2) for k, u in tones]
[2.4, 3.83, 3.83, 5.14]
>>> round(find_root(lambda x: besselj(0, x), 2), 2)
2.4

With a potential as ``absorb``, these are the energies of a quantum particle in the plane.

Shocks
------

A `ConservationLaw` says how much flows, depending on what is there. If more cars mean that they drive slower, a jam forms, with a sharp end that moves backwards:

>>> road = ConservationLaw(lambda u: 100*u*(1 - u/150))          # cars per hour, with u cars per km. Also ConservationLaw.traffic(100, 150)
>>> road.riemann(30, 150)
<shock at -20*t>

``riemann`` is the exact solution when two different states meet. `ConservationLaw.solve` takes any start:

>>> u = road.solve(lambda x: 120 if 0 < x < 1 else 30, (-3, 3), 0.02, cells=300)
>>> round(u(0.02, 0.5)), round(u(0.02, -2))
(94, 30)

Gases and shallow water are ready to use. A state of a gas is [density, speed, pressure]. With ``adapt``, cells near shocks are cut in half up to so many times:

>>> gas = ConservationLaw.gas()
>>> left, right = [1, 0, 1], [0.125, 0, 0.1]
>>> u = gas.solve(lambda x: left if x < 0 else right, (-1, 1), 0.4, cells=40, adapt=4)
>>> round(u(0.4, 0.5)[0], 3), round(gas.riemann(left, right)(0.5/0.4)[0], 3)
(0.266, 0.266)
>>> u.total(0)[0] == u.total(0.4)[0]                      # nothing got lost
True

With ``dimensions=2`` the cells are triangles, so a shock can run through any shape. "wall" throws it back, and "open" lets it out:

>>> room = TriangleMesh.of([(0, 0), (2, 0), (2, 1), (0, 1)], size=0.15, holes=[Circle((1.4, 0.5), 0.2)])
>>> blast = ConservationLaw.gas(dimensions=2)
>>> u = blast.solve(lambda x, y: [1, 0, 0, 10 if (x - 0.4)**2 + (y - 0.5)**2 < 0.04 else 1], room, 0.2, boundary="wall", frames=5)
>>> abs(u.total(0.2)[0] - u.total(0)[0]) < 1e-9             # no gas gets lost
True

Finite differences
------------------

The oldest method puts numbers on a grid and replaces derivatives by differences. It is simple, but a bad choice of steps makes it explode. A `DifferenceScheme` knows which steps are good:

>>> scheme = DifferenceScheme.heat(0.6)
>>> scheme
<scheme new[j] = 0.6*old[j-1] - 0.2*old[j] + 0.6*old[j+1]>
>>> scheme.is_stable(), scheme.growth(pi())
(False, -1.4)
>>> DifferenceScheme.stable_up_to(DifferenceScheme.heat)
0.5

And it says which equation it really solves. This one for u_t = -u_x also has a bit of u_xx, so it smears everything like heat:

>>> DifferenceScheme.advection(0.5, "upwind").effective(3)
[0, -0.5, 0.125, 0]

You can write your own scheme as factors on the old values, and on the new ones.

What to watch out for
---------------------

- All of this uses floats, and the error comes from the grid: 3 to 6 right digits are usual. For more on a rectangle, use `solve_pde`.
- ``u.error`` is an estimate and not a proof. It doesn't see an error in the shape itself, or in a condition that jumps along the edge.
- A coefficient that jumps, such as from one material to another, is best when the jump runs along edges of triangles.
- `FiniteElements.heat` and `FiniteElements.waves` control the error of the steps in time. That of the triangles stays, so compare with a finer mesh.
- The solution of a `ConservationLaw` is smeared over about two cells at a shock, and a bit more where two gases touch.
- In the plane, `ConservationLaw.solve` takes a while: 1000 triangles and 100 steps are about 3 seconds.

To watch a simulation run in the browser, see `FlowSimulation` and `HeatSimulation` on the page about :doc:`simulations <simulations>`.
