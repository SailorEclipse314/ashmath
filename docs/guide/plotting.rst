Plotting
========

.. currentmodule:: ashmath

A `Plot` opens a page in your browser. It needs the C++ core.

.. code-block:: python

   p = Plot(title="Waves")
   p.function(sin)
   p.function(lambda x: sin(x)/x, color="red", dash="dashed")
   p.show()

Your program waits until you close the page. With ``p.show(wait=False)`` it goes on.

What you can add
----------------

.. list-table::
   :widths: 35 65

   * - ``p.function(f)``
     - y = f(x), or the surface z = f(x, y) in 3D
   * - ``p.parametric(f)``
     - a curve [x(t), y(t)], or in 3D also a surface with u and v
   * - ``p.implicit(f, 1)``
     - where f is 1
   * - ``p.contours(f)``
     - lines where f has the same value, or surfaces in 3D
   * - ``p.heatmap(f)``
     - colors for the values of f, or for rows of data
   * - ``p.points(xs, ys)``
     - data points, also with error bars
   * - ``p.fit(xs, ys, 1)``
     - the line, or another curve or surface, that fits points best
   * - ``p.histogram(data)``
     - how many numbers are in each interval, in 3D for two variables
   * - ``p.bars(names, heights)``
     - bars. ``p.box(data)`` makes a box plot
   * - ``p.distribution("normal")``
     - a probability distribution
   * - ``p.area(f, x=(0, 1))``
     - the area under a curve with its integral, or the volume in 3D
   * - ``p.field(F)``
     - arrows of a vector field
   * - ``p.slopes(f)``
     - the slopes y' = f(x, y)
   * - ``p.solution(f, start)``
     - a solution of a differential equation against t
   * - ``p.trajectory(f, start)``
     - the path of a system
   * - ``p.pde(F, domain, ...)``
     - the solution of a partial differential equation, which moves
   * - ``p.polar(f)``
     - r = f(theta), or in 3D the surface z = f(r, theta)
   * - ``p.cylindrical(f)``, ``p.spherical(f)``
     - surfaces r = f(theta, z) and r = f(theta, phi) in 3D
   * - ``p.in_coordinates(c, f)``
     - a graph in other coordinates, also your own
   * - ``p.grid_lines(c)``
     - the lines of a coordinate system
   * - ``p.domain_coloring(f)``
     - a complex function in colors

Each of them returns what it added, so that you can change it later with ``.style(...)`` or take it
out with ``p.remove(...)``.

Sliders
-------

A slider is a number that you can use in any function. When you move it in the page, everything that
uses it is worked out again, also solutions of differential equations:

.. code-block:: python

   p = Plot(dimensions=3)
   a = p.slider("a", 1, low=0, high=3)
   p.function(lambda x, y: sin(a*x) * cos(y), colors="plasma")
   p.show()

Axes
----

The plot chooses the ranges, unless you give them. ``p.scale(y=log)`` shows log(y) along the axis,
so that exponential growth becomes a straight line:

.. code-block:: python

   p = Plot(x=(-5, 5), y=(-3, 3), x_label="time", grid=False)
   p.scale(y=log)
   p.function(exp)
   p.show()

Other coordinates
-----------------

``coordinates="polar"`` also works for ``implicit``, ``contours``, ``heatmap``, ``field``,
``parametric`` and ``points``, and so do the other systems that `Coordinates` lists:

.. code-block:: python

   p = Plot()
   p.implicit(lambda r, theta: r**2, lambda r, theta: 4*cos(2*theta), coordinates="polar")
   p.field(lambda r, theta: [0, 1/r], coordinates="polar")      # nothing outward, 1/r around
   p.show()

In 3D there are "cylindrical", "spherical" and others. In "spherical", theta is the angle from the z
axis. If you know it the other way around, use "spherical-math", or ``p.spherical(f, swap=True)``.
For a system of your own, give a function, or a `Coordinates` with the way back too:

.. code-block:: python

   skew = Coordinates(lambda u, v: [u + v/2, v], find=lambda x, y: [x - y/2, y])
   p = Plot()
   p.grid_lines(skew)
   p.heatmap(lambda u, v: sin(u)*sin(v), coordinates=skew)
   p.show()

Complex functions
-----------------

``p.domain_coloring(f)`` gives each place z = x + i*y a color for the angle of f(z): red for positive
numbers, cyan for negative ones. ``coloring`` chooses what else to show: "phase" (nothing more),
"rings", "tiles", "lines", "checkerboard", "brightness", or a function of your own that gives
[red, green, blue].

.. code-block:: python

   p = Plot(dimensions=3)
   p.domain_coloring(zeta, x=(-10, 10), y=(-10, 10), surface="log", coloring="tiles")
   p.show()

In 3D, ``surface`` is what the height shows: "size", "log", "real", "imag" or "flat". Or "sphere", for
all complex numbers on a ball. A function t -> complex number in ``p.parametric`` is a complex curve,
and ``p.grid_lines(lambda z: z**2)`` shows what a complex function does to a square grid.

Statistics
----------

A histogram with ``density=True`` has the area 1, so a distribution fits on top. ``area`` shades a
part of it, and the legend says how likely that is:

.. code-block:: python

   data = normal_sample(500, 100, 15)
   p = Plot()
   p.histogram(data, density=True)
   p.distribution("normal", mean(data), standard_deviation(data), area=(85, 115))
   p.show()

The parameters can be sliders. Distributions for counts, "binomial" and "poisson", are bars, and
``show="cumulative"`` shows the chance of being at most x. In 3D there are two variables: a pair such
as ``p.distribution("normal", (0, 1), (1, 2), correlation=0.7)`` has the parameters for x and for y.

``p.fit`` takes the degree of a polynomial, or a function with parameters as in `curve_fit`:

.. code-block:: python

   xs, ys = [0, 1, 2, 3, 4], [2.1, 2.8, 5.2, 6.9, 11.5]
   p = Plot()
   p.points(xs, ys, error=0.5)
   p.fit(xs, ys, 1, dash="dashed")
   p.fit(xs, ys, lambda x, a, b: a*exp(b*x), start=[1, 1])
   p.show()

Partial differential equations
------------------------------

``p.pde`` takes the equation, the domain, the sides and the start in the same way as `solve_pde`:

.. code-block:: python

   p = Plot()
   k = p.slider("k", 1, low=0.1, high=3)
   p.pde(lambda t, x, u, D: k*D("x", "x"), (0, 1), {"all": 0}, lambda x: sin(pi()*x), t=(0, 0.3))
   p.show()

This is a heat map with x across and the time t up. ``show="curve"`` makes it a curve that moves, and
in 3D it's a surface. With x and y, the plot shows one moment as a heat map or in 3D as a surface. What
moves has a slider t, and its Play button plays it.

The plot solves the equation in ordinary floats, on a grid, so it's right to about 3 digits. For values
with checked digits, use `solve_pde`. What that returns can go into ``p.pde`` too.

In the page
-----------

Drag to move a 2D plot or to turn a 3D one, and scroll to zoom. The page also has the settings, and
a button that saves a PNG. "Copy as code" gives the Python for what you changed there.

The :doc:`gallery <../gallery>` has more pictures, with the code for each.
