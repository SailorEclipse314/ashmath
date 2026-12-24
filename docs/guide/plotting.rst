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
     - data points
   * - ``p.field(F)``
     - arrows of a vector field
   * - ``p.slopes(f)``
     - the slopes y' = f(x, y)
   * - ``p.solution(f, start)``
     - a solution of a differential equation against t
   * - ``p.trajectory(f, start)``
     - the path of a system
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

In the page
-----------

Drag to move a 2D plot or to turn a 3D one, and scroll to zoom. The page also has the settings, and
a button that saves a PNG. "Copy as code" gives the Python for what you changed there.

The :doc:`gallery <../gallery>` has more pictures, with the code for each.
