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
   * - ``p.mandelbrot()``
     - the Mandelbrot set. ``p.julia(c)``, ``p.burning_ship()``, ``p.newton(f)``,
       ``p.fractal(step)`` and ``p.copies([f, g])`` are :doc:`fractals <fractals>` too
   * - ``p.key_points(f, g)``
     - marks for roots, highest and lowest points, and where the graphs cross
   * - ``p.region(lambda x, y: x < y)``
     - where an inequality holds, or a solid shape in 3D
   * - ``p.point("A", (1, 2))``
     - a point that you can drag, for use in functions
   * - ``p.draw(Circle((0, 0), 1))``
     - an object of :doc:`geometry <geometry>`: a line, triangle, conic, sphere, hyperbolic tiling and so on
   * - ``p.tape(machine, "1011")``
     - the tape of a :doc:`Turing machine <computability>`, step by step
   * - ``p.tangent(f, 1)``
     - the tangent line there, or in 3D the plane
   * - ``p.taylor(f, 0, degree=5)``
     - a Taylor polynomial
   * - ``p.riemann(f, x=(0, 1), n=10)``
     - the bars of a Riemann sum, or boxes in 3D
   * - ``p.resting_points(F)``
     - where a system stands still, and whether that is stable
   * - ``p.flow(F)``
     - lines along a vector field that fill the plot
   * - ``p.section(F, start, z=27)``
     - a slice through an attractor
   * - ``p.bifurcation(f, r=(2.5, 4))``
     - where x ends up when it becomes f(r, x) again and again
   * - ``p.text("words", 1, 2)``
     - words at a place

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

Play moves a slider by itself, in 8 seconds from ``low`` to ``high``. Below each slider the page has its speed, which is 1
at first and can be any number from 0, and what happens at the end. You can set both in your program too:

.. code-block:: python

   a = p.slider("a", 1, low=0, high=3, speed=2, end="loop")

================== ==============================================================
``end="back"``     it goes back to ``low``, then up again, and so on (the usual)
``end="loop"``     it starts again at ``low``. ``loop=True`` is the same
``end="stop"``     it stops at ``high``
``end="grow"``     it never stops, and the number gets larger and larger
================== ==============================================================

``p.input_box`` makes a number that you type into a box, without a slider. It can be any number, and Play makes it grow by
its speed each second:

.. code-block:: python

   n = p.input_box("n", 2)
   p.function(lambda x: cos(n*x))

The button "Box" in the page turns a slider into such a box, and "Slider" turns it back. ``p.sliders`` has all of them, so
``p.sliders["a"].speed = 3``, ``.end = "stop"`` and ``.box = True`` also change those that something else made.

Points that you can drag
------------------------

``p.point`` adds a point that you can move with the mouse. Its coordinates work in your functions like
sliders, so everything that uses them follows. With ``on=f`` the point stays on the graph of f:

.. code-block:: python

   p = Plot(x=(-6, 6), y=(-3, 3))
   A = p.point("A", 1, on=sin)
   p.function(sin)
   p.tangent(sin, A)
   p.taylor(sin, A, degree=4, dash="dashed")

   B = p.point("B", (3, -2))
   p.region(lambda x, y: (x - B.x)**2 + (y - B.y)**2 < 1)
   p.show()

In your program, ``B.value`` has the coordinates, and ``B.value = 0, 1`` moves the point.

Shapes
------

``p.draw`` draws the objects of :doc:`Euclidean, affine, projective, non-Euclidean and metric geometry <geometry>`.
Give it the objects themselves, or a function of points and sliders. The names of its inputs say which ones:

.. code-block:: python

   p = Plot()
   p.point("A", (0, 0)), p.point("B", (4, 0)), p.point("C", (1, 3))
   p.draw(lambda A, B, C: Triangle(A, B, C))
   p.draw(lambda A, B, C: Triangle(A, B, C).incircle(), color="red")
   p.draw(Circle((0, 0), 5), dash="dashed")
   p.show()

Here A is the whole point, a `Vector`. When there is nothing to draw, for example because the three points are
on one line, the shape is gone until there is again.

Inequalities
------------

``p.region`` shades the part of the plot where a condition holds. Join several with ``&`` (and), ``|``
(or) and ``~`` (not), and put each one in parentheses. The edge is dashed if it doesn't belong to the region:

.. code-block:: python

   p = Plot(x=(-4, 4), y=(-2, 6))
   p.region(lambda x, y: (y >= x**2) & (y < x + 2))
   p.show()

In 3D this makes a solid shape.

Axes
----

The plot chooses the ranges, unless you give them. ``p.scale(y=log)`` shows log(y) along the axis,
so that exponential growth becomes a straight line:

.. code-block:: python

   p = Plot(x=(-5, 5), y=(-3, 3), x_label="time", grid=False)
   p.scale(y=log)
   p.function(exp)
   p.show()

The numbers along the axis are then those of log(y), so 100 is where it says 2. With
``true_numbers=True`` it says 100 there. ``x_ticks="pi"`` counts in multiples of π.

``p.cut(z=1)`` takes away what is above z = 1 in a 3D plot, so that you can look inside, and
``p.view(angle="z")`` looks along an axis. The page has sliders and buttons for both.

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

Systems in the long run
-----------------------

These show what a system of differential equations does without solving it for one start. Resting
points are filled if they are stable, which means that what starts close to them comes closer. The label at
the mouse says which kind each one is:

.. code-block:: python

   pendulum = lambda x, y: [y, -sin(x) - y/5]
   p = Plot(x=(-7, 7), y=(-4, 4), x_ticks="pi")
   p.flow(pendulum)
   p.resting_points(pendulum)
   p.show()

``p.section`` marks where a path in space goes through a plane, and ``p.bifurcation`` shows how steps
like x → r x (1 - x) go from order to chaos.

Plots beside each other
-----------------------

``p.beside()`` makes another plot in the same window. It has the same sliders and points, so both
change together:

.. code-block:: python

   p = Plot(dimensions=3)
   r = p.slider("r", 28, low=0, high=60)
   lorenz = lambda x, y, z: [10*(y - x), x*(r - z) - y, x*y - 8*z/3]
   p.trajectory(lorenz, (1, 1, 1), width=1)
   q = p.beside()
   q.section(lorenz, (1, 1, 1), z=27)
   p.show()

Key points
----------

``p.key_points`` looks for the roots, the highest and lowest points, and the crossings in the part that
you see. In 2D it uses `proven_roots`: a filled mark is proven to be there, and the legend says "all
proven" if it's also sure that none is missing. A hollow mark is only as good as ordinary floats, for
example where a graph touches 0 without crossing it.

.. code-block:: python

   p = Plot()
   a = p.slider("a", 1, low=0, high=3)
   marks = p.key_points(p.function(lambda x: sin(a*x)), p.function(lambda x: x/3))
   p.show()

After that, ``marks.found`` has the points. In 3D the marks are peaks, pits and saddles, and nothing is
proven.

Zooming far in
--------------

A 2D plot can be zoomed further in than ordinary floats can go, down to about 1e-40 and beyond. From about 11
digits on, the points are worked out with `Num`, and the numbers on the axes show the difference from
the one in the middle. To start there, give the ranges as text or `Num`:

.. code-block:: python

   Num.precision = 50
   r, w = find_root(lambda x: cos(x) - x, 0.7), Num("1e-30")
   p = Plot(x=(r - w, r + w), y=(r - w, r + w))
   p.function(cos)
   p.function(lambda x: x)
   p.show()

This works for functions, equations, heat maps, domain coloring, and the Mandelbrot set and Julia sets with a whole
power. The page
says which of the other things it leaves out.

Code that runs in the page
--------------------------

The page has a box for Python code. It knows what your program made, all of ashmath, the sliders by
their names, and the plot as ``p``. Ctrl+Enter runs it. ``p.settings(code_box=False)`` takes it out.

Your program can also run a function when something happens in the page: a click, a slider that
moves, or each new frame:

.. code-block:: python

   p = Plot(x=(-3, 3), y=(-2, 2))
   a = p.slider("a", 0, low=-1, high=1)
   p.function(lambda x: a*sin(3*x))

   @p.on("frame")
   def swing(seconds):
       a.value = cos(2*seconds)

   @p.on("click")
   def mark(x, y):
       p.points([x], [y])

   p.show()

The time in a "frame" doesn't count pauses. A function for "restart" gives the page the button "Start again" and runs when somebody clicks
it. :doc:`Simulations <simulations>` have all of this ready: planets, pendulums, springs, balls, and your own rules.

Saving
------

The page saves a PNG, an SVG in 2D, and a video: a GIF or a WebM where a slider goes from low to high,
or where a 3D plot turns around. It also saves these two, and so does your program:

.. code-block:: python

   p.save("waves.py")         # a program that makes this plot again
   p.save("waves.html")       # the plot in one file, to send to someone
   p = Plot.open("waves.py")

The .html file works without Python. It can be moved, turned and zoomed, and its sliders have
20 places each, or as many as ``steps`` says. A number from ``input_box`` without ends stays as it is, and nothing can grow
beyond its slider. Points can't be dragged in it. The .py file has all plots
beside each other, and the .html file only the one that you save. It has only the part of the plot around what you saw.

In the page
-----------

Drag to move a 2D plot or to turn a 3D one, and scroll to zoom. The label at the mouse has the values
there. With the setting "Clicks add points", or ``p.settings(click_points=True)``, a click on a curve or a surface leaves a point
there with its values, and another click takes it away. Ctrl+Z undoes what you changed in the page, and Ctrl+Shift+Z does it
again. The page also has the settings, and "Copy changes as code" gives the Python for what you changed there.

The :doc:`gallery <../gallery>` has more pictures, with the code for each.
