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

In the page
-----------

Drag to move a 2D plot or to turn a 3D one, and scroll to zoom. The page also has the settings, and
a button that saves a PNG. "Copy as code" gives the Python for what you changed there.

The :doc:`gallery <../gallery>` has more pictures, with the code for each.
