Fractals
========

.. currentmodule:: ashmath

Take a number z, square it, add c, and do that again and again. For some numbers z stays close to 0
forever, and for others it gets larger and larger. The edge between the two is a fractal: however far you
zoom in, there is more to see. A `Plot` shows these in 2D:

.. list-table::
   :widths: 35 65

   * - ``p.mandelbrot()``
     - each place is a number c, and z starts at 0
   * - ``p.julia(c)``
     - c is the same everywhere, and each place is the first z
   * - ``p.burning_ship()``
     - like the Mandelbrot set, but the signs of both parts of z are dropped before each step

.. code-block:: python

   p = Plot(title="The Mandelbrot set")
   p.mandelbrot()
   p.show()

The set itself is black. The other colors say how many steps it takes until z has left, which means that
it's further than 2 from 0 (and than c), so that it can't come back. The label at the mouse has the number of
steps for that place. Scroll to zoom in, and the picture is worked out again for what you see.

To start further in, give the part that you want to see to `Plot`:

.. code-block:: python

   p = Plot(x=(-1.81, -1.69), y=(-0.01, 0.08))
   p.burning_ship(colors="ember")
   p.show()

.. image:: ../_static/gallery/burning_ship.png
   :alt: A ship with tall burning masts

One Julia set for each c
------------------------

Each place in the Mandelbrot set has its own Julia set. Drag c over the one, and the other follows:

.. code-block:: python

   p = Plot(title="Drag c")
   m = p.mandelbrot()
   c = p.point("c", (-0.8, 0.156))
   m.orbit(c)

   q = p.beside(title="Its Julia set")
   q.julia(c)
   p.show()

When c is inside the Mandelbrot set, its Julia set is in one piece. Outside, it falls apart into dust.

``m.orbit(c)`` draws the path of z for that c. Inside the set the path comes closer to a point or goes around
a few of them, and outside it leaves. In a Julia set, ``.orbit(z)`` takes the first z.

.. image:: ../_static/gallery/mandelbrot.png
   :alt: The Mandelbrot set in black, with a bright edge and a path of white lines inside it

``c`` can also be a number such as ``-0.8 + 0.156*I``, or a pair with sliders, like ``p.julia((a, 0.1))``.

Other powers, and the Burning Ship
----------------------------------

``power=3`` uses z**3 + c, and so on. It doesn't have to be a whole number, and it can be a slider:

.. code-block:: python

   p = Plot(x=(-1.6, 1.6), y=(-1.4, 1.4))
   n = p.slider("n", 2, low=2, high=6)
   p.mandelbrot(power=n)
   p.show()

``start`` is the first z of a Mandelbrot set, which is 0 if you don't say.

In the Burning Ship, z = x + i*y becomes (\|x\| - i*\|y\|)**2 + c. Most texts have a plus there, and draw y
downward. With y upward that would show the ship upside down, so ashmath uses the minus. ``upright=False``
gives the formula with the plus. ``p.burning_ship(c=...)`` shows its Julia sets.

Colors
------

.. list-table::
   :widths: 25 75

   * - ``coloring``
     - ``"smooth"`` for the number of steps without edges, ``"bands"`` with them, ``"distance"`` with a dark
       line around the set, so that its thin parts show, or ``"trap"`` for how close z came to 0 (or with
       ``trap="cross"`` to the axes, and with ``trap="circle"`` to the circle with radius 1)
   * - ``colors``
     - ``"fire"``, ``"ice"``, ``"ember"`` or ``"rainbow"``, which can go around again and again, or one of
       the color maps of other plots, which go there and back
   * - ``cycle``, ``shift``
     - after how many steps the colors begin again, and where they begin, from 0 to 1. Each time around takes
       more steps than the one before, because the numbers of steps grow fast close to the set
   * - ``inside``
     - the color of the set, or None to see through it
   * - ``max_steps``
     - how many steps to try before a place counts as inside

They can also be changed in the page. A function gives your own colors, from the number of steps and the
last z:

.. code-block:: python

   p.mandelbrot(coloring=lambda n, z: [n/50, abs(z)/9, 0.5])          # red, green and blue

What to watch out for
---------------------

- Black means that z didn't leave within ``max_steps``. Close to the edge it may still do so later. If you
  don't give a number, ashmath takes about 200, and more the further you zoom in. The label at the mouse says how many.
- The numbers are ordinary floats with 16 digits, so you can zoom in to about 11 digits.
- ``"distance"`` is an estimate, which is best close to the set.
- They need the C++ core, as all plots do.
