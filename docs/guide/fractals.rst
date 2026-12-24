Fractals
========

.. currentmodule:: ashmath

Take a number z, square it, add c, and do that again and again. For some numbers z stays close to 0
forever, and for others it gets larger and larger. The edge between the two is a fractal: however far you
zoom in, there is more to see. Other fractals are shapes made of smaller copies of themselves. A `Plot` shows these in
2D:

.. list-table::
   :widths: 35 65

   * - ``p.mandelbrot()``
     - each place is a number c, and z starts at 0
   * - ``p.julia(c)``
     - c is the same everywhere, and each place is the first z
   * - ``p.burning_ship()``
     - like the Mandelbrot set, but the signs of both parts of z are dropped before each step
   * - ``p.newton(f)``
     - which root of f Newton's method finds from each place
   * - ``p.fractal(step)``
     - your own formula
   * - ``p.copies([f, g])``
     - a shape made of smaller copies of itself, such as a fern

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

Newton's method
---------------

Newton's method looks for a root of f: z becomes z - f(z)/f'(z) again and again. Which root it finds
depends on where it starts, and the places between two roots are a fractal:

.. code-block:: python

   p = Plot()
   m = p.newton(lambda z: z**3 - 1)
   p.show()

.. image:: ../_static/gallery/newton.png
   :alt: Three colored areas, and between them chains of smaller areas in the same colors

Each root has a color, which is darker where it takes more steps. The label at the mouse has the root and the
steps, and ``m.orbit(z)`` draws the way from z to its root. Black places never settle.

``relax`` makes the steps longer or shorter: z - relax*f(z)/f'(z). It can be a slider, or a pair for a complex number.
ashmath works out f' by itself. If it can't, give it as ``derivative=``.

Your own fractals
-----------------

``p.fractal`` takes the step as a function. With z and c, each place is a number c, as in the Mandelbrot set. With z
alone, each place is the first z, as in a Julia set:

.. code-block:: python

   p = Plot()
   p.fractal(lambda z, c: conjugate(z)**2 + c)
   p.show()

   p = Plot(x=(-5, 5), y=(-3, 3))
   a = p.slider("a", 0.3, low=0, high=1)
   p.fractal(lambda z: (1 + a*I)*sin(z), stop=lambda z: abs(imag(z)) > 50, colors="ice")
   p.show()

.. list-table::
   :widths: 25 75

   * - ``start``
     - the first z, if there is a c: a number, or a function of c such as ``lambda c: c/2``. Usually 0
   * - ``stop``
     - when z has left. Usually when abs(z) is above 100
   * - ``settle``
     - ``True`` if z should come to rest instead, as in Newton's method. With z alone, each number where
       it does so has a color. With c too, the colors are for the number of steps
   * - ``tolerance``
     - how short a step is when z has come to rest

Very far in
-----------

Ordinary floats have about 16 digits, and so a picture of them gets blocky after zooming in to about 11 digits. The
Mandelbrot set and Julia sets with a whole ``power`` go on after that, down to views of about 1e-290. ashmath
then works out the path of one place with as many digits as it takes, and that of every other place as a small
difference from it. Give the numbers as text to start there, so that no digits are lost:

.. code-block:: python

   p = Plot(x=("-0.74364388703715870475219150612477", "-0.74364388703715870475219150610477"),
            y=("0.13182590420531197049313205637514", "0.13182590420531197049313205639514"))
   p.mandelbrot(colors="ice")
   p.show()

.. image:: ../_static/gallery/deep_mandelbrot.png
   :alt: A blue disk with a white ring, and around it more of these on a dark red background

Some places need tens of thousands of steps, and then a picture takes a few seconds. ashmath tries a few places
first to see how many steps to take. If a view is black that shouldn't be, give a larger ``max_steps``.

The c of a Julia set has all its digits there if it's exact, as in ``p.julia((Num("-0.8"), Num("0.156")))``.

Shapes made of smaller copies
-----------------------------

Another kind of fractal is made of smaller copies of itself. Each function in ``p.copies`` says where one of the
copies goes. This triangle is three triangles that are half as large, and each of those is three again:

.. code-block:: python

   p = Plot()
   p.copies([lambda x, y: [x/2, y/2],
             lambda x, y: [x/2 + 1/2, y/2],
             lambda x, y: [x/2 + 1/4, y/2 + 1/2]])
   p.show()

A function of one variable gets a complex number, which is handy for turning: ``(1 + I)*z/2`` turns z by 45
degrees and makes it smaller.

.. code-block:: python

   p = Plot()
   p.copies([lambda z: (1 + I)*z/2, lambda z: 1 - (1 - I)*z/2], colors="copies")
   p.show()

.. image:: ../_static/gallery/dragon.png
   :alt: A dragon curve with one half in orange and the other in blue

The functions must bring places closer to each other, at least most of the time. They can be curved, and they can use
sliders and points to drag. The label at the mouse says which copy a place is in.

.. list-table::
   :widths: 25 75

   * - ``weights``
     - the picture is made of dots that go through the functions in a random order, and this says how often
       each function is used, such as ``[1, 85, 7, 7]``. If you don't say, the dots are about evenly apart
   * - ``colors``
     - ``"copies"`` for a color for each copy, or a color map of other plots for how many dots there are. Or give one
       ``color``
   * - ``points``
     - how many dots. Usually that's about 5 for each pixel. When you zoom in, all of them go where you look

Colors of the steps
-------------------

These are for all but ``p.copies``:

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

In ``p.newton``, and in ``p.fractal`` where places have the color of the number that they go to, ``coloring`` is
``"smooth"`` or ``"bands"``, ``colors`` can also be ``"roots"``, and a lower ``cycle`` makes the colors darker.

They can also be changed in the page. A function gives your own colors, from the number of steps and the
last z:

.. code-block:: python

   p.mandelbrot(coloring=lambda n, z: [n/50, abs(z)/9, 0.5])          # red, green and blue

What to watch out for
---------------------

- Black means that z didn't leave within ``max_steps``. Close to the edge it may still do so later. If you
  don't give a number, ashmath takes about 200, and more the further you zoom in. The label at the mouse says how many.
- Only the Mandelbrot set and Julia sets with a whole power can be zoomed in further than about 11 digits. The other
  fractals, and the paths of ``.orbit()``, aren't shown there.
- ``"distance"`` is an estimate, which is best close to the set. For your own formulas it's a rougher one, that
  comes from the picture.
- A formula with an if, or with a function that C++ doesn't have, such as ``lambertw``, runs in Python. That is much
  slower, so the picture is coarser, and it takes 50 steps if you don't say.
- In ``p.copies`` few dots are in faint places, so thin parts can have gaps. More ``points`` fill them.
- They need the C++ core, as all plots do.
