Gallery
=======

.. currentmodule:: ashmath

Pictures that :py:obj:`Plot` made, each with all of its code. When you run it, the picture opens in
your browser, where you can move it and use the sliders. Start each one with
``from ashmath import *``.

Functions
---------

.. image:: _static/gallery/taylor.png
   :alt: The sine curve, and four Taylor polynomials that follow it further and further

A Taylor polynomial follows its function further with each term:

.. code-block:: python

   p = Plot(title="Taylor polynomials of sin(x)", x=(-10, 10), y=(-3, 3))
   p.function(sin, width=4, label="sin(x)")
   for n in (1, 3, 7, 13):
       p.function(taylor(sin, 0, n), dash="dashed", label=f"degree {n}")
   p.show()

.. image:: _static/gallery/square_wave.png
   :alt: Three Fourier series that come closer to a square wave

A square wave made of the waves up to n = 1, 5 and 25. The bumps next to the jumps never go away:

.. code-block:: python

   p = Plot(title="A square wave from Fourier series", x=(-5, 5), y=(-1.6, 1.6))
   for n in (1, 5, 25):
       wave = fourier_series(lambda x: 1 if x > 0 else -1, terms=n)
       p.function(wave.formula(), label=f"up to n = {n}")
   p.show()

.. image:: _static/gallery/primes.png
   :alt: The number of primes up to x, with the logarithmic integral just above it

How many primes there are up to x, and two estimates:

.. code-block:: python

   p = Plot(title="Counting primes", x=(2, 200), y=(0, 52))
   p.function(primepi, label="primes up to x")
   p.function(li, dash="dashed", label="li(x)")
   p.function(lambda x: x/ln(x), dash="dotted", label="x / ln(x)")
   p.show()

.. image:: _static/gallery/fit.png
   :alt: Six points and a curve of exponential growth close to them

Data and the curve that fits it:

.. code-block:: python

   xs, ys = [0, 1, 2, 3, 4, 5], [2.1, 2.9, 4.6, 6.4, 10.2, 15.1]
   fit = curve_fit(lambda x, a, b: a*exp(b*x), xs, ys, [1, 1])
   a, b = fit.parameters
   p = Plot(title="Exponential growth", x=(-0.5, 5.5), y=(0, 18))
   p.points(xs, ys, size=10, label="data")
   p.function(lambda x: a*exp(b*x), label="a exp(b x)")
   p.show()

Curves and equations
--------------------

.. image:: _static/gallery/lissajous.png
   :alt: A Lissajous curve on a dark background

The sliders m and n change how often it goes up and across:

.. code-block:: python

   p = Plot(title="Lissajous", theme="dark", equal=True)
   m = p.slider("m", 3, low=1, high=9, step=1)
   n = p.slider("n", 2, low=1, high=9, step=1)
   p.parametric(lambda t: [cos(m*t), sin(n*t)], width=3)
   p.show()

.. image:: _static/gallery/heatmap.png
   :alt: A heat map with contour lines and a white circle

A heat map, lines where the function has the same value, and an equation:

.. code-block:: python

   wave = lambda x, y: sin(x)*cos(y)
   p = Plot(title="sin(x) cos(y)", x=(-6, 6), y=(-4, 4), equal=True)
   p.heatmap(wave)
   p.contours(wave, levels=[-0.5, 0, 0.5], color="black", width=1)
   p.implicit(lambda x, y: x**2 + y**2, 9, color="white", width=4, label="a circle")
   p.show()

.. image:: _static/gallery/elliptic_curves.png
   :alt: Several elliptic curves, some in one piece and some in two

Elliptic curves ``y**2 = x**3 - 3*x + c``. At c = 2 the two pieces meet:

.. code-block:: python

   p = Plot(title="y^2 = x^3 - 3x + c", x=(-3, 4), y=(-5, 5))
   p.contours(lambda x, y: y**2 - x**3 + 3*x, levels=[-1, 0, 1, 2, 4])
   p.show()

Polar and other coordinates
---------------------------

.. image:: _static/gallery/polar.png
   :alt: A flower with eight petals and a heart-shaped curve on a round grid

Curves where the distance r depends on the angle. The slider n changes the petals:

.. code-block:: python

   p = Plot(title="Polar curves", x=(-3, 3), y=(-2.2, 2.2), equal=True)
   n = p.slider("n", 4, low=1, high=9, step=1)
   p.polar(lambda theta: 2*cos(n*theta), theta=(0, 2*pi()), width=3)
   p.polar(lambda theta: 1 - sin(theta), color="crimson", width=3)
   p.show()

.. image:: _static/gallery/polar_heat.png
   :alt: Red and blue patches arranged around the middle, with less color further out

A heat map in polar coordinates:

.. code-block:: python

   p = Plot(title="exp(-r/6) sin(r) cos(3 theta)", x=(-10, 10), y=(-6, 6), equal=True)
   p.heatmap(lambda r, theta: exp(-r/6)*sin(r)*cos(3*theta), coordinates="polar", colors="coolwarm")
   p.show()

.. image:: _static/gallery/bipolar.png
   :alt: Two families of circles around two points

The lines of a coordinate system, here bipolar coordinates:

.. code-block:: python

   p = Plot(title="Bipolar coordinates", x=(-3.4, 3.4), y=(-2.2, 2.2), equal=True)
   p.grid_lines("bipolar", lines=24)
   p.show()

.. image:: _static/gallery/spherical.png
   :alt: A ball with bumps all over it

A surface in spherical coordinates, where theta is the angle from the z axis:

.. code-block:: python

   p = Plot(dimensions=3, title="r = 1 + sin(5 phi) sin(theta)^5 / 3")
   m = p.slider("m", 5, low=0, high=12, step=1)
   p.spherical(lambda theta, phi: 1 + sin(m*phi)*sin(theta)**5/3)
   p.show()

Complex functions
-----------------

.. image:: _static/gallery/domain.png
   :alt: Colors that turn around zeros and poles, with a net of small squares

Each place z has a color for the angle of f(z). All colors meet at the zeros and at the poles:

.. code-block:: python

   p = Plot(title="Three zeros and two poles", x=(-3.5, 3.5), y=(-2.2, 2.2),
            equal=True)
   p.domain_coloring(lambda z: (z**2 - 1)*(z - 2 - I)**2/(z**2 + 2 + 2*I), coloring="tiles")
   p.show()

.. image:: _static/gallery/gamma.png
   :alt: The gamma function as a landscape with a row of towers

The size of the gamma function as the height, with a tower at each pole:

.. code-block:: python

   p = Plot(dimensions=3, title="gamma(z)", x=(-4, 4), y=(-3, 3), z=(0, 6))
   p.domain_coloring(gamma)
   p.show()

.. image:: _static/gallery/sphere.png
   :alt: A colored ball

All complex numbers on a ball, with 0 at the bottom and infinity at the top:

.. code-block:: python

   p = Plot(dimensions=3, title="z^3 - 1 on the Riemann sphere")
   p.domain_coloring(lambda z: z**3 - 1, surface="sphere")
   p.show()

.. image:: _static/gallery/square_map.png
   :alt: A square grid bent into parabolas

What ``z**2`` does to a square grid, and a complex curve:

.. code-block:: python

   p = Plot(title="z^2", x=(-7, 7), y=(-2, 9), equal=True)
   p.grid_lines(lambda z: z**2, x=(0, 2), y=(0, 2), label="a square grid after z^2")
   p.parametric(lambda t: exp(I*t) + exp(-3*I*t)/2, width=3)
   p.show()

Differential equations
----------------------

.. image:: _static/gallery/slopes.png
   :alt: A field of short lines with seven solutions running along them

A slope field, and solutions with different starts:

.. code-block:: python

   p = Plot(title="y' = x - y", x=(-2, 5), y=(-4, 5))
   p.slopes(lambda x, y: x - y)
   p.solution(lambda x, y: x - y, [(0, y) for y in range(-3, 4)], label="solutions")
   p.show()

.. image:: _static/gallery/rabbits.png
   :alt: Rabbits and foxes that go up and down in turn

Rabbits and foxes. The slider c says how fast foxes come and go:

.. code-block:: python

   p = Plot(title="Rabbits and foxes", x_label="time")
   c = p.slider("c", 1, low=0.2, high=3)
   hunt = lambda t, x, y: [x - x*y/2, c*(x*y/3 - y)]
   rabbits, foxes = p.solution(hunt, (0, 5, 1), t=(0, 30))
   rabbits.style(label="rabbits")
   foxes.style(label="foxes")
   p.show()

.. image:: _static/gallery/lorenz.png
   :alt: The two wings of the Lorenz attractor

The Lorenz attractor:

.. code-block:: python

   p = Plot(dimensions=3, title="The Lorenz attractor")
   s, r, b = p.slider("s", 10, 0, 30), p.slider("r", 28, 0, 60), p.slider("b", Num(8)/3, 0, 6)
   p.trajectory(lambda x, y, z: [s*(y - x), x*(r - z) - y, x*y - b*z], (1, 1, 1), width=1.5)
   p.show()

Surfaces
--------

.. image:: _static/gallery/waves.png
   :alt: A surface of hills and valleys, colored by height

A function of two variables, colored by its height:

.. code-block:: python

   p = Plot(dimensions=3, title="sin(x) cos(y)", x=(-6, 6), y=(-6, 6))
   h = p.slider("h", 1, low=0, high=3)
   p.function(lambda x, y: h*sin(x)*cos(y), colors="plasma")
   p.show()

.. image:: _static/gallery/torus.png
   :alt: A torus

A torus:

.. code-block:: python

   p = Plot(dimensions=3, title="A torus")
   r = p.slider("r", 1, low=0.1, high=3)
   p.parametric(lambda u, v: [(3 + r*cos(v))*cos(u), (3 + r*cos(v))*sin(u), r*sin(v)])
   p.show()

.. image:: _static/gallery/hyperboloids.png
   :alt: Three hyperboloids inside each other

Surfaces where ``x**2 + y**2 - z**2`` has the values -2, 1 and 6:

.. code-block:: python

   p = Plot(dimensions=3, title="x^2 + y^2 - z^2")
   p.contours(lambda x, y, z: x**2 + y**2 - z**2, levels=[-2, 1, 6])
   p.show()
