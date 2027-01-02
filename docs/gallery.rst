Gallery
=======

.. currentmodule:: ashmath

Pictures that :py:obj:`Plot` made, each with all of its code. When you run it, the picture opens in
your browser, where you can move it and use the sliders. Start each one with
``from ashmath import *``.

Simulations
-----------

These move when you run them. :doc:`The guide <guide/simulations>` shows what else they can do.

.. image:: _static/gallery/colliding_galaxies.png
   :alt: Two clouds of stars, one orange and one blue, that pull each other out of shape

Two galaxies that run into each other:

.. code-block:: python

   GravitySimulation.colliding_galaxies(6000).run(5).show()

.. image:: _static/gallery/inner_planets.png
   :alt: The sun with four planets and the lines along which they moved

The sun and its four closest planets, half a year after January 1, 2026:

.. code-block:: python

   s = GravitySimulation.solar_system("2026-01-01", ["sun", "mercury", "venus", "earth", "mars"])
   s.run("180 days").show()

.. image:: _static/gallery/butterfly.png
   :alt: A hundred double pendulums, spread out in a pattern of colors

A hundred double pendulums that started almost the same way:

.. code-block:: python

   PendulumSimulation([120, 130], copies=100, apart=0.01).run(5).show()

.. image:: _static/gallery/pile.png
   :alt: Balls of different sizes in a box

Balls that fall into a box. Take one with the mouse and throw it:

.. code-block:: python

   CollisionSimulation.pile().run(1).show()

.. image:: _static/gallery/hot_plate.png
   :alt: A plate where hot spots have spread out into soft clouds of color

Heat that spreads through a copper plate with hot spots. Touch it with the mouse to heat it:

.. code-block:: python

   HeatSimulation.spots().run("20 s").show()

.. image:: _static/gallery/heat_sink.png
   :alt: Outlines of a block with seven fins, warm at the bottom and cooler further up

A hot chip under a block of aluminum with fins:

.. code-block:: python

   HeatSimulation.heat_sink().run("60 s").show()

.. image:: _static/gallery/mixing.png
   :alt: Orange and blue balls that begin to mix in the middle of a box

Two gases that mix. Nothing pushes them to do that:

.. code-block:: python

   GasSimulation.mixing().run(1).show()

.. image:: _static/gallery/brownian.png
   :alt: A big ball among many small ones, with the path that it took

Small balls push a big one around:

.. code-block:: python

   GasSimulation.brownian().run(30).show()

.. image:: _static/gallery/wake.png
   :alt: Red and blue whirls that leave a cylinder in turns

Wind around a cylinder. Blue whirls turn to the right, and red ones to the left:

.. code-block:: python

   FlowSimulation.wind_tunnel().run(14).show()

.. image:: _static/gallery/rising_smoke.png
   :alt: A thin column of smoke that spreads under a ceiling and curls down on both sides

Smoke that rises in a closed room. Push it with the mouse:

.. code-block:: python

   FlowSimulation.rising_smoke().run(6).show()

.. image:: _static/gallery/convection.png
   :alt: Warm streams that rise from the floor, between rolls of a liquid

A liquid that is heated from below:

.. code-block:: python

   FlowSimulation.convection().run(25).show()

.. image:: _static/gallery/broken_dam.png
   :alt: Water that runs through a gap between two walls and spreads out behind them

A dam breaks:

.. code-block:: python

   WaterSimulation.dam_break().run(1.5).show()

.. image:: _static/gallery/splash.png
   :alt: Many blue drops that run through a box as a wave

Water made of drops, that runs from wall to wall:

.. code-block:: python

   SplashSimulation.dam_break(spacing=0.03).run(0.9).show()

.. image:: _static/gallery/light_lens.png
   :alt: Straight waves of light that a lens turns into round ones, which meet in a point

Waves of light that go through a lens. Draw more glass with the mouse:

.. code-block:: python

   LightSimulation.lens().run("60 fs").show()

.. image:: _static/gallery/two_slits.png
   :alt: Bright and dark stripes that spread out behind a wall with two slits

How bright it is behind two slits:

.. code-block:: python

   LightSimulation.double_slit(show="brightness").run("90 fs").show()

.. image:: _static/gallery/aurora.png
   :alt: Paths in space that wind around the field lines of a planet, from pole to pole

Charged particles that a planet's magnetic field catches:

.. code-block:: python

   ChargeSimulation.aurora().run(12).show()

.. image:: _static/gallery/compasses.png
   :alt: Rows of compasses next to a big magnet

Compasses around a magnet. Drag it, and they follow:

.. code-block:: python

   MagnetSimulation.compasses().run(4).show()

.. image:: _static/gallery/lamps.png
   :alt: A battery with three branches of lamps and switches, where dots show the current

Lamps in a row share the voltage, and those side by side don't. Click on the switches:

.. code-block:: python

   CircuitSimulation.lamps().run(1).show()

.. image:: _static/gallery/blinker.png
   :alt: A circuit of two transistors, two capacitors and two lights, one of which is on

Two transistors that turn each other off, so that the lights blink:

.. code-block:: python

   c = CircuitSimulation.blinker()
   c.run(4).show()

.. image:: _static/gallery/crack.png
   :alt: A plate where a crack grows from the end of a cut, with the highest stress at its tip

A plate with a cut, which is pulled up and down. The stress is highest where the cut ends, so a crack grows from there:

.. code-block:: python

   SolidSimulation.crack().run(0.82).show(play=False)

.. image:: _static/gallery/tablecloth.png
   :alt: A square cloth with folds that lies over a ball

A cloth that fell over a ball:

.. code-block:: python

   ClothSimulation.tablecloth().run(2).show()

.. image:: _static/gallery/freezing.png
   :alt: Many round atoms in patches of different colors, one for each crystal

Atoms of a liquid that was cooled down. Each color is a crystal that is turned in its own way:

.. code-block:: python

   AtomSimulation.freezing().run(150).show()

.. image:: _static/gallery/jelly.png
   :alt: A block of small balls and springs that leans while it bounces

A block made of springs that falls on the floor:

.. code-block:: python

   SpringSimulation.jelly().run(0.3).show()

.. image:: _static/gallery/black_hole.png
   :alt: A black disk with a bright ring of gas that is bent over and under it

A black hole with glowing gas around it. Its gravity bends the light, so that you see the back of the disk above it:

.. code-block:: python

   AccretionDiskSimulation().run(50).show()

.. image:: _static/gallery/light_rays.png
   :alt: Lines of light that bend around a black disk, and some that end in it

Light that comes from the right. Some of it falls into a black hole:

.. code-block:: python

   BlackHoleSimulation.light_rays().run(32).show()

.. image:: _static/gallery/train.png
   :alt: A train with two circles of light, and a diagram with places and times

Lightning hits both ends of a train at the same time. For someone in the train, it hits the front first:

.. code-block:: python

   RelativitySimulation.train().run(3).show()

.. image:: _static/gallery/electron_slits.png
   :alt: A wave behind a wall with two slits, bright in stripes

One electron that goes through two slits at once:

.. code-block:: python

   QuantumSimulation.double_slit().run("10 fs").show()

.. image:: _static/gallery/atom.png
   :alt: A bright spot of a wave beside the middle of a round one

An electron in two levels of an atom at the same time. The bright spot goes around:

.. code-block:: python

   QuantumSimulation.atom().run("0.4 fs").show()

.. image:: _static/gallery/custom.png
   :alt: A pendulum with the trail of its swing

Your own equations, with units, sliders, and a switch for what slows it down:

.. code-block:: python

   s = CustomSimulation(["m*L*a'' = -m*g*sin(a) + friction"], {"a": "120 deg"}, m="1 kg", L=("1 m", 0.5, 3),
                        g=("9.8 m/s^2", 0, 25), friction={"air": "-(0.1 kg/m)*L^2*a'*abs(a')", "none": "0 N"})
   s.draw("line", [0, 0], ["L*sin(a)", "-L*cos(a)"])
   s.draw("ball", ["L*sin(a)", "-L*cos(a)"], trail=True, size="8 cm")
   s.chart("a").run(1.7).show(play=False)

.. image:: _static/gallery/tunneling.png
   :alt: A wave that is partly thrown back by a wall and partly gets through

An electron at a wall that is higher than its energy. A part of its wave gets through:

.. code-block:: python

   CustomSimulation.tunneling().run("11 fs").show(play=False)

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

.. image:: _static/gallery/fractional_derivative.png
   :alt: A parabola, a line, and three curves that go from the one to the other

The derivatives of ``x**2`` of the orders 0 to 1. They turn the parabola into the line 2x bit by bit:

.. code-block:: python

   p = Plot(title="From x^2 to 2x", x=(0, 3), y=(0, 6))
   for order in ("0", "0.25", "0.5", "0.75", "1"):
       p.function(fractional_derivative(lambda x: x**2, order), label=f"order {order}")
   p.show()

.. image:: _static/gallery/key_points.png
   :alt: A curve and a line with black marks where they cross 0, turn around and cross each other

Roots, highest and lowest points, and crossings. All of them are proven, and that none is missing too:

.. code-block:: python

   p = Plot(title="Key points", x=(-6, 6), y=(-2.5, 4))
   a = p.slider("a", 2, low=0, high=4)
   wave = p.function(lambda x: a*sin(x)*exp(-x**2/20))
   line = p.function(lambda x: x/3)
   p.key_points(wave, line)
   p.show()

.. image:: _static/gallery/tangent.png
   :alt: A curve with a tangent line, a dashed parabola-like curve and bars under it

A tangent, a Taylor polynomial and a Riemann sum. The point A can be dragged along the curve, and the
others follow:

.. code-block:: python

   f = lambda x: sin(x) + x/4 + 1
   p = Plot(x=(-4, 7), y=(-1, 4))
   p.riemann(f, x=(3, 6), n=12, rule="middle")
   A = p.point("A", 1, on=f)
   p.function(f)
   p.tangent(f, A)
   p.taylor(f, A, degree=3, dash="dashed")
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

.. image:: _static/gallery/hermitian_circles.png
   :alt: Circles inside each other, and a straight line between them

A Hermitian form B on pairs of complex numbers gives a real number for each vector (z, 1). Where it is 0,
z runs through a circle or a line. Here are those of B - c*C for several c:

.. code-block:: python

   B = SesquilinearForm([[1, -1 - I], [-1 + I, 1]])
   C = SesquilinearForm([[1, 1 + I], [1 - I, 1]])
   p = Plot(title="Circles from Hermitian forms", x=(-5, 5), y=(-5, 5), equal=True)
   height = lambda form: lambda x, y: real(form(Vector(x + I*y, 1), Vector(x + I*y, 1)))
   for c in (0, 0.3, 0.6, 1, 2, 5):
       p.implicit(height(B - c*C), 0, label=f"c = {c}", width=3)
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

.. image:: _static/gallery/regions.png
   :alt: A shaded lens between a parabola and a line, and a disk with a dashed edge

Inequalities. Each condition goes in parentheses, with ``&`` for "and":

.. code-block:: python

   p = Plot(x=(-5, 5), y=(-2, 5))
   a = p.slider("a", 2, low=0, high=4)
   p.region(lambda x, y: (y >= x**2) & (y <= x + a))
   p.region(lambda x, y: (x - 3)**2 + y**2 < 2)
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

.. image:: _static/gallery/euler_product.png
   :alt: A calm colored disk with petals at its edge, and stripes everywhere outside it

Euler's product (1 - q)(1 - q\ :sup:`2`)(1 - q\ :sup:`3`)... for complex q, from its terms up to
q\ :sup:`100`. Inside the circle they come close to the product. Outside it there is no product, and only the last
term matters:

.. code-block:: python

   q = q_series()
   euler = q_pochhammer(q, q).polynomial(100)
   p = Plot(title="Euler's product", x=(-1.6, 1.6), y=(-1, 1), equal=True)
   p.domain_coloring(lambda z: euler(z), coloring="tiles", label="up to q^100")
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

Geometry
--------

.. image:: _static/gallery/triangle.png
   :alt: A triangle with its circumcircle, its incircle, its nine-point circle and a dashed line through their centers

A triangle with three of its circles and the Euler line. The corners can be dragged:

.. code-block:: python

   p = Plot(title="A triangle")
   p.point("A", (0, 0)), p.point("B", (6, 0)), p.point("C", (1, 4))
   p.draw(lambda A, B, C: Triangle(A, B, C), label="triangle")
   p.draw(lambda A, B, C: Triangle(A, B, C).circumcircle(), label="circumcircle")
   p.draw(lambda A, B, C: Triangle(A, B, C).incircle(), label="incircle")
   p.draw(lambda A, B, C: Triangle(A, B, C).nine_point_circle(), label="nine-point circle")
   p.draw(lambda A, B, C: Triangle(A, B, C).euler_line(), dash="dashed", label="Euler line")
   p.show()

.. image:: _static/gallery/conics.png
   :alt: An ellipse and a hyperbola with their four common points and the four tangents of the ellipse there

An ellipse and a hyperbola with the same foci always cross at right angles. Here are the tangents of the ellipse
where they meet:

.. code-block:: python

   e, h = Conic.ellipse((0, 0), 5, 3), Conic.hyperbola((0, 0), 2, sqrt(12))
   p = Plot(title="Conics with the same foci", x=(-9, 9), y=(-7, 7))
   p.draw(e, h)
   p.draw(e.foci(), label="foci")
   p.draw([e.polar(q) for q in e.intersection(h)], dash="dashed", label="tangents")
   p.draw(e.intersection(h), color="black", label="where they meet")
   p.show()

.. image:: _static/gallery/affine_map.png
   :alt: A circle and its image, an ellipse, over a slanted grid

An affine map turns a square grid into a slanted one, and a circle into an ellipse:

.. code-block:: python

   f = AffineMap([[1, 0.5], [0.2, 0.8]], (1, 0))
   circle = Circle((0, 0), 2)
   p = Plot(title="An affine map", x=(-6, 6), y=(-5, 5))
   p.draw(f, color="gray", width=1)
   p.draw(circle, dash="dashed", label="circle")
   p.draw(f(circle), width=4, label="its image")
   p.show()

.. image:: _static/gallery/projective_map.png
   :alt: A grid in perspective whose lines lead to a point on the horizon

What a photo does to a square grid. Its parallel lines meet on the horizon:

.. code-block:: python

   f = ProjectiveMap([[1, 0.3, 0], [0, 0.6, -2], [0, 0.12, 1]])
   horizon = f(ProjectiveLine(0, 0, 1))
   p = Plot(title="A projective map", x=(-8, 11), y=(-6, 7))
   p.draw(f, width=1.5)
   p.draw(horizon, label="horizon")
   p.draw(f(ProjectivePoint(0, 1, 0)).affine(), size=12, label="where the lines meet")
   p.show()

.. image:: _static/gallery/hyperbolic.png
   :alt: A disk full of triangles in two colors that get smaller towards the edge

Triangles with the angles pi/2, pi/3 and pi/7 fill the hyperbolic plane. In it they all have the same size:

.. code-block:: python

   H = HyperbolicPlane()
   one, two = H.triangle_tiling(2, 3, 7, count=1500)
   p = Plot(title="The hyperbolic plane", x_axis=False, y_axis=False, grid=False, legend=False)
   p.draw(H, color="black")
   p.draw(one, color="navy", fill=1, width=0.5)
   p.draw(two, color="navy", fill=0.12, width=0.5)
   p.show()

.. image:: _static/gallery/parallels.png
   :alt: Many half circles through one point above another half circle that none of them crosses

In the half-plane, lines are half circles. Through the point P there are many that never meet the first one. The two
in red only touch it at infinity. P can be dragged:

.. code-block:: python

   H = HyperbolicPlane("half")
   line = H.line((-1, 1), (1, 1))
   p = Plot(title="Parallels", x=(-7, 7), y=(-0.5, 7))
   p.draw(H, color="black", label="infinity")
   p.draw(line, width=4)
   p.point("P", (0.5, 3))
   p.draw(lambda P: H.parallels(line, P), color="red", label="the two limits")
   middle = lambda P: line.perpendicular(P).perpendicular(P)
   p.draw(lambda P: [H.rotation(P, a)(middle(P)) for a in (-0.4, -0.2, 0, 0.2, 0.4)],
          dash="dashed", width=1.5, label="some between")
   p.show()

.. image:: _static/gallery/sphere_tiling.png
   :alt: A ball covered with triangles in two colors

On a sphere, the triangles with the angles pi/2, pi/3 and pi/5 fit 120 times:

.. code-block:: python

   one, two = SphericalPlane().triangle_tiling(2, 3, 5)
   p = Plot(dimensions=3, title="A sphere", legend=False)
   p.draw(one, color="navy", opacity=1)
   p.draw(two, color="gold", opacity=1)
   p.show()

.. image:: _static/gallery/space.png
   :alt: A ball cut by a plane, with the circle where they meet

A sphere, a plane, and the circle that they share. The slider moves the plane:

.. code-block:: python

   ball = Sphere((0, 0, 0), 2)
   p = Plot(dimensions=3, x=(-3, 3), y=(-3, 3), z=(-3, 3))
   p.slider("h", 1, low=-2, high=2)
   p.draw(ball)
   p.draw(lambda h: Plane((0, 0, h), (1, 1, 3)), label="plane")
   p.draw(lambda h: ball.intersection(Plane((0, 0, h), (1, 1, 3))), color="black", width=5, label="circle")
   p.show()

.. image:: _static/gallery/metric_balls.png
   :alt: A square on its corner, a shape between that and a circle, a circle and a square

All points with a distance of at most 1 from the middle, for four ways to measure it:

.. code-block:: python

   p = Plot(title="Balls for the powers 1, 1.5, 2 and infinity")
   for k, power in enumerate((1, 1.5, 2, inf)):
       p.draw(MetricBall((2.5*k, 0), 1, power), label=f"power {power}")
   p.show()

.. image:: _static/gallery/fano.png
   :alt: Seven points, six straight lines and a circle

The smallest projective plane has 7 points and 7 lines, one of which is drawn as a circle:

.. code-block:: python

   p = Plot(x_axis=False, y_axis=False, grid=False)
   p.draw(ProjectivePlane(2), width=3, size=14)
   p.show()

.. image:: _static/gallery/two_surfaces.png
   :alt: Two transparent curved surfaces that meet in a straight red line and a black curve

Where do the surfaces ``z = x*y`` and ``x*z = y**2`` meet? ``R.ideal(z - x*y, x*z - y**2).minimal_primes()`` answers ``[(y, z), (x**2 - y, x*y - z, y**2 - x*z)]``: on a line, and
on the curve (t, t^2, t^3):

.. code-block:: python

   p = Plot(dimensions=3, title="Two surfaces", x=(-1.5, 1.5), y=(-1.5, 1.5), z=(-1.5, 1.5))
   p.implicit(lambda x, y, z: z - x*y, opacity=0.5, label="z = x y")
   p.implicit(lambda x, y, z: x*z - y**2, opacity=0.5, label="x z = y^2")
   p.parametric(lambda t: [t, 0, 0], t=(-1.5, 1.5), color="red", width=7, label="the line")
   p.parametric(lambda t: [t, t**2, t**3], t=(-1.14, 1.14), color="black", width=7, label="the curve")
   p.show()

Symmetry
--------

.. image:: _static/gallery/e8_roots.png
   :alt: 240 points on eight circles, joined by thousands of thin lines that make a pattern like a flower

The 240 roots of the largest exceptional Lie algebra, E8. They live in eight dimensions, and `coxeter_plane` finds the direction from where
their shadow looks most regular. Lines join the roots that are closest to each other:

.. code-block:: python

   E8 = RootSystem("E8")
   roots, points = E8.roots(), list(coxeter_plane(E8))
   place = dict(zip(roots, points))
   close = [(r, s) for i, r in enumerate(roots) for s in roots[:i] if E8.inner(r, s) == 1]
   p = Plot(title="The roots of E8", y=(-1.4, 1.6), axes=False, grid=False, legend=False, equal=True)
   p.draw([Segment(place[r], place[s]) for r, s in close], color="#7fa8d1", width=0.5, opacity=0.4)
   for k, color in enumerate(["#d62728", "#ff7f0e", "#bcbd22", "#2ca02c", "#17becf", "#1f77b4", "#9467bd", "#e377c2"]):
       ring = sorted(points, key=lambda z: z[0]**2 + z[1]**2)[30*k:30*k + 30]
       p.points(ring, color=color, size=7)
   p.show()

.. image:: _static/gallery/weight_diagram.png
   :alt: Points in a hexagon with long and short sides, which get larger and darker toward the middle

The weights of a representation of SU(3) with 60 dimensions. The inner ones are there several times:

.. code-block:: python

   weights = coxeter_plane("A2", 4, 2)
   p = Plot(title="Weights of the representation (4, 2) of A2", y=(-5, 5.8), axes=False, grid=False, equal=True)
   for m, color in enumerate(["#9ecae1", "#4292c6", "#08306b"], 1):
       p.points([z for z in weights if weights[z] == m], size=6 + 5*m, color=color, label=f"{m} times")
   p.show()

.. image:: _static/gallery/hopf.png
   :alt: Many colored circles, linked with each other, that lie on tori inside of each other

All spinors for one direction make a circle, and two of these circles are always linked like those of a chain. This is Hopf's fibration of the
sphere in four dimensions, seen in three. Each color belongs to one direction around the axis:

.. code-block:: python

   def circle(up, angle):
       a, b = spinor_from_direction([sqrt(1 - up**2)*cos(angle), sqrt(1 - up**2)*sin(angle), up])
       turns = [exp(2*pi()*I*k/72) for k in range(73)]
       places = [((a*t).real, (a*t).imag, (b*t).real, (b*t).imag) for t in turns]
       return [(x/(1 - w), y/(1 - w), z/(1 - w)) for x, y, z, w in places]
   colors = ["#e6194b", "#f58231", "#ffe119", "#bfef45", "#3cb44b", "#42d4f4", "#4363d8", "#911eb4", "#f032e6"]
   p = Plot(dimensions=3, title="Hopf's fibration", axes=False, grid=False, legend=False, equal=True)
   for up in (Num("0"), Num("0.75")):
       for k in range(18):
           p.points(circle(up, 2*pi()*k/18 + Num("0.05")), line=True, size=0.5, width=3, color=colors[k//2])
   p.show()

.. image:: _static/gallery/mckay_e8.png
   :alt: Nine dots with the numbers 1 to 6 and 4, 2, 3, in a row with one branch

The rotations of an icosahedron, as 2 x 2 matrices, have nine irreducible representations. Multiply each by these matrices, and join it to what you get. That
is the Dynkin diagram of E8 with one more vertex, as John McKay noticed. The numbers are the dimensions:

.. code-block:: python

   F = GF(5)
   G = Group(MatrixRing(F, 2)([[1, 1], [0, 1]]), MatrixRing(F, 2)([[1, 0], [1, 1]]))
   V = next(V for V in irreducible_representations(G) if V.dimension == 2)
   sizes = [W.dimension for W in irreducible_representations(G)]
   place = {0: (0, 0), 1: (1, 0), 4: (2, 0), 5: (3, 0), 7: (4, 0), 8: (5, 0), 6: (6, 0), 2: (7, 0), 3: (5, 1)}
   p = Plot(title="McKay's graph for the icosahedron", x=(-0.7, 7.7), y=(-1, 1.8), axes=False, grid=False, legend=False, equal=True)
   p.draw([Segment(place[i], place[j]) for i, j in mckay_graph(V).edges()], color="gray", width=3)
   p.points(list(place.values()), size=38, color="#a9cdea")
   for i, (x, y) in place.items():
       p.text(str(sizes[i]), x, y, color="black", size=18, dot=False)
   p.show()

.. image:: _static/gallery/random_unitary.png
   :alt: Two circles of points: the inner ones are spread evenly, and the outer ones have clusters and gaps

The eigenvalues of a random unitary matrix, inside, keep away from each other. Points that know nothing of each other, outside, don't:

.. code-block:: python

   set_seed(4)
   values = eigenvalues(Matrix(MatrixGroup("U(50)").random(), fast=True))
   angles = uniform_sample(50, 0, 2*pi())
   p = Plot(title="50 points on a circle", x=(-1.8, 1.8), y=(-1.4, 2.1), axes=False, grid=False, equal=True)
   p.points([(z.real, z.imag) for z in values], size=9, label="eigenvalues of a random matrix")
   p.points([(1.3*cos(t), 1.3*sin(t)) for t in angles], size=9, label="random points")
   p.show()

.. image:: _static/gallery/pappus.png
   :alt: Two black lines with three points each, six thin lines that join them crosswise, and a red line through the three points where those meet

The theorem of Pappus: the three red points are always on a line. With Grassmann numbers, ``a*b`` is the line through two points and ``meet``
gives the point where two lines cross:

.. code-block:: python

   G = GrassmannAlgebra("x y w")
   def point(x, y):
       return G.vector(x, y, 1)
   def flat(a):
       x, y, w = a.vector()
       return x/w, y/w
   A, B = [point(0, 0), point(2, 0.4), point(5, 1)], [point(0.5, 3), point(2.5, 3.5), point(4.5, 4)]
   p = Plot(title="The theorem of Pappus", axes=False, grid=False, equal=True, legend=False)
   crossings = []
   for i, j in [(0, 1), (0, 2), (1, 2)]:
       crossings.append(flat((A[i]*B[j]).meet(A[j]*B[i])))
       p.points([flat(A[i]), flat(B[j])], line=True, color="gray", size=1, width=1)
       p.points([flat(A[j]), flat(B[i])], line=True, color="gray", size=1, width=1)
   for line in (A, B):
       p.points([flat(a) for a in line], line=True, color="black", size=10, width=2)
   p.points(crossings, line=True, color="red", size=10, width=3)
   p.show()

Orders
------

.. image:: _static/gallery/hasse.png
   :alt: The twelve divisors of 60, with lines from each number up to its multiples

The divisors of 60 as a Hasse diagram. A number divides another if you can go up from it to the other along lines:

.. code-block:: python

   p = Plot(title="The divisors of 60", axes=False, grid=False, legend=False)
   p.draw(Poset.divisors(60), size=10)
   p.show()

Graphs
------

.. image:: _static/gallery/petersen.png
   :alt: The Petersen graph as a star in a pentagon, with its ten vertices in three colors

The Petersen graph, with as few colors as possible such that neighbors have different ones. `subgraph` keeps the
places, so the colored vertices land on top of the graph:

.. code-block:: python

   G = Graph.petersen()
   color = G.coloring()
   p = Plot(title="The Petersen graph", axes=False, grid=False, legend=False)
   p.draw(G, color="gray")
   for number, name in enumerate(["red", "blue", "orange"], 1):
       p.draw(G.subgraph([v for v in G if color[v] == number]), color=name, size=16)
   p.show()

.. image:: _static/gallery/spanning_tree.png
   :alt: Seven towns joined by roads with their lengths, where the roads of the shortest network are thick and red

Towns and the lengths of the roads between them. The red roads join all towns with the smallest total length:

.. code-block:: python

   roads = Graph([("A", "B", 7), ("A", "D", 5), ("B", "C", 8), ("B", "D", 9), ("B", "E", 7), ("C", "E", 5),
                  ("D", "E", 15), ("D", "F", 6), ("E", "F", 8), ("E", "G", 9), ("F", "G", 11)])
   p = Plot(title="The shortest network", axes=False, grid=False, legend=False)
   p.draw(roads, color="gray", size=12)
   p.draw(roads.minimum_spanning_tree(), color="red", width=5, size=12)
   p.show()

.. image:: _static/gallery/bridges.png
   :alt: Four places joined by seven lines, two pairs of which are curved because they join the same places

The seven bridges of Königsberg. Euler showed that no walk uses each of them once, because more than two places have an
odd number of bridges. Two edges between the same vertices are bent:

.. code-block:: python

   p = Plot(title="The bridges of Königsberg", axes=False, grid=False, legend=False)
   p.draw(Graph([("North", "Island"), ("North", "Island"), ("South", "Island"), ("South", "Island"),
                 ("North", "East"), ("South", "East"), ("Island", "East")]), size=12)
   p.show()

.. image:: _static/gallery/weather.png
   :alt: Two vertices, sun and rain, with an arrow each way between them and a loop at each

The weather of tomorrow, with the probability on each arrow. A loop means that it stays the same:

.. code-block:: python

   p = Plot(title="The weather", axes=False, grid=False, legend=False)
   p.draw(DirectedGraph([("rain", "rain", 0.6), ("rain", "sun", 0.4), ("sun", "sun", 0.8), ("sun", "rain", 0.2)],
                        places={"rain": (0, 0), "sun": (2, 0)}), size=12)
   p.show()

Proofs
------

.. image:: _static/gallery/theorems.png
   :alt: The three axioms of a group at the bottom, with arrows up to five theorems

The first theorems about groups. Each arrow goes from an axiom or theorem to one that uses it. All of these proofs are checked, and
ashmath found most of their steps:

.. code-block:: python

   T = Theory.groups()
   T.prove("right inverse", "forall x: x*inv(x) = e", """
       take x
       x*inv(x) = (inv(inv(x))*inv(x))*(x*inv(x))      by left inverse, left identity
                = inv(inv(x))*((inv(x)*x)*inv(x))      by associative
                = e                                    by left inverse, left identity
   """)
   T.prove("right identity", "forall x: x*e = x", "by right inverse, associative, left inverse, left identity")
   T.prove("only one identity", "forall u: (forall x: x*u = x) -> u = e", "by left identity")
   T.prove("only one inverse", "forall x, y: x*y = e -> y = inv(x)", """
       take x, y
       suppose x*y = e
       y = (inv(x)*x)*y                                by left inverse, left identity
         = inv(x)*e                                    by associative
         = inv(x)                                      by right identity
   """)
   T.prove("inverse twice", "forall x: inv(inv(x)) = x", "by only one inverse, left inverse")
   p = Plot(title="Theorems about groups", axes=False, grid=False, legend=False)
   p.draw(T.graph(), size=12)
   p.show()

.. image:: _static/gallery/library_of_theorems.png
   :alt: Names of theories such as groups, rings and fields, with arrows up to the theories that build on them

How the theories in ashmath's library of theorems lead to the real numbers. An arrow goes to a theory that uses all theorems of the one below it:

.. code-block:: python

   part = FormalLibrary(formal_library().text("orders", "total orders", "groups", "commutative groups", "rings", "commutative rings",
                                              "integral domains", "fields", "ordered fields", "real numbers", "metric spaces"))
   p = Plot(title="From groups to real numbers", axes=False, grid=False, legend=False)
   p.draw(part.graph(), size=12)
   p.show()

.. image:: _static/gallery/two_programs.png
   :alt: Ten states with names such as "wi1", and arrows marked with 1 and 2 for the steps of the two programs

Two programs that share a printer. Each one is idle, waits or prints, so "ip2" says that the first is idle, the second prints, and the second was the last to
start waiting. These are all states that they can get to, and "pp" isn't one of them. That is how `TransitionSystem.holds` proves that they never clash:

.. code-block:: python

   def polite(me):
       def steps(state):
           mine, other, last = state[me], state[1 - me], state[2]
           if mine == "w" and other != "i" and last == "12"[me]:
               return []                                     # let the other one go first
           if mine == "i":
               last = "12"[me]
           new = {"i": "w", "w": "p", "p": "i"}[mine]
           return [new + other + last if me == 0 else other + new + last]
       return steps

   S = TransitionSystem("ii1", {"1": polite(0), "2": polite(1)}, {"clash": ["pp1", "pp2"]})
   S.holds("G not clash")                                # True
   p = Plot(title="Two programs and one printer", axes=False, grid=False, legend=False)
   p.draw(S, size=12)
   p.show()

.. image:: _static/gallery/what_it_needs.png
   :alt: The spectral theorem at the top, with arrows up to it from the theorems that its proof rests on

What a usual proof of the spectral theorem rests on. An arrow goes to a theorem that uses the one below it:

.. code-block:: python

   p = Plot(title="What the spectral theorem needs", x=(-9, 13), axes=False, grid=False, legend=False)
   p.draw(knowledge_graph().graph("spectral theorem"), size=12)
   p.show()

.. image:: _static/gallery/guessed_bounds.png
   :alt: Points for graphs between a straight line below and a curve above

Two bounds that ashmath guessed: how many edges a connected graph can have. Each point stands for all graphs with so many vertices and edges:

.. code-block:: python

   graphs = [g for n in (2, 3, 4, 5, 6) for g in Graph.all(n, connected=True)]
   edges = {"edges": lambda g: len(g.edges())}
   above, below = conjecture_bounds(graphs, edges, {"n": len}, products=True)
   p = Plot(title="Connected graphs", x=(1, 9), y=(0, 17), x_label="vertices", y_label="edges", equal=False)
   p.points([len(g) for g in graphs], [len(g.edges()) for g in graphs], size=9, label="graphs")
   p.function(lambda n: n**2/2 - n/2, label=above.statement)
   p.function(lambda n: n - 1, label=below.statement)
   p.show()

.. image:: _static/gallery/who_knows.png
   :alt: Three worlds with arrows between them that have the names Ann and Bob on them

Ann and Bob have a hat each, red (r) or not (n), and see only the other one's. Everyone knows that at least one is red. An arrow leads to a world
that Ann or Bob can't tell apart from the first one. What is true is next to each world, a for "Ann's is red":

.. code-block:: python

   hats = KripkeModel.knowledge(["rr", "rn", "nr", "nn"], {"Ann": lambda w: w[1], "Bob": lambda w: w[0]},
                                {"a": lambda w: w[0] == "r", "b": lambda w: w[1] == "r"})
   p = Plot(title="Who knows what?", axes=False, grid=False, legend=False)
   p.draw(hats.announce("a or b"), size=14)
   p.show()

.. image:: _static/gallery/not_yet_known.png
   :alt: Worlds with arrows that lead to worlds where more is known

Why "(p -> q) or (q -> p)" has no proof in intuitionistic logic, though it is always true in ordinary logic. In world 0 nothing is known yet, and later it can turn out
that only p is true, or only q:

.. code-block:: python

   p = Plot(title="Nobody knows yet", axes=False, grid=False, legend=False)
   p.draw(IntuitionisticFormula("(p -> q) or (q -> p)").countermodel(), size=14)
   p.show()

.. image:: _static/gallery/linear_proof.png
   :alt: A tree of sequents, with A * (B + C) on top and A |- A at the ends

A proof in linear logic, where everything is used exactly once. Each line follows from the ones below it:

.. code-block:: python

   p = Plot(title="A proof in linear logic", axes=False, grid=False, legend=False)
   p.draw(LinearSequent("A * (B + C) |- (A * B) + (A * C)").proof())
   p.show()

.. image:: _static/gallery/contradiction_proof.png
   :alt: A tree of statements that hold or don't hold, with a contradiction at the end of each way

Why q follows from "p or q", "not p" and "p is consistent" in the paraconsistent logic mbC. It assumes that q doesn't hold, and each way ends with a contradiction:

.. code-block:: python

   p = Plot(title="No contradiction about p", axes=False, grid=False, legend=False)
   p.draw(ParaconsistentLogic("mbC").proof(["p or q", "not p", "@p"], "q"))
   p.show()

Heat
----

.. image:: _static/gallery/liquid_and_gas.png
   :alt: Six curves of the pressure over the volume, and a black dome under which liquid and gas are together

The pressure of a van der Waals gas at six temperatures. Under the black line it splits into a liquid and a gas, which have the
same pressure on both sides. At the top is the critical point:

.. code-block:: python

   gas = van_der_waals_gas(a=3, b=1/3, R=8/3)        # so that the critical point is at 1, 1, 1
   p = Plot(title="Liquid and gas", x=(0.4, 4), y=(0, 2), x_label="V", y_label="p", equal=False)
   def pressure(T):
       return lambda V: gas.p(T, V)
   for T in (0.85, 0.9, 0.95, 1, 1.1, 1.2):
       p.function(pressure(T), label=f"T = {T}")
   pairs = [gas.coexistence(1 - Num(k)**2/2000) for k in range(20, 0, -1)]
   dome = [(s.V, s.p) for s, _ in pairs] + [(1, 1)] + [(s.V, s.p) for _, s in pairs[::-1]]
   p.points(dome, line=True, size=4, width=3, color="black", label="liquid + gas")
   p.show()

.. image:: _static/gallery/otto_cycle.png
   :alt: The four steps of a gasoline engine as a closed curve

The four steps of a gasoline engine: squeeze, burn, push, and let the heat out. The area inside is its work:

.. code-block:: python

   air = ideal_gas("0.04 mol", C_V="20.8 J/(mol K)")
   otto = ThermodynamicCycle(air, {"T": "300 K", "V": "1 L"},
       ("S", {"V": "0.1 L"}), ("V", {"T": "2000 K"}), ("S", {"V": "1 L"}), "V")
   otto.diagram(title=f"An engine with an efficiency of {otto.efficiency*100:.3} %").show()

Statistics
----------

.. image:: _static/gallery/histogram.png
   :alt: A histogram under a bell curve, whose middle part is shaded

A histogram, and the normal distribution with the same mean and standard deviation. The legend has the
chance of the shaded part:

.. code-block:: python

   set_seed(1)
   data = normal_sample(600, 100, 15)
   p = Plot(title="A sample of 600")
   p.histogram(data, density=True)
   p.distribution("normal", mean(data), standard_deviation(data), area=(85, 115), width=3)
   p.show()

.. image:: _static/gallery/counts.png
   :alt: Bars for a binomial distribution next to a smooth normal curve

A binomial distribution looks more and more like a normal one as n grows:

.. code-block:: python

   p = Plot(title="Heads in n throws of a coin")
   n = p.slider("n", 20, low=1, high=100, step=1)
   p.distribution("binomial", n, 0.5)
   p.function(lambda x: normal_pdf(x, n/2, sqrt(n)/2), width=3)
   p.show()

.. image:: _static/gallery/joint.png
   :alt: A long bell-shaped hill that lies across the axes

Two normal variables that go up together:

.. code-block:: python

   p = Plot(dimensions=3, title="Two variables")
   r = p.slider("r", 0.7, low=-0.95, high=0.95)
   p.distribution("normal", 0, 1, correlation=r)
   p.view(angle=(-90, 50))
   p.show()

.. image:: _static/gallery/box.png
   :alt: Three box plots with whiskers and some dots

Box plots of three samples:

.. code-block:: python

   set_seed(2)
   samples = [normal_sample(200, 10, 2), exponential_sample(200, 4), uniform_sample(200, 0, 20)]
   p = Plot()
   p.box(samples, names=["normal", "exponential", "uniform"])
   p.show()

.. image:: _static/gallery/uniform_sums.png
   :alt: A box, a triangle and two smooth bells that get lower and wider

Add up random numbers from -1 to 1, and the sum looks more and more like a normal variable. That is the
central limit theorem. For 6 of them they are already very close:

.. code-block:: python

   p = Plot(title="Sums of n random numbers from -1 to 1", x=(-5, 5), y=(-0.05, 0.65))
   for n in (1, 2, 3, 6):
       S = sum(RandomVariable.uniform(-1, 1).copies(n))
       p.function(S.pdf, (-5, 5), label=f"n = {n}", width=3)
   p.function(RandomVariable.normal(0, S.standard_deviation()).pdf, (-5, 5),
              label="normal", color="black", dash="dashed")
   p.show()

.. image:: _static/gallery/learning.png
   :alt: Four hills that get higher and narrower around 0.7

What you know about a coin after more and more throws, by Bayes's theorem. At first every chance of heads is
equally likely:

.. code-block:: python

   p = Plot(title="The chance of heads", x=(0, 1), y=(-0.5, 9.5))
   for heads, tails in ((0, 0), (3, 1), (14, 6), (70, 30)):
       known = posterior(RandomVariable.uniform(), [1]*heads + [0]*tails, "coin")
       p.function(known.pdf, (0, 1), label=f"{heads} of {heads + tails}", width=3)
   p.show()

Partial differential equations
------------------------------

.. image:: _static/gallery/shock.png
   :alt: A heat map in red and blue whose colors meet in a sharp line

Burgers' equation. The high and the low part move towards each other until they meet in a steep step.
The time goes up:

.. code-block:: python

   p = Plot(title="Burgers' equation")
   v = p.slider("v", 0.02, low=0.005, high=0.2)
   p.pde(lambda t, x, u, D: v*D("x", "x") - u*D("x"), (-1, 1), {"all": 0},
         lambda x: -sin(pi()*x), t=(0, 1.5), colors="coolwarm")
   p.show()

.. image:: _static/gallery/drum.png
   :alt: A surface with round waves

A wave on a square whose edges stay in place. Press Play to see it move:

.. code-block:: python

   p = Plot(dimensions=3, title="A wave")
   p.pde(lambda t, x, y, u, D: D("x", "x") + D("y", "y"), [(0, 1), (0, 1)], {"all": 0},
         [lambda x, y: exp(-80*((x - 0.35)**2 + (y - 0.5)**2)), 0], t=(0, 2), colors="turbo")
   p.sliders["t"].value = 0.3
   p.show()

.. image:: _static/gallery/solitons.png
   :alt: A surface with a tall ridge that overtakes a low one

The Korteweg-De Vries equation: a tall wave overtakes a low one, and both keep their shape.

.. code-block:: python

   p = Plot(dimensions=3, title="Two waves in shallow water")
   p.view(angle=(-105, 45))
   p.pde(lambda t, x, u, D: -6*u*D("x") - D("x", "x", "x"), (0, 30), {"all": periodic()},
         lambda x: 2/cosh(x - 5)**2 + 0.5/cosh((x - 12)/2)**2, t=(0, 5))
   p.show()

.. image:: _static/gallery/adapted_corner.png
   :alt: A shape like an L filled with triangles that get tiny around the inner corner

An elastic skin over an L that gets pushed evenly. ``solve(error=...)`` makes small triangles only where they help, which is around the inner corner:

.. code-block:: python

   L = TriangleMesh.of([(0, 0), (2, 0), (2, 1), (1, 1), (1, 2), (0, 2)], size=0.5)
   u = FiniteElements(L, source=1).solve(error=0.02)
   p = Plot(title=f"{len(u.mesh.triangles)} triangles, slopes about {u.error*100:.2} % wrong", x=(-0.1, 2.1), y=(-0.1, 2.3), legend=False, equal=True)
   p.heatmap(u, detail=2)
   p.draw(u.mesh, color="white", width=1)
   p.show()

.. image:: _static/gallery/hot_pipes.png
   :alt: A plate with three round holes, one hot and two cold, and lines of equal temperature between them

A plate with a hot pipe and two cold ones. The edge outside loses heat to the air:

.. code-block:: python

   pipes = [Circle((1, 1), 0.4), Circle((3, 1.4), 0.3), Circle((2.6, 0.5), 0.2)]
   plate = TriangleMesh.of([(0, 0), (4, 0), (4, 2), (0, 2)], size=0.15, holes=pipes)
   u = FiniteElements(plate, {"hole 1": 90, "holes": 10, "outer": robin(1, 2, 20)}).solve()
   p = Plot(title="Three pipes in a plate", x=(-0.1, 4.1), y=(-0.1, 2.3), legend=False, equal=True)
   p.heatmap(u, colors="turbo", detail=3)
   p.contours(u, levels=[15*k for k in range(1, 6)], color="black", width=1.5)
   p.draw(pipes, color="#444444", fill=1)
   p.show()

.. image:: _static/gallery/heart_drum.png
   :alt: A heart with red and blue spots

The 12th tone of a drum that has the form of a heart. Red parts go up when blue ones go down:

.. code-block:: python

   def heart(t):
       a = 2*pi()*t
       return 16*sin(a)**3/16, (13*cos(a) - 5*cos(2*a) - 2*cos(3*a) - cos(4*a))/16

   k, u = FiniteElements(TriangleMesh.of(heart, size=0.12)).vibrations(12)[-1]
   p = Plot(title=f"A tone of {sqrt(k):.4}", x=(-1.2, 1.2), y=(-1.2, 1), legend=False, equal=True)
   p.heatmap(u, colors="coolwarm", detail=3)
   p.show()

.. image:: _static/gallery/shock_tube.png
   :alt: Points that follow a line with a slope, a small step and a large step, close together at the steps

A tube with thick gas on the left and thin gas on the right, just after the wall between them is gone. The points are the cells. They get small by themselves near the steps:

.. code-block:: python

   gas, left, right = ConservationLaw.gas(), [1, 0, 1], [0.125, 0, 0.1]
   u = gas.solve(lambda x: left if x < 0 else right, (-1, 1), 0.4, cells=40, adapt=4)
   exact, edges = gas.riemann(left, right), u.edges(0.4)
   p = Plot(title="Shock tube", x=(-1, 1), y=(0, 1.1), x_label="x", y_label="density")
   p.function(lambda x: exact(x/0.4)[0], x=(-1, 1), color="#999999", width=3, label="exact")
   p.points([((a + b)/2, u(0.4, (a + b)/2)[0]) for a, b in zip(edges, edges[1:])], size=5, color="#d62728", label=f"{u.cells(0.4)} cells")
   p.show()

.. image:: _static/gallery/blast.png
   :alt: Rings of high density in a room that wrap around a pillar and come back from the walls

An explosion in a room with a pillar. The colors are the density of the air:

.. code-block:: python

   room = TriangleMesh.of([(0, 0), (2, 0), (2, 1), (0, 1)], size=0.05, holes=[Circle((1.3, 0.5), 0.15)])
   u = ConservationLaw.gas(dimensions=2).solve(
       lambda x, y: [1, 0, 0, 10 if (x - 0.5)**2 + (y - 0.4)**2 < 0.02 else 1], room, 0.4, boundary="wall", frames=2)
   density = u.part(0)
   p = Plot(title="An explosion next to a pillar", x=(-0.05, 2.05), y=(-0.05, 1.15), legend=False, equal=True)
   p.heatmap(lambda x, y: density(0.4, x, y), colors="plasma", detail=2)
   p.draw(Circle((1.3, 0.5), 0.15), color="#444444", fill=1)
   p.show()

.. image:: _static/gallery/three_schemes.png
   :alt: A box and three curves: one is smeared, one has wiggles, one is close to the box

A box moves to the right, by two finite difference schemes and by finite volumes. Upwind smears it, since it really solves an equation with some heat in it. Lax and Wendroff's scheme wiggles:

.. code-block:: python

   n, box = 100, lambda x: 1 if 0.1 < x < 0.3 else 0
   start = [box((k + 0.5)/n) for k in range(n)]
   p = Plot(title="Three ways to move a box", x=(0, 1), y=(-0.4, 1.5))
   p.function(lambda x: box(x - 0.5), color="#bbbbbb", width=4, label="exact")
   for kind, color in (("upwind", "#1f77b4"), ("lax-wendroff", "#ff7f0e")):
       moved = DifferenceScheme.advection(0.5, kind).run(start, 100)
       p.points([((k + 0.5)/n, v) for k, v in enumerate(moved)], line=True, size=3, width=2, color=color, label=kind)
   u = ConservationLaw(lambda u: u).solve(box, (0, 1), 0.5, cells=n, boundary="periodic")
   p.points([((k + 0.5)/n, u(0.5, (k + 0.5)/n)) for k in range(n)], line=True, size=3, width=2, color="#2ca02c", label="finite volumes")
   p.show()

.. image:: _static/gallery/three_rods.png
   :alt: Three rods in a row, and the path of each end

Three rods that hang from each other and are let go from the side. The equations are for x and y of each end, together with the condition that every rod keeps its length:

.. code-block:: python

   X, Y = [[UnknownFunction(f"{name}{k}", "t") for k in (1, 2, 3)] for name in "xy"]
   rod = lambda j, k: lambda t: (X[k](t) - X[j](t))**2 + (Y[k](t) - Y[j](t))**2 - 1
   L = Lagrangian(lambda t: sum((derivative(x)(t)**2 + derivative(y)(t)**2)/2 - 9.81*y(t) for x, y in zip(X, Y)),
                  zero=[lambda t: X[0](t)**2 + Y[0](t)**2 - 1, rod(0, 1), rod(1, 2)])
   start = {"x1": 1, "x2": 2, "x3": 3, "y1": 0, "y2": 0, "y3": 0, "dy1": 0, "dy2": 0, "dy3": 0}
   s = solve_dae(DAE.from_lagrangian(L), 0, start, precision=8)
   states = [s.state(Num(k)/100) for k in range(251)]
   p = Plot(title="Three rods, 2.5 seconds", x=(-4.2, 4.2), y=(-3.3, 1.5), legend=False)
   for k, color in ((1, "#1f77b4"), (2, "#ff7f0e"), (3, "#2ca02c")):
       p.points([(v[f"x{k}"], v[f"y{k}"]) for v in states], line=True, size=1, width=2, color=color)
   p.points([(0, 0)] + [(states[-1][f"x{k}"], states[-1][f"y{k}"]) for k in (1, 2, 3)], line=True, size=12, width=4, color="#444444")
   p.show()

.. image:: _static/gallery/separating.png
   :alt: Vertical stripes in two colors that form at the bottom, and some of them vanish further up

A mixture that separates by itself. Time goes up. At first there are many thin stripes, and then some of them vanish and the others grow:

.. code-block:: python

   def mixture(t, x, u, w, D):
       return [D(u, "t") - D(w, "x", "x"), w - u**3 + u + 0.0005*D(u, "x", "x")]
   start = lambda x: sum(sin(2*pi()*k*x + k*k)/50 for k in range(1, 12))
   s = solve_pdae(mixture, (0, 1), [start, None], 0.15, {"u": periodic(), "w": periodic()}, error=0.05)
   p = Plot(title="Cahn and Hilliard's equation", x=(0, 1), y=(0, 0.15), y_label="time", legend=False)
   p.heatmap(lambda x, t: s["u"](t, x), x=(0, 1), y=(0, 0.15), colors="viridis")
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

.. image:: _static/gallery/fractional_equation.png
   :alt: Five curves that start at 1. The first ones fall to 0, and the later ones swing more and more

The equation "the derivative of y is -y", for orders from 1/2 to 2. It goes from something that dies out to
something that swings:

.. code-block:: python

   p = Plot(title="D^q y = -y", x=(0, 15), y=(-1.1, 1.1))
   for q in ("0.5", "1", "1.5", "1.8", "2"):
       start = [1] if Num(q) <= 1 else [1, 0]
       p.function(solve_fde(lambda t, y: -y, q, 0, start), x=(0, 15), label=f"q = {q}")
   p.show()

.. image:: _static/gallery/lorenz.png
   :alt: The two wings of the Lorenz attractor

The Lorenz attractor:

.. code-block:: python

   p = Plot(dimensions=3, title="The Lorenz attractor")
   s, r, b = p.slider("s", 10, 0, 30), p.slider("r", 28, 0, 60), p.slider("b", Num(8)/3, 0, 6)
   p.trajectory(lambda x, y, z: [s*(y - x), x*(r - z) - y, x*y - b*z], (1, 1, 1), width=1.5)
   p.show()

.. image:: _static/gallery/pendulum.png
   :alt: Lines that swirl into three black dots, with two rings between them

A pendulum with friction. The filled points are stable, and the hollow ones are the pendulum upside down:

.. code-block:: python

   pendulum = lambda x, y: [y, -sin(x) - y/5]
   p = Plot(x=(-8, 8), y=(-4, 4), x_ticks="pi", title="A pendulum")
   p.flow(pendulum)
   p.resting_points(pendulum, size=12)
   p.show()

.. image:: _static/gallery/bifurcation.png
   :alt: A line that splits in two, again and again, until it fills a whole part of the plot

The numbers that ``x = r*x*(1 - x)`` comes back to, for each r. Zoom in to see small copies of the whole:

.. code-block:: python

   p = Plot(x=(2.8, 4), y=(0, 1), x_label="r")
   p.bifurcation(lambda r, x: r*x*(1 - x), r=(2.8, 4))
   p.show()

.. image:: _static/gallery/late_reaction.png
   :alt: Four curves that start at 1. One goes straight to 0, one swings and dies out, one keeps swinging, and one swings more and more

``x'(t) = -x(t - d)`` for four delays d. The later it reacts, the more it swings, and from pi/2 on it doesn't stop:

.. code-block:: python

   last = DelaySystem(0, {1: -1}).stable_delays()[0][1]
   p = Plot(title=f"Too late from d = {last:.4} on", x=(0, 30), y=(-3, 4), x_label="time")
   for d, label in ((Num("0.3"), "d = 0.3"), (Num(1), "d = 1"), (last, "d = pi/2"), (Num("1.7"), "d = 1.7")):
       x = solve_dde(lambda t, x, late: -late, d, 0, 1, precision=10)
       p.function(x, x=(0, 30), width=3, label=label)
   p.show()

.. image:: _static/gallery/late_blood.png
   :alt: A tangle of loops that never close

A model for how the body makes blood cells, by Mackey and Glass. The body sees only 17 days later how many there are, and then the number never settles down. Here it is
against itself 17 days earlier:

.. code-block:: python

   x = solve_dde(lambda t, x, late: late/5/(1 + late**10) - x/10, 17, 0, "0.5", precision=8)
   p = Plot(title="Chaos from a delay", x=(0.2, 1.45), y=(0.2, 1.45), x_label="x(t)", y_label="x(t - 17)", legend=False)
   p.points([(x(t), x(t - 17)) for t in (Num(k)/2 for k in range(300, 2200))], line=True, size=0.5, width=1.5, color="#1f77b4")
   p.show()

.. image:: _static/gallery/both_ways.png
   :alt: Three curves that rise from 0 with corners on the way, and end at about a half

An equation that looks back and ahead, ``y'(t) = y(t - 1) - 2*y(t) + y(t + 1)``. It is 0 before the start and 1 after the end, and jumps up to 1 there:

.. code-block:: python

   p = Plot(title="Between the past and the future", x=(0, 5.5), y=(0, 0.8), x_label="time")
   for end in (1, 3, 5):
       y = solve_functional(lambda t, y: y(t - 1) - 2*y(t) + y(t + 1), 0, history=0, future=1, end=end, precision=8)
       p.function(y, x=(0, end - Num("0.001")), width=3, label=f"end = {end}")
   p.show()

Mechanics
---------

.. image:: _static/gallery/double_pendulum.png
   :alt: Two tangled curves that start together and then go different ways

A double pendulum, and one that starts a thousandth of a radian higher. These are the paths of their lower ends. They stay
together for a while, and then go different ways:

.. code-block:: python

   a, b = UnknownFunction("a", "t"), UnknownFunction("b", "t")
   first = lambda t: [sin(a(t)), -cos(a(t))]
   second = lambda t: [sin(a(t)) + sin(b(t)), -cos(a(t)) - cos(b(t))]
   double = Lagrangian.from_positions([(1, first), (1, second)],
                                      V=lambda t: 9.81*(first(t)[1] + second(t)[1]))
   p = Plot(title="Two double pendulums", x=(-2.5, 2.5), y=(-2.2, 1.6), equal=True)
   for start, color in ((2.2, "blue"), (2.201, "red")):
       motion = double.solve([start, 2.5], precision=8)
       places = [motion(Num(k)/100) for k in range(1001)]
       p.points([sin(u) + sin(v) for u, v in places], [-cos(u) - cos(v) for u, v in places],
                size=3, line=True, color=color, label=f"start at {start}")
   p.show()

.. image:: _static/gallery/tennis_racket.png
   :alt: Three curves. The middle one jumps between 1 and -1

A tennis racket that spins around its middle axis flips over again and again:

.. code-block:: python

   spin = RigidBody([1, 2, 3]).spin([0, 1, 0.001], precision=8)
   p = Plot(title="A tennis racket", x=(0, 60), y=(-1.3, 1.3), x_label="time")
   times = [Num(k)/10 for k in range(601)]
   omegas = [spin.omega(t) for t in times]
   for k, name in enumerate(["first axis", "middle axis", "third axis"]):
       p.points(times, [omega[k] for omega in omegas], size=3, line=True, label=name)
   p.show()

.. image:: _static/gallery/planets.png
   :alt: The orbits of the four inner planets, with a dot on each

The inner planets on December 25, 2026:

.. code-block:: python

   p = Plot(title="December 25, 2026", x=(-1.8, 1.8), y=(-1.8, 1.8), equal=True, legend=False)
   p.points([0], [0], size=16, color="orange")
   for name, color in (("mercury", "gray"), ("venus", "gold"), ("earth", "blue"), ("mars", "red")):
       orbit = celestial_body(name).orbit_on("2026-12-25")
       p.parametric(orbit.curve("au", dimensions=2), t=(0, 2*pi()), color=color, width=1.5)
       x, y, z = orbit.position(0).to("au").value
       p.points([x], [y], size=9, color=color)
       p.text(name, x + 0.02, y + 0.12, dot=False)
   p.show()

.. image:: _static/gallery/lagrange_points.png
   :alt: Contour lines around two bodies, with five points

Where a spacecraft can stay in place, for two bodies where one is ten times as heavy. The lines show the energy that it needs
to get somewhere:

.. code-block:: python

   system = RestrictedThreeBody(10, 1)
   p = Plot(title="Lagrange points", x=(-1.6, 1.6), y=(-1.4, 1.4), equal=True, legend=False)
   p.contours(lambda x, y: system.effective_potential(x, y), levels=[-2.4, -2, -1.8, -1.7, -1.6, -1.5, -1.47])
   p.points([-system.mu, 1 - system.mu], [0, 0], size=14, color="black")
   for name, (x, y) in system.lagrange_points().items():
       p.text(name, x, y, color="red")
   p.show()

Fractals
--------

.. image:: _static/gallery/mandelbrot.png
   :alt: The Mandelbrot set in black, with a bright edge on a blue background

The Mandelbrot set. The path shows where z goes for one c, which can be dragged:

.. code-block:: python

   p = Plot(title="The Mandelbrot set")
   m = p.mandelbrot()
   c = p.point("c", (-0.5, 0.5))
   m.orbit(c)
   p.show()

.. image:: _static/gallery/julia.png
   :alt: Spirals of orange and white on dark blue

One of its Julia sets:

.. code-block:: python

   p = Plot(title="The Julia set of -0.8 + 0.156i")
   p.julia(-0.8 + 0.156*I, colors="ice", detail=2)
   p.show()

.. image:: _static/gallery/burning_ship.png
   :alt: A ship with tall burning masts

The Burning Ship, close to the ship that it's named after:

.. code-block:: python

   p = Plot(x=(-1.81, -1.69), y=(-0.01, 0.08), x_axis=False, y_axis=False)
   p.burning_ship(colors="ember", detail=2)
   p.show()

.. image:: _static/gallery/newton.png
   :alt: Three colored areas, and between them chains of smaller areas in the same colors

Which of the three roots of z**3 - 1 Newton's method finds from each place:

.. code-block:: python

   p = Plot()
   p.newton(lambda z: z**3 - 1, detail=2)
   p.show()

.. image:: _static/gallery/sine_fractal.png
   :alt: A row of large spirals with smaller ones around them

A fractal from a formula of your own:

.. code-block:: python

   p = Plot(x=(-5, 5), y=(-3, 3))
   p.fractal(lambda z: (1 + 0.3*I)*sin(z), stop=lambda z: abs(imag(z)) > 50, colors="ice", detail=2)
   p.show()

.. image:: _static/gallery/fern.png
   :alt: A green fern whose leaves look like the whole fern

A fern, made of four smaller copies of itself. The first one is the stem:

.. code-block:: python

   p = Plot(x_axis=False, y_axis=False, grid=False)
   p.copies([lambda x, y: [0, 0.16*y],
             lambda x, y: [0.85*x + 0.04*y, -0.04*x + 0.85*y + 1.6],
             lambda x, y: [0.2*x - 0.26*y, 0.23*x + 0.22*y + 1.6],
             lambda x, y: [-0.15*x + 0.28*y, 0.26*x + 0.24*y + 0.44]], color="#2e7d32", detail=2, label="fern")
   p.show()

.. image:: _static/gallery/dragon.png
   :alt: A dragon curve with one half in orange and the other in blue

A dragon, which is two smaller dragons that are turned:

.. code-block:: python

   p = Plot()
   p.copies([lambda z: (1 + I)*z/2, lambda z: 1 - (1 - I)*z/2], colors="copies", detail=2, label="dragon")
   p.show()

.. image:: _static/gallery/seahorses.png
   :alt: Spirals with many arms, with dark lines through them

Far into the Mandelbrot set, with a dark line around its thin parts:

.. code-block:: python

   p = Plot(x=(-0.7445, -0.7425), y=(0.1310, 0.1325))
   p.mandelbrot(coloring="distance", detail=2)
   p.show()

.. image:: _static/gallery/deep_mandelbrot.png
   :alt: A blue disk with a white ring, and around it more of these on a dark red background

The same set, 1 followed by 29 zeros times larger. This takes a few seconds:

.. code-block:: python

   p = Plot(x=("-0.74364388703715870475219150612477", "-0.74364388703715870475219150610477"),
            y=("0.13182590420531197049313205637514", "0.13182590420531197049313205639514"))
   p.mandelbrot(colors="ice", detail=1.5)
   p.show()

Light and sound
---------------

.. image:: _static/gallery/antenna.png
   :alt: Red and blue rings that spread out from the middle to both sides, and get weak straight up

The electric field around a small upright antenna, in units where c is 1. The waves go to the sides, and none straight up. Move
the time to see them run:

.. code-block:: python

   antenna = field_of_dipole(electric=[0, 0, 1], frequency="0.5", medium=Medium.natural())
   p = Plot(title="The waves of an antenna", x=(-8, 8), y=(-5, 5))
   t = p.slider("t", 0, low=0, high=2, loop=True)
   p.heatmap(lambda x, z: atan(4*pi()*sqrt(x*x + z*z)*antenna.E(x, 0, z, t)[2]/5),
             colors="coolwarm", label="the upright part of E")
   p.show()

.. image:: _static/gallery/light_meets_glass.png
   :alt: A pulse in front of a wall of glass, and later a small upside-down pulse in front and a narrow one inside

A pulse of light runs into glass at x = 2. A small part comes back upside down, and the rest is slower and narrower inside:

.. code-block:: python

   glass = lambda x: 4 if x > 2 else 1
   light = simulate_light(lambda x: exp(-(x - 1)**2/0.02), 4, "7 ns", glass)
   p = Plot(title="Light meets glass", x=(0, 4), y=(-0.6, 1.2))
   p.region(lambda x, y: x > 2, label="glass with an index of 2")
   p.function(lambda x: light(x, 0), x=(0, 4), width=3, label="at the start")
   p.function(lambda x: light(x, "6 ns"), x=(0, 4), width=3, label="after 6 ns")
   p.show()

.. image:: _static/gallery/coatings.png
   :alt: The reflection of plain glass at 4 percent, and of two coatings that are lower in the middle

How much light glass reflects, without a coating, with one layer, and with three:

.. code-block:: python

   def reflected(layers):
       return lambda w: 100*thin_films(1, "1.52", layers, w/10**9).R

   coatings = {"plain glass": [], "one layer": [("1.38", "99.6 nm")],
               "three layers": [("1.38", "99.6 nm"), ("2.1", "131 nm"), ("1.63", "84.4 nm")]}
   p = Plot(title="Reflection in percent", x=(400, 750), y=(0, 5))
   for name, stack in coatings.items():
       p.function(reflected(stack), label=name)
   p.show()

.. image:: _static/gallery/drum_mode.png
   :alt: A round surface with hills and valleys that take turns around the middle

A drum in one of its modes, with two lines and one circle inside that stay still:

.. code-block:: python

   move = Drum(1, 1).shape(2, 2)
   p = Plot(dimensions=3, title="A mode of a drum", x=(-1, 1), y=(-1, 1), z=(-1, 1))
   t = p.slider("t", 0, low=0, high=2, loop=True)
   p.cylindrical(lambda r, theta: move(r, theta, t), r=(0, 1), gives="z", colors="plasma")
   p.show()

Fluids and beams
----------------

.. image:: _static/gallery/spinning_cylinder.png
   :alt: Lines of a flow that bend around a gray disk, over colors that show a low pressure above it

Air around a cylinder that spins clockwise. It is faster above the cylinder, so the pressure is lower there
and lifts it:

.. code-block:: python

   flow = PotentialFlow.cylinder(speed=1, radius=1, circulation=-6)
   p = Plot(x=(-3.5, 3.5), y=(-3, 3), equal=True, legend=False, x_axis=False, y_axis=False)
   p.heatmap(flow.pressure_coefficient, limits=(-6, 1))
   p.region(lambda x, y: x**2 + y**2 <= 1, color="#555555", fill=1)
   p.flow(lambda x, y: flow.velocity(x, y) if x**2 + y**2 > 1 else [0, 0], color="white")
   p.show()

.. image:: _static/gallery/wing.png
   :alt: A wing with lines of air that flow around it

Air around a wing, at an angle of 8 degrees:

.. code-block:: python

   wing = JoukowskiAirfoil(thickness=0.1, camber=0.1)
   p = Plot(title="A Joukowski airfoil", x=(-3.5, 3.5), y=(-3, 3), equal=True, legend=False,
            x_axis=False, y_axis=False)
   p.flow(lambda x, y: wing.velocity(x, y, attack=8), color="#1f77b4")
   p.parametric(wing.surface, t=(0, 360), color="black", width=3)
   p.show()

.. image:: _static/gallery/beam.png
   :alt: Two curves over a beam, one with straight parts and jumps and one that is bent

The shear force and the bending moment in a beam that sticks out over its right support:

.. code-block:: python

   beam = Beam("8 m", {0: "pin", "6 m": "roller"})
   beam = beam.distributed_load("2 kN/m", end="6 m").load("3 kN", at="8 m")
   p = Plot(title="Shear force (N) and bending moment (N m)", x=(-0.5, 8.5), y=(-9000, 9000))
   p.function(beam.curve("shear"), x=(0, 8), label="shear force")
   p.function(beam.curve("moment"), x=(0, 8), label="bending moment")
   p.show()

.. image:: _static/gallery/airfoil_pressure.png
   :alt: Two curves that meet at both ends: low pressure over a wing, and higher pressure under it

The pressure on a NACA 2412 wing at an angle of 6 degrees. Low pressure is up, as pilots draw it. The space
between the two sides is the lift:

.. code-block:: python

   wing = Airfoil.naca("2412")
   places, pressures = zip(*wing.pressures(attack=6))
   below, above = [], []
   for (x, y), c in zip(places, pressures):
       (above if len(below) + len(above) >= len(places)/2 else below).append((x, -c))
   p = Plot(title="Pressure coefficient, times -1", x=(-0.05, 1.05), y=(-1.2, 3))
   p.points(above, line=True, size=4, width=4, label="above the wing")
   p.points(below, line=True, size=4, width=4, label="below the wing")
   p.show()

.. image:: _static/gallery/rubber.png
   :alt: Three curves that start together. One gets flatter, and one goes steeply up near 6

How much force a rubber band needs, by three models. Only the last one knows that rubber has an end:

.. code-block:: python

   p = Plot(title="Force on a rubber band, by how many times longer it is", x=(1, 7), y=(0, 4))
   for name, rubber in (("neo-Hookean", HyperelasticMaterial.neo_hookean(0.4)),
                        ("Mooney-Rivlin", HyperelasticMaterial.mooney_rivlin(0.15, 0.05)),
                        ("Gent", HyperelasticMaterial.gent(0.4, 50))):
       lengths = [Num(n)/10 for n in range(10, 71)]
       p.points(lengths, [rubber.pull(x, nominal=True).value for x in lengths], line=True, size=4,
                width=4, label=name)
   p.show()

Plasmas
-------

.. image:: _static/gallery/tokamak.png
   :alt: Seven closed curves inside each other, shaped like the letter D

The surfaces that hold the plasma in a tokamak like ITER. Its axis is far to the left, and the pressure
pushes the innermost surfaces to the right:

.. code-block:: python

   ring = TokamakEquilibrium("6.2 m", "2 m", "5.3 T", "15 MA", elongation=1.7, triangularity=0.33)
   p = Plot(title="Magnetic surfaces, R and z in m", x=(3, 9.4), y=(-3.8, 3.8), equal=True, legend=False)
   for part in (0.02, 0.1, 0.25, 0.45, 0.7):
       p.points(ring.surface(part, 300), line=True, size=4, width=2, color="#1f77b4")
   p.points(ring.surface(1, 300), line=True, size=4, width=4, color="black")
   p.show()

.. image:: _static/gallery/fusion.png
   :alt: Three curves that rise with the temperature. The one for deuterium and tritium is far above the others

How fast nuclei fuse, for temperatures from 1 to 100 keV. Both axes show powers of 10. Deuterium and
tritium are the easiest:

.. code-block:: python

   p = Plot(title="Reactivity in 1e-22 cm^3/s, by temperature in keV", x=(0, 2), y=(0, 9))
   p.scale(x=log, y=log)
   heats = [Num(10)**(Num(n)/20) for n in range(41)]
   for name in ("D-T", "D-D", "D-He3"):
       rates = [fusion_reactivity(name, Quantity(T, "keV")).to("cm^3/s").value*10**22 for T in heats]
       p.points(heats, rates, line=True, size=4, width=4, label=name)
   p.show()

.. image:: _static/gallery/hartmann.png
   :alt: Four curves between two walls, a round one and others that get flatter in the middle

Liquid metal between two plates. The stronger the magnetic field across it, the flatter the flow, with thin
layers at the walls. Each curve is divided by its average speed:

.. code-block:: python

   p = Plot(title="Flow between plates, for Hartmann numbers", x=(-1, 1), y=(0, 1.8))
   for Ha in (0, 5, 20, 100):
       flow = HartmannFlow(half_width=1, field=Ha, viscosity=1, conductivity=1, slope=1)
       places = [Num(n)/100 for n in range(-100, 101)]
       p.points(places, [flow.speed(y)/flow.mean_speed for y in places], line=True, size=4, width=4,
                label=f"Ha = {Ha}")
   p.show()

Relativity
----------

.. image:: _static/gallery/light_and_black_hole.png
   :alt: Twenty rays come from the right toward a black disk. The outer ones bend around it, and the inner ones end in it

Light that comes past a black hole, in units of its mass. Rays that would pass closer than 5.2 fall in. The gray circle
is where light can go around:

.. code-block:: python

   hole = schwarzschild_spacetime(1, "eddington-finkelstein")       # these go through the horizon
   far = 16
   p = Plot(title="Light around a black hole", x=(-12, 14), y=(-10, 10), equal=True, legend=False)
   for y in range(1, 11):
       x = sqrt(Num(far**2 - y**2))
       ray = hole.light_ray([0, far, pi()/2, atan2(y, x)], [-x/far, 0, y/Num(far)**2], precision=6,
                            stop=lambda v, r, theta, phi: (r - 1)*(17 - r))
       points = []
       for n in range(81):
           v, r, theta, phi = ray(ray.end*n/80)
           points.append((r*cos(phi), r*sin(phi)))
       for side in (1, -1):                          # the same from the other side
           p.points([(x, side*y) for x, y in points], line=True, size=4, width=2.5, color="#ff7f0e")
   circle = [(cos(2*pi()*n/100), sin(2*pi()*n/100)) for n in range(101)]
   p.points([(3*x, 3*y) for x, y in circle], line=True, size=4, width=1.5, color="gray")
   for k in range(1, 21):
       p.points([(x*k/10, y*k/10) for x, y in circle], line=True, size=4, width=6, color="black")
   p.show()

.. image:: _static/gallery/shadows.png
   :alt: Four closed curves. One is a circle, and the others are flatter on the left side the faster the hole spins

The shadow of a black hole that spins, seen from the side. The faster it spins, the flatter it gets on the side that comes
toward us:

.. code-block:: python

   p = Plot(title="Shadows of black holes, in units of G*M/c^2", x=(-9, 11), y=(-6.5, 6.5), equal=True)
   for spin in ("0", "0.6", "0.9", "1"):
       p.points(BlackHole(1, spin=spin).shadow(90, 160), line=True, size=4, width=3, label=f"spin {spin}")
   p.show()

.. image:: _static/gallery/wormhole.png
   :alt: Two wide funnels that are joined at their narrow ends

A slice through Ellis' wormhole, bent into ordinary space so that all lengths on it are right. The two sides can be far
apart:

.. code-block:: python

   p = Plot(dimensions=3, title="A wormhole", equal=True)
   p.parametric(lambda l, phi: [sqrt(l**2 + 1)*cos(phi), sqrt(l**2 + 1)*sin(phi), asinh(l)],
                u=(-5, 5), v=(0, 2*pi()))
   p.show()

.. image:: _static/gallery/chirp.png
   :alt: A wave that gets faster and higher until it stops

The gravitational wave of two black holes that come together, like the first one that was ever measured. It ends when
they are at their last stable orbit:

.. code-block:: python

   pair = CompactBinary("36 Msun", "29 Msun", frequency="30 Hz")
   plus, cross = pair.waveform("410 Mpc")
   end = pair.time_to_merger().value - Quantity("8 ms").to("s").value
   p = Plot(title="Strain in 1e-21, by time in s", x=(0, 0.3), y=(-2.6, 2.6), legend=False)
   times = [end*n/1200 for n in range(1201)]
   p.points(times, [plus(t)*10**21 for t in times], line=True, size=4, width=2.5)
   p.show()

.. image:: _static/gallery/universes.png
   :alt: Three curves that all go through the point for today. The one for our universe goes up ever faster

How universes grow. All of them have the same size and speed today:

.. code-block:: python

   p = Plot(title="Size of the universe, by billions of years from now", x=(-15, 25), y=(0, 3))
   for name, matter, dark in (("ours", "0.315", "0.685"), ("matter only", 1, 0), ("empty", 0, 0)):
       world = Universe("67.4", matter, dark, radiation=0)
       points = []
       for n in range(1, 61):
           z = Num(20)/n - 1
           points.append(((world.age(z) - world.age()).to("Gyr").value, 1/(1 + z)))
       p.points(points, line=True, size=4, width=4, label=name)
   p.show()

Analysis and operators
----------------------

.. image:: _static/gallery/devils_staircase.png
   :alt: A staircase from 0 to 1 with endlessly many flat steps

The devil's staircase: the part of Cantor's measure that is to the left of x. It goes from 0 to 1, but its slope is 0 almost
everywhere:

.. code-block:: python

   mu = cantor_measure()
   x = [Num(n)/729 for n in range(730)]
   p = Plot(title="The devil's staircase", x=(0, 1), y=(0, 1), legend=False)
   p.points(x, [mu.cdf(t) for t in x], line=True, size=4, width=3)
   p.show()

.. image:: _static/gallery/unit_balls.png
   :alt: Five closed curves inside each other, from a star with four points to a square

All vectors of length 1, for different ideas of length. Below p = 1 the shape isn't convex, so that isn't a norm:

.. code-block:: python

   p = Plot(title="Where |x|_p = 1", x=(-1.6, 1.6), y=(-1.2, 1.2), equal=True)
   for k in ("0.5", "1", "2", "4", "20"):
       k, points = Num(k), []
       for n in range(361):
           a, b = cos(2*pi()*n/360), sin(2*pi()*n/360)
           size = (abs(a)**k + abs(b)**k)**(1/k)
           points.append((a/size, b/size))
       p.points(points, line=True, size=4, width=3, label=f"p = {k}")
   p.show()

.. image:: _static/gallery/numerical_range.png
   :alt: A smooth closed curve with five points inside

The numerical range of a matrix: all values of ``inner(x, A x)`` for x of length 1. It's always convex, and has the eigenvalues in it:

.. code-block:: python

   A = Matrix([[2, 1, 0, 0, I], [0, 2*I, 2, 0, 0], [0, 0, -2, 1, 0], [1, 0, 0, -2*I, 1], [0, 0, 0, 0, 0.5]])
   edge = numerical_range(A).boundary(240)
   p = Plot(title="A numerical range", x=(-4.5, 4.5), y=(-3, 3), equal=True)
   p.points([(z.real, z.imag) for z in edge + edge[:1]], line=True, size=4, width=3, label="edge of the numerical range")
   p.points([(z.real, z.imag) for z in eigenvalues(A)], size=9, label="eigenvalues")
   p.show()

.. image:: _static/gallery/toeplitz_symbol.png
   :alt: A closed curve with loops, and points on arcs inside of it

A Toeplitz operator has the same number along each diagonal. Its spectrum is the curve of its symbol, with all that the curve goes
around. The eigenvalues of its finite matrices are only on arcs inside, however large they are:

.. code-block:: python

   T = toeplitz_operator({-2: 1, 1: 1, 2: 0.4*I})
   curve = T.curve(300)
   p = Plot(title="Toeplitz operator and its first 40 rows", x=(-4, 4), y=(-2.6, 2.6), equal=True)
   p.points([(z.real, z.imag) for z in curve + curve[:1]], line=True, size=4, width=3, label="symbol")
   p.points([(z.real, z.imag) for z in eigenvalues(T.matrix(40))], size=6, label="eigenvalues of 40 rows")
   p.show()

.. image:: _static/gallery/anharmonic.png
   :alt: A steep valley with five horizontal levels, and a wave drawn on each

The lowest energies of a particle in the valley x**4, each with its wave:

.. code-block:: python

   H = SchrodingerOperator(lambda x: x**4)
   p = Plot(title="-u'' + x^4 u", x=(-3, 3), y=(0, 20), legend=False)
   p.function(lambda x: x**4, width=4)
   x = [Num(n)/20 for n in range(-56, 57)]
   for energy, u in H.eigenfunctions(5):
       p.points(x, [energy + 1.5*u(t) for t in x], line=True, size=4, width=3)
   p.show()

.. image:: _static/gallery/hofstadter.png
   :alt: A butterfly made of horizontal lines, with smaller butterflies inside

Hofstadter's butterfly: the energies of an electron on a lattice, by the strength of the magnetic field. For each fraction it's the
spectrum of an element of a rotation algebra:

.. code-block:: python

   p = Plot(title="Hofstadter's butterfly", x=(-4, 4), y=(0, 1), legend=False)
   for q in range(1, 24):
       for k in range(q//2 + 1):
           if gcd(k, q) == 1:
               for low, high in RotationAlgebra(f"{k}/{q}").bands():
                   for y in (Num(k)/q, 1 - Num(k)/q):
                       p.points([(low, y), (high, y)], line=True, size=4, width=2, color="#3b6fd4")
   p.show()

Ordinals, automata and computing
--------------------------------

.. image:: _static/gallery/hydra.png
   :alt: Trees next to each other, the first with a tall neck and later ones with many short heads

The game of Hercules and the Hydra. Every head that is cut off makes more grow, and still the ordinal below each one gets smaller, so
the hydra always loses:

.. code-block:: python

   p = Plot(title="Each cut makes the ordinal smaller", axes=False, grid=False, legend=False)
   p.draw(Hydra("((()(())))").play(3))
   p.show()

.. image:: _static/gallery/surreal_numbers.png
   :alt: A tree that starts at 0 and splits in two at each step, with the numbers 1, 2 and 1/2 on its branches

The first surreal numbers by their birthdays. Each has two children on the next day, the simplest numbers below and above it:

.. code-block:: python

   numbers = Surreal.born_by(4)
   place = {x: (k, -int(x.birthday())) for k, x in enumerate(numbers)}
   p = Plot(title="Surreal numbers of the first days", x=(-1, 31), y=(-4.6, 0.7), axes=False, grid=False, legend=False)
   for x in numbers:
       for sign in "+-":
           child = Surreal.from_signs(x.signs() + sign)
           if child in place:
               p.points([place[x], place[child]], line=True, size=5, color="#3b6fd4")
       p.text(str(x), place[x][0], place[x][1] + (0.2 if x.birthday() < 4 else -0.2), dot=False)
   p.show()

.. image:: _static/gallery/automaton.png
   :alt: Three circles with arrows between them that have 0 or 1 on them

A machine that reads a number in base 2 and accepts it if 3 divides it. The state is the remainder so far:

.. code-block:: python

   p = Plot(title="Is it divisible by 3?", axes=False, grid=False, legend=False)
   p.draw(FiniteAutomaton.divisible_by(3, base=2), size=14)
   p.show()

.. image:: _static/gallery/parse_tree.png
   :alt: A tree with E on top and the letters x + x * x at the ends

How a grammar makes ``x+x*x``, with the product inside of the sum:

.. code-block:: python

   G = Grammar("""
       E -> E + T | T
       T -> T * F | F
       F -> ( E ) | x""")
   p = Plot(title="x + x * x", axes=False, grid=False, legend=False)
   p.draw(G.parse("x+x*x"))
   p.show()

.. image:: _static/gallery/rule_30.png
   :alt: A triangle with stripes on the left and disorder on the right

Rule 30, from a single cell. Each row comes from the one above it by the same simple rule, and still the middle looks random:

.. code-block:: python

   rows = CellularAutomaton(30).run(steps=150)
   p = Plot(title="Rule 30", x=(-150, 150), y=(-151, 0), axes=False, grid=False, legend=False)
   p.heatmap(rows[::-1], x=(-150.5, 150.5), y=(-151, 0), colors="gray", smooth=False)
   p.show()

.. image:: _static/gallery/busy_beaver.png
   :alt: A growing triangle of stripes, with time going down

The tape of the busy beaver with 5 states in all of its 47176870 steps, with time going down. In the page you can zoom in on
any of them:

.. code-block:: python

   p = Plot(title="The busy beaver with 5 states")
   p.tape(busy_beaver(5), steps=50_000_000)
   p.show()

.. image:: _static/gallery/turing_steps.png
   :alt: Nine rows of cells with 0 and 1, one for each step, with an orange frame around the head

A Turing machine that adds 1 to a binary number. It goes to the right end, and then carries to the left:

.. code-block:: python

   add_one = TuringMachine({("right", "0"): ("0", "R", "right"), ("right", "1"): ("1", "R", "right"),
                            ("right", "_"): ("_", "L", "carry"), ("carry", "1"): ("0", "L", "carry"),
                            ("carry", "0"): ("1", "N", "done"), ("carry", "_"): ("1", "N", "done")}, accept="done")
   p = Plot(title="1011 + 1 = 1100")
   p.tape(add_one, "1011")
   p.show()

.. image:: _static/gallery/turing_running.png
   :alt: Circles for the states with arrows, and below them a tape with a marker at the head

The busy beaver with 4 states while it runs. In the page, press Play:

.. code-block:: python

   p = busy_beaver(4).animate(steps=107, title="The busy beaver with 4 states")
   p.sliders["step"].value = 60
   p.show()

.. image:: _static/gallery/turing_whole_tape.png
   :alt: Circles for the states with arrows, and below them the whole tape in 53 small cells with a marker at the head

The one with 5 states after 500 steps, with its whole tape instead of only the cells near the head. "Whole tape" and "Cells in
view" in the page change that too:

.. code-block:: python

   p = busy_beaver(5).animate(full=True, title="The busy beaver with 5 states")
   p.sliders["step"].value = 500
   p.show()

.. image:: _static/gallery/guessing_machine.png
   :alt: Five states with arrows from one to the next. At the first one there are two arrows for the sign 1, one of which leads back to it

This machine guesses. At each 1 it can go on, or claim that this is the third sign from the end, and check it:

.. code-block:: python

   third = NondeterministicTuringMachine([("look", "0", "0", "R", "look"), ("look", "1", "1", "R", "look"), ("look", "1", "1", "R", "two"),
                                          ("two", "0", "0", "R", "one"), ("two", "1", "1", "R", "one"), ("one", "0", "0", "R", "end"),
                                          ("one", "1", "1", "R", "end"), ("end", "_", "_", "N", "yes")], accept="yes")
   p = Plot(title="Is the third sign from the end a 1?", axes=False, grid=False, legend=False)
   p.draw(third)
   p.show()

.. image:: _static/gallery/quantum_walk.png
   :alt: A narrow hill around 0 for the ordinary walk, and a wide line with a high peak on the right for the quantum walk

Two walks with 60 steps. In the ordinary one a coin decides each step, and in the quantum one the coin is part of the machine. There ways can cancel each other, and it gets much
further:

.. code-block:: python

   h = 1/sqrt(2)
   quantum = QuantumTuringMachine([("right", "_", h, "_", "R", "right"), ("right", "_", h, "_", "L", "left"),
                                   ("left", "_", h, "_", "R", "right"), ("left", "_", -h, "_", "L", "left")]).after(60).places()
   p = Plot(title="Where a walk is after 60 steps", x=(-62, 62), y=(-0.01, 0.25))
   p.points([(x, Num(binomial(60, 30 + x//2))/2**60) for x in range(-60, 61, 2)], line=True, label="a coin for each step")
   p.points([(x, quantum.get(x, 0)) for x in range(-60, 61, 2)], line=True, label="a quantum coin")
   p.show()

Fourier analysis
----------------

.. image:: _static/gallery/gibbs.png
   :alt: A square wave, a sum of waves that swings past it at the jump, and a smoother sum that doesn't

Next to a jump the sum of a Fourier series swings past the function, however many waves it has. Fejér's averages of the sums
don't:

.. code-block:: python

   S = fourier_series(lambda x: 1 if x > 0 else -1, terms=15)
   p = Plot(title="A square wave from 15 waves", x=(-3.2, 3.2), y=(-1.5, 1.5))
   p.points([(-pi(), -1), (0, -1), (0, 1), (pi(), 1)], line=True, size=4, width=2, color="gray", label="square wave")
   p.function(S.formula(), width=3, label="sum")
   p.function(S.smoothed().formula(), width=3, label="Fejér's average")
   p.show()

.. image:: _static/gallery/spectrogram.png
   :alt: A map of time and frequency with a bright line that goes up and another that waves up and down

Two sounds at the same time, one that gets higher and one that goes up and down. The spectrogram shows which frequencies there are
at each moment:

.. code-block:: python

   t = [Num(k)/400 for k in range(1600)]
   data = [sin(2*pi()*(10*s + 10*s**2)) + sin(2*pi()*(140*s + 10*sin(3*s))) for s in t]
   S = short_time_fourier_transform(data, 128, step=16, rate=400)
   p = Plot(title="Spectrogram", x=(0, 4), y=(0, 200))
   p.heatmap(S.powers(), x=(0, 4), y=(0, 200), colors="plasma")
   p.show()

.. image:: _static/gallery/wavelets.png
   :alt: Two jagged curves that are 0 outside of a short stretch

Daubechies' shortest smooth wavelet, and the function whose copies make the smooth part. All their copies by whole steps, and in
all sizes by powers of 2, are orthogonal:

.. code-block:: python

   points = Wavelet("db2").table(8)
   p = Plot(title="The wavelet db2", x=(-0.3, 3.3), y=(-1.6, 2.1))
   p.points([(x, phi) for x, phi, psi in points], line=True, size=4, width=3, label="scaling function")
   p.points([(x, psi) for x, phi, psi in points], line=True, size=4, width=3, label="wavelet")
   p.show()

.. image:: _static/gallery/denoising.png
   :alt: Scattered points, and a clean line with four jumps through them

Noise taken away with wavelets. The jumps stay sharp, which a filter for frequencies can't do:

.. code-block:: python

   set_seed(3)
   true = [0]*70 + [2]*90 + [1]*150 + [3]*60 + [0.5]*142
   data = [a + b/4 for a, b in zip(true, normal_sample(512))]
   p = Plot(title="Noise taken away with wavelets", x=(0, 512), y=(-1, 4.5))
   p.points(list(range(512)), data, size=3, opacity=0.5, label="data")
   p.points(list(range(512)), wavelet_transform(data).denoised(), line=True, size=3, width=3, label="without noise")
   p.show()

Distributions
-------------

.. image:: _static/gallery/square_convolutions.png
   :alt: A square, a triangle and a round hill, each lower and wider than the one before

A square pulse, its convolution with itself, and that with the square once more. Each one is smoother than the one before:

.. code-block:: python

   square = Distribution(1, on=(-0.5, 0.5))
   triangle = square.convolve(square)
   hill = triangle.convolve(square)
   p = Plot(title="Convolutions of a square pulse", x=(-2, 2), y=(-0.1, 1.2))
   for T, name in ((square, "square"), (triangle, "square * square"), (hill, "square * square * square")):
       x = [Num(k)/50 + Num("0.001") for k in range(-100, 100)]
       p.points(x, [T(v) for v in x], line=True, size=4, width=3, label=name)
   p.show()

.. image:: _static/gallery/pushed_spring.png
   :alt: A curve that swings, higher after each of three short pushes

A weight on a spring that is pushed three times. The answer is the convolution of the force with the answer to a single hit:

.. code-block:: python

   E = fundamental_solution(lambda D: D**2 + 1)
   force = sum((Distribution(1, on=(a, a + 1)) for a in (1, 7, 13)), Distribution(0))
   y = E.convolve(force)
   x = [Num(k)/10 + Num("0.001") for k in range(250)]
   p = Plot(title="Three pushes in step with a spring", x=(0, 25), y=(-3.5, 5))
   p.points(x, [force(v) for v in x], line=True, size=4, width=2, label="force")
   p.points(x, [y(v) for v in x], line=True, size=4, width=3, label="place")
   p.show()

Numerical algebra
-----------------

.. image:: _static/gallery/narrow_order.png
   :alt: On the left points all over a square, on the right only along its diagonal

Where the numbers of a sparse matrix are, on the left in a random order, and on the right with its rows and columns in a better one.
Elimination only has to work inside the band:

.. code-block:: python

   set_seed(1)
   A = SparseMatrix.grid_laplacian(12, 12)
   A = A.permuted(random_sample(list(range(144)), 144))
   B = A.permuted(A.narrow_order())
   p = Plot(title="The same matrix in two orders", x=(-10, 320), y=(-160, 16), equal=True)
   p.points([v for v in A.points()], size=3, label="random order")
   p.points([(x + 165, y) for x, y in B.points()], size=3, label="narrow order")
   p.show()

.. image:: _static/gallery/conjugate_gradients.png
   :alt: Three lines that go down, the one without help the slowest

How far conjugate gradients are from solving 2500 equations after each step, as powers of 10. A preconditioner helps:

.. code-block:: python

   A = SparseMatrix.grid_laplacian(50, 50, fast=True)
   p = Plot(title="Digits won with each step", x=(0, 115), y=(-14, 4))
   for name, M in (("plain", None), ("incomplete", preconditioner(A)), ("ssor", preconditioner(A, "ssor", "1.8"))):
       s = conjugate_gradient(A, [1]*2500, precondition=M)
       p.points([(k, log(r)) for k, r in enumerate(s.residuals) if r], line=True, size=4, width=3, label=name)
   p.show()

Automatic differentiation
-------------------------

.. image:: _static/gallery/learning_to_aim.png
   :alt: Five paths of a ball, each one ending closer to a cross than the one before

A ball with air drag should be at the cross after 2 seconds. The first throw in gray misses by far. `ode_gradient` says how the end depends on the two parts of the speed, and each of the next
throws goes a step in that direction:

.. code-block:: python

   def flight(t, x, y, u, v):
       drag = sqrt(u*u + v*v)/20
       return Vector(u, v, -drag*u, -10 - drag*v)

   goal, u, v = (14, 6), Num(4), Num(9)
   miss = lambda x, y, u, v: (x - goal[0])**2 + (y - goal[1])**2
   p = Plot(title="Learning to aim", x=(-1, 22), y=(-3, 10), equal=True)
   for k in range(5):
       path = solve_ode(flight, 0, [0, 0, u, v], precision=8)
       p.points([tuple(path(Num(i)/10)[:2]) for i in range(21)], line=True, size=5 if k else 4, width=3, color="#888888" if k == 0 else None, label=f"throw {k + 1}")
       slopes = ode_gradient(flight, 0, [0, 0, u, v], 2, loss=miss, precision=8).initial
       u, v = u - slopes[2]/4, v - slopes[3]/4
   p.points([goal], shape="cross", size=14, color="black", label="goal")
   p.show()

Work in parts
-------------

.. image:: _static/gallery/split_disc.png
   :alt: A ring of points in four colors, one for each quarter

A ring of 1048 points is split into four parts of the same size, with as few connections between them as possible. So four processors can each work on one of them, and rarely have to
talk to each other:

.. code-block:: python

   places = [(x, y) for x in range(-20, 21) for y in range(-20, 21) if 64 < x*x + y*y < 400]
   near = set(places)
   ring = Graph([(v, w) for v in places for w in ((v[0] + 1, v[1]), (v[0], v[1] + 1)) if w in near])
   parts = split_graph(ring, 4)
   p = Plot(title=f"Only {len(parts.cut)} connections are cut", x=(-22, 30), y=(-22, 22), equal=True)
   for k, part in enumerate(parts.parts):
       p.points(part, size=7, label=f"processor {k + 1}")
   p.show()

Fast algorithms
---------------

.. image:: _static/gallery/hierarchical_blocks.png
   :alt: A square with small bright squares along its diagonal and larger and larger dark ones away from it

A matrix of forces between 512 points on a line. Far away from the diagonal, large blocks have such a low rank that hardly any numbers are needed (dark). Only next to the diagonal all of them
are kept (bright):

.. code-block:: python

   A = HierarchicalMatrix(lambda x, y: 1/(0.01 + abs(x - y)), [k/512 for k in range(512)], precision=6, leaf=16)
   share = [[0]*128 for _ in range(128)]                            # one cell for 4 x 4 numbers
   for i, j, n, m, rank in A.blocks:
       for a in range(i//4, (i + n)//4):
           for b in range(j//4, (j + m)//4):
               share[127 - a][b] = 100 if rank is None else 100*rank*(n + m)/(n*m)
   p = Plot(title="Percent of the numbers that are kept", x=(-20, 720), y=(-30, 580), equal=True)
   p.heatmap(share, x=(0, 512), y=(0, 512), limits=(0, 100), smooth=False)
   p.show()

Discrete mathematics
--------------------

.. image:: _static/gallery/josephus.png
   :alt: Points on slanted lines that begin again and again at the bottom

People stand in a circle, and every second or third one has to go until one is left. Which place is safe?

.. code-block:: python

   p = Plot(title="The safe place in the circle", x=(0, 130), y=(0, 165))
   for step, name in ((2, "every second one goes"), (3, "every third one goes")):
       p.points([(n, josephus(n, step)) for n in range(1, 129)], size=4, label=name)
   p.show()

Asymptotic series and small numbers
-----------------------------------

.. image:: _static/gallery/best_term.png
   :alt: Three lines that first go down and then up again, for larger x lower and later

How wrong the series of ``erfc(x)`` for large x is after each term, as powers of 10. It gets better up to a point and then worse, and for a
larger x that point comes later:

.. code-block:: python

   terms = asymptotic_series(lambda x: erfc(x)*exp(x**2), terms=41).terms
   p = Plot(title="Digits won with each term", x=(0, 42), y=(-18, 6))
   for x in (2, 4, 6):
       true, total, points = erfc(x)*exp(x**2), 0, []
       for n, term in enumerate(terms, 1):
           total += term(x)
           points.append((n, log(abs(total/true - 1))))
       p.points(points, line=True, size=5, width=3, label=f"x = {x}")
   p.show()

.. image:: _static/gallery/boundary_layers.png
   :alt: Three curves that rise from 0 at the left, faster and faster, and then go down together

The solution of eps*y'' + y' + y = 0 with y(0) = 0 and y(1) = 1. The smaller eps is, the thinner is the layer at the left:

.. code-block:: python

   p = Plot(title="A boundary layer", x=(0, 1), y=(0, 3))
   x = [(Num(k)/150)**2 for k in range(151)]
   for eps in (0.1, 0.03, 0.005):
       y = boundary_layer_solution(1, 1, 0, left=0, right=1, eps=eps, order=2)
       p.points(x, [y(t) for t in x], line=True, size=4, width=3, label=f"eps = {eps}")
   p.points(x, [y.outer(t) for t in x], line=True, size=4, width=2, color="gray", label="without the layer")
   p.show()

.. image:: _static/gallery/slow_vibration.png
   :alt: A wave that grows from small to a fixed size, between two smooth curves

Van der Pol's equation swings itself up. `multiple_scales` finds how the amplitude grows (red), without following each swing:

.. code-block:: python

   v = multiple_scales(lambda x, dx: (x**2 - 1)*dx)
   x = solve_ode(lambda t, x, dx: -x + 0.1*(1 - x**2)*dx, 0, [0.2, 0])
   t = [Num(k)/5 for k in range(401)]
   size = solve_ode(lambda t, a: 0.1*v.amplitude_rate(a), 0, 0.2)
   p = Plot(title="A vibration that grows by itself", x=(0, 80), y=(-3, 3), legend=False)
   p.points(t, [x(s) for s in t], line=True, size=4, width=2)
   for sign in (1, -1):
       p.points(t, [sign*size(s) for s in t], line=True, size=4, width=4, color="#d62728")
   p.show()

Green's functions
-----------------

.. image:: _static/gallery/mirror_charges.png
   :alt: Closed curves around a point between two walls that meet at 60 degrees, and the same around five more points outside

A charge at the right between two walls that meet at 60 degrees, and lines where its potential is the same. Five mirror images hold the walls
at 0, three with the opposite sign (gray) and two with the same (blue). What is outside of the walls is only there in the calculation:

.. code-block:: python

   G = method_of_images("laplace", angle=pi()/3)
   source = (2, 1)
   p = Plot(title="A charge and its mirror images", x=(-3.4, 4.6), y=(-2.6, 3), equal=True, legend=False)
   p.points([(9, 0), (0, 0), (5, 5*sqrt(3))], line=True, size=4, width=5, color="black")
   p.contours(G.formula(source), levels=[0.02, 0.05, 0.1, 0.2, 0.3], color="#1f77b4", width=2)
   p.contours(G.formula(source), levels=[-0.02, -0.05, -0.1, -0.2, -0.3], color="#bbbbbb", width=2)
   for sign, color in ((1, "#1f77b4"), (-1, "#888888")):
       p.points([s for s, strength in G.images(source) if strength == sign], size=10, color=color)
   p.show()

.. image:: _static/gallery/beam_push.png
   :alt: Three curves that go down from the left end, the lower the further right the push is

A beam that is clamped at the left and pushed down at one place. Each curve is Green's function for one place:

.. code-block:: python

   G = green_function(lambda D: D**4, left="clamped", right="free")
   x = [Num(k)/100 for k in range(101)]
   p = Plot(title="A beam that is pushed at s", x=(0, 1), y=(-0.36, 0.1))
   for s in (0.4, 0.7, 1):
       p.points(x, [-G(t, s) for t in x], line=True, size=4, width=4, label=f"s = {s}")
   p.points([(s, -G(s, s)) for s in (0.4, 0.7, 1)], size=10, color="black", label="the push")
   p.show()

Optimization
------------

.. image:: _static/gallery/workshop.png
   :alt: A colored region with four corners, slanted gray lines, and a red dot at its upper right corner

A table brings 30 and a chair 20. The blue region is what 40 boards and 60 hours allow. On each gray line the money is the same, and the last line that still
touches the region touches it at a corner:

.. code-block:: python

   P = LinearProgram("30*x + 20*y", ["2*x + y <= 40", "x + 2*y <= 60", "x >= 0", "y >= 0"], maximize=True)
   best = P.solve()
   p = Plot(title="Tables and chairs", x=(0, 30), y=(0, 40), x_label="tables", y_label="chairs")
   p.region(lambda x, y: (2*x + y <= 40) & (x + 2*y <= 60) & (x >= 0) & (y >= 0), label="possible")
   p.contours(lambda x, y: 30*x + 20*y, levels=[200, 400, 600], color="#999999", width=1, label="the same money")
   p.contours(lambda x, y: 30*x + 20*y, levels=[float(best.value)], color="#d62728", width=3, label="the most money")
   p.points([(float(c["x"]), float(c["y"])) for c in P.corners()], size=9, color="black", label="corners")
   p.points([(float(best["x"]), float(best["y"]))], size=14, color="#d62728", label="the best one")
   p.show()

.. image:: _static/gallery/ways_downhill.png
   :alt: Curved contour lines of a bent valley with four colored paths that lead to its lowest point

Four ways to walk down into the banana valley of Rosenbrock. Newton's method and BFGS learn how the valley bends. The steepest way down goes to the bottom of the
valley at once, but then goes on in tiny zigzags:

.. code-block:: python

   def banana(x, y):
       return (1 - x)**2 + 100*(y - x**2)**2
   p = Plot(title="Ways downhill", x=(-1.6, 1.4), y=(-0.5, 1.8))
   p.contours(banana, levels=[1, 4, 15, 50, 150, 400], color="#bbbbbb", width=1, label="the same height")
   for method, color in (("gradient", "#7f7f7f"), ("adam", "#ff7f0e"), ("bfgs", "#1f77b4"), ("newton", "#d62728")):
       path = descend(banana, ["-1.2", 1], method, steps=300)
       p.points(path.points, line=True, size=4, width=3, color=color, label=f"{method}: {path.steps} steps")
   p.points([(1, 1)], size=13, color="black", label="the lowest place")
   p.show()

Dynamical systems
-----------------

.. image:: _static/gallery/limit_cycle.png
   :alt: Paths from inside and outside that wind onto one closed black curve

Van der Pol's oscillator. Every path ends on the same closed one:

.. code-block:: python

   system = DynamicalSystem.van_der_pol()
   cycle = system.limit_cycle(1, 0)
   p = Plot(title=f"Van der Pol's oscillator, period {cycle.period:.6}", x=(-4.2, 4.2), y=(-4.2, 4.2), x_label="x", y_label="speed", legend=False)
   for start, color in (((0.05, 0), "#ff7f0e"), ((4, 4), "#1f77b4"), ((-4, -4), "#2ca02c"), ((-3, 4), "#9467bd"), ((3, -4), "#17becf")):
       p.points(system.points(*start, time=25, count=1500), line=True, size=0.5, width=2, color=color)
   p.points(cycle.points(400), line=True, size=0.5, width=6, color="black")
   p.show()

.. image:: _static/gallery/tangle.png
   :alt: A red and a blue curve that leave two corners and cross each other in ever longer loops

Where chaos comes from. A pendulum that is pushed at equal times rests upside down at the two black dots. Orbits leave them along the red curve and come to
them along the blue one. The two cross once, so they must cross again and again, in loops that get longer and thinner. Henri Poincaré saw this in 1890, and
didn't try to draw it:

.. code-block:: python

   f = IteratedMap.standard("1.2")
   p = Plot(title="A homoclinic tangle", x=(-0.6, 6.9), y=(-3.4, 3.4), x_label="angle", y_label="speed", legend=False)
   for x in (0, 2*pi()):
       for paths, color in ((f.stable_paths([x, 0], 22), "#1f77b4"), (f.unstable_paths([x, 0], 22), "#d62728")):
           for path in paths:
               p.points(path, line=True, size=0.5, width=2, color=color)
   p.points([(0, 0), (2*pi(), 0)], size=11, color="black")
   p.show()

.. image:: _static/gallery/rossler_section.png
   :alt: Points that lie nearly on one curve with a single top, like a hill

Each dot is one round of Rössler's system: how far out it is when it goes through a plane, and how far out the next time. The system has three unknowns, but
the dots lie on a curve with one top, like the logistic map. That is why its rhythm doubles in the same way:

.. code-block:: python

   section = DynamicalSystem.rossler().poincare_section(1, 1, 0, coordinate="x", count=1200)
   out = [-q[1] for q in section]
   p = Plot(title="From one round to the next", x=(2, 12), y=(2, 12), x_label="this time", y_label="next time")
   p.points(list(zip(out, out[1:])), size=5)
   p.function(lambda x: x, color="#999999", width=1)
   p.show()

.. image:: _static/gallery/rolling_air.png
   :alt: One line that splits into three branches, blue where stable and red where not

Lorenz's system describes air that is heated from below. ``follow_fixed_points`` finds where it rests for each temperature. Blue is stable. At 1 the air begins to roll,
to the left or to the right, and at 470/19 this gets unstable too. After that comes chaos:

.. code-block:: python

   def air(r, x, y, z):
       return [10*(y - x), x*(r - z) - y, x*y - 8*z/3]
   p = Plot(title="Rolling air", x=(0, 30), y=(-10, 10), x_label="temperature", y_label="rolling", legend=False)
   for start, first in ([0, 0, 0], 0), ([2, 2, 2], "2.5"), ([-2, -2, 2], "2.5"):
       for last in (30, "1.0001") if any(start) else (30,):
           branch = follow_fixed_points(air, start, (first, last))
           for stable, line in branch.pieces():
               p.points(line, line=True, size=0.5, width=4, color="#1f77b4" if stable else "#d62728")
           for b in branch.bifurcations:
               p.points([(b.parameter, b.x[0])], size=11, color="black")
               p.text(b.kind, b.parameter + Num("1.2"), b.x[0] + Num("0.9"), color="black", dot=False)
   p.show()

Approximation
-------------

.. image:: _static/gallery/equal_errors.png
   :alt: A red wave whose seven tops and valleys all touch two thin lines, a blue wave that goes a little further, and a gray curve that shoots up at the right

The error of three polynomials of degree 5 for the sine. Taylor's is perfect near 0 and bad far away. The best one spreads its error evenly: it touches the
two lines seven times, and no other polynomial stays between them. A Chebyshev series that is cut off is almost as good:

.. code-block:: python

   end = pi()/2
   best = best_polynomial(sin, 5, 0, end)
   series = ChebyshevSeries(sin, 0, end).truncated(5)
   million = 10**6
   p = Plot(title="Errors in millionths", x=(0, 1.62), y=(-25, 25))
   p.function(lambda x: (taylor(sin)(x) - sin(x))*million, x=(0, 1), color="#999999", label="Taylor")
   p.function(lambda x: (series(x) - sin(x))*million, x=(0, end), color="#1f77b4", label="Chebyshev series")
   p.function(lambda x: (best(x) - sin(x))*million, x=(0, end), color="#d62728", width=4, label="the best")
   p.implicit(lambda x, y: abs(y) - best.error*million, color="black", width=1, label="its largest error")
   p.show()

.. image:: _static/gallery/poles_of_a_corner.png
   :alt: Dots on the vertical axis that crowd together towards the middle

A fraction of polynomials can be close to ``abs(x)``, though that has a corner. It does it with poles above and below the corner, which get closer and closer to it.
So they are drawn with the logarithm of the distance:

.. code-block:: python

   p = Plot(title="Where the poles are", x=(0, 41), y=(-7, 1), x_label="number of the pole", y_label="log10 of its distance to the corner")
   for degree, color in ((10, "#2ca02c"), (20, "#ff7f0e"), (40, "#1f77b4")):
       r = rational_approximation(abs, degree=degree)
       sizes = sorted((abs(q) for q in r.poles()), reverse=True)
       p.points([(k + 1, ln(s)/ln(10)) for k, s in enumerate(sizes)], size=7, color=color, label=f"degree {degree}, error {r.error:.2}")
   p.show()

.. image:: _static/gallery/drawn_curve.png
   :alt: A smooth red curve that follows a gray zigzag line of numbered points

A curve that follows its control points, as in drawing programs. Move one, and only the curve nearby changes:

.. code-block:: python

   points = [(0, 0), (1, 3), (3, 3), (3, 0), (5, -1), (7, 1), (6, 4), (9, 4)]
   curve = BSpline.clamped(points)
   p = Plot(title="A B-spline curve", equal=True, x=(-1, 10), y=(-1.6, 4.6), legend=False)
   p.points(points, line=True, size=9, width=1, color="#999999")
   p.points([curve(Num(k)/200) for k in range(201)], line=True, size=0.5, width=5, color="#d62728")
   p.points([curve(t) for t in curve.knots], size=9, color="black")
   p.show()

Stochastic processes
--------------------

.. image:: _static/gallery/gambler.png
   :alt: Many zigzag lines that start at the same height and end at an upper or a lower line

Twelve players begin with 10 coins and bet one at a time until they have 30 or none. The game is fair, and on average one of three gets rich. It takes 200
bets on average:

.. code-block:: python

   game = MarkovChain.gamblers_ruin(30)
   chance, bets = game.hitting_chances(30)[10], game.hitting_times([0, 30])[10]
   p = Plot(title=f"Chance to win {chance}, and {bets} bets on average", x=(-25, 500), y=(-2, 34), x_label="bets", y_label="coins", legend=False)
   for seed in range(12):
       coins = game.simulate(10, 500, seed=seed)
       end = next((k for k, c in enumerate(coins) if c in (0, 30)), 500)
       color = "#2ca02c" if coins[end] == 30 else "#d62728" if coins[end] == 0 else "#999999"
       p.points(list(enumerate(coins[:end + 1])), line=True, size=0.5, width=2, color=color)
       p.points([(end, coins[end])], size=9, color=color)
   p.show()

.. image:: _static/gallery/random_curves.png
   :alt: A black curve through five dots inside a gray band that gets thin at the dots, with thin colored curves

Five points of a curve are known. A Gaussian process tells what the rest can look like. At each time it is between the gray lines with a chance of 95 %. Black is the
mean, and the thin lines are random curves that fit:

.. code-block:: python

   times, values = [0, 1, "2.5", 4, 6], [0, "1.2", "0.3", -1, "0.5"]
   curve = GaussianProcess.smooth(1).given(times, values)
   grid = [Num(k)/10 for k in range(-10, 81)]
   middle, sizes = [curve.mean(t) for t in grid], [2*curve.sd(t) for t in grid]
   p = Plot(title="What lies between five points", x=(-1, 8), y=(-3, 3), legend=False)
   p.points([(t, m + s) for t, m, s in zip(grid, middle, sizes)], line=True, size=0.5, width=2, color="#999999")
   p.points([(t, m - s) for t, m, s in zip(grid, middle, sizes)], line=True, size=0.5, width=2, color="#999999")
   for seed, color in enumerate(("#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd")):
       p.points(curve.simulate(grid, seed=seed + 1), line=True, size=0.5, width=1.5, color=color)
   p.points(list(zip(grid, middle)), line=True, size=0.5, width=4, color="black")
   p.points(list(zip(times, values)), size=12, color="#d62728")
   p.show()

.. image:: _static/gallery/two_valleys.png
   :alt: A jagged path that stays near 1 for a while, then jumps to -1 and back

Something in a valley with two lowest places, 1 and -1, that is pushed at random. It stays in one of them for a long time, and then a few pushes in a row bring it to the
other one. ``ItoProcess.time_between`` works out how long that takes on average:

.. code-block:: python

   X = ItoProcess(lambda t, x: x - x**3, "0.5")
   path = X.simulate(200, 1, 6000, seed=5)
   wait = X.time_between(4, 0, 1)
   p = Plot(title=f"From one valley to the hill between them: {wait:.3} on average", x=(0, 200), y=(-2, 2), x_label="time", legend=False)
   p.points(path, line=True, size=0.5, width=1, color="#1f77b4")
   p.function(lambda t: 0*t, color="#d62728", width=2)
   p.show()

.. image:: _static/gallery/same_noise.png
   :alt: Three jagged lines that follow each other, the ones with more steps closer together

One random path with the same noise, but with 8, 32 and very many steps. ``solve_sde`` doubles the number of steps until nothing changes anymore:

.. code-block:: python

   X = ItoProcess(lambda t, x: 3*sin(x), lambda t, x: 1 + cos(x)/2)
   noise = BrownianPath(seed=3)
   p = Plot(title="The same noise with more and more steps", x=(0, 2), y=(0.5, 4), x_label="time")
   exact = solve_sde(X, 2, 1, error="0.002", noise=noise)
   p.points(exact.points[::max(1, exact.steps//2048)], line=True, size=1, width=1.5, color="#999999", label=f"{exact.steps} steps")
   for steps, color in ((32, "#1f77b4"), (8, "#d62728")):
       p.points(solve_sde(X, 2, 1, steps=steps, noise=noise).points, line=True, size=6, width=2.5, color=color, label=f"{steps} steps")
   p.show()

.. image:: _static/gallery/crashes.png
   :alt: Light blue zigzag lines and a red one that rise slowly and fall straight down now and then

A price that grows 8 % a year on average, but crashes about every second year:

.. code-block:: python

   stock = JumpDiffusion.merton("0.08", "0.12", rate="0.5", mean="-0.35", sd="0.1")
   p = Plot(title="Prices with crashes", x=(0, 6), y=(0, 320), x_label="years", y_label="price", legend=False)
   for seed in range(12):
       p.points(stock.simulate(6, 100, 600, seed=seed), line=True, size=0.5, width=1.2, color="#9ecae1" if seed else "#d62728")
   p.points([(t, stock.mean(t, 100)) for t in range(7)], line=True, size=0.5, width=3, color="black")
   p.show()

.. image:: _static/gallery/stock_paths.png
   :alt: Blue zigzag lines that spread out from one point, and two red curves around them

A stock that goes up 8 % a year on average with a volatility of 25 %, forty times. Ninety of 100 paths are between the red lines at each time, and black is the
average:

.. code-block:: python

   stock = ItoProcess.geometric("0.08", "0.25")
   p = Plot(title="Forty ways for a price to go", x=(0, 3), y=(0, 280), x_label="years", y_label="price", legend=False)
   for seed in range(40):
       p.points(stock.simulate(3, 100, 300, seed=seed), line=True, size=0.5, width=1, color="#9ecae1")
   times = [Num(k)/20 for k in range(1, 61)]
   for part in ("0.05", "0.95"):
       p.points([(0, 100)] + [(t, stock.at(t, 100).quantile(part)) for t in times], line=True, size=0.5, width=3, color="#d62728")
   p.points([(t, stock.mean(t, 100)) for t in times], line=True, size=0.5, width=3, color="black")
   p.show()

Monte Carlo methods
-------------------

.. image:: _static/gallery/even_points.png
   :alt: Two squares with 512 dots each, on the left with holes and heaps, on the right evenly spread

Chance makes heaps and holes. Sobol's points on the right avoid both, which is why integrals from them are much better:

.. code-block:: python

   set_seed(3)
   dots = uniform_sample(1024)
   p = Plot(title="512 random points, and 512 even ones", x=(-0.1, 2.3), y=(-0.1, 1.2), legend=False, grid=False)
   p.points(list(zip(dots[::2], dots[1::2])), size=5, color="#d62728")
   p.points([(x + 1.2, y) for x, y in sobol_points(512, 2)], size=5, color="#1f77b4")
   p.show()

.. image:: _static/gallery/walk_in_a_density.png
   :alt: Blue dots that fill a bent banana shape

A walk through a density in the shape of a banana. It goes to each place as often as the density says, though it only knows its logarithm up to a constant:

.. code-block:: python

   banana = lambda x, y: -x**2/2 - 5*(y - x**2/2)**2
   chain = hamiltonian_sample(banana, [0, 0], count=3000, seed=1)
   p = Plot(title="3000 points from a banana", x=(-4, 4), y=(-1.5, 7))
   p.points(chain.points, size=3, color="#1f77b4", label="points")
   p.points(chain.points[:12], line=True, size=8, width=2, color="#d62728", label="the first 12")
   p.show()

Sums of divergent series
------------------------

.. image:: _static/gallery/divergent_averages.png
   :alt: Gray dots that jump up and down further and further, red dots that jump between two heights, and blue dots that go to a line

The running totals of 1 - 2 + 3 - 4 + ... in gray jump further and further. Their averages in red still jump, between 0 and 1/2. The averages of order 2 in blue go to
1/4, which is the sum of the series by Cesaro's method:

.. code-block:: python

   term = lambda n: (-1)**(n - 1)*n
   p = Plot(title=f"1 - 2 + 3 - 4 + ... = {cesaro_sum(term, 1)}", x=(0, 60), y=(-3, 3), x_label="terms", y_label="")
   for order, color, label in ((0, "#999999", "totals"), (1, "#d62728", "averages"), (2, "#1f77b4", "averages of order 2")):
       means = SummationMethod.cesaro(order).series_means(term, 60, 1)
       p.points(list(enumerate(means, 1)), line=order == 1, width=1, size=7, color=color, label=label)
   p.function(lambda n: 0*n + 0.25, color="black", width=1.5, label="1/4")
   p.show()

Integro-differential equations
------------------------------

.. image:: _static/gallery/poisoned_population.png
   :alt: Four curves that start together, one goes up to a level and stays there, and the others go up and then down to zero

A population in a closed box grows until there is no more room, as the gray curve shows. If its waste stays in the box and is poisonous, it dies out in the end, because y'
depends on the integral of y over the whole past:

.. code-block:: python

   p = Plot(title="y' = y*(1 - y - c*(integral of y)), y(0) = 0.05", x=(0, 20), y=(0, 1.1), x_label="time", y_label="population")
   for c, color in (("0", "#999999"), ("0.05", "#2ca02c"), ("0.2", "#1f77b4"), ("1", "#d62728")):
       y = solve_ide(lambda t, y, z: y*(1 - y - Num(c)*z), 1, 0, 0.05)
       p.points([(Num(k)/5, y(Num(k)/5)) for k in range(101)], line=True, size=4, width=3, color=color, label=f"c = {c}")
   p.show()

Symplectic geometry
-------------------

.. image:: _static/gallery/kept_area.png
   :alt: A disc of dots, and the same dots later, bent into a longer and longer shape around the center

A disc of pendulums that start with slightly different angles and speeds. The motion bends the disc more and more, but its area never changes, because the motion of an
energy keeps the symplectic form:

.. code-block:: python

   pendulum = lambda q, p: p**2/2 - cos(q)
   start = [(1.3 + 0.5*r*cos(a), 0.5*r*sin(a)) for r in (0.2, 0.4, 0.6, 0.8, 1) for a in (2*pi()*k/60 for k in range(60))]
   ends = [symplectic_flow(pendulum, point, 18, 360).points for point in start]
   p = Plot(title="The same area after 0, 2, 5.5 and 18 seconds", x=(-3.1, 3.1), y=(-2.2, 2.2), x_label="angle", y_label="speed")
   for k, color, label in ((0, "black", "0 s"), (40, "#1f77b4", "2 s"), (110, "#2ca02c", "5.5 s"), (360, "#d62728", "18 s")):
       p.points([path[k] for path in ends], size=3.5, color=color, label=label)
   p.show()

.. image:: _static/gallery/energy_drift.png
   :alt: A red line that climbs steadily and a blue line that stays flat

A planet for about 160 rounds, with about 126 steps each. With an ordinary method (Runge-Kutta, in red) the error of the energy grows with every round. With symplectic steps of the same
order it only goes up and down by less than half a millionth:

.. code-block:: python

   planet = lambda x, y, px, py: (px**2 + py**2)/2 - 1/sqrt(x**2 + y**2)
   time, steps = 628.0, 20000
   path = symplectic_flow(planet, [1, 0, 0, 0.8], time, steps)
   force = lambda v: (v[2], v[3], -v[0]/(v[0]**2 + v[1]**2)**1.5, -v[1]/(v[0]**2 + v[1]**2)**1.5)
   step = lambda v, k, h: tuple(a + h*b for a, b in zip(v, k))
   v, h, usual = (1.0, 0.0, 0.0, 0.8), time/steps, []
   for n in range(steps):
       if n % 100 == 0:
           usual.append((n*h, abs((v[2]**2 + v[3]**2)/2 - (v[0]**2 + v[1]**2)**-0.5 + 0.68)*1e6))
       a = force(v)
       b = force(step(v, a, h/2))
       c = force(step(v, b, h/2))
       d = force(step(v, c, h))
       v = tuple(x + h/6*(k + 2*l + 2*m + n) for x, k, l, m, n in zip(v, a, b, c, d))
   p = Plot(title="Error of the energy, in millionths", x=(0, time), y=(-8, 160), x_label="time", y_label="")
   p.points(usual, line=True, size=4, width=3, color="#d62728", label="Runge-Kutta")
   p.points([(t, abs(e + 0.68)*10**6) for t, e in list(zip(path.times, path.energies))[::100]], line=True, size=4, width=3, color="#1f77b4", label="symplectic")
   p.show()

Counting
--------

.. image:: _static/gallery/bracelets.png
   :alt: Thirteen rings of six beads in red and blue, sorted by the number of blue beads

All bracelets of 6 beads in two colors, if turning one around or over makes no difference:

.. code-block:: python

   p = Plot(title="The 13 bracelets of 6 beads", x=(-0.8, 6.8), y=(-2.9, 0.9), axes=False, grid=False, legend=False, equal=True)
   rings = sorted(necklaces(6, 2, flips=True), key=sum)
   for i, ring in enumerate(rings):
       x, y = (i % 7, 0) if i < 7 else (i - 7 + 0.5, -1.5)
       places = [(x + 0.35*sin(pi()*k/3), y + 0.35*cos(pi()*k/3)) for k in range(6)]
       p.points(places + places[:1], line=True, size=1, width=2, color="#999999")
       for bead, color in enumerate(("#d62728", "#1f77b4")):
           some = [place for place, b in zip(places, ring) if b == bead]
           if some:
               p.points(some, size=13, color=color)
   p.show()

.. image:: _static/gallery/random_trees.png
   :alt: Three jagged mountain ranges in different colors that begin and end at height 0

Three trees with 1000 vertices, where all trees of this size had the same chance. Walk around a tree and draw how far you are from the root:

.. code-block:: python

   Z = CombinatorialClass()
   trees = CombinatorialClass.recursive(lambda T: Z * T.sequences())
   p = Plot(title="Walks around random trees with 1000 vertices", x=(0, 2000), y=(0, 75), x_label="steps", y_label="distance from the root", legend=False)
   for seed, color in ((1, "#1f77b4"), (4, "#d62728"), (5, "#2ca02c")):
       heights, waiting = [], [(trees.random(1000, seed=seed), 0)]
       while waiting:
           tree, height = waiting.pop()
           heights.append(height)
           if tree:
               for branch in reversed(tree[1]):
                   waiting += [(None, height), (branch, height + 1)]
       p.points(list(enumerate(heights)), line=True, size=0.5, width=1.5, color=color)
   p.show()

Clifford theory
---------------

.. image:: _static/gallery/clifford_splitting.png
   :alt: Seven vertices above, five below in three groups, and lines from each one above to those below that are in it

The characters of SL(2, 3) above, and those of the quaternion group inside it below, with their degrees. Lines show what is in a character if only the subgroup is left. The last
three below are turned into each other by the whole group, so a character above has all or none of them:

.. code-block:: python

   G = special_linear_group(2, 3)
   C = CliffordTheory(G, next(N for N in G.normal_subgroups() if N.order() == 8))
   above, below = list(G.character_table()), [theta for orbit in C.orbits() for theta in orbit]
   p = Plot(title="Characters of SL(2, 3) over Q8", x=(-0.6, 6.8), y=(-0.5, 2.7), axes=False, grid=False, legend=False)
   place = dict(zip(sorted(below, key=lambda t: (len(C.orbit(t)), t.degree)), [1, 3.5, 5.2, 5.8, 6.4]))
   order = sorted(above, key=lambda chi: place[C.split(chi).orbit[0]])
   for i, chi in enumerate(order):
       for theta in C.split(chi).orbit:
           p.points([(i, 2), (place[theta], 0)], line=True, size=1, width=2, color="#999999")
   for i, chi in enumerate(order):
       p.text(str(chi.degree), i, 2)
       p.points([(i, 2)], size=16, color="#1f77b4")
   for theta, x in place.items():
       p.text(str(theta.degree), x, 0)
       p.points([(x, 0)], size=16, color="#d62728" if len(C.orbit(theta)) > 1 else "#2ca02c")
   p.show()

High precision
--------------

.. image:: _static/gallery/digits_lost.png
   :alt: A red line that goes down from 50 to 0, and a blue line at 0

Two formulas for the same function. The first takes the difference of two numbers that are nearly the same for a small x, and loses two digits each time x gets 10 times
smaller. With 50 digits, nothing is left when x gets to about 10**-25. Here x is 10**k/3:

.. code-block:: python

   p = Plot(title="Wrong digits out of 50, for x = 10**k/3", x=(-31, 11), y=(-4, 72), x_label="k")
   for f, color, label in ((lambda x: 1 - cos(x), "#d62728", "1 - cos(x)"), (lambda x: 2*sin(x/2)**2, "#1f77b4", "2 sin(x/2)**2")):
       p.points([(k, digits_lost(f, Num(10)**k/3)) for k in range(-30, 1)], line=True, size=7, width=2, color=color, label=label)
   p.show()

Quantum mechanics
-----------------

.. image:: _static/gallery/hydrogen_orbital.png
   :alt: Two blue spots above and below the middle and two red ones beside it, and four smaller ones inside with the colors the other way around

The wave function of an electron in hydrogen with n = 4, l = 2 and m = 0, on a cut through the nucleus. It's above 0 where it's red and below 0 where it's blue. Lengths are in
Bohr radii:

.. code-block:: python

   psi = HydrogenAtom().state(4, 2, 0)
   def cut(x, z):
       r = sqrt(x*x + z*z) + 1e-9
       return r * psi(r, acos(z/r), 0).real
   p = Plot(title="r times the wave function 4d of hydrogen", x=(-38, 38), y=(-38, 38), x_label="x", y_label="z", equal=True, legend=False)
   p.heatmap(cut, colors="coolwarm", limits=(-0.18, 0.18), detail=2)
   p.show()

.. image:: _static/gallery/electron_cloud.png
   :alt: Many points in space that make two thick lobes around an empty middle

Where the electron is found if you look at 3000 atoms in the same state, here with n = 2, l = 1 and m = 0:

.. code-block:: python

   x, y, z = zip(*HydrogenAtom().state(2, 1, 0).sample(3000, seed=1))
   p = Plot(dimensions=3, title="3000 electrons in the state 2p", x=(-10, 10), y=(-10, 10), z=(-10, 10), axes=False, legend=False)
   p.points(x, y, z, size=2.5, color="#1f77b4", opacity=0.6)
   p.show()

.. image:: _static/gallery/quantum_wall.png
   :alt: A bell moves to a low wall, makes ripples there, and then there are two bells that move apart

A particle flies to a wall that is a bit higher than its energy. Afterwards it's on both sides, until somebody looks. The wall is drawn 10 times lower than it is:

.. code-block:: python

   wall = lambda x: 2.2*exp(-x**2)
   packet = WaveFunction.packet(at=-8, width=1, momentum=2)
   p = Plot(title="The density of a particle that meets a wall", x=(-18, 18), y=(0, 0.45), x_label="x")
   p.function(lambda x: wall(x)/10, color="#999999", width=2, label="wall")
   for t, color in ((0, "#1f77b4"), (4, "#ff7f0e"), (8, "#2ca02c")):
       p.function((packet.evolve(t, wall) if t else packet).density, color=color, width=2.5, label=f"time {t}")
   p.show()

.. image:: _static/gallery/two_walls.png
   :alt: A line that rises slowly, and another one with three narrow peaks up to 1

How much gets through one wall of the height 5, and through two of them with a gap between. At some energies the waves in the gap add up, and everything gets through:

.. code-block:: python

   one = PiecewisePotential([0, 1], [0, 5, 0])
   two = PiecewisePotential([0, 1, 3, 4], [0, 5, 0, 5, 0])
   p = Plot(title="What gets through a wall", x=(0, 9), y=(0, 1.05), x_label="energy", y_label="part that gets through")
   p.function(lambda E: one.transmission(E), color="#1f77b4", width=2.5, label="one wall")
   p.function(lambda E: two.transmission(E), color="#d62728", width=2.5, label="two walls")
   p.show()

.. image:: _static/gallery/wave_around_post.png
   :alt: A bright horseshoe that is open to the right, and weaker arcs to the left of it

The same in the plane: a particle came from the left and met a round post at 0. Some of it comes back, and the rest flows around:

.. code-block:: python

   post = lambda x, y: 6*exp(-(x**2 + y**2)*2)
   later = WaveFunction.packet(at=[-6, 0], width=[1, 1.5], momentum=[3, 0]).evolve(2.6, post)
   p = Plot(title="A particle that meets a post", x=(-6, 7), y=(-6, 6), x_label="x", y_label="y", equal=True, legend=False)
   p.heatmap(lambda x, y: later.density(x, y), colors="viridis")
   p.show()

.. image:: _static/gallery/quantum_paths.png
   :alt: Four rugged lines that go up and down and end where they began

Some of the paths whose sum is the quantum mechanics of a particle on a spring, at a low temperature. The gray lines show the spread of a particle at the
lowest energy:

.. code-block:: python

   paths = PathIntegral(lambda x: x**2/2).sample(8, count=4, slices=300, seed=3)
   p = Plot(title="Paths of a particle on a spring", x=(0, 8), y=(-2.6, 2.6), x_label="imaginary time", y_label="x", legend=False)
   for path, color in zip(paths, ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728")):
       p.points([(8*Num(k)/300, x) for k, x in enumerate(path)], line=True, size=0.5, width=1.5, color=color)
   for x in (-sqrt(Num(1)/2), sqrt(Num(1)/2)):
       p.points([(0, x), (8, x)], line=True, size=0.5, width=2, color="#999999")
   p.show()

Atoms, molecules and their light
--------------------------------

.. image:: _static/gallery/shells_of_argon.png
   :alt: A line with three peaks: a narrow and a wider one that are equally high, and a low wide one

Where the 18 electrons of argon are, by the method of Hartree and Fock. The three shells can be seen:

.. code-block:: python

   argon = HartreeFock("Ar")
   p = Plot(title="The electrons of argon", x=(0, 4), y=(0, 25), x_label="distance from the nucleus in Bohr radii", y_label="electrons per Bohr radius", legend=False)
   p.function(lambda r: 4*pi()*r*r*argon.density(r) if r > 0 else 0, color="#1f77b4", width=2.5)
   p.show()

.. image:: _static/gallery/rubidium_in_a_field.png
   :alt: Three and five lines that start at two points and spread out to the right, where they make two bundles of four

The two lowest levels of rubidium in a magnetic field. F = 1 is blue and F = 2 red. On the left the electron and the nucleus are coupled, and on the right each one turns on its own:

.. code-block:: python

   rubidium = CoupledLevels("1/2", "3/2", 3417.341, g_J=2.00233, g_I=-0.000995)
   fields = [Num(k)/50 for k in range(61)]
   states = [{(s.F, s.m): s.energy.value/1000 for s in rubidium.in_field(B)} for B in fields]
   p = Plot(title="Rubidium 87 in a magnetic field", x=(0, 1.2), y=(-22, 20), x_label="tesla", y_label="GHz", legend=False)
   for F, color in ((1, "#1f77b4"), (2, "#d62728")):
       for m in range(-F, F + 1):
           p.points([(B, s[F, m]) for B, s in zip(fields, states)], line=True, size=0.5, width=2, color=color)
   p.show()

.. image:: _static/gallery/hydrogen_molecule_ion.png
   :alt: Two curves that fall steeply on the left. The lower one has a minimum near 2 and the upper one keeps falling

Why atoms stick together: the exact energy of one electron and two protons. In the lowest state (blue) it has a minimum, and in the next one (red) the protons push
each other away. The gray line is an atom with a proton far away:

.. code-block:: python

   distances = [Num(k)/10 for k in range(5, 81)]
   p = Plot(title="One electron and two protons", x=(0.5, 8), y=(-0.65, 0.1), x_label="distance in Bohr radii", y_label="energy in hartrees", legend=False)
   for inner, color in ((0, "#1f77b4"), (1, "#d62728")):
       p.points([(R, HydrogenMoleculeIon(R).energy(inner=inner)) for R in distances], line=True, size=0.5, width=2.5, color=color)
   p.points([(0, -0.5), (8, -0.5)], line=True, size=0.5, width=1.5, color="#999999")
   p.show()

.. image:: _static/gallery/spectrum_of_hcl.png
   :alt: Two groups of sharp peaks with a gap in the middle

What a cell with the gas hydrogen chloride takes out of infrared light. Each peak is another rotation:

.. code-block:: python

   band = vibrational_spectrum("HCl")
   p = Plot(title="Hydrogen chloride in the infrared", x=(2600, 3100), y=(0, 0.26), x_label="wave number in 1/cm", y_label="absorption", legend=False)
   p.function(lambda x: band.at(x, gauss=1, lorentz=2.5), color="#1f77b4", width=1.5)
   p.show()

Molecules from first principles, and reactions
----------------------------------------------

.. image:: _static/gallery/breaking_hydrogen.png
   :alt: Three curves that fall to the same minimum. On the right one goes far up, one stays flat, and one lies lowest

Two hydrogen atoms that are pulled apart. Hartree and Fock's method with pairs of electrons (red) can't break the bond. With an orbital for each spin (orange) the end is right,
and all configurations together (blue) are right everywhere:

.. code-block:: python

   def atoms(r):
       return [("H", 0, 0, 0), ("H", 0, 0, r)]
   distances = [Num(k)/20 for k in range(8, 91)]
   p = Plot(title="Breaking the bond of hydrogen", x=(0.3, 4.5), y=(-1.2, -0.7), x_label="distance in angstrom", y_label="energy in hartrees", legend=False)
   ways = [("#d62728", lambda r: MolecularHartreeFock(atoms(r), "6-31G**")),
           ("#ff7f0e", lambda r: MolecularHartreeFock(atoms(r), "6-31G**", unrestricted=True)),
           ("#1f77b4", lambda r: ConfigurationInteraction(atoms(r), basis="6-31G**"))]
   for color, way in ways:
       p.points([(r, way(r).energy) for r in distances], line=True, size=0.5, width=2.5, color=color)
   p.show()

.. image:: _static/gallery/benzene_orbital.png
   :alt: Two red and two blue spots that are spread over a ring of six atoms

One of the two highest orbitals of benzene that have electrons, half an angstrom above the ring. The black points are the carbon atoms:

.. code-block:: python

   benzene = MolecularHartreeFock("benzene")
   psi = benzene.orbital(20)
   places = [Num(k)/10 - 4 for k in range(81)]
   p = Plot(title="An orbital of benzene", x=(-4, 4), y=(-4, 4), x_label="angstrom", y_label="angstrom", equal=True, legend=False)
   p.heatmap([[psi(x, y, 0.5) for x in places] for y in places], x=(-4, 4), y=(-4, 4), colors="coolwarm", limits=(-0.2, 0.2))
   p.points([(x, y) for s, (x, y, z) in zip(benzene.molecule.symbols, benzene.molecule.places) if s == "C"], color="black", size=7)
   p.show()

.. image:: _static/gallery/over_the_pass.png
   :alt: A map with three dark valleys, and a white line that leads from one over two passes to another one

A landscape of energies with three valleys. The white line is the easiest way between them, and the crosses are the two transition states:

.. code-block:: python

   surface = muller_brown_surface()
   passes = [[-0.822, 0.624], [0.212, 0.293]]
   p = Plot(title="The easiest way over the passes", x=(-1.5, 1.2), y=(-0.3, 2), legend=False)
   p.contours(surface.function, levels=[-140 + 15*k for k in range(17)], filled=True, colors="viridis", limits=(-145, 100))
   for start in passes:
       p.points([(x[0], x[1]) for x in surface.reaction_path(start).points], line=True, size=0.5, width=3, color="white")
   p.points([tuple(surface.saddle(start)) for start in passes], shape="cross", size=14, color="#d62728")
   p.show()

.. image:: _static/gallery/brusselator.png
   :alt: Two curves that go up and down again and again, one with sharp peaks

A mixture that never comes to rest: the Brusselator, four reactions whose amounts go up and down forever. X is blue and Y red:

.. code-block:: python

   mixture = ReactionNetwork({"0 -> X": 1, "2 X + Y -> 3 X": 1, "X -> Y": 3, "X -> 0": 1}).solve({"X": 1, "Y": 1})
   times = [Num(k)/10 for k in range(401)]
   p = Plot(title="The Brusselator", x=(0, 40), y=(0, 6), x_label="time", y_label="amount", legend=False)
   for name, color in (("X", "#1f77b4"), ("Y", "#d62728")):
       p.points([(t, mixture(t)[name]) for t in times], line=True, size=0.5, width=2.5, color=color)
   p.show()

Nuclei and crystals
-------------------

.. image:: _static/gallery/nilsson_levels.png
   :alt: Lines that start together in a few points in the middle and spread out to both sides

The orbits of protons in a nucleus that is stretched (to the right) or pressed flat (to the left). In the middle it's round, and the gaps there are the magic numbers:

.. code-block:: python

   model = NilssonModel("p")
   lines = {}
   for k in range(-15, 16):
       for orbit in model.levels(Num(k)/50, 4):
           lines.setdefault((orbit.name, orbit.parity), []).append((Num(k)/50, orbit.energy))
   p = Plot(title="Nilsson's levels", x=(-0.3, 0.3), y=(2, 5.6), x_label="deformation", y_label="energy in hbar omega", legend=False)
   for (name, parity), points in lines.items():
       p.points(points, line=True, size=0.5, width=2, color="#1f77b4" if parity > 0 else "#d62728")
   p.show()

.. image:: _static/gallery/nuclides.png
   :alt: A long narrow band of colored points from the lower left to the upper right, with black ones along its middle

All nuclides with a known half-life. The black ones are stable, and the brighter a color, the shorter they live. Light nuclei have as many neutrons as protons, heavy ones more:

.. code-block:: python

   colors = ["#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"]
   groups = {"#000000": [x for x in Nuclide.known() if x.stable]}
   for x in Nuclide.known():
       if x.half_life:
           power = log(x.half_life.to("s").value, 10)
           groups.setdefault(colors[sum(power < limit for limit in (7, 3, 0, -3))], []).append(x)
   p = Plot(title="Chart of nuclides", x=(0, 180), y=(0, 120), x_label="neutrons", y_label="protons", legend=False)
   for color, found in groups.items():
       p.points([(x.N, x.Z) for x in found], size=3.5, color=color)
   p.show()

.. image:: _static/gallery/technetium.png
   :alt: A curve that falls, and one that rises from 0 and then falls together with it

Molybdenum-99 (blue) decays into technetium-99m (red), which hospitals wash out each morning. After a day there is enough again:

.. code-block:: python

   chain = DecayChain({"Mo-99": ("65.9 h", {"Tc-99m": "0.875", "Tc-99": "0.125"}), "Tc-99m": ("6.01 h", "Tc-99")})
   hours = range(0, 121, 2)
   found = [chain.activity({"Mo-99": 1e15}, Quantity(t, "h")) for t in hours]
   p = Plot(title="Technetium for hospitals", x=(0, 120), y=(0, 3.1), x_label="hours", y_label="decays per second, in billions", legend=False)
   for name, color in (("Mo-99", "#1f77b4"), ("Tc-99m", "#d62728")):
       p.points([(t, activity[name].value/10**9) for t, activity in zip(hours, found)], line=True, size=0.5, width=2.5, color=color)
   p.show()

.. image:: _static/gallery/brillouin_zone.png
   :alt: The edges of a body with 8 sides that have six corners and 6 squares

The first Brillouin zone of copper: all waves that are really different on its lattice. The red points are the closest ones of the reciprocal lattice:

.. code-block:: python

   copper = CrystalLattice("fcc", "3.615")
   zone = copper.brillouin_zone()
   p = Plot(dimensions=3, title="The Brillouin zone of copper", x=(-2, 2), y=(-2, 2), z=(-2, 2), legend=False)
   for a, b in zone.edges():
       p.points([tuple(zone.vertices[a]), tuple(zone.vertices[b])], line=True, size=4, width=3, color="#1f77b4")
   p.points([tuple(g) for g in copper.reciprocal().points(3.1)], size=9, color="#d62728")
   p.show()

.. image:: _static/gallery/powder_rings.png
   :alt: Narrow peaks of different heights

What X-rays from a copper tube show of ordinary salt (blue) and of silicon (orange). Each crystal has its own pattern, so this tells what a powder is made of:

.. code-block:: python

   p = Plot(title="Salt and silicon in X-rays", x=(20, 80), y=(0, 105), x_label="angle in degrees", y_label="brightness", legend=False)
   for name, color in (("NaCl", "#1f77b4"), ("Si", "#ff7f0e")):
       for ring in Crystal(name).powder_pattern("1.5406", highest_angle="80 deg"):
           angle = ring.angle*180/pi()
           p.points([(angle, 0), (angle, ring.intensity)], line=True, size=0.5, width=3, color=color)
   p.show()

Electrons and vibrations in crystals
------------------------------------

.. image:: _static/gallery/silicon_bands.png
   :alt: Ten curved lines over a way with five corners, with an empty strip between the lower four and the others

The energies of electrons in silicon along the usual way through its Brillouin zone. Four bands are full (blue), and above the gap they are empty (orange):

.. code-block:: python

   way = TightBinding.material("Si").along(points=50)
   p = way.plot(-13, 7, colors=["#1f77b4"]*4 + ["#ff7f0e"], title="The bands of silicon")
   p.show()

.. image:: _static/gallery/graphene_bands.png
   :alt: Two surfaces, one above the other, that touch in the tips of six cones

Graphene has two bands that touch in six tips. Near them electrons move as if they had no mass:

.. code-block:: python

   p = Plot(dimensions=3, title="Graphene", x=(-2.6, 2.6), y=(-2.6, 2.6), z=(-3, 3), legend=False)
   r = lambda x, y: sqrt(abs(3 + 2*cos(x*1.42*sqrt(3)) + 4*cos(x*1.42*sqrt(3)/2)*cos(y*1.42*1.5)))
   p.function(r, colors="plasma")
   p.function(lambda x, y: -r(x, y), colors="viridis")
   p.show()

.. image:: _static/gallery/copper_phonons.png
   :alt: Three lines that start at 0, rise and fall again between five corners

How copper swings, from one number: the stiffness of the springs between neighbors. The lines that go to 0 are sound:

.. code-block:: python

   p = LatticeVibrations(Crystal("Cu"), [27.5]).along().plot(title="Phonons of copper", low=0)
   p.show()

.. image:: _static/gallery/van_hove.png
   :alt: Three curves with sharp corners, one of them with a high peak in the middle

How many states there are at each energy on a chain (gray), a square (blue) and a cubic lattice (red). The corners and peaks are van Hove's:

.. code-block:: python

   p = Plot(title="Densities of states", x=(-6.5, 6.5), y=(0, 1), x_label="energy", y_label="states", legend=False)
   for name, points, color in (("chain", 600, "#999999"), ("square", 100, "#1f77b4"), ("sc", 30, "#d62728")):
       dos = TightBinding.neighbors(name, [-1]).density_of_states(points)
       p.points(dos.curve(300), line=True, size=0.5, width=2.5, color=color)
   p.show()

.. image:: _static/gallery/quantum_hall.png
   :alt: A line that goes up in flat steps, and a lower one with a peak at each step

The quantum Hall effect. The resistance across the current (blue) goes up in steps that are the same for every sample, and the one along it (red) is 0 on them:

.. code-block:: python

   layer = LandauLevels("3e11", g=3, width="0.0004")
   fields = [Num(k)/40 for k in range(40, 561)]
   p = Plot(title="The quantum Hall effect", x=(1, 14), y=(0, 28), x_label="magnetic field in T", y_label="resistance in kilo-ohm", legend=False)
   p.points([(B, layer.hall_resistance(B, 1).value/1000) for B in fields], line=True, size=0.5, width=2.5, color="#1f77b4")
   p.points([(B, layer.resistance_along(B, 1).value/1000) for B in fields], line=True, size=0.5, width=2, color="#d62728")
   p.show()

Many particles at once
----------------------

.. image:: _static/gallery/hubbard_gap.png
   :alt: Three curves: one with peaks everywhere, and two that fall apart into a left and a right half

What it costs to add an electron to a ring of 6 places, or to take one out. Without forces (gray) the dip in the middle is only there because the ring is
short. The stronger two electrons on one place push each other (blue, then red), the further
the two halves move apart, and a metal turns into an insulator:

.. code-block:: python

   p = Plot(title="Electrons that push each other", x=(-9, 9), y=(0, 0.55), x_label="energy", y_label="states", legend=False)
   for U, color in ((0, "#999999"), (4, "#1f77b4"), (10, "#d62728")):
       ring = HubbardModel(6, 1, U, up=3, down=3, chemical_potential=Num(U)/2)
       G = ring.green_function((0, "up"))
       p.points(G.curve(0.3, 500, -9, 9), line=True, size=0.5, width=2.5, color=color)
   p.show()

.. image:: _static/gallery/spinons.png
   :alt: Dots between two arches, the largest along the lower one, which touches 0 on both sides and in the middle

How a neutron can shake a ring of 12 spins, by how much its momentum and its energy change. Larger dots are more likely. In an endless chain almost everything lies between the two curves, because
each flipped spin falls apart into two halves:

.. code-block:: python

   ring = SpinModel.heisenberg(12, magnetization=0)
   p = Plot(title="Spins fall apart in two", x=(0, 2*pi()), y=(0, 3.4), x_label="momentum", y_label="energy", legend=False)
   p.function(lambda q: pi()/2*abs(sin(q)), color="#999999")
   p.function(lambda q: pi()*abs(sin(q/2)), color="#999999")
   for m in range(1, 12):
       q = 2*pi()*m/12
       wave = [(exp(I*q*j)/sqrt(12), "z", j) for j in range(12)]
       for energy, weight in ring.excitations(wave, steps=60):
           if weight > 0.0003:
               p.points([(q, energy)], size=2 + 16*sqrt(weight), color="#1f77b4")
   p.show()

.. image:: _static/gallery/melting_wall.png
   :alt: A colored map: two halves, one blue and one yellow, with a cone between them that gets wider upwards

Six spins up next to six spins down. The wall between them melts, and the news travels at a fixed speed (time goes up):

.. code-block:: python

   row = SpinModel.heisenberg(12, periodic=False, magnetization=0)
   times = [Num(k)/4 for k in range(33)]
   start = ["1/2"]*6 + ["-1/2"]*6
   spins = [row.evolved_mean([(1, "z", j)], start, times) for j in range(12)]
   p = Plot(title="A melting wall", x=(0, 11), y=(0, 8), x_label="place", y_label="time", legend=False)
   p.heatmap(lambda x, t: spins[min(11, int(x + 0.5))][min(32, int(4*t + 0.5))], colors="viridis")
   p.show()

Data and measurements
---------------------

.. image:: _static/gallery/decay_fit.png
   :alt: Points with error bars that go down, a curve through them, and a narrow band around it

Counts from a radioactive sample, each with its uncertainty, and the curve that fits best. The band is where the true curve is with a chance of 95%:

.. code-block:: python

   t = Table({"time [h]": range(10), "count": [212, 148, 107, 69, 58, 36, 22, 20, 11, 8]})
   fit = fit_report(lambda t, N, k: N*exp(-k*t), t["time"], t["count"], [200, 0.3], y_errors=[sqrt(n) for n in t["count"]])
   p = fit.plot()
   p.settings(title=f"Half-life {ln(2)/fit['k']} hours")
   p.show()

.. image:: _static/gallery/badly_known_ratio.png
   :alt: Bars that rise steeply and fall slowly, with a symmetric bell curve on top that doesn't fit

10.0 +- 0.5 divided by 2.0 +- 0.4. The usual rule gives the red bell curve. Random inputs show that large answers are much likelier than it says:

.. code-block:: python

   x, y = Measurement("10.0 +- 0.5"), Measurement("2.0 +- 0.4")
   spread = propagate_randomly(lambda x, y: x/y, x, y, count=20000, seed=1)
   p = Plot(title="Is the uncertainty the same on both sides?", x=(1.5, 13), y=(-0.03, 0.46))
   p.histogram([v for v in spread.values if 1.5 < v < 13], bins=70, density=True, label="random inputs")
   p.distribution("normal", (x/y).value, (x/y).uncertainty, color="#d62728", width=3, label=f"the usual rule: {x/y}")
   p.show()

.. image:: _static/gallery/best_conditions.png
   :alt: A colored hill from above with a cross at its top and 13 points around it

Which temperature and time give the most? Dots are the 13 experiments, and the colors are the curved surface that fits their results. The cross is its top:

.. code-block:: python

   t = central_composite_design({"T [degC]": (50, 70), "time [min]": (20, 40)}, center=5)
   t = t.with_column("yield", [61, 72, 65, 70, 60, 73, 66, 69, 79, 78, 80, 79, 78], "%")
   s = response_surface(t, "yield")
   p = Plot(title=f"{s.value:.3g} at {s.best['T']:.3g} and {s.best['time']:.3g}", x=(44, 80), y=(14, 48), legend=False, x_label="T [degC]", y_label="time [min]")
   p.heatmap(lambda x, y: s(T=x, time=y).value, x=(44, 76), y=(14, 46))
   p.points(t["T"].numbers, t["time"].numbers, color="black", size=8)
   p.points([(s.best["T"].value, s.best["time"].value)], shape="cross", size=16, color="white")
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

.. image:: _static/gallery/solid.png
   :alt: A ball without the piece in front, and with a small red ball inside

A solid shape from an inequality: a ball without one of its eight parts, and another one inside it:

.. code-block:: python

   p = Plot(dimensions=3, x=(-3, 3), y=(-3, 3), z=(-3, 3))
   p.region(lambda x, y, z: (x**2 + y**2 + z**2 < 8) & ~((x > 0) & (y < 0) & (z > 0)))
   p.region(lambda x, y, z: x**2 + y**2 + z**2 < 1.5)
   p.show()
