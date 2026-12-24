Geometry
========

.. currentmodule:: ashmath

Curves
------

A `Curve` is a point that depends on t. A helix, where a and b are constants:

>>> helix = Curve(lambda t, a, b: [a*cos(t), a*sin(t), b*t])
>>> helix.curvature()
lambda t, a, b: abs(a)/(a**2 + b**2)
>>> helix.torsion()
lambda t, a, b: b/(a**2 + b**2)
>>> helix.length(0, 2*pi(), constants={"a": 3, "b": 4})
Num('31.4159265358979')

Surfaces
--------

>>> ball = Surface(lambda u, v, R: [R*sin(u)*cos(v), R*sin(u)*sin(v), R*cos(u)])
>>> ball.gaussian_curvature()
lambda u, v, R: 1/R**2
>>> ball.area([0, 0], [pi(), 2*pi()], constants={"R": 1})
Num('12.5663706143592')

`Surface.graph` makes a surface from a height:

>>> Surface.graph(lambda x, y: x*y).gaussian_curvature()
lambda x, y: -1/(x**2 + y**2 + 1)**2

The Gaussian curvature doesn't change if you bend a surface without stretching it. A sheet of paper
has 0, a ball doesn't. That is why no flat map of the Earth can be right everywhere.

Ready-made spaces
-----------------

`sphere`, `hyperbolic_space`, `flat_space` and `product_space` give a `Metric`:

>>> hyperbolic_space(2).scalar_curvature()
lambda x, y: -2
>>> sphere().distance([0, 0], [pi()/2, 1])
Num('1.5707963267948966192313216916397514420985846996876')

Differential forms
------------------

`differentials` gives dx, dy and so on. ``*`` between them is the wedge product, so the order gives
a sign:

>>> dx, dy = differentials("x, y")
>>> dy * dx
lambda x, y: -dx*dy

``d()`` is the exterior derivative, and `potential` goes back:

>>> w = DifferentialForm(lambda x, y: [2*x*y, x**2])
>>> w.d()
lambda x, y: 0
>>> potential(w)
lambda x, y: x**2*y
