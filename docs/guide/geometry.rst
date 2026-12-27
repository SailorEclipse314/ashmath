Geometry
========

.. currentmodule:: ashmath

Lines, circles and triangles
----------------------------

These are objects for points in the plane and in space. A point is a pair or a triple, or a `Vector`. None
of this needs a plot, but `Plot.draw` can draw all of it, as :ref:`below <drawing-geometry>`.

>>> line = Line((0, 0), (2, 2))
>>> line.distance((0, 2)) == sqrt(2), line.reflect((0, 2))
(True, Vector(2, 0))
>>> Line((0, 0), (3, 4)).intersection(Circle((0, 0), 5))
[Vector(-3, -4), Vector(3, 4)]

``intersection`` always gives a list, which is empty if the two don't meet. It works for any two of
`Line`, `Segment`, `Ray`, `Circle`, `Polygon`, `Triangle` and `Conic`, and in space for lines, `Plane`,
`Sphere`, circles and `Quadric`.

>>> t = Triangle((0, 0), (4, 0), (0, 3))
>>> t.describe(), t.area(), t.incircle()
('right triangle', Num('6'), Circle((1, 1), 1))
>>> t.circumcenter(), t.centroid(), t.orthocenter()
(Vector(2, 1.5), Vector(1.3333333333333333333333333333333333333333333333333, 1), Vector(0, 0))
>>> t.euler_line().contains(t.nine_point_circle().center)
True

Two shapes are equal if they are the same set of points, apart from rounding:

>>> Circle.through((1, 0), (0, 1), (-1, 0)) == Circle((0, 0), 1)
True

``equation()`` goes from a shape to its formula, which is what analytic geometry is about. `Conic` goes the
other way, and says what an equation of degree 2 is:

>>> Line((0, 1), (1, 3)).equation()
lambda x, y: 2*x - y + 1
>>> c = Conic(lambda x, y: x**2 + 4*y**2 - 2*x - 3)
>>> c.describe(), c.center(), c.semi_axes()
('ellipse', Vector(1, 0), (Num('2'), Num('1')))
>>> c.eccentricity() == sqrt(3)/2
True
>>> Conic.through((2, 0), (-2, 0), (0, 1), (0, -1), (1, 2)).describe()
'hyperbola'

`Quadric` does the same in space:

>>> Quadric(lambda x, y, z: x**2 + y**2 - z**2 - 1).describe()
'hyperboloid of one sheet'

Affine geometry
---------------

Affine geometry is what is left without distances and angles: lines, parallels and ratios. An `AffineMap`
is a matrix and a shift, and works on points and on shapes:

>>> f = AffineMap([[2, 1], [0, 1]], (1, 0))
>>> f((1, 1)), f(Circle((0, 0), 1)).describe()
(Vector(4, 1), 'ellipse')
>>> (f @ f.inverse())((5, 7))
Vector(5, 7)
>>> AffineMap.rotation(pi()/2, (1, 0)).describe()
'rotation'

Three points and where they go are enough for one:

>>> g = AffineMap.from_points([(0, 0), (1, 0), (0, 1)], [(1, 1), (3, 1), (1, 4)])
>>> g((1, 1))
Vector(3, 4)

`barycentric` writes a point as an average of the corners of a triangle, and `affine_combination` goes back:

>>> weights = barycentric((1, 1), [(0, 0), (4, 0), (0, 4)])
>>> weights
Vector(0.5, 0.25, 0.25)
>>> affine_combination([(0, 0), (4, 0), (0, 4)], weights)
Vector(1, 1)

`AffineSubspace` holds points, lines, planes and so on in any dimension. In four dimensions two planes can
share a single point:

>>> a = AffineSubspace((0, 0, 0, 0), (1, 0, 0, 0), (0, 1, 0, 0))
>>> b = AffineSubspace((1, 2, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1))
>>> a.intersection(b).dimension
0

Projective geometry
-------------------

Here parallel lines meet too, at a point at infinity:

>>> a, b = ProjectiveLine.of(Line((0, 0), (1, 1))), ProjectiveLine.of(Line((0, 1), (1, 2)))
>>> a.meet(b), a.meet(b).is_infinite()
(ProjectivePoint(-1, -1, 0), True)

A `ProjectiveMap` is what a photo does to a flat picture. Four points say what it is, and it keeps the
`cross_ratio`:

>>> f = ProjectiveMap.from_points([(0, 0), (1, 0), (1, 1), (0, 1)], [(0, 0), (4, 0), (3, 2), (1, 2)])
>>> f((0.5, 0.5))
Vector(2, 1.3333333333333333333333333333333333333333333333333)
>>> four = [(0, 0), (0.25, 0), (0.5, 0), (1, 0)]
>>> cross_ratio(*four), cross_ratio(*[f(p) for p in four])
(Num('1.5'), Num('1.5'))

`pascal_line` and `desargues` are the two famous theorems. The coordinates can also come from a finite field.
A `ProjectivePlane` is a whole plane like that:

>>> fano = ProjectivePlane(2)
>>> len(fano.points), len(fano.lines), len(fano.points_on(fano.lines[0]))
(7, 7, 3)

Non-Euclidean geometry
----------------------

In a `HyperbolicPlane` a line has many parallels through a point, and in a `SphericalPlane` it has none. The
angles of a triangle add up to less than pi, or to more:

>>> H, S = HyperbolicPlane(), SphericalPlane()
>>> H.triangle((0, 0), (0.5, 0), (0, 0.5)).area() < pi()/2
True
>>> S.triangle((1, 0, 0), (0, 1, 0), (0, 0, 1)).angles() == [pi()/2]*3
True

The points of the hyperbolic plane are written in a model: ``"disk"`` (Poincaré's), ``"half"``, ``"klein"`` or
``"hyperboloid"``. ``convert`` goes from one to another.

>>> half = HyperbolicPlane("half")
>>> half.distance((0, 1), (0, 5)) == ln(5)
True
>>> line = half.line((-1, 1), (1, 1))
>>> left, right = half.parallels(line, (0, 3))
>>> left.is_parallel(line), left.contains((0, 3))
(True, True)
>>> H.convert((0, 0), "half")
Vector(0, 1)

The angles alone say how large a triangle is, so there are no small copies of a large one:

>>> t = H.triangle_from_angles(pi()/2, pi()/3, pi()/7)
>>> round(t.area()*42/pi(), 30)
Num('1')

``translation``, ``rotation`` and ``reflection`` move things without changing distances, and ``tiling`` fills
the plane with regular polygons. Here three heptagons meet at each corner:

>>> tiles = H.tiling(7, 3, 50)
>>> len(tiles), len(S.tiling(5, 3))             # on the sphere, 12 pentagons are all of them
(50, 12)

`hyperbolic_space` and `sphere` give the `Metric` of such a space, for its curvature and so on. With
``SphericalPlane(elliptic=True)`` opposite points are the same one, so that two lines meet only once.

Metric geometry
---------------

All that is needed here is a distance. `minkowski_distance` has several, and `MetricBall` is the ball of any:

>>> [minkowski_distance((0, 0), (3, 4), power) for power in (1, 2, inf)]
[Num('7'), Num('5'), Num('4')]
>>> MetricBall((0, 0), 1, inf).contains((0.9, 0.9)), MetricBall((0, 0), 1, 1).contains((0.9, 0.9))
(True, False)

A `FiniteMetricSpace` has a few points, with distances from a function, a matrix or the edges of a graph:

>>> ring = FiniteMetricSpace.from_graph([("a", "b"), ("b", "c"), ("c", "d"), ("d", "a")])
>>> ring.distance("a", "c"), ring.diameter(), len(ring.isometries())
(Num('2'), Num('2'), 8)
>>> ring.euclidean_dimension() is None          # it doesn't fit in any flat space
True
>>> ring.is_tree_like(), ring.hyperbolicity()
(False, Num('1'))

How far apart are two sets, or two whole spaces?

>>> hausdorff_distance([(0, 0), (1, 0)], [(0, 0), (5, 0)])
Num('4')
>>> gromov_hausdorff_distance(ring, FiniteMetricSpace.from_matrix([[0, 4], [4, 0]]))
Num('1.5')

`comparison_angle` compares a triangle with one in a flat or curved plane, and
``ring.is_curved_at_least(0)`` asks if a space is curved in Alexandrov's sense.

.. _drawing-geometry:

Drawing it
----------

`Plot.draw` draws all of these. It takes one or more objects, and each is a layer with its own color. A list
is one layer:

.. code-block:: python

   p = Plot()
   p.draw(Circle((0, 0), 2), Line((0, 0), (1, 1)))
   p.draw(HyperbolicPlane().tiling(7, 3), fill=0.3)
   p.show()

A sphere, a `Plane` and the model ``"hyperboloid"`` need a 3D plot, ``Plot(dimensions=3)``.

For shapes that move, give a function of sliders and of points that can be dragged. Its inputs have their names:

.. code-block:: python

   p = Plot()
   p.point("A", (0, 0)), p.point("B", (4, 0)), p.point("C", (1, 3))
   p.slider("r", 1, low=0, high=3)
   p.draw(lambda A, B, C: Triangle(A, B, C))
   p.draw(lambda A, B, C: Triangle(A, B, C).circumcircle())
   p.draw(lambda A, r: MetricBall(A, r, 1))
   p.show()

The :doc:`gallery </gallery>` has pictures for each of the five.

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

The same product without functions is on the page about :doc:`Grassmann algebra <grassmann_algebra>`.
