Grassmann algebra
=================

.. currentmodule:: ashmath

Grassmann numbers change sign when you swap them: a b = -b a. So a a = 0. They describe electrons, two of which can't be in the same state, and
also lines and planes.

>>> G = GrassmannAlgebra("a b c d")
>>> a, b, c, d = G.generators()
>>> b*a, a*a
(-a*b, 0)
>>> x = 2 + a*b + c*d
>>> x**2
4 + 4*a*b + 4*c*d + 2*a*b*c*d

Functions
---------

Every number is an ordinary one, its body, plus a soul that becomes 0 after enough products. So all power series stop, and functions have exact values:

>>> x.body, x.soul
(Num('2'), a*b + c*d)
>>> 1/x
0.5 - 0.25*a*b - 0.25*c*d + 0.25*a*b*c*d
>>> (a*b + c*d).exp()
1 + a*b + c*d + a*b*c*d

``exp``, ``ln``, ``sqrt``, ``sin`` and ``cos`` are methods, and ``apply`` takes any other function. The number next to a*b is then the derivative:

>>> (3 + a*b).apply(lambda t: t**4)
81 + 108*a*b

Derivatives and integrals
-------------------------

A derivative brings the generator to the front and takes it away. The Berezin integral does the same, since the integral of 1 da is 0 and that of a da is 1:

>>> (5 + 7*a*b).derivative(b)
-7*a
>>> berezin_integral(5 + 7*a*b, b, a)
7

The order matters: ``berezin_integral(x, b, a)`` does the integral over a first.

The integral of a bell curve gives a determinant, or for an antisymmetric matrix its square root, the `pfaffian`:

>>> A = [[0, 1, 2, 3], [-1, 0, 4, 5], [-2, -4, 0, 6], [-3, -5, -6, 0]]
>>> f = (a*b + 2*a*c + 3*a*d + 4*b*c + 5*b*d + 6*c*d).exp()
>>> berezin_integral(f), pfaffian(A), det(A)
(Num('8'), Num('8'), Num('64'))

`wick_average` has the averages of products with such a weight.

Counting with Pfaffians
-----------------------

How many ways are there to cover a chessboard with 32 dominoes? Give the squares the numbers 0 to 63, and each pair of neighbors an entry 1 or -1, such
that around each square of four neighbors an odd number of signs is turned. Then every way counts as 1 in the Pfaffian (Kasteleyn's method):

>>> def dominoes(n):
...     A = [[0]*n**2 for _ in range(n**2)]
...     for i in range(n):
...         for j in range(n):
...             k = n*i + j
...             if j + 1 < n:
...                 A[k][k + 1], A[k + 1][k] = 1, -1
...             if i + 1 < n:
...                 A[k][k + n], A[k + n][k] = (-1)**j, -(-1)**j
...     return abs(pfaffian(A))
>>> dominoes(2), dominoes(4)
(Num('2'), Num('36'))
>>> round(dominoes(8))
12988816

Lines and planes
----------------

If the generators are directions, a product of vectors is the piece of a line, plane or space that they span. Three vectors in space give their determinant:

>>> E = GrassmannAlgebra("x y z")
>>> E.vector(1, 2, 0) * E.vector(0, 1, 3) * E.vector(4, 0, 1)
25*x*y*z

Give points of the plane a 1 as third number. Then the product of two points is the line through them, and ``meet`` gives the point where two lines cross:

>>> def point(x, y):
...     return E.vector(x, y, 1)
>>> cross = (point(0, 0)*point(2, 2)).meet(point(0, 2)*point(2, 0)).vector()
>>> cross[0]/cross[2], cross[1]/cross[2]
(Num('1'), Num('1'))

Not every sum is a product of vectors. ``factors`` finds the vectors, or None:

>>> (a*b + a*c).factors()
[Vector(1, 0, 0, 0), Vector(0, 1, 1, 0)]
>>> (a*b + c*d).is_blade()
False

Physics
-------

`fermion_operators` are the matrices that remove an electron from a state. Their transposes put one in:

>>> p, q = fermion_operators(2)
>>> p @ q + q @ p == Matrix.zeros(4), p @ p.T + p.T @ p == Matrix.identity(4)
(True, True)

A `Supermatrix` mixes ordinary and Grassmann numbers, with its own trace and determinant:

>>> M = Supermatrix([[2]], [[a]], [[b]], [[4]])
>>> M.supertrace(), M.berezinian()
(-2, 0.5 - 0.0625*a*b)

If the squares of the generators aren't 0, you have a :doc:`Clifford algebra <clifford_algebra>`, where products of vectors turn things.

For the same product with functions, see `DifferentialForm` in :doc:`geometry`.
