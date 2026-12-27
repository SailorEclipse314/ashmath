Clifford algebra and spinors
============================

.. currentmodule:: ashmath

In a Clifford algebra you can multiply vectors. The product of a vector with itself is its length squared, and vectors at a right angle change sign when you
swap them. With that, one formula turns things in every dimension, and divides by vectors.

>>> A = CliffordAlgebra(3, names="x y z")
>>> x, y, z = A.generators()
>>> x*x, y*x
(1, -x*y)
>>> a, b = A.vector(1, 2, 2), A.vector(3, 0, 4)
>>> a*b
11 - 6*x*y - 2*x*z + 8*y*z

The number in a*b is the dot product, and the rest is the plane that both span. ``a | b`` and ``a ^ b`` give one of them alone. Vectors have an inverse:

>>> a | b, a ^ b
(11, -6*x*y - 2*x*z + 8*y*z)
>>> A.vector(0, 3, 4).inverse()
0.12*y + 0.16*z

`CliffordAlgebra` takes three numbers: how many of the squares are 1, how many are -1, and how many are 0.

=============================  =======================================================================
``CliffordAlgebra(0, 1)``      the complex numbers
``CliffordAlgebra(0, 2)``      the quaternions
``CliffordAlgebra(3)``         ordinary space, with Pauli's matrices
``CliffordAlgebra(1, 3)``      space and time, with Dirac's gamma matrices
``CliffordAlgebra(3, 0, 1)``   space with moves too: planes, lines and points
=============================  =======================================================================

If all squares are 0, it is a :doc:`Grassmann algebra <grassmann_algebra>`.

Turning and mirroring
---------------------

``-n*v/n`` is the mirror image of v, with n at a right angle to the mirror:

>>> v = A.vector(1, 2, 3)
>>> -z*v/z
x + 2*y - 3*z

Two mirrors make a rotation, by twice the angle between them. So a product of two unit vectors is a rotor. ``rotor`` makes the one that takes one
vector to another, and ``turn`` uses it, on vectors, planes and anything else:

>>> R = A.rotor(x, y)
>>> R.turn(v), R.turn(x*z)
(-2*x + y + 3*z, y*z)
>>> R.rotation_matrix()
Matrix([[0, -1, 0],
        [1,  0, 0],
        [0,  0, 1]])

Rotors come from planes with ``exp``, and ``ln`` goes back. This one turns by 60 degrees from x to y:

>>> R = (-pi()/6 * x*y).exp()
>>> R.turn(x)
0.5*x + 0.8660254037844386467637231707529361834714026269052*y
>>> R.ln() / pi()
-0.16666666666666666666666666666666666666666666666667*x*y

A rotor for half the way is the root:

>>> R.sqrt().turn(x) == (-pi()/12 * x*y).exp().turn(x)
True

Points, lines and planes
------------------------

With one more unit whose square is 0, rotors also move things. A plane a x + b y + c z = d is the vector a x + b y + c z - d e. Two planes ``^`` give the
line where they meet, and three give a point:

>>> P = CliffordAlgebra(3, 0, 1, names="x y z e")
>>> x, y, z, e = P.generators()
>>> line = (x - 2*e) ^ (y - 3*e)
>>> line
x*y - 3*x*e + 2*y*e
>>> T = 1 + 5*x*e/2
>>> T.turn(x - 2*e)
x - 7*e

The product of two rotors does one after the other, whether they turn or move. With ``CliffordAlgebra(4, 1)`` you can also have circles
and balls.

Which matrices they are
-----------------------

Every Clifford algebra is the same as some matrices with real, complex or quaternion entries. ``describe`` says which. After 8 steps it repeats, with
matrices that have 16 times as many rows:

>>> for n in range(1, 10):
...     print(n, CliffordAlgebra(0, n).describe())
1 C
2 H
3 H + H
4 M2(H)
5 M4(C)
6 M8(R)
7 M8(R) + M8(R)
8 M16(R)
9 M16(C)

``x.matrix()`` gives the matrix of an element, and ``A.from_matrix`` goes back.

Spinors
-------

A spinor is what such a matrix acts on. In space it has two complex numbers, and belongs to a direction:

>>> up, other = spinor_from_direction([0, 0, 1]), spinor_from_direction([24, 0, -7])

>>> up, other
(Vector(1, 0), Vector(0.6, 0.8))
>>> 25 * direction_of_spinor(other)
Vector(24, 0, -7)

If you turn a spinor all the way around, it changes its sign. Only after two turns it is back:

>>> A = CliffordAlgebra(3, names="x y z")
>>> x, y, z = A.generators()
>>> (-pi() * x*y).exp()
-1
>>> wigner_d_matrix("1/2", 0, 2*pi()) @ up == -up
True

If you follow all spinors for one direction, they make a circle. The circles for all directions fill space, each linked with every other one. The
:doc:`gallery <../gallery>` has a picture of this, Hopf's fibration.

Electrons
---------

`gamma_matrices` are matrices with the products of the units of space and time. You can have them in the basis of Dirac, Weyl or Majorana, and in any
number of dimensions:

>>> g = gamma_matrices()
>>> g[0] @ g[0] == Matrix.identity(4), g[1] @ g[1] == -Matrix.identity(4)
(True, True)
>>> gamma_matrices(1, 3, "majorana")[0]
Matrix([[0,  0, 0, -i],
        [0,  0, i,  0],
        [0, -i, 0,  0],
        [i,  0, 0,  0]])

Dirac's equation says ``slash(p) @ u == m*u`` for an electron with mass m, energy p[0] and momentum p[1:]. `dirac_spinor` solves it:

>>> p = [5, 0, 0, 3]
>>> u = dirac_spinor(p)
>>> u, slash(p) @ u == 4*u
(Vector(3, 0, 1, 0), True)

An electron that you see from a moving train has another momentum. `spin_matrix` turns a :doc:`Lorentz transformation <special_relativity>` into one for spinors:

>>> S = spin_matrix(lorentz_boost([0, 0, "-0.6"]))
>>> S @ dirac_spinor([4, 0, 0, 0]) == u
True

`spinor_bilinears` finds what can be measured: the density and the current are a four-vector.

>>> spinor_bilinears(u)["vector"]
Vector(10, 0, 0, 6)

In some dimensions spinors can be real (Majorana) or have only one handedness (Weyl). `spinor_kinds` knows which, and how many real numbers they have. Both
together is possible in ten dimensions, which string theory uses:

>>> spinor_kinds(1, 3)
{'Dirac': 8, 'Weyl': 4, 'Majorana': 4, 'smallest': 4}
>>> spinor_kinds(1, 9)
{'Dirac': 64, 'Weyl': 32, 'Majorana': 32, 'Majorana-Weyl': 16, 'smallest': 16}
