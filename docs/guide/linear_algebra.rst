Linear algebra
==============

.. currentmodule:: ashmath

Matrices and vectors
--------------------

A `Matrix` is made from its rows. ``*`` multiplies, and ``**-1`` is the inverse:

>>> A = Matrix([[2, 1], [1, 3]])
>>> A * Vector(1, 2)
Vector(4, 7)
>>> A**-1
Matrix([[ 0.6, -0.2],
        [-0.2,  0.4]])
>>> det(A)
5

Solving equations
-----------------

The equations 2x + y = 3 and x + 3y = 5:

>>> solve(A, Vector(3, 5))
Vector(0.8, 1.4)

Use `solve` rather than the inverse: it is quicker and loses fewer digits. If there are more
equations than unknowns, `least_squares` comes as close as it can:

>>> least_squares(Matrix([[1, 0], [1, 1], [1, 2]]), Vector(1, 2, 4))
Vector(0.83333333333333333333333333333333333333333333333333, 1.5)

If a matrix is singular, `null_space` says which vectors it takes to 0:

>>> B = Matrix([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
>>> rank(B)
2
>>> null_space(B).basis
[Vector(1, -2, 1)]

`cond` says how many digits you may lose. A condition number around ``10**k`` can cost k digits:

>>> H = Matrix([[Num(1) / (i + j + 1) for j in range(6)] for i in range(6)])
>>> print(round(cond(H)))
14951059

Eigenvalues
-----------

>>> S = Matrix([[2, 1], [1, 2]])
>>> eigenvalues(S)
[1, 3]
>>> P, D = diagonalize(S)
>>> D
Matrix([[1, 0],
        [0, 3]])
>>> P * D * P**-1
Matrix([[2, 1],
        [1, 2]])

Not every matrix can be diagonalized, but every one has a Jordan form:

>>> N = Matrix([[3, 1], [-1, 1]])
>>> is_diagonalizable(N)
False
>>> jordan_form(N)[1]
Matrix([[2, 1],
        [0, 2]])

Taking a matrix apart
---------------------

`lu`, `qr`, `cholesky`, `schur` and `svd` write a matrix as a product of simpler ones:

>>> U, s, V = svd(Matrix([[3, 0], [0, -2]]))
>>> s
[3, 2]

`expm`, `sqrtm`, `logm` and `powm` are functions of a whole matrix:

>>> sqrtm(Matrix([[5, 4], [4, 5]]))
Matrix([[2, 1],
        [1, 2]])

Subspaces
---------

`span` makes a `Subspace`. ``&`` is where two of them meet, and ``+`` what they span together:

>>> P1 = span(Vector(1, 0, 0), Vector(0, 1, 0))
>>> P2 = span(Vector(0, 1, 0), Vector(0, 0, 1))
>>> (P1 & P2).basis
[Vector(0, 1, 0)]
>>> (P1 + P2).dim
3
>>> project(Vector(1, 2, 3), P1)
Vector(1, 2, 0)

Complex numbers
---------------

All of the above works with complex numbers. `inner` conjugates its first vector, so the inner product of a vector with itself
is a real number. A `SesquilinearForm` is a more general product like that. If it is Hermitian, its
signature says for how many directions it is above 0, below 0 and 0:

>>> B = SesquilinearForm([[1, 2*I], [-2*I, 1]])
>>> B(Vector(1, I), Vector(1, I))
-2
>>> B.is_hermitian(), B.signature()
(True, (1, 1, 0))

``B.orthogonal_basis()``, ``B.gram_schmidt(...)``, ``B.adjoint(T)`` and ``B.is_isometry(T)`` work like those for
the usual product.

A complex number is a pair of real ones, so a complex matrix is also a real matrix that is twice as big. `realify`
and `complexify` go there and back:

>>> realify(Matrix([[1 + 2*I]]))
Matrix([[1, -2],
        [2,  1]])

To make a real space a complex one you need a matrix J with J*J = -1, which says what "times i" does. That is a
`ComplexStructure`. It splits every real matrix into a complex linear part and an antilinear one:

>>> J = ComplexStructure.standard(1)
>>> J.is_complex_linear(Matrix([[3, -4], [4, 3]]))
True
>>> linear, antilinear = J.split(Matrix([[1, 2], [3, 4]]))
>>> linear
Matrix([[2.5, -0.5],
        [0.5,  2.5]])

Conjugation is antilinear: it takes ``i*v`` to ``-i`` times the conjugate of v. So it isn't a `LinearMap`, but an
`AntilinearMap`. Doing it twice gives a linear map:

>>> C = AntilinearMap([[0, 1], [1, 0]])
>>> C(Vector(I, 2))
Vector(2, -i)
>>> C.is_real_structure(), C.fixed_vectors()
(True, [Vector(1, 1), Vector(-i, i)])

A `LinearMap` has an adjoint, and its eigenspaces are subspaces:

>>> R = LinearMap([[0, -1], [1, 0]])
>>> R.is_unitary()
True
>>> [value for value, space in R.eigenspaces()]
[-i, i]

`takagi` writes a complex matrix A with A = A.T as ``U * D * U.T``, also if it can't be diagonalized.

Large matrices
--------------

If 15 digits are enough, ``Matrix(rows, fast=True)`` uses ordinary floats, which is far faster. A graphics card can multiply
the largest ones, see :doc:`several cores and graphics cards <parallel_computing>`. For matrices
that are mostly 0, for systems too large for elimination, and for error bounds, see :doc:`numerical algebra <numerical_algebra>`, and for those
with a pattern, :doc:`fast and structured algorithms <fast_algorithms>`.
