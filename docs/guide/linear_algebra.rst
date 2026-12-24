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
Num('5')

Solving equations
-----------------

The equations 2x + y = 3 and x + 3y = 5:

>>> solve(A, Vector(3, 5))
Vector(0.8, 1.4)

Use `solve` rather than the inverse: it is quicker and loses fewer digits. If there are more
equations than unknowns, `least_squares` comes as close as it can:

>>> least_squares(Matrix([[1, 0], [1, 1], [1, 2]]), Vector(1, 2, 4))
Vector(0.83333333333333333333333333333333333333333333333332, 1.5)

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
[Num('1'), Num('3')]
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
[Num('3'), Num('2')]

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

Large matrices
--------------

If 15 digits are enough, ``Matrix(rows, fast=True)`` uses ordinary floats, which is far faster.
