Matrix groups
=============

.. currentmodule:: ashmath

Rotations, Lorentz transformations and the symmetries of quantum mechanics are groups of matrices that you can change a little at a time.
A `MatrixGroup` is one of them, by its usual name:

>>> G = MatrixGroup("SO(3)")
>>> [[0, -1, 0], [1, 0, 0], [0, 0, 1]] in G
True
>>> G.problem([[1, 0, 0], [0, 1, 0], [0, 0, -1]])
"its determinant isn't 1"

There are GL, SL, O, SO, U, SU, Sp and USp of every size, also with complex numbers as "SL(2,C)", those of forms with minus signs, like
"SO(1,3)" and "SU(2,1)", and the motions of space, "E(3)" and "SE(3)". ``MatrixGroup.of_form`` makes the group that keeps a form of your own.

In Sp(n) and USp(n), n is the size of the matrices. Some books write half of it.

What a group looks like
-----------------------

>>> G = MatrixGroup("SU(3)")
>>> G.dimension, G.rank, G.center()
(8, 2, 'C3')
>>> G.is_compact(), G.is_simply_connected()
(True, True)

The rotations of space have a loop that you can't pull together, a full turn, but two full turns can be undone:

>>> MatrixGroup("SO(3)").fundamental_group()
'C2'

Lorentz transformations come in four pieces, and ``piece`` tells which one a matrix is in. The signs say whether it keeps the direction of
time, and whether it keeps left and right:

>>> G = MatrixGroup("O(1,3)")
>>> G.pieces, G.piece(Matrix.diagonal([-1, 1, 1, 1]))
(4, (-1, 1))
>>> G.maximal_compact()
'O(1) x O(3)'

Random matrices and averages
----------------------------

``random`` gives an element where, in a compact group, every part of the group is equally likely:

>>> set_seed(1)
>>> G = MatrixGroup("U(3)")
>>> G.random() in G
True

``average`` is for functions like the trace, which don't change when you look from another side. The average of ``trace**4`` over
SU(2) counts in how many ways four spins of 1/2 can have the spin 0 together:

>>> MatrixGroup("SU(2)").average(lambda A: A.trace()**4)
Num('2')

``nearest`` repairs a rotation that has collected rounding errors:

>>> MatrixGroup("SO(2)").nearest([["0.61", "-0.79"], ["0.81", "0.59"]]) in MatrixGroup("SO(2)")
True

Close to 1
----------

The directions in which you can leave 1 are the :doc:`Lie algebra <lie_theory>` of the group. ``exp`` goes in one of them, and ``log``
finds the way back:

>>> G = MatrixGroup("SO(3)")
>>> G.lie_algebra()
<Lie algebra of dimension 3>
>>> X = G.log([[-1, 0, 0], [0, -1, 0], [0, 0, 1]])
>>> [round(x, 20) for x in G.coordinates(X)]
[Num('0'), Num('0'), Num('3.14159265358979323846')]

So half a turn around z is pi times the third direction. In a group that isn't compact, some matrices have no logarithm:

>>> MatrixGroup("SL(2)").log([[-1, 1], [0, -1]])
Traceback (most recent call last):
ValueError: found no logarithm of this matrix in the Lie algebra of SL(2): maybe there is none

Taking matrices apart
---------------------

>>> K, P = polar_decomposition([[0, -2], [3, 0]])          # a rotation and a stretch
>>> K
Matrix([[0, -1],
        [1,  0]])
>>> P
Matrix([[3, 0],
        [0, 2]])

`iwasawa_decomposition` gives a rotation, a diagonal and a triangular matrix, and `bruhat_decomposition` two triangular ones with a
permutation between them. `cayley_rotation` makes rotations from antisymmetric matrices with only fractions.

Rotations as 2 x 2 matrices
---------------------------

Every matrix in SU(2) belongs to a rotation, and every one in SL(2, C) to a Lorentz transformation. A and -A give the same one. This is how
particles with spin 1/2 turn:

>>> def turn(t):                         # around z
...     return expm(Matrix([[-I*t/2, 0], [0, I*t/2]]))
>>> rotation_from_su2(turn(pi()))
Matrix([[-1,  0, 0],
        [ 0, -1, 0],
        [ 0,  0, 1]])
>>> turn(2*pi()) == -Matrix.identity(2)
True

After a full turn an electron has changed its sign, and only a second one brings it back. `sl2_from_lorentz` goes the other way, from a rotation or
a `LorentzTransformation`:

>>> A = sl2_from_lorentz(lorentz_boost([0, 0, "0.6"]))
>>> LorentzTransformation(lorentz_from_sl2(A)) == lorentz_boost([0, 0, "0.6"])
True

The same for any number of dimensions, with spinors, is on the page about :doc:`Clifford algebra <clifford_algebra>`.
The matrices of ``MatrixGroup("Sp(4)")`` keep a form that measures areas. That is what :doc:`symplectic geometry <symplectic_geometry>` is about.
