Lie theory
==========

.. currentmodule:: ashmath

A Lie algebra holds the directions in which you can leave 1 in a :doc:`matrix group <matrix_groups>`. Instead of a product it has a
bracket, [x, y] = x y - y x. `LieAlgebra` and `RootSystem` are about the algebras themselves:

>>> e, f, h = sl(2).basis()
>>> e.bracket(f)
h
>>> print(RootSystem("F4").dynkin_diagram())
o---o=>=o---o
1   2   3   4

`classify_lie_algebra` says which simple ones a Lie algebra is made of, so you can see when two are the same:

>>> classify_lie_algebra(so(6)), classify_lie_algebra(su(4))
('A3', 'A3')
>>> classify_lie_algebra(MatrixGroup("SO+(1,3)").lie_algebra())
'A1 + A1'

`compact_form` gives the one of a compact group, also for the exceptional ones.

Representations
---------------

A representation has a matrix for each element, with the same brackets. The irreducible ones are named by their highest weight, a whole number
for each node of the Dynkin diagram:

>>> V = highest_weight_representation(sl(3), 2, 0)
>>> V.dimension, V.is_irreducible()
(6, True)
>>> x = V.algebra.basis()[0]
>>> x
e12
>>> V(x)
Matrix([[0, 2, 0, 0, 0, 0],
        [0, 0, 2, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 2, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0]])

In physics e and f should be transposes of each other, which needs square roots. For spin 1:

>>> spin = highest_weight_representation(sl(2), 2)
>>> e, f, h = spin.algebra.basis()
>>> A, B = spin(e, orthonormal=True), spin(f, orthonormal=True)
>>> A == B.T, A[0, 1] == sqrt(2)
(True, True)

New representations come from old ones: ``V + W``, ``V * W`` for the tensor product, ``dual``, ``symmetric_power`` and ``exterior_power``.
``decompose`` finds what is in them. A quark and an antiquark make a family of eight particles and a single one:

>>> quark = LieRepresentation(sl(3))
>>> (quark * quark.dual()).decompose()
{(1, 1): 1, (0, 0): 1}

``parts`` gives the spaces too, whose vectors have the Clebsch-Gordan coefficients:

>>> V = LieRepresentation(sl(2))
>>> for weight, basis in (V * V).parts():
...     print(weight, basis.T)
(2,) Matrix([[1, 0, 0, 0],
        [0, 1, 1, 0],
        [0, 0, 0, 2]])
(0,) Matrix([[0, 1, -1, 0]])

If you only need dimensions and weights, a `RootSystem` has them without any matrix, also for representations with millions of dimensions:

>>> R = RootSystem("E6")
>>> R.representation_dimension(1, 0, 0, 0, 0, 0), R.representation_type(1, 0, 0, 0, 0, 0)
(27, 'complex')
>>> R.casimir(1, 0, 0, 0, 0, 0), R.dynkin_index(1, 0, 0, 0, 0, 0)
(13/18, 6)

Smaller Lie algebras inside
---------------------------

`branching_rule` takes a node out of the Dynkin diagram and splits a representation for what is left. In a theory where SU(5) holds all forces but gravity,
these are the particles of one family. The numbers in square brackets are charges, here -6 times the hypercharge:

>>> branching_rule("A4", (0, 0, 0, 1), remove=3)
<A2 x A1 x U(1): (3*, 1)[-2] + (1, 2)[3]>
>>> branching_rule("A4", (0, 1, 0, 0), remove=3)
<A2 x A1 x U(1): (3, 2)[-1] + (3*, 1)[4] + (1, 1)[-6]>

With ``extended=True`` the smaller Lie algebra has the same rank:

>>> branching_rule("E8", (0, 0, 0, 0, 0, 0, 0, 1), remove=2, extended=True)
<A8: (84) + (84*) + (80)>

Exponentials
------------

If x and y don't commute, e^x e^y is not e^(x + y). `baker_campbell_hausdorff` has the right exponent, made of brackets:

>>> p, q, z = heisenberg_algebra().basis()
>>> baker_campbell_hausdorff(p, q)
p + q + 1/2*z

`expm_derivative` says how e^X changes when X does.

A picture
---------

`coxeter_plane` gives points for the roots, or for the weights of a representation, in the plane where they look most regular. The
:doc:`gallery <../gallery>` has the 240 roots of E8:

>>> len(coxeter_plane("E8"))
240

For finite groups and for adding spins, see :doc:`representation theory <representation_theory>`.
