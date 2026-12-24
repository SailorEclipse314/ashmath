Topology
========

.. currentmodule:: ashmath

Shapes from triangles
---------------------

A `SimplicialComplex` is a shape made of points, edges, triangles and so on. You give the largest
parts. The edge of a triangle is a circle:

>>> ring = SimplicialComplex([[1, 2], [2, 3], [1, 3]])
>>> ring.betti_numbers()
[1, 1]

That says: one piece and one hole. Some shapes are ready-made:

>>> torus = SimplicialComplex.torus()
>>> torus.betti_numbers(), torus.euler_characteristic()
([1, 2, 1], 0)

Homology also sees that a surface is twisted. That gives the C2 here:

>>> SimplicialComplex.klein_bottle().homology()
[ZZ, ZZ x C2, 0]

Which surface is it?
--------------------

Two projective planes glued together:

>>> P = SimplicialComplex.projective_space()
>>> P.connected_sum(P).describe()
'Klein bottle'

Loops
-----

The fundamental group says which loops can't be pulled together:

>>> torus.fundamental_group().describe()
'ZZ**2'
>>> SimplicialComplex.sphere(2).fundamental_group().describe()
'trivial group'

Finite spaces
-------------

A `FiniteSpace` has points and open sets:

>>> X = FiniteSpace([1, 2, 3], [[], [1], [1, 2], [1, 2, 3]])
>>> X.closure([2]), X.interior([1, 3])
({2, 3}, {1})
>>> X.is_connected(), X.is_hausdorff()
(True, False)

Sets of real numbers
--------------------

>>> S = RealSet("[0, 1)", "(1, 2]")
>>> S.closure()
RealSet('[0, 2]')
>>> S.is_compact()
False
