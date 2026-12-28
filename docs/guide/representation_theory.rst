Representation theory
=====================

.. currentmodule:: ashmath

A representation of a group gives each element a matrix, such that products stay products. So you can study a group with linear algebra, and use its symmetry
to take a problem apart. The page about :doc:`abstract algebra <abstract_algebra>` has the groups and their character tables. Here are the matrices.

>>> G = symmetric_group(3)
>>> V = GroupRepresentation(G)
>>> g, h = Permutation((1, 2, 3)), Permutation((1, 2))
>>> V(g)
[[0, 0, 1], [1, 0, 0], [0, 1, 0]]
>>> V(g) * V(h) == V(g * h)
True

Without more, a group of permutations moves unit vectors. You can also give one matrix for each generator:

>>> W = GroupRepresentation(cyclic_group(4), [[[0, -1], [1, 0]]])
>>> W.is_irreducible(), W.is_faithful()
(False, True)

These are the quarter turns of a square. No real direction stays where it is, but complex ones do, so this one can still be split. The entries are exact: fractions, or numbers from the field that the characters need.

Taking them apart
-----------------

Every representation is a sum of irreducible ones, those without a smaller one inside. ``decompose`` counts them, with the numbers of the rows in the
character table. ``parts`` gives a basis for each:

>>> print(G.character_table())
class  ()  (1 2 3)  (1 2)
size    1        2      3
X1      1        1      1
X2      1        1     -1
X3      2       -1      0
>>> V.decompose()
{0: 1, 2: 1}
>>> for i, basis in V.parts():
...     print(i, basis)
0 [[1, 1, 1]]
2 [[1, 1, -2], [-2, 1, 1]]

The first is the vector (1, 1, 1), which all permutations leave alone. In the other two directions the group turns and mirrors a triangle.

`irreducible_representations` finds all of them, as matrices:

>>> G = dihedral_group(4)
>>> [V.dimension for V in irreducible_representations(G)]
[1, 1, 1, 1, 2]
>>> V = irreducible_representations(G)[4]
>>> [V(g) for g in G.generators]
[[[0, -1], [1, 0]], [[1, 0], [0, -1]]]
>>> representation_from_character(alternating_group(5).character_table()[1]).field
QQ(z5)

For the last, the symmetries of an icosahedron, the golden ratio is needed, so there are no matrices of fractions.

New ones from old ones
----------------------

``V + W`` puts two together, ``V * W`` is their tensor product, and there are ``symmetric_power``, ``exterior_power``, ``dual``, ``restricted`` (to a
subgroup) and ``GroupRepresentation.induced`` (from one):

>>> V = irreducible_representations(symmetric_group(4))[3]
>>> V.dimension, (V * V).decompose(), V.exterior_power(2).decompose()
(3, {0: 1, 2: 1, 3: 1, 4: 1}, {3: 1})

How many polynomials of each degree does a group leave alone? For the symmetries of a cube, with 3 variables:

>>> V.count_invariants(6)
[1, 0, 1, 0, 2, 0, 3]
>>> V.homomorphisms(V)
[[[1, 0, 0], [0, 1, 0], [0, 0, 1]]]

By Schur's lemma, only multiples of the identity commute with an irreducible one.

Other fields
------------

Modulo a prime that divides the order of the group, a representation can have a smaller one inside without being a sum. ``composition_factors``
finds the pieces:

>>> V = GroupRepresentation(symmetric_group(3))
>>> V.over(GF(3)).composition_factors()
[<representation of S3 of dimension 1 over GF(3)>, <representation of S3 of dimension 1 over GF(3)>, <representation of S3 of dimension 1 over GF(3)>]
>>> V.over(GF(5)).composition_factors()
[<representation of S3 of dimension 1 over GF(5)>, <representation of S3 of dimension 2 over GF(5)>]

McKay's graphs
--------------

Take a group of rotations of space, as 2 x 2 matrices. Draw a line from each irreducible representation to those that you get when you multiply it by these
matrices. John McKay saw that this gives the Dynkin diagrams of :doc:`Lie algebras <lie_theory>`, with one more vertex:

>>> V = irreducible_representations(quaternion_group())[4]
>>> mckay_graph(V).edges()
[(0, 4), (1, 4), (2, 4), (3, 4)]

This is D4 with one more vertex. The :doc:`gallery <../gallery>` has the picture for E8.

Permutations and Young diagrams
-------------------------------

For permutations of n things there is one irreducible representation for each way to write n as a sum. `specht_representation` makes it from the shape:

>>> V = specht_representation((3, 1))
>>> V(Permutation((1, 2, 3, 4))), V.dimension
([[-1/3, 8/9, 0], [-1/2, -1/6, 3/4], [-1, -1/3, -1/2]], 3)

The same shapes belong to representations of the matrices GL(n). `schur_polynomial` is the character, and `littlewood_richardson` multiplies two:

>>> schur_polynomial((2, 1), 2)
x1**2*x2 + x1*x2**2
>>> littlewood_richardson((2,), (1, 1))
{(3, 1): 1, (2, 1, 1): 1}

Adding spins
------------

For rotations, there is a representation for each spin j = 0, 1/2, 1, ... with 2 j + 1 dimensions. `spin_matrices` has the three small rotations, and
`wigner_d_matrix` the finite ones:

>>> spin_matrices(1)[2]
Matrix([[1, 0,  0],
        [0, 0,  0],
        [0, 0, -1]])
>>> wigner_d_matrix("1/2", 0, pi()/2)
Matrix([[0.70710678118654752440084436210484903928483593768846, -0.70710678118654752440084436210484903928483593768849],
        [0.70710678118654752440084436210484903928483593768849,  0.70710678118654752440084436210484903928483593768846]])

Two particles with spins j1 and j2 together have a spin from \|j1 - j2\| to j1 + j2. `clebsch_gordan` has the numbers for that. An electron with orbital spin 1,
together with its own spin 1/2, has the spin 3/2 in two of three cases here:

>>> half = "1/2"
>>> [round(clebsch_gordan(1, half, j, 0, half, half)**2, 20) for j in ("3/2", half)]
[Num('0.66666666666666666667'), Num('0.33333333333333333333')]

`wigner_3j` is the same with more symmetry. `wigner_6j` and `wigner_9j` are for three and four spins.

How a representation splits over a normal subgroup is on the page about :doc:`Clifford theory <clifford_theory>`.

The representations of Lie algebras such as those of SU(3) or E8 are on the page about :doc:`Lie theory <lie_theory>`.
