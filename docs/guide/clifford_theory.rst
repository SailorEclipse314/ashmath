Clifford theory
===============

.. currentmodule:: ashmath

What happens to an irreducible representation of a group if you only look at a normal subgroup? Alfred Clifford answered that in 1937, and the answer also shows how to
build the characters of a group from those of a smaller one. It has nothing to do with :doc:`Clifford algebras <clifford_algebra>`, which are named after another Clifford. The
page about :doc:`representation theory <representation_theory>` has the basics.

Going down
----------

>>> G = symmetric_group(4)
>>> N = G.normal_subgroups()[1]
>>> C = CliffordTheory(G, N)
>>> C
<CliffordTheory of S4 over C2 x C2>

An element x of G turns a character of N into another one, whose value at n is the old one at x\ :sup:`-1` n x. So the characters of N fall into orbits:

>>> [len(orbit) for orbit in C.orbits()]
[1, 3]

Clifford's theorem says: on N, an irreducible character of G is some number e times the sum of one orbit. ``split`` finds both. You can give a character by its number in the
character table:

>>> s = C.split(3)
>>> s.multiplicity, s.orbit
(1, [<character 1 1 -1 -1>, <character 1 -1 1 -1>, <character 1 -1 -1 1>])

Printing C shows everything at once. X1 is the first character in the table:

>>> print(C)
S4 over C2 x C2
orbit  length  degree  inertia group  extends  characters above
X1     1       1       S4             yes      X1, X2, 2*X3
X2     3       1       D4             yes      X4, X5

The spaces do the same as the characters. In an irreducible representation of G, each character in the orbit has a space of its own, and G moves these spaces around:

>>> V = irreducible_representations(G)[3]
>>> [len(basis) for theta, basis in C.homogeneous_parts(V)]
[1, 1, 1]

Going up
--------

The inertia group of a character theta of N has all elements of G that leave theta as it is. Its characters above theta are in a one-to-one correspondence with those
of G above theta: each one, induced to G, is irreducible.

>>> T = C.inertia_group(1)
>>> T.describe()
'D4'
>>> [(psi.degree, chi.degree) for psi, chi in C.correspondence(1)]
[(1, 3), (1, 3)]

So only the step from N to T is left. If theta can be extended to T, then Gallagher's theorem gives all characters above it: they are the products of one extension with the
characters of T/N.

>>> C.extends(1), len(C.extensions(1))
(True, 2)
>>> [(beta.degree, chi.degree) for beta, chi in C.gallagher(0)]
[(1, 1), (1, 1), (2, 2)]

Not every character extends. The center of the quaternion group has a character that is -1 at -1. If it extended, the group would have a character of degree 1 that isn't 1 at
-1, but -1 is a commutator:

>>> Q = quaternion_group()
>>> C = CliffordTheory(Q, Q.center())
>>> C.is_invariant(1), C.extends(1), C.split(4).multiplicity
(True, False, 2)

Characters from smaller groups
------------------------------

If the orbit is longer than 1, the character of G is induced from a smaller group. `primitive_source` goes down like this as far as it can, also through subgroups that aren't
normal. If it ends with a character of degree 1, there is a basis where all matrices have only one number in each row and column. `monomial_source` looks for that:

>>> H, psi = monomial_source(symmetric_group(4).character_table()[4])
>>> H.describe(), psi.degree
('D4', 1)

A group where this works for all characters is an M-group. All of them are solvable, but not all solvable groups are M-groups. The smallest exception has 24 elements:

>>> G = special_linear_group(2, 3)
>>> G.is_solvable(), is_monomial_group(G)
(True, False)

What to watch out for
---------------------

- The characters are those over the complex numbers. Modular representations are different.
- A `Character` belongs to one group object. Use ``C.normal.character_table()`` for those of N, and not those of another copy of the same group.
- `monomial_source` and `primitive_source` go through the subgroups, so they are for groups of up to a few thousand elements. `CliffordTheory` only needs the character tables.
