Abstract algebra
================

.. currentmodule:: ashmath

Rings and fields
----------------

You call a ring to get one of its elements, and then calculate as usual:

>>> R = IntegersMod(12)
>>> R(5) * R(7)
11
>>> R.units()
[1, 5, 7, 11]

`GF` gives a finite field, also with 4, 8 or 9 elements:

>>> F = GF(9)
>>> a = F.generator
>>> a**2, a.order()
(2*a + 1, 8)

`NumberField` adds a root of a polynomial to the fractions. The cube root of 2, exactly:

>>> r = NumberField(lambda x: x**3 - 2, "r").generator
>>> r**3
2
>>> 1 / (1 + r)
(r**2 - r + 1)/3

Polynomials
-----------

`factor` factors over the fractions, or over the field you say:

>>> factor(lambda x: x**4 + 1)
(1, [(x**4 + 1, 1)])
>>> factor(lambda x: x**4 + 1, GF(5))
(1, [(x**2 + 2, 1), (x**2 + 3, 1)])

Equations in several variables go in an ideal. Its Groebner basis in the order "lex" gets rid of
one variable after the other. Where do ``x**2 + y**2 = 5`` and ``x*y = 2`` meet?

>>> Q = PolynomialRing(QQ, "x", "y")
>>> x, y = Q.variables
>>> basis = Q.ideal(x**2 + y**2 - 5, x*y - 2).groebner_basis("lex")
>>> basis
[x + 1/2*y**3 - 5/2*y, y**4 - 5*y**2 + 4]

The last one has only y in it, and it factors:

>>> factor(lambda y: y**4 - 5*y**2 + 4)
(1, [(y - 1, 1), (y + 1, 1), (y - 2, 1), (y + 2, 1)])

So y is 1, -1, 2 or -2, and the first one gives the x for each.

Groups
------

A `Group` is made from a few of its elements. Those can be permutations, matrices, or anything else
you can multiply:

>>> G = Group(Permutation((1, 2, 3, 4)), Permutation((1, 3)))
>>> G.order(), G.describe()
(8, 'D4')
>>> [H.order() for H in G.subgroups() if G.is_normal(H)]
[1, 2, 4, 4, 4, 8]
>>> print(G.character_table())
class  ()  (1 2 3 4)  (1 3)  (1 3)(2 4)  (1 4)(2 3)
size    1          2      2           1           2
X1      1          1      1           1           1
X2      1          1     -1           1          -1
X3      1         -1      1           1          -1
X4      1         -1     -1           1           1
X5      2          0      0          -2           0

Permutation groups can be very large. All positions of a Rubik's cube:

>>> rubiks_cube_group().order()
43252003274489856000

Which equations have a formula
------------------------------

Galois theory says when the roots of a polynomial can be written with roots:

>>> galois_group(lambda x: x**5 - x - 1).describe()
'S5'
>>> is_solvable_by_radicals(lambda x: x**5 - x - 1)
False

Turning things in space
-----------------------

Quaternions do this without the trouble that angles give:

>>> q = rotation_quaternion([1, 1, 1], 2*pi()/3)
>>> [round(x, 30) for x in q.rotate([1, 2, 3])]
[Num('3'), Num('1'), Num('2')]

Lie algebras
------------

>>> e, f, h = sl(2).basis()
>>> e.bracket(f)
h
>>> RootSystem("E8").dimension()
248
