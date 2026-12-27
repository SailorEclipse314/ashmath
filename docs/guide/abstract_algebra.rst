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

It also works with several variables:

>>> x, y = PolynomialRing(QQ, "x", "y").variables
>>> factor(x**4 + 4*y**4)
(1, [(x**2 + 2*x*y + 2*y**2, 1), (x**2 - 2*x*y + 2*y**2, 1)])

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

So y is 1, -1, 2 or -2, and the first one gives the x for each. The page about :doc:`commutative algebra <commutative_algebra>` shows how to take such a set
of equations apart.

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

The matrices that belong to these characters are on the page about :doc:`representation theory <representation_theory>`.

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

Hypercomplex numbers
--------------------

These have other units than i. In split-complex numbers the square of j is 1, and in dual numbers the
square of e is 0:

>>> split_complex(1, 2) * split_complex(3, 4)
11 + 10j
>>> dual_number(2, 1)**3
8 + 12e

The 12 is the slope of ``x**3`` at 2. Not every number has an inverse, because two that aren't 0 can
have the product 0:

>>> split_complex(1, 1) * split_complex(1, -1)
0
>>> split_complex(1, 1).is_zero_divisor()
True

There are also `dual_complex`, `bicomplex`, `split_quaternion` and `split_octonion`, and
`quaternion`, `octonion` and `sedenion` for the ones where all squares are -1. The numbers have
``exp()``, ``ln()`` and ``sqrt()``, unless the brackets in a product matter:

>>> split_quaternion(5, 0, 4).sqrt()
2 + j

For others, name the units and say what each two of them give:

>>> S = HypercomplexSystem("a b", {("a", "a"): "b", ("a", "b"): 1, ("b", "b"): "a"})
>>> a, b = S.basis()
>>> (1 + a) * (2 + b)
3 + 2a + b
>>> S.is_commutative(), S.is_associative()
(True, True)

Your own number system
----------------------

A `NumberSystem` is made from your own rules for + and ``*``. Each is a function of two values, or a
table. Here are four elements with tables:

>>> S = NumberSystem([[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]],
...                  [[0, 0, 0, 0], [0, 1, 2, 3], [0, 2, 3, 1], [0, 3, 1, 2]])
>>> S(2) + S(3), S(2) * S(3), 1 / S(2)
(1, 1, 3)
>>> S.describe()
'field'

``laws()`` shows which laws hold, with numbers that break the others. In rock, paper, scissors, let the
sum of two be the one that wins, and the product the first one:

>>> beats = {("rock", "scissors"), ("paper", "rock"), ("scissors", "paper")}
>>> game = NumberSystem(lambda a, b: a if a == b or (a, b) in beats else b,
...                     lambda a, b: a, ["rock", "paper", "scissors"])
>>> game("rock") + game("paper")
paper
>>> game.laws()["+ commutative"]
a + b = b + a: yes
>>> game.laws()["+ associative"]
(a + b) + c = a + (b + c): no: a = paper, b = rock, c = scissors

You can also try a law of your own. None means that nothing breaks it:

>>> S.counterexample(lambda a, b: (a + b)**2 == a**2 + b**2)
>>> S.counterexample(lambda a, b: (a + b)**3 == a**3 + b**3)
(1, 2)

With a list of elements every case is tried, so the answers are proven. If there are infinitely many
elements, give some of them as ``samples``. Then "no" is still certain, as long as your rules don't
round, but the rest only "seems so". The numbers a + b*r, where r*r = r + 1:

>>> T = NumberSystem(lambda x, y: (x[0] + y[0], x[1] + y[1]),
...                  lambda x, y: (x[0]*y[0] + x[1]*y[1], x[0]*y[1] + x[1]*y[0] + x[1]*y[1]),
...                  samples=[(a, b) for a in range(-2, 3) for b in range(-2, 3)])
>>> T((0, 1))**10
(34, 55)
>>> T.describe()
'seems to be an integral domain'

A system that obeys the laws of a ring can become a `Ring`, and then it works with polynomials,
matrices and so on. In a ring a plain 2 means 1 + 1, so your own elements go in as ``R(S(2))``:

>>> R = S.ring()
>>> factor(lambda x: x**2 + x + 1, R)
(1, [(x + 2, 1), (x + 3, 1)])

To write ordinary numbers with other digits, see :ref:`bases <bases>`.

Lie algebras
------------

>>> e, f, h = sl(2).basis()
>>> e.bracket(f)
h
>>> RootSystem("E8").dimension()
248

Their representations as matrices, and more, are on the page about :doc:`Lie theory <lie_theory>`. Groups such as SO(3) and SU(2) are on the one
about :doc:`matrix groups <matrix_groups>`.
