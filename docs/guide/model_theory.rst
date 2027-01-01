Model theory
============

.. currentmodule:: ashmath

Model theory is about formulas and the structures where they hold. Read :doc:`first_order` first, which explains
`FirstOrderFormula` and `Structure`.

Finding structures
------------------

A model of some axioms is a structure where they all hold. `find_model` searches for one of a given size. These are
the axioms of a group:

>>> group = ["forall x, y, z: x*(y*z) = (x*y)*z",
...          "forall x: x*e = x and e*x = x",
...          "forall x: exists y: x*y = e"]
>>> G = find_model(group, 2)
>>> G.tables()["*"][1, 1], G.tables()["e"]
(0, (0,))

It is a good way to find counterexamples: ask for the axioms and the opposite of a claim. Is every group
commutative?

>>> G = find_model(group + ["exists x, y: x*y != y*x"], range(1, 7))
>>> len(G.items)
6

So no, and the smallest one that isn't has 6 things.

.. warning::

   If there is none, it is certain only for the sizes you asked for. There can still be larger ones, or only infinite
   ones.

`all_models` gives all of them, where those that only differ in names count as the same:

>>> [sum(1 for G in all_models(group, n)) for n in range(1, 6)]
[1, 1, 1, 2, 1]

Structures from the rest of ashmath
-----------------------------------

Structure.of makes one from a group, a finite ring or field, a `Poset` or a `Relation`:

>>> S3 = Structure.of(symmetric_group(3))                 # *, inverse(x) and e
>>> len(S3.find("x*x = e"))
4
>>> Structure.of(GF(9)).holds("exists x: x*x = -1")       # + - * 0 and 1
True

The same up to names
--------------------

>>> square = Structure.of(cyclic_group(4))
>>> square.is_isomorphic(Structure.of(klein_four_group()))
False
>>> sum(1 for f in square.automorphisms())                # ways to rename that change nothing
2

If an automorphism takes one thing to another, then no formula can tell them apart. orbits shows these groups, and
is_definable says if a formula can describe just some of the things:

>>> D = Structure.of(Poset.divisors(6))
>>> D.orbits() == [{1}, {2, 3}, {6}]
True
>>> D.is_definable([2]), D.is_definable([2, 3])
(False, True)

Two finite structures that aren't isomorphic differ in some sentence. rounds_to_tell_apart says how many "for all" and
"there exists" it needs inside each other:

>>> three, four = Structure.of(Poset.chain(3)), Structure.of(Poset.chain(4))
>>> three.rounds_to_tell_apart(four)
3

An endless order
----------------

The fractions are infinite, so no `Structure` can hold them. But their order is simple enough to decide everything
about it. `eliminate_quantifiers` finds a formula without "for all" and "there exists" that says the same:

>>> eliminate_quantifiers("exists x: a < x and x < b")
FirstOrderFormula('a < b')
>>> eliminate_quantifiers("forall x, y: x < y -> exists z: x < z < y")
FirstOrderFormula('true')

It works for every order that has no gaps and no ends, so also for the real numbers. It only knows ``=`` and ``<``, and
not ``+`` or ``*``.

Arithmetic with + and <
-----------------------

Say which numbers you mean, and there can be ``+``, ``-`` and multiples too. For real numbers:

>>> eliminate_quantifiers("exists x: a < 2*x and x < b", numbers="reals")
FirstOrderFormula('a < 2*b')

For whole numbers, ``divides(3, x)`` can be a part of the answer:

>>> eliminate_quantifiers("exists x: a = 3*x and x > 1", numbers="integers")
FirstOrderFormula('divides(3, a) and 6 <= a')

Without free names, only true or false is left. `decide_arithmetic` says which. With coins of 3 and 5 you can pay everything from 8 up, but not 7:

>>> decide_arithmetic("forall n: n >= 8 -> exists a, b: a >= 0 and b >= 0 and n = 3*a + 5*b")
True
>>> decide_arithmetic("forall n: n >= 7 -> exists a, b: a >= 0 and b >= 0 and n = 3*a + 5*b")
False

Presburger showed in 1929 that this always works for whole numbers. As soon as x*y can be a part of the statement, no program can do it, which is what Gödel found
two years later. `Theory.integers` has proofs for such statements, when ashmath finds them.
