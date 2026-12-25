Sets and relations
==================

.. currentmodule:: ashmath

For finite sets, ashmath uses Python's own, which already have ``|``, ``&``, ``-`` and ``in``. These functions add
what they don't have. For sets of real numbers, see `RealSet`.

Subsets, groups and pairs
-------------------------

>>> list(subsets([1, 2, 3], 2))                 # leave out the 2 for all sizes
[{1, 2}, {1, 3}, {2, 3}]
>>> for way in set_partitions([1, 2, 3]):       # all ways to split it into groups
...     print(way)
[{1, 2, 3}]
[{1, 2}, {3}]
[{1, 3}, {2}]
[{1}, {2, 3}]
[{1}, {2}, {3}]
>>> sorted(cartesian_product([1, 2], "ab"))
[(1, 'a'), (1, 'b'), (2, 'a'), (2, 'b')]

`subsets` and `set_partitions` give one at a time, because there can be very many. To only count them, use
`binomial`, `bell` and `stirling2`.

Relations
---------

A `Relation` is a set of pairs. Give the pairs, or a rule:

>>> R = Relation([(1, 2), (2, 3)])
>>> (1, 2) in R, R[2]
(True, {3})
>>> divides = Relation.where([1, 2, 3, 6], lambda a, b: b % a == 0)
>>> divides[2]
{2, 6}

These say what kind of relation it is:

=====================  ============================================================
is_reflexive           everything is related to itself
is_irreflexive         nothing is
is_symmetric           if a is related to b, then b is related to a
is_antisymmetric       that never happens for two different things
is_transitive          if a is related to b and b to c, then a is related to c
is_connected           any two different things are related, at least one way
is_equivalence         reflexive, symmetric and transitive
is_partial_order       reflexive, antisymmetric and transitive
is_total_order         a partial order that is connected
is_function            everything is related to just one thing
is_injective           a function that never gives the same thing twice
is_surjective          a function that gives everything in the second set
is_bijective           both
=====================  ============================================================

>>> divides.is_partial_order(), divides.is_total_order()
(True, False)

.. note::

   Some answers depend on the set and not just on the pairs. Without ``on=``, the set is everything in the pairs.

   >>> Relation([(1, 1)]).is_reflexive(), Relation([(1, 1)], on=[1, 2]).is_reflexive()
   (True, False)

A relation can also go from one set to another:

>>> f = Relation.where([1, 2], lambda a, b: b == 2*a, to=[2, 4, 6])
>>> f.is_injective(), f.is_surjective()
(True, False)

New relations
-------------

The closures add as few pairs as they can:

>>> R.transitive_closure()
Relation([(1, 2), (1, 3), (2, 3)])
>>> R.symmetric_closure()
Relation([(1, 2), (2, 1), (2, 3), (3, 2)])

then does one relation after another, and ``**`` does the same one several times:

>>> R.then(R) == R**2 == Relation([(1, 3)], on=[1, 2, 3])
True

.. warning::

   ``R.then(S)`` does R first. Many books write that as S∘R, with the first one on the right.

An equivalence relation splits its set into classes, and from_classes goes the other way:

>>> same = Relation.where(range(6), lambda a, b: a % 3 == b % 3)
>>> same.classes()
[{0, 3}, {1, 4}, {2, 5}]
>>> Relation.from_classes([[0, 3], [1, 4], [2, 5]]) == same
True
