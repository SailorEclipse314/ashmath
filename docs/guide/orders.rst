Order theory
============

.. currentmodule:: ashmath

In a partial order some things are below others, and some can't be compared. A `Poset` (partially ordered set) is a
finite one. Give pairs where the first is below the second, and what follows from them is added:

>>> P = Poset([("socks", "shoes"), ("trousers", "shoes"), ("shoes", "leave")])
>>> P.is_below("socks", "leave"), P.is_comparable("socks", "trousers")
(True, False)

There are other ways to make one:

>>> D = Poset.divisors(12)                                          # a is below b if it divides b
>>> S = Poset.subsets("abc")                                        # sets inside each other
>>> W = Poset.where([1, 2, 3, 4, 6], lambda a, b: b % a == 0)       # your own rule

Hasse diagrams
--------------

Plot draws an order with a line from each thing up to those that cover it, which are above it with nothing in
between:

.. code-block:: python

   p = Plot(axes=False, grid=False)
   p.draw(Poset.divisors(60))
   p.show()

There is a picture in the :doc:`gallery <../gallery>`. The same pairs as a list:

>>> D.covers()
[(1, 2), (1, 3), (2, 4), (2, 6), (3, 6), (4, 12), (6, 12)]

Top and bottom
--------------

A greatest thing is above everything. A maximal one only has nothing above it, so there can be several:

>>> W.maximal(), W.greatest()
([4, 6], None)
>>> P.minimal(), P.greatest()
(['socks', 'trousers'], 'leave')

join is the least thing above two others, and meet is the greatest one below both. For divisors they are the least
common multiple and the greatest common divisor. In a lattice every two things have both:

>>> D.join(4, 6), D.meet(4, 6), D.is_lattice()
(12, 2, True)
>>> print(W.join(4, 6))
None

Chains and antichains
---------------------

In a chain any two things can be compared, and in an antichain no two can:

>>> D.longest_chain(), D.height()
([1, 2, 4, 12], 4)
>>> S.width()                             # the size of the largest antichain
3

Dilworth's theorem says that you need just as many chains to cover the whole set:

>>> len(S.chain_cover())
3

Putting it in a list
--------------------

A linear extension is a list of everything where nothing comes before what is below it, such as an order to do
tasks in:

>>> for order in P.linear_extensions():
...     print(order)
['socks', 'trousers', 'shoes', 'leave']
['trousers', 'socks', 'shoes', 'leave']
>>> Poset.antichain(15).count_linear_extensions() == factorial(15)
True

The Möbius function
-------------------

It undoes sums over all that is below something. For divisors it is the one from number theory:

>>> D.mobius(1, 6), D.mobius(2, 12), mobius(6)
(1, 1, 1)
>>> S.mobius(frozenset(), frozenset("abc"))
-1

Other forms
-----------

>>> Poset.divisors(30).is_isomorphic(Poset.subsets("abc"))
True
>>> Poset.chain(2).product(Poset.chain(3)).width()
2

dual turns an order upside down, restrict keeps only some things, relation gives a `Relation`, and space gives the
`FiniteSpace` where a set is open if it has everything below its points.
