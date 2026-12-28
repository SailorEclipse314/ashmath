Discrete mathematics
====================

.. currentmodule:: ashmath

Formulas for sequences whose numbers come from the ones before, generating functions, and counting. Primes, binomials and partitions
are on the page about :doc:`number theory <number_theory>`, and there are pages about :doc:`graphs <graph_theory>`,
:doc:`logic <logic>` and :doc:`automata <automata>`. Counting of trees, paths, permutations and colorings is on the page about
:doc:`enumerative combinatorics <enumerative_combinatorics>`.

Recurrences
-----------

`solve_recurrence` turns a rule into a formula. Here is the number of moves for the towers of Hanoi:

>>> solve_recurrence(lambda a, n: 2*a(n-1) + 1, [0])
lambda n: 2**n - 1
>>> solve_recurrence(lambda a, n: a(n-1) + a(n-2), [0, 1])
lambda n: sqrt(5)*(((1 + sqrt(5))/2)**n - ((1 - sqrt(5))/2)**n)/5
>>> solve_recurrence(lambda a, n: 3*a(n-1) - 2*a(n-2) + n, [0, 1])
lambda n: 2**(n + 2) - (n**2 + 5*n + 8)/2
>>> solve_recurrence(lambda a, n: n*a(n-1), [1])
lambda n: gamma(n + 1)

The list has the first numbers, from ``a(0)`` on. If they begin somewhere else, say so with ``first=``.

A `Recurrence` keeps the rule. It gives single numbers, also very late ones, and works without a formula:

>>> r = Recurrence(lambda a, n: a(n-1)**2 + 1, [1])
>>> r.terms(6)
[1, 2, 5, 26, 677, 458330]
>>> Recurrence(lambda a, n: a(n-1) + a(n-2), [0, 1]).at(10**18, modulo=1000)
875

If you only have the numbers, `conjecture_formula` guesses the rule.

How long does a program take?
-----------------------------

A program that cuts its problem into 2 halves and does n steps besides takes about this many steps. `master_theorem` knows it from the
number of parts, how much smaller they are, and the other work:

>>> master_theorem(2, 2, lambda n: n)
lambda n: n*ln(n)
>>> master_theorem(7, 2, lambda n: n**2)
lambda n: n**(ln(7)/ln(2))

Generating functions
--------------------

A generating function has the whole sequence in one function, f(0) + f(1)*x + ``f(2)*x**2`` + ...:

>>> generating_function(lambda n: n**2)
lambda x: (x + x**2)/(1 - x)**3
>>> generating_function(fibonacci)
lambda x: x/(1 - x - x**2)
>>> generating_function(lambda n: factorial(2*n)/factorial(n)**2)
lambda x: 1/sqrt(1 - 4*x)

With ``exponential=True`` each number is divided by n! first. That is the usual way to count things that have names:

>>> generating_function(derangements, exponential=True)
lambda x: exp(-x)/(1 - x)

`coefficient_formula` goes back, and `power_series` gives the numbers one by one. How many ways are there to pay n cents with coins of
1 and 2 cents?

>>> f = coefficient_formula(lambda x: 1/((1 - x)*(1 - x**2)))
>>> f
lambda n: (-1)**n/4 + (2*n + 3)/4
>>> [int(f(n)) for n in range(8)]
[1, 1, 2, 2, 3, 3, 4, 4]

Inclusion and exclusion
-----------------------

To count what is in at least one of several sets, add up their sizes, take away what is in two of them, add what is in three, and so
on. `inclusion_exclusion` does that for sets:

>>> sets = [{1, 2, 3, 4}, {3, 4, 5}, {4, 5, 6}]
>>> inclusion_exclusion(sets), inclusion_exclusion(sets, exactly=2)
(6, 2)

or for a function that says how large each overlap is. It gets the numbers of the sets, such as (0, 2). How many numbers up to 1000 can be divided by 2, 3 or 5?

>>> p = [2, 3, 5]
>>> inclusion_exclusion(lambda some: 1000 // lcm(*[p[i] for i in some]), 3)
734

`surjections` counts the ways to give n things to k people so that everybody gets one, and `restricted_permutations` the orders where
some things may not be in some places:

>>> surjections(5, 3)
150
>>> restricted_permutations(4, [(0, 0), (1, 1), (2, 2), (3, 3)])
9

Sums of whole numbers
---------------------

`count_solutions` says in how many ways weights add up to a total, for example how to change a dollar. `integer_solutions` lists them:

>>> count_solutions(100, [1, 5, 10, 25, 50])
292
>>> integer_solutions(5, [1, 2])
[(1, 2), (3, 1), (5, 0)]

``limits`` gives the least and the most of each one. `compositions` are the ways to write a number as a sum where the order counts.

Orders and pairs
----------------

>>> gray_code(2)
[(0, 0), (0, 1), (1, 1), (1, 0)]
>>> de_bruijn_sequence("01", 3)
'00010111'
>>> josephus(41, 3)
31

In a `gray_code` only one digit changes from each line to the next. A `de_bruijn_sequence`, written around a circle, has every word of
that length exactly once. `josephus` says who is left when every third one in a circle has to go.

`stable_matching` makes pairs from wishes, so that no two would both rather have each other:

>>> stable_matching({"Ann": ["Xi", "Yu"], "Bo": ["Xi", "Yu"]}, {"Xi": ["Bo", "Ann"], "Yu": ["Ann", "Bo"]})
{'Ann': 'Yu', 'Bo': 'Xi'}

What to watch out for
---------------------

- There are formulas for linear rules with fixed numbers, also with polynomials and powers of n beside them, and for many rules that go
  back one step. For others you get a ValueError, and ``Recurrence`` still gives the numbers.
- If the roots aren't square roots, the formula has long decimals in it. Its values are right to about ``Num.precision`` digits, while
  ``r[n]`` is exact.
