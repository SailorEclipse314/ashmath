Guessing theorems
=================

.. currentmodule:: ashmath

Before something can be proven, someone has to guess it. ashmath can do that too: it looks at many examples, says what they all have in common, throws out
what has a counterexample, and tries to prove the rest. What it gives are `Conjecture` objects, which are ``proven`` or ``open``.

Laws
----

`conjecture_laws` needs only a theory. From the three axioms of a group it finds what a book has in its first chapter:

>>> for c in conjecture_laws(Theory.groups()):
...     print(c)            # doctest: +ELLIPSIS
inv(e) = e
Proven, and known as inverse of e in groups.
Rests on: associative, left identity, left inverse
...

Each c has a ``statement``, and its ``theorem`` has the proof. If the law is in the :doc:`library of theorems <formal_mathematics>`, ``known_as`` says what it is called
there. So this gives only what is new to ashmath:

>>> T = Theory("Flips", {"back": "forall x, y: f(f(x, y), y) = x"})
>>> found = conjecture_laws(T, conditions=1)
>>> [c for c in found if c.is_new]
[<proven: forall x, y, z: f(x, y) = f(z, y) -> x = z>, <proven: forall x, y: f(x, y) = y -> f(y, y) = x>]

With ``conditions=1`` there are also statements "if p, then q", and with 2 they can have two conditions:

>>> conjecture_laws(Theory.orders(), conditions=2, size=3)
[<proven: forall x: x <= x>, <proven: forall x, y, z: x <= y and y <= z -> x <= z>, <proven: forall x, y: x <= y and y <= x -> y = x>]

For whole numbers it takes 0, 1, 2, ... as examples, and proves the laws by induction:

>>> for c in conjecture_laws(Theory.peano(), "0 1 + *"):
...     print(c.status, c.statement)
proven forall x, y: x*y = y*x
proven forall x, y: x + y = y + x
proven forall x: 0*x = 0
proven forall x: 1*x = x
proven forall x: 0 + x = x
proven forall x, y, z: x*(y + z) = x*y + x*z
proven forall x, y, z: x*y*z = x*(y*z)
proven forall x, y, z: x + y + z = x + (y + z)

Theories with many signs have very many laws, so choose a few signs, as here. A larger ``size`` gives longer laws, and more ``seconds`` more proofs.

Bounds
------

`conjecture_bounds` guesses inequalities between numbers that belong to things. In a connected graph, how many points can there be without an edge between any two of them?

>>> graphs = [g for n in (2, 3, 4, 5) for g in Graph.all(n, connected=True)]
>>> numbers = {"vertices": len, "matching": lambda g: len(g.maximum_matching()), "radius": Graph.radius}
>>> for c in conjecture_bounds(graphs, "independence_number", numbers, more=Graph.all(6, connected=True)):
...     print(c.statement, "|", len(c.examples), "of", c.tested)
independence_number <= vertices - matching | 90 of 142
independence_number >= radius | 35 of 142

The second number says for how many graphs the two sides are equal. Both are true for all connected graphs, but ashmath doesn't know that: they are open. The things in ``more`` are there to
prove guesses wrong. Take many small things for the examples and a few large or odd ones for ``more``.

Afterwards, test compares a guess with even more things:

>>> c = conjecture_bounds(graphs, "independence_number", numbers)[0]
>>> c.test(Graph.random(12, seed=k) for k in range(20)) is None
True

Rules
-----

`conjecture_rules` does the same for properties that are true or false. It gives a short list from which all others follow:

>>> numbers = {"prime": isprime, "even": lambda n: n % 2 == 0, "above 2": lambda n: n > 2, "square": lambda n: integer_root(n, 2)**2 == n,
...            "odd number of divisors": lambda n: len(divisors(n)) % 2 == 1}
>>> for c in conjecture_rules(range(1, 1000), numbers):
...     print(c.statement)
square -> odd number of divisors
odd number of divisors -> square
even and odd number of divisors -> above 2
never prime and odd number of divisors
never prime and even and above 2

Formulas
--------

`conjecture_formula` looks at the first numbers of a sequence. In how many ways can n letters be put into n envelopes, all of them wrong?

>>> c = conjecture_formula([1, 0, 1, 2, 9, 44, 265, 1854, 14833, 133496, 1334961])
>>> c
<open: a(n) = (n - 1)*a(n - 1) + (n - 1)*a(n - 2), a(0) = 1, a(1) = 0>
>>> c.predict(20) == derangements(20)
True

It also takes a function. The squares of the Fibonacci numbers have a rule of their own:

>>> conjecture_formula(lambda n: fibonacci(n)**2)
<open: a(n) = 2*a(n - 1) + 2*a(n - 2) - a(n - 3), a(0) = 0, a(1) = 1, a(2) = 1>

For power series there are `find_congruences` and `find_series_relations`, on the page about :doc:`q_series`.

Keeping a guess
---------------

A guess can go into a theory, where everything that rests on it says so, or into a :doc:`knowledge graph <knowledge>`:

>>> K = KnowledgeGraph()
>>> K.add("bound for the radius", "conjecture", formula="independence_number >= radius")
<conjecture bound for the radius>

.. note::

   Open means that it held for all the examples, and nothing more. It can be false, true and well known, or true and new. Some famous guesses held for very many numbers and
   were still false. A law that is proven is certain, because its proof is checked down to the axioms.
