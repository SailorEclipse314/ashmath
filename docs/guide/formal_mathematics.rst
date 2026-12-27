A library of theorems
=====================

.. currentmodule:: ashmath

ashmath comes with a library of theorems, from "not not p is p" to "there are infinitely many primes". Each one has a proof that is checked down to the axioms.
You can look things up, use them in your own proofs, and add your own. This page needs :doc:`proof_system`.

Looking something up
--------------------

`formal_theorem` finds a theorem by its name. print shows what it says in words, the formula, the proof, and the axioms that it needs:

>>> print(formal_theorem("prime divisor"))      # doctest: +ELLIPSIS
prime divisor (theorem in numbers)
Every number but 1 has a prime that divides it.
∀n: n ≠ 1 → (∃p: prime(p) ∧ divides(p, n))
Proof:
...
Rests on: zero is first, next is different, add zero, add next, times zero, times next, induction

`formal_theorems` looks for words. They can be in the name, in the formula or in the description:

>>> [t.name for t in formal_theorems("infinit", "numbers")]
['infinitely many primes']
>>> formal_theorems("fixed point")
[<theorem knaster and tarski in complete orders: (∀x, y: x ≤ y → f(x) ≤ f(y)) → (∃x: f(x) = x ∧ (∀y: f(y) = y → y ≤ x))>]

If you know the formula but not the name, give the formula. The names of the variables don't matter:

>>> formal_theorems("forall a: a*inv(a) = e")
[<theorem right inverse in groups: ∀x: x*inv(x) = e>]

What is in it
-------------

===========================================  ==================================================================================
Theories                                     Some of the theorems
===========================================  ==================================================================================
logic                                        De Morgan's laws, the drinker paradox, the barber
sets                                         Russell's paradox, ordered pairs, Cantor's theorem, the whole numbers as sets
orders, total orders, complete orders        only one least thing, fixed points (Knaster and Tarski)
lattices, distributive lattices,             absorption, De Morgan's laws again
boolean algebras
groups, commutative groups                   undoing two things, cosets, conjugates, homomorphisms and their kernels
rings, commutative rings, integral domains,  minus times minus is plus, quadratic equations, adding fractions
fields
ordered fields, real numbers                 squares aren't negative, no i in an ordered field, whole numbers get larger than any
                                             real number (Archimedes)
numbers                                      1 + 1 = 2, division with a remainder, Euclid's lemma, infinitely many primes, the
                                             square root of 2 isn't a fraction
conjectures                                  what would follow from Goldbach's conjecture
projective planes, duality                   every theorem with points and lines swapped
tarski geometry                              geometry with only points, and reflecting them
metric spaces, topological spaces            balls are open, limits are unique, open and closed sets
===========================================  ==================================================================================

``print(formal_library())`` says more about each, and ``print(formal_theory("groups"))`` lists everything in one. The :doc:`gallery <../gallery>` has a picture of how they
build on each other.

Using it in your own proofs
---------------------------

`formal_theory` gives a `Theory` with all its theorems. It is your own copy, so go on from there:

>>> N = formal_theory("numbers")
>>> N.prove("next to each other", "forall p, n: prime(p) and divides(p, n) -> not divides(p, n + 1)", """
...     take p, n
...     suppose prime(p) and divides(p, n)
...     suppose divides(p, n + 1)
...     divides(p, 1)               by divides the rest
...     p = 1                       by divides one
...     contradiction               by prime
... """)
<theorem next to each other: ∀p, n: prime(p) ∧ divides(p, n) → ¬divides(p, n + 1)>

Say which theorems a step needs, with ``by``. ashmath can still look for a whole proof by itself, but with 100 theorems to choose from it takes longer.

Proven or assumed
-----------------

Nobody knows if Goldbach's conjecture is true. In the library it is only *assumed*, and whatever uses it says so:

>>> t = formal_theorem("primes in the middle")
>>> t.is_proven, t.theorem.assumptions
(False, ('goldbach',))
>>> [t.name for t in formal_theorems(kind="assumed")]
['goldbach', 'twin primes']

Everything outside of the theory ``conjectures`` is proven from the axioms of its theory.

Writing your own
----------------

A library is text that people can read too. Below each thing you can say in words what it means:

>>> library = FormalLibrary('''
... theory switches: Switches
...     Each switch s can be pressed, and press(s) is what it is after that.
...     constants: on, off
...
... axiom twice: forall s: press(press(s)) = s
...     Pressing it twice changes nothing.
... axiom changes: press(on) = off
... axiom different: on != off
...
... theorem back: press(off) = on
...     proof: by twice, changes
...
... theorem no switch stays: forall s: s = on or s = off -> press(s) != s
...     proof:
...         take s
...         suppose s = on or s = off
...         case s = on:
...             by changes, different
...         case s = off:
...             by back, different
... ''')
>>> library
<formal library: 1 theory, 2 theorems>
>>> library["switches", "no switch stays"].is_proven
True

The class `FormalLibrary` lists all kinds of lines. A theory can go on from another one, with ``goes on from: groups``, and ``include`` takes the theorems of another theory with other signs, like
`Theory.include`.

If something is wrong, the error says in which line:

>>> library.add('''
... theory switches:
... theorem always on: forall s: s = on
...     proof: by twice, changes
... ''')
>>> try:
...     library.theory("switches")
... except LibraryError as error:
...     print(error)
always on in switches: line 4, "by twice, changes": "forall s: s = on" doesn't follow from twice and changes. It can still be false

``library.remove("switches", "always on")`` takes it out again.

add with ``theory switches:`` and no title added to the theory that was there. add also takes a `Theory` that you made in Python. ``library.save("mine.txt")`` writes
everything to a file, and ``library.load("mine.txt")`` reads it again. To have your theories next to those of ashmath, use ``formal_library().load("mine.txt")``.

When proofs are checked
-----------------------

Reading a library and looking for theorems is quick, because it checks no proofs. A proof is checked when you ask for the theorem itself, for example with print, ``rests_on`` or
`formal_theory`, together with everything before it in its theory. `FormalLibrary.check` checks all of them:

>>> formal_library().check()
True

.. note::

   This is first-order logic, so there are no "for all sets of numbers" or "for all functions" in the theory of whole numbers. A theorem about any map f or any property P is possible, as in
   "homomorphism keeps e" and "strong induction". For analysis there are theorems in words, without proofs: see `analysis_theorem`.

:doc:`knowledge` shows how all theorems hang together, and :doc:`conjectures` how to guess new ones.
