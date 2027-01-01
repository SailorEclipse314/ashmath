Proofs from axioms
==================

.. currentmodule:: ashmath

A `Theory` has some axioms, and you prove theorems from them. Every proof is checked, down to the rules of logic. You can
use ready-made axioms, such as those of groups, whole numbers or ZFC, or make up your own. You can also assume something
without a proof, and see what follows from it. This page needs :doc:`first_order`.

A first theorem
---------------

>>> T = Theory("Groups", {"associative": "forall x, y, z: (x*y)*z = x*(y*z)",
...                       "identity": "forall x: e*x = x",
...                       "inverse": "forall x: inv(x)*x = e"}, constants="e")

These axioms only say that ``e*x`` is x. Is ``x*e`` also x? First show that ``x*inv(x)`` is e:

>>> T.prove("right inverse", "forall x: x*inv(x) = e", """
...     take x
...     x*inv(x) = e*(x*inv(x))                         by identity
...              = (inv(inv(x))*inv(x))*(x*inv(x))      by inverse
...              = inv(inv(x))*((inv(x)*x)*inv(x))      by associative
...              = inv(inv(x))*inv(x)                   by inverse, identity
...              = e                                    by inverse
... """)
<theorem right inverse: ∀x: x*inv(x) = e>
>>> T.prove("right identity", "forall x: x*e = x", "by right inverse, associative, inverse, identity")
<theorem right identity: ∀x: x*e = x>

If a step doesn't follow, prove raises a `ProofError` that says where. If it can, it also gives a small structure where the
reasons hold and the step doesn't:

>>> try:
...     T.prove("commutative", "forall x, y: x*y = y*x", """
...         take x, y
...         x*y = y*x   by associative
...     """)
... except ProofError as error:
...     print(error)
line 3, "x*y = y*x   by associative": "x*y = y*x" doesn't follow from associative. It can still be false

Writing proofs
--------------

Each line is one step. A line can use the reasons after ``by`` and everything that was shown before it. ashmath fills in
the small steps in between, so a line can be about as large as in a book.

==============================  =====================================================================
Line                            What it does
==============================  =====================================================================
``x*e = x  by a, b``            shows this from a and b. ``by`` can be left out
``= y  by a``                   goes on with the last line, as in ``x*e = ... = y``
``... as h``                    gives what the line says a name, to use after ``by``
``take x``                      to show "for all x", take any x
``suppose p``                   to show "p -> q", suppose p
``suppose not p``               to show p, suppose the opposite and look for a contradiction
``obtain x where p  by a``      something like this exists, so call it x
``use t``                       to show "there exists x", it is enough to show it for t
``show p:``                     shows p by the lines below it, further to the right
``case p:``                     the proof if p holds, below it. One of the cases must always hold
``by a, b``                     what is left to show follows from these
``contradiction  by a``         what is known can't be
``# ...``                       a remark
==============================  =====================================================================

This one uses many of them:

>>> O = Theory.orders(total=True)
>>> O.define("less", "x < y <-> x <= y and x != y")
<definition less: ∀x, y: x < y ↔ x ≤ y ∧ x ≠ y>
>>> O.prove("not both", "forall x, y: not (x < y and y < x)", """
...     take x, y
...     suppose x < y and y < x
...     x <= y and y <= x and x != y    by less
...     contradiction                   by antisymmetric
... """)
<theorem not both: ∀x, y: ¬(x < y ∧ y < x)>
>>> O.prove("least of two", "forall x, y: exists z: z <= x and z <= y and (z = x or z = y)", """
...     take x, y
...     x <= y or y <= x                by total
...     case x <= y:
...         use x
...         by reflexive
...     case y <= x:
...         use y
...         by reflexive
... """)
<theorem least of two: ∀x, y: ∃z: z ≤ x ∧ z ≤ y ∧ (z = x ∨ z = y)>

``by associative with x: a, y: b`` uses a "for all" for these terms, if ashmath doesn't find by itself which ones it needs.

If you don't see yet how a proof goes, make it one step at a time, and look at what is left after each step. See :doc:`interactive_proofs`.

Many theorems need no proof at all. Leave it out, and ashmath looks for one, as in :doc:`automatic_proofs`:

>>> O.prove("less is transitive", "forall x, y, z: x < y and y < z -> x < z")
<theorem less is transitive: ∀x, y, z: x < y ∧ y < z → x < z>

`Theory.follows` asks if something follows without adding it, and `Theory.counterexample` looks for a structure that shows
that it doesn't:

>>> O.follows("forall x: x < x") is None
True
>>> O.counterexample("forall x, y: x < y").holds("forall x: x <= x")
True

Axioms for any formula
----------------------

Induction isn't one axiom, but one for each formula. In a theory it has a relation P that stands for any formula:

>>> N = Theory.peano()
>>> N["induction"].statement.symbols()
'P(0) ∧ (∀n: P(n) → P(s(n))) → (∀n: P(n))'

Here ``s(n)`` is the next number. If you want to show something "for all n", then ``by induction`` works out what P is:

>>> N.prove("zero plus", "forall n: 0 + n = n", "by induction, add zero, add next")
<theorem zero plus: ∀n: 0 + n = n>
>>> N.prove("next plus", "forall m, n: s(m) + n = s(m + n)", """
...     take m
...     by induction, add zero, add next
... """)
<theorem next plus: ∀m, n: s(m) + n = s(m + n)>
>>> N.prove("commutative", "forall m, n: m + n = n + m", """
...     take m
...     m + 0 = 0 + m                                   by add zero, zero plus
...     show forall n: m + n = n + m -> m + s(n) = s(n) + m:
...         by add next, next plus
...     by induction
... """)
<theorem commutative: ∀m, n: m + n = n + m>

Otherwise say what P is, with ``with``. Here is Russell's paradox as a theorem. ``separation`` says that every set A has a
subset of those x with P(x):

>>> Z = Theory.zfc()
>>> Z.prove("no set of everything", "not exists V: forall x: x in V", """
...     suppose exists V: forall x: x in V
...     obtain V where forall x: x in V
...     obtain R where forall x: x in R <-> x in V and x not in x   by separation with P(x): x not in x
...     contradiction                                               # is R in R?
... """)
<theorem no set of everything: ¬∃V: ∀x: x ∈ V>

Your own axioms can do the same, with ``schemas=``.

Assuming things
---------------

What would follow if something were true? Assume it, without a proof:

>>> T.assume("squares", "forall x: x*x = e")
<assumed squares: ∀x: x*x = e>
>>> t = T.prove("commutative", "forall x, y: x*y = y*x", """
...     take x, y
...     (x*y)*(x*y) = e                 by squares
...     x*y = x*((x*y)*(x*y))*y         by squares, right identity
...         = (x*x)*(y*x)*(y*y)         by associative
...         = y*x                       by squares, identity, right identity
... """)

A theorem knows what it rests on, also through other theorems:

>>> t.is_proven, t.rests_on
(False, ('associative', 'identity', 'inverse', 'squares'))
>>> T.consequences("squares")
['commutative']

This is also how to use a deep theorem before you have its proof. When you prove it later under the same name, everything that
rests on it is proven too:

>>> A = Theory("Example", {"first": "p", "second": "p -> q"})
>>> A.assume("big theorem", "q or r")
<assumed big theorem: q ∨ r>
>>> small = A.prove("small theorem", "not q -> r", "by big theorem")
>>> small.is_proven
False
>>> A.prove("big theorem", proof="by first, second")
<theorem big theorem: q ∨ r>
>>> small.is_proven, small.rests_on
(True, ('first', 'second'))

A proof can't go in a circle: the proof of the big theorem can't use the small one.

`Theory.extend` makes a new theory with more axioms and leaves the old one as it is, so you can try an axiom and also its
opposite.

Definitions
-----------

`Theory.define` gives a new relation, function or constant a meaning, as ``less`` above. If a theorem says that there is just
one thing of some kind, `Theory.define_unique` gives it a name:

>>> Z.prove("empty set", "exists! E: forall x: x not in E", """
...     obtain I where (exists E in I: forall x: x not in E)    by infinity
...     by extensionality
... """)
<theorem empty set: ∃!E: ∀x: x ∉ E>
>>> Z.define_unique("empty", "empty set")
<definition empty: ∀x: x ∉ empty>
>>> Z.prove("empty is a subset", "forall x: subset(empty, x)", "by empty, subset").rests_on
('extensionality', 'infinity')

Use the name of a definition after ``by``, like that of a theorem. Definitions can't prove anything new about the old signs.

Calculating in proofs
---------------------

`Theory.integers` and `Theory.reals` are about numbers with ``+``, ``-``, ``*``, ``<`` and ``<=``. There each step can calculate, so lines can be as large as in a book:

>>> Z = Theory.integers()
>>> Z.prove("even square", "forall n: mod(n*n, 2) = mod(n, 2)", """
...     take n
...     n = 2*div(n, 2) + mod(n, 2)               by division
...     mod(n, 2) = 0 or mod(n, 2) = 1            by division
...     n*n = 2*(2*div(n, 2)*div(n, 2) + 2*div(n, 2)*mod(n, 2)) + mod(n, 2)*mod(n, 2)
...     by division
... """).rests_on
('division', 'arithmetic')

The axiom ``arithmetic`` stands for every statement that is true because of what ``+``, ``-``, ``<`` and multiples mean. `decide_arithmetic` finds out which
ones are. :doc:`automatic_proofs` has more.

Theorems with other signs
-------------------------

What holds for all groups also holds for +, because the numbers of a ring are a group with + for ``*``, 0 for e and -x for ``inv(x)``. `Theory.include` takes the
theorems over, so nobody has to prove them twice:

>>> G = Theory.groups()
>>> G.prove("cancel", "forall a, b, c: a*b = a*c -> b = c")
<theorem cancel: ∀a, b, c: a*b = a*c → b = c>
>>> R = Theory.rings()
>>> R.include(G, {"x*y": "x + y", "e": "0", "inv(x)": "-x"}, "{} for +")
['left identity for +', 'left inverse for +', 'cancel for +']
>>> R["cancel for +"]
<theorem cancel for +: ∀a, b, c: a + b = a + c → b = c>

The axioms of groups must hold for the new signs. Those that aren't there yet are proven first, as the two others here. Then every step of each proof is
made again with the new signs, by the same rules of logic.

Many theories with their theorems are ready to use, in :doc:`formal_mathematics`.

Looking at a theory
-------------------

>>> print(A)
Example
<BLANKLINE>
Axioms
    first: p
    second: p → q
<BLANKLINE>
Theorems
    big theorem: q ∨ r
    small theorem: ¬q → r

print of a theorem shows its proof. formal_proof has every single step, with the rule of logic behind it:

>>> print(A["big theorem"].formal_proof())
 1. ¬(q ∨ r)   [assumption]
 2. q          [assumption]
 3. q ∨ r      [at least one 2]
 4. ⊥          [contradiction 1, 3]
 5. ¬q         [impossible 4]
 6. p → q      [assumption]
 7. p          [first]
 8. q          [so 6, 7]
 9. ⊥          [contradiction 5, 8]
10. ¬(p → q)   [impossible 9]
11. p → q      [second]
12. ⊥          [contradiction 10, 11]
13. q ∨ r      [the opposite is impossible 12]

The arrows of `Theory.graph` go from each axiom or theorem to those that use it. ``Plot().draw(T.graph())`` draws them, as in
the :doc:`gallery <../gallery>`. pickle and copy work with theories, and check every proof again.

What to trust
-------------

A theorem can only be made by the rules of logic, which are all in one small file, ``proof_system/kernel.py``. The part that
fills in small steps is much larger, but it can only use those rules. A mistake there means that it misses a proof, never that
it finds a wrong one.

The axiom ``arithmetic`` of `Theory.integers` and `Theory.reals` is the only one that isn't a formula. What it says comes from `decide_arithmetic`, so a theorem that
has it in ``rests_on`` also trusts that. `Theorem.check` decides all those statements again.

What this can't check is if the axioms are what you meant. Axioms that contradict each other prove everything.
`Theory.model` looks for a finite structure where they all hold. If there is one, they don't contradict each other:

>>> Theory.groups().model(2) is not None
True

.. note::

   This is classical first-order logic with equality. For others see :doc:`nonclassical_logic` and :doc:`type_theory`. No program can prove everything that is true. If a step is right but not
   found, give more reasons or a step in between.
