Proofs that ashmath finds
=========================

.. currentmodule:: ashmath

ashmath can look for a proof by itself. This page shows how to ask for one, how to read what it found, and what it can't do. It
needs :doc:`proof_system`.

Asking for a proof
------------------

Leave the proof out:

>>> T = Theory.groups()
>>> t = T.prove("inverse of a product", "forall x, y: inv(x*y) = inv(y)*inv(x)")
>>> t.is_proven, t.rests_on
(True, ('associative', 'left identity', 'left inverse'))

It works for any axioms. If every x*x is e, the group is commutative:

>>> S = T.extend("Groups of flips", {"squares": "forall x: x*x = e"})
>>> print(S.prove("commutative", "forall x, y: x*y = y*x"))
commutative (theorem)
∀x, y: x*y = y*x
Proof, found by ashmath:
    by associative, left identity, squares
Rests on: associative, left identity, squares

Each line comes from the axiom, theorem or lines in the square brackets. The x, y, z in a line are about all things. To prove
something, ashmath supposes the opposite: there are an x1 and a y1 where the statement is false. ⊥ is the contradiction at the
end. `Theorem.outline` gives only these lines, and `Theorem.formal_proof` every single step.

Every proof goes through the same small file of rules as one that you write, so a mistake in the search can't make a wrong
theorem.

``seconds`` says how long to look. It is 10 if you leave it out, and harder theorems can need a few minutes:

>>> R = Theory.rings().extend("Rings with x*x = x", {"squares": "forall x: x*x = x"})
>>> R.prove("commutative", "forall x, y: x*y = y*x", seconds=60)
<theorem commutative: ∀x, y: x*y = y*x>

When there is no proof
----------------------

If it finds a small structure where the statement is false, the error has it:

>>> try:
...     T.prove("only one thing", "forall x: x = e")
... except ProofError as error:
...     print(error)
...     print(error.counterexample.holds("exists x: x != e"))
"forall x: x = e" doesn't follow, because there is a small structure where it's false
True

Sometimes it can go through everything that follows, and then it is certain too, without a structure. The smallest group that
isn't commutative has 6 things:

>>> try:
...     T.prove("commutative", "forall x, y: x*y = y*x", seconds=60)
... except ProofError as error:
...     print(error)
"forall x, y: x*y = y*x" doesn't follow. The search tried everything, and found no contradiction in its opposite

Otherwise the error only says that it found no proof in this time. That says nothing about the statement.

`Theory.follows` asks the same, without adding a theorem.

Inductions
----------

With an axiom like induction, it tries an induction for each variable. Often that needs smaller theorems first. It finds
those by looking at where an induction gets stuck, as a person would:

>>> N = Theory.peano()
>>> t = N.prove("commutative", "forall m, n: m + n = n + m", seconds=300)
>>> for line in t.outline().split("\n"):
...     if "by induction" in line:
...         print(line)
(1) ∀k: 0 + k = k   by induction
(2) ∀k, m: s(k) + m = s(k + m)   by induction
∀m, n: m + n = n + m   by induction

The same works for ``m*n = n*m`` from the axioms alone, with four smaller theorems. They are only a part of this proof. If you want to
use them again, prove them under a name of their own. That also makes the next theorems much quicker.

Your own axiom can have a form of induction too. These are lists, where cons(x, y) puts x in front of the list y:

>>> L = Theory("Lists", {"empty": "forall y: app(nil, y) = y",
...                      "longer": "forall x, y, z: app(cons(x, y), z) = cons(x, app(y, z))"}, "nil",
...            {"induction": "P(nil) and (forall x, y: P(y) -> P(cons(x, y))) -> forall y: P(y)"})
>>> L.prove("associative", "forall x, y, z: app(app(x, y), z) = app(x, app(y, z))")
<theorem associative: ∀x, y, z: app(app(x, y), z) = app(x, app(y, z))>

Larger steps in your own proofs
-------------------------------

The search also helps with proofs that you write. If a line is more than a small step, ashmath looks a bit longer for it, always for the
same number of steps, so a proof works on every computer or on none.
In an :doc:`interactive proof <interactive_proofs>`, the step ``auto`` does it for one goal. For a long proof, write the main ideas as lines and let
ashmath do what is in between.

Which expressions are equal?
----------------------------

A `RewriteSystem` uses equations in one direction, to make expressions simpler. `RewriteSystem.complete` adds the
rules that are missing, by the method of Knuth and Bendix:

>>> G = RewriteSystem(["(x*y)*z = x*(y*z)", "e*x = x", "inv(x)*x = e"], constants="e").complete()
>>> G
<RewriteSystem with 10 rules, complete>
>>> G.simplify("inv(x*inv(y))*x")
'y'
>>> G.steps("inv(x*inv(y))*x")
['inv(x*inv(y))*x', 'inv(inv(y))*inv(x)*x', 'y*inv(x)*x', 'y*(inv(x)*x)', 'y*e', 'y']

Now two expressions are equal in all groups if and only if they have the same simplest form, so ``same`` always has an answer:

>>> G.same("inv(x*y)", "inv(y)*inv(x)"), G.same("inv(x*y)", "inv(x)*inv(y)")
(True, False)

This is also a way to calculate in a group that is given by a few equations. With two flips a and b where a*b three times is
nothing, there are 6 different products:

>>> flips = RewriteSystem(["(x*y)*z = x*(y*z)", "e*x = x", "x*e = x", "a*a = e", "b*b = e", "a*(b*(a*(b*(a*b)))) = e"],
...                       constants="a, b, e").complete()
>>> flips.simplify("b*(a*(b*(a*b)))")
'a'

It doesn't work for all equations. ``x*y = y*x`` has no simpler side, so it can't be a rule, and for others the list of rules
never ends. Then there is an error, and a `Theory` can still prove single equations.

How it works
------------

There are three searches, one after the other:

1. The search for small steps. It takes statements apart, keeps groups of equal terms, and tries both cases of each "or". This is a
   *tableau* method.
2. *Superposition*, which is resolution that knows about equality. It writes everything as clauses such as "not a or b", and
   combines them until there is a contradiction. An order of the terms keeps it from doing the same thing in many ways, and
   equations make all other clauses simpler. Four versions of it take turns, because each is good at other theorems.
3. Inductions with smaller theorems.

.. note::

   No program can prove everything that is true. This one is good at equations and at statements with a few axioms.
   It is less good with many axioms at the same time, as in ZFC, and with theorems that need a new idea in the middle.
   Give it that idea as a theorem of its own, or as a line in a proof.
