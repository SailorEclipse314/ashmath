Higher-order logic
==================

.. currentmodule:: ashmath

In :doc:`first_order` and :doc:`proof_system`, "for all" is about things: all numbers, or all members of a group. In higher-order logic it can also be about sets, functions, and sets
of sets. Then you can say that there is no largest set, or that two things are the same if they have the same properties.

Terms and types
---------------

A `HigherOrderTerm` is written as in the lambda calculus of :doc:`computability`, with the signs of logic. Everything has a type: i is for things, o for statements, and ``i -> o`` is for
functions from things to statements. Those are the same as sets of things: ``P x`` says that x is in P.

>>> HigherOrderTerm("forall x. P x -> exists y. R x y").names()
{'P': 'i -> o', 'R': 'i -> i -> o'}
>>> union = HigherOrderTerm(r"\P Q x. P x or Q x")
>>> union.type()
'(i -> o) -> (i -> o) -> i -> o'

The types are found from how names are used. If you need others, give them: ``forall P : (i -> o) -> o. ...``. They also keep paradoxes away. "The set of all sets that aren't in
themselves" has no type:

>>> try:
...     HigherOrderTerm(r"\P. not P P")
... except TypingError as error:
...     print(error)
P has the type i -> i, but i is needed in '\\P. not P P'

Proofs
------

A `HigherOrderLogic` finds many proofs by itself. Here is Leibniz's idea of "the same": what has all properties of a is a.

>>> logic = HigherOrderLogic()
>>> logic.prove("Leibniz", "(forall P : i -> o. P a -> P b) -> a = b")
<theorem Leibniz: (∀P : i -> o. P a → P b) → a = b>

For that it needs a good choice for P, and it found "being equal to a". This one is Cantor's theorem. There are more sets of things than things, so no function gives all of them:

>>> cantor = logic.prove("Cantor", "not exists f : i -> i -> o. forall S. exists x. f x = S")
>>> cantor.check()
True

ashmath had to find the set of all x that aren't in f x. print(cantor.steps()) shows how the proof goes. check() goes through it once more with only a few simple rules, which are all in one
small file. So a mistake in the search can't make a wrong theorem.

If something is false, counterexample often finds a small world that shows it:

>>> logic.counterexample("(forall x. exists y. R x y) -> exists y. forall x. R x y") is None
False
>>> logic.counterexample("(forall x. P x or Q x) -> (forall x. P x) or (forall x. Q x)")
{'P': {1}, 'Q': {0}}

Proofs in steps
---------------

No search finds everything. For harder theorems, write the steps, one in each line. ashmath fills in what is between them. Let F be a function from sets to sets, where a larger set gives
a larger one. Then there is a set that F doesn't change (Knaster and Tarski):

>>> logic.prove("fixed set", """(forall A B : i -> o. (forall x. A x -> B x) -> forall x. F A x -> F B x) ->
...     exists A : i -> o. forall x. F A x <-> A x""", r"""
...     suppose forall A B : i -> o. (forall x. A x -> B x) -> forall x. F A x -> F B x
...     obtain M with forall x. M x <-> (forall A : i -> o. (forall y. F A y -> A y) -> A x)
...     forall A : i -> o. (forall y. F A y -> A y) -> forall x. M x -> A x
...     forall A : i -> o. (forall y. F A y -> A y) -> forall x. F M x -> F A x
...     forall x. F M x -> M x
...     forall x. F (F M) x -> F M x
...     forall x. M x -> F M x
...     use M
... """).check()
True

M is what is in all sets that F makes smaller. help(HigherOrderLogic) lists the steps: suppose, take, obtain, use, and statements with or without "by".

Axioms of your own
------------------

Here are the whole numbers. Induction is one axiom, which is about all sets. In first-order logic it takes one for each formula:

>>> N = HigherOrderLogic.peano()
>>> N["induction"]
<axiom induction: ∀P : nat -> o. P zero ∧ (∀n : nat. P n → P (succ n)) → (∀n : nat. P n)>
>>> N.prove("zero plus", "forall n. plus zero n = n").rests_on
('add zero', 'add next', 'induction')

``HigherOrderLogic(constants, axioms)`` makes your own, and define gives a name to a term:

>>> N.define("even", r"\n. exists m. n = plus m m")
'nat -> o'
>>> N.prove("zero is even", "even zero", "use zero").check()
True

What can stand for a function?
------------------------------

A search for proofs must find out what can stand for an unknown function. `higher_order_unify` does that. Names with a question mark are what it looks for:

>>> for found in higher_order_unify("?F a", "g a a", {"?F": "i -> i"}):
...     print(found["?F"])
\x : i. g x x
\x : i. g a x
\x : i. g x a
\x : i. g a a

.. note::

   No method can find a proof for everything that is true here, not even in principle (Gödel). follows gives True or None, and never False. The search is good for short proofs. For
   theorems about things only, a `Theory` is much stronger, see :doc:`proof_system` and :doc:`automatic_proofs`. There is no axiom of choice from the start, but you can add it. For a logic where
   proofs are programs, see :doc:`type_theory`.
