Proofs in steps
===============

.. currentmodule:: ashmath

You don't have to know a whole proof before you start. In an `InteractiveProof` you say one step, see what is left to show, and go on from there.
Programs such as Rocq (Coq) and Lean work in the same way. This page needs :doc:`proof_system`. Its last part is about :doc:`type_theory`.

A first proof
-------------

``start_proof`` of a `Theory` gives a proof with one goal, the statement itself:

>>> N = Theory.peano()
>>> p = N.start_proof("zero plus", "forall n: 0 + n = n")
>>> p.do("induction n")
<proof of zero plus, 2 goals left>
1. ⊢ 0 + 0 = 0
2. n
   h1: 0 + n = n
   ⊢ 0 + s(n) = s(n)

Now there are two goals. What is after ⊢ is to be shown, and above it is what is known there. A step is always about the first goal:

>>> p.do("by add zero")
<proof of zero plus, 1 goal left>
n
h1: 0 + n = n
⊢ 0 + s(n) = s(n)
>>> p.do("rewrite add next")
<proof of zero plus, 1 goal left>
n
h1: 0 + n = n
⊢ s(0 + n) = s(n)
>>> p.do("rewrite h1")
<proof of zero plus, nothing left>
>>> p.finish()
<theorem zero plus: ∀n: 0 + n = n>

``rewrite add next`` used the axiom m + s(n) = s(m + n) from left to right. After ``rewrite h1`` the goal was s(n) = s(n), and such a goal is done by itself.
finish checks the whole proof and adds the theorem.

The steps
---------

What helps depends on what the goal looks like, or what is known:

=================================  ======================================================================
If there is                        Step
=================================  ======================================================================
"for all x" in the goal            ``take x``, or ``induction x``
"p -> q" or "not p" in the goal    ``suppose``
"p and q", "p <-> q" in the goal   ``split``
"p or q" in the goal               ``left`` or ``right``
"there exists x" in the goal       ``use t`` with the right t
an equation that helps             ``rewrite a``, or ``rewrite <- a`` for the other direction
a theorem that ends like the goal  ``apply a``. What it needs becomes the goal
"or", "and", "there exists" in h   ``cases h``
something that is true or not      ``cases p``
a small step left                  ``by a, b``
something to show first            ``show p``, or in one step ``p  by a, b``
no idea                            ``auto``
=================================  ======================================================================

The class `InteractiveProof` lists all of them. do can also have several, one in each line:

>>> O = Theory.orders(total=True)
>>> p = O.start_proof("least of two", "forall x, y: exists z: z <= x and z <= y and (z = x or z = y)")
>>> p.do('''
...     take x, y
...     cases x <= y or y <= x by total
...     use x
...     split
... ''')
<proof of least of two, 3 goals left>
1. x, y
   h1: x ≤ y ∨ y ≤ x
   h2: x ≤ y
   ⊢ x ≤ x
2. x, y
   h1: x ≤ y ∨ y ≤ x
   h2: x ≤ y
   ⊢ x = x ∨ x = y
3. x, y
   h1: x ≤ y ∨ y ≤ x
   h2: y ≤ x
   ⊢ ∃z: z ≤ x ∧ z ≤ y ∧ (z = x ∨ z = y)

x <= y was the second part of the first case. It is missing, because it is known as h2. The rest:

>>> t = p.do('''
...     by reflexive
...     left
...     use y
...     split
...     by reflexive
...     right
... ''').finish()

What comes out is an ordinary proof as for `Theory.prove`, and you can also use it there:

>>> print(t.text)
take x, y
x <= y or y <= x  by total
case x <= y:
    use x
    x <= x  by reflexive
    x = x or x = y
case y <= x:
    use y
    y <= y  by reflexive
    y = x or y = y

When you are stuck
------------------

If a step doesn't work, there is a `ProofError` that says why, and the proof stays as it was:

>>> G = Theory.groups()
>>> p = G.start_proof("cancel", "forall a, b, c: a*b = a*c -> b = c").do("take a, b, c").do("suppose")
>>> try:
...     p.do("by associative")
... except ProofError as error:
...     print(error)
"b = c" doesn't follow from associative and what was shown before it. It can still be false

undo takes steps back, and redo does them again. hint tries what could work here. The first ones leave the least to show:

>>> p.hint()[0]
'by associative, left identity, left inverse'

It only knows what works, and not what is a good idea. ``auto`` looks for a proof of the first goal alone, for up to 10 seconds, and ``auto 60`` for longer.
Often it can do the boring goals, and you do the others:

>>> q = N.start_proof("next plus", "forall m, n: s(m) + n = s(m + n)").do("induction n").do("auto").do("auto")
>>> q.steps
['induction n', 'by add zero', 'by add next']

In the terminal
---------------

``p.interact()`` asks for one step after the other, and adds the theorem at the end. There you can also type hint, undo, text, ``save file``, help and quit:

.. code-block:: text

   zero plus: ∀n: 0 + n = n

   1 goal left

   ⊢ ∀n: 0 + n = n

   > induction n
   zero plus: ∀n: 0 + n = n

   2 goals left

   1. ⊢ 0 + 0 = 0
   2. n
      h1: 0 + n = n
      ⊢ 0 + s(n) = s(n)

   >

Stopping and going on
---------------------

A proof can be saved before it is complete. The file has one step in each line, and you can change it by hand:

.. code-block:: python

   p.save("cancel.txt")
   p = InteractiveProof.load(Theory.groups(), "cancel.txt")

Something that the theory only assumed can be proven too. Then start_proof needs no statement: ``T.start_proof("squares")``.

Proofs that are programs
------------------------

`TypeTheory` has start_proof as well. There a goal is a type, and the steps make a program of this type:

>>> T = TypeTheory()
>>> p = T.start_proof("swap", "(A B : Type) -> A * B -> B * A")
>>> p.do("take A B").do("suppose h").do("cases h as a, b").do("split")
<proof of swap, 2 goals left>
1. A : Type
   B : Type
   a : A
   b : B
   ⊢ B
2. A : Type
   B : Type
   a : A
   b : B
   ⊢ A
>>> p.do("by b").do("by a").text
'\\A B h. Pair.rec (\\_. B * A) (\\a b. pair b a) h'
>>> p.finish()
>>> T.normal_form("swap Nat Bool (pair 3 true)")
'pair true 3'

``take`` and ``suppose`` are the same here, because a proof of "if A, then B" is a function. After ``by`` comes any term, and a ``_`` in it can become a
new goal. ``induction`` and ``cases`` work for all types with constructors, also your own:

>>> T.data('''
...     Tree (A : Type)
...       leaf : Tree A
...       node : Tree A -> A -> Tree A -> Tree A''')
>>> T.define("mirror", r"\t. Tree.rec (\_. Tree _) leaf (\l x r m n. node n x m) t", "{A : Type} -> Tree A -> Tree A")
>>> p = T.start_proof("mirror_twice", "{A : Type} (t : Tree A) -> mirror (mirror t) = t")
>>> print(p.do("take A t").do("induction t as l, x, r, left_known, right_known").goals[0])
A : Type
l : Tree A
x : A
r : Tree A
left_known : mirror (mirror l) = l
right_known : mirror (mirror r) = r
⊢ node (mirror (mirror l)) x (mirror (mirror r)) = node l x r
>>> p.do("rewrite left_known").do("rewrite right_known").finish()
>>> T.rests_on("mirror_twice")
[]

Many theorems are proven already, and :doc:`formal_mathematics` shows where to find them.

What to trust
-------------

None of the steps has to be trusted. In a Theory they become lines of an ordinary proof, and in a TypeTheory a term. Both are checked by the same
small files as everything else there.

.. note::

   A step in a Theory looks for at most 10 seconds. ``induction n`` must come before ``take n`` in a Theory, but in a TypeTheory it can also come after it.
   What is known about n then changes with it.
