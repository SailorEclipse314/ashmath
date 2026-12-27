The axioms of set theory
========================

.. currentmodule:: ashmath

Most of mathematics is built on ZFC, the axioms of Zermelo and Fraenkel with the axiom of choice. Everything is a set
there, and ``in`` is the only sign. This page needs :doc:`first_order`.

The axioms
----------

>>> print(zfc_axiom("union"))
Union. For any set of sets there is a set of everything that is in one of them.
∀A: ∃U: ∀x: x ∈ U ↔ (∃y ∈ A: x ∈ y)

Each one has ``.formula``, a `FirstOrderFormula`, and ``.about`` in words. `zfc_axioms` gives all that are one formula:

>>> [axiom.name for axiom in zfc_axioms()]
['extensionality', 'foundation', 'pairing', 'union', 'power set', 'infinity', 'choice']

Separation and replacement are missing there. They are infinitely many axioms, one for each formula. Give a formula to
get the axiom for it:

>>> zfc_axiom("separation", "x not in c").formula
FirstOrderFormula('forall c, A: exists B: forall x: x in B <-> x in A and x not in c')

For separation the formula is about x, and says which x to keep. For replacement it is about x and y, and says which y
comes in place of x.

Sets made of sets
-----------------

A `PureSet` has only sets in it. The first one is the empty set ∅:

>>> empty = PureSet()
>>> PureSet([empty, [empty]])
{∅, {∅}}

Whole numbers are sets too. Each one is the set of all smaller ones, so ``<`` is ``in``:

>>> two, three = PureSet.number(2), PureSet.number(3)
>>> two, two in three
({∅, {∅}}, True)

An ordered pair is ``{{a}, {a, b}}``, which is another set if a and b change places:

>>> PureSet.pair(empty, two) == PureSet.pair(two, empty)
False

Small worlds
------------

`von_neumann_universe` has all sets that can be made from nothing in some steps, as a `Structure`:

>>> V = von_neumann_universe(3)
>>> V.items
(∅, {∅}, {{∅}}, {∅, {∅}})
>>> for axiom in zfc_axioms():
...     print(axiom.name, V.holds(axiom.formula))
extensionality True
foundation True
pairing False
union True
power set False
infinity False
choice True

Pairing fails because some pairs would only come in the next step:

>>> V.counterexample(zfc_axiom("pairing").formula)
{'x': ∅, 'y': {{∅}}}

.. note::

   No finite world has all the axioms, because the axiom of infinity needs infinitely many sets. So ashmath can show
   what the axioms say, but it can't show that ZFC holds somewhere. To prove theorems from the axioms, use
   ``Theory.zfc()``: see :doc:`proof_system`.

Russell's paradox
-----------------

Is there a set of all sets that aren't in themselves? If it is in itself, it isn't, and the other way around. So no
structure can have it, whatever ``in`` means there:

>>> print(find_model("exists y: forall x: x in y <-> x not in x", range(1, 6)))
None

That is why separation only gives the x that are in a set A that is already there.

The sizes of infinite sets, and what the axioms don't say about them, are on the page :doc:`ordinals`.
