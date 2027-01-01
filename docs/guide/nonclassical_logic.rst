Other logics
============

.. currentmodule:: ashmath

In ordinary logic each statement is true or false, and stays so. :doc:`logic` is about that. The logics on this page change one thing each:
what must be and what is known, what has a proof, more values than two, contradictions that don't break everything, reasons that must matter, and things that are used up.

What must be: modal logic
-------------------------

A `ModalFormula` can have boxes. ``[]p`` says that p must be, and ``<>p`` that it can be:

>>> ModalFormula("[](p -> q) -> ([]p -> []q)").is_valid()
True
>>> ModalFormula("<>p <-> not []not p").is_valid()
True

What "must" means depends on what you use it for. If it is about what is so in every possible world, then what must be is also so here. If it
is about duties, it may not be so. So there are many logics with their own names, and logics() lists those where a formula is always true:

>>> ModalFormula("[]p -> p").logics()
('T', 'B', 'S4', 'S5')
>>> ModalFormula("[]p -> <>p").is_valid("D")                  # for duties: what must be done is allowed
True

Worlds and arrows
-----------------

A `KripkeModel` has worlds with arrows between them. ``[]p`` is true in a world if p is true wherever its arrows lead:

>>> M = KripkeModel("abc", [("a", "b"), ("a", "c"), ("c", "c")], {"p": "bc", "q": "c"})
>>> M.where("[]p"), M.where("<>q")
(['a', 'b', 'c'], ['a', 'c'])

In b nothing can be seen, so there ``[]`` holds for everything. If a formula isn't always true, you get a model that shows it, where it
fails in world 0:

>>> ModalFormula("[]p -> [][]p").countermodel("T")
KripkeModel([0, 1, 2], [(0, 0), (0, 1), (1, 1), (1, 2), (2, 2)], {'p': [0, 1]})

World 0 sees only worlds with p, but one of them sees one without. That can't happen if arrows are transitive. Many formulas say something about
the arrows alone in this way:

>>> steps = KripkeModel(range(3), [(0, 1), (1, 2), (0, 2)])
>>> steps.holds_for_any_values("[]p -> [][]p"), steps.holds_for_any_values("[]p -> p"), steps.properties()
(True, False, ['transitive', 'ends'])

Worlds that no formula can tell apart are bisimilar, and minimal() makes one of them. ``p.draw(M)`` draws a model.

Who knows what?
---------------

If the arrows of a person lead to all worlds that they can't tell apart from the real one, then ``[ann]p`` means "Ann knows that p". Two people have
a hat each, red or not, and see only the other one's. For KripkeModel.knowledge you say what each person sees of a world:

>>> hats = KripkeModel.knowledge(["rr", "rn", "nr", "nn"], {"ann": lambda w: w[1], "bob": lambda w: w[0]},
...                              {"a": lambda w: w[0] == "r", "b": lambda w: w[1] == "r"})
>>> hats.where("[ann]a")                                     # nobody knows their own color
[]

Now somebody says aloud that at least one hat is red. Then Ann says that she doesn't know her color:

>>> told = hats.announce("a or b")
>>> told.where("[ann]a")
['rn']
>>> told.announce("not [ann]a and not [ann]not a").where("[bob]b")
['rr', 'nr']

In all worlds that are left Bob now knows that his hat is red, just because Ann didn't know hers. Before the first announcement, everybody could see at least
one red hat if both are red. What was new is that all know that all know it, and so on:

>>> hats.common_knowledge("a or b"), told.common_knowledge("a or b")
([], ['rr', 'rn', 'nr'])

What can be proven
------------------

In the logic GL, ``[]p`` means "it can be proven that p", for a theory such as that of whole numbers. It has one surprising rule, Löb's theorem. Gödel's second
theorem follows from it: a theory that proves that it has no contradiction has one.

>>> ModalFormula("[]([]p -> p) -> []p").is_valid("GL")
True
>>> ModalFormula("[] not []false -> []false").is_valid("GL")
True

What has a proof: intuitionistic logic
--------------------------------------

For an `IntuitionisticFormula` only what has a proof counts. A proof of "p or q" must say which one, so "p or not p" isn't
always true: for some statements nobody has either.

>>> f = IntuitionisticFormula("p or not p")
>>> f.is_valid(), f.is_classical()
(False, True)
>>> f.countermodel()
KripkeModel([0, 1], [(0, 0), (0, 1), (1, 1)], {'p': [1]})

Here worlds are what is known so far, and arrows lead to what may be known later. In world 0 p isn't known. But "not p" isn't known either,
because p comes out in world 1.

If there is a proof, you get it as a program. "and" is a pair, "or" is one of two, and "->" is a function:

>>> f = IntuitionisticFormula("(p -> r) and (q -> r) -> (p or q -> r)")
>>> f.proof()
'\\p q r x y. case y (\\z. first x z) (\\u. second x u)'
>>> TypeTheory().check(f.proof(), f.as_type())
True

The last line lets another part of ashmath check it. See :doc:`type_theory`. Ordinary logic isn't lost: negative_translation gives a
formula that has a proof here just when the first one is always true there, and to_modal says the same in the logic S4.

More than two values
--------------------

A `ManyValuedLogic` has other values as well. In Kleene's logic one of them is "unknown", as in databases:

>>> kleene = ManyValuedLogic("kleene")
>>> kleene.value("p and q", p="U", q="F"), kleene.value("p or not p", p="U")
('F', 'U')

In Priest's logic a statement can be both true and false, such as "this sentence is false". One contradiction doesn't prove everything there:

>>> priest = ManyValuedLogic("priest")
>>> priest.value("p <-> not p", p="B")
'B'
>>> priest.counterexample(["p", "not p"], "q")
{'p': 'B', 'q': 'F'}

In fuzzy logic values are numbers from 0 to 1. With "lukasiewicz" and "godel" ashmath decides what always holds even for all the numbers:

>>> fuzzy = ManyValuedLogic("lukasiewicz")
>>> print(fuzzy.value("tall and strong -> fast", tall=0.75, strong=0.5, fast=0.25))
3/4
>>> fuzzy.is_tautology("((p -> q) -> q) -> ((q -> p) -> p)"), fuzzy.is_tautology("p or not p")
(True, False)

There are also "belnap" and "bochvar", and you can give your own values with your own tables.

Contradictions: paraconsistent logic
------------------------------------

In ordinary logic everything follows from a contradiction. But a large database, a book of laws or a theory that isn't finished can have one somewhere, and the rest can still be
useful. A `ParaconsistentLogic` allows that:

>>> lp = ParaconsistentLogic("LP")
>>> lp.entails(["rain", "not rain", "cold"], "moon"), lp.entails(["rain", "not rain", "cold"], "cold and rain")
(False, True)

There is a price. From "p or q" and "not p" you can't go to q, because p could be both true and false. needs_consistent says where that matters. Here the step is right if
there is no contradiction about p:

>>> lp.counterexample(["p or q", "not p"], "q")
{'p': 'B', 'q': 'F'}
>>> lp.needs_consistent(["p or q", "not p"], "q")
['p']

Some of these logics can say that themselves. ``@p`` means that p is consistent, so not both it and its opposite hold. That was the idea of da Costa and others in Brazil:

>>> mbc = ParaconsistentLogic("mbC")
>>> mbc.explodes(), mbc.entails(["p", "not p"], "q"), mbc.entails(["@p", "p", "not p"], "q")
(False, False, True)

These are the logics, and what holds in them:

>>> names = "LP", "FDE", "RM3", "LFI1", "P1", "mbC", "bC", "Ci", "C1"
>>> [name for name in names if ParaconsistentLogic(name).is_valid("p or not p")]
['LP', 'RM3', 'LFI1', 'P1', 'mbC', 'bC', 'Ci', 'C1']
>>> [name for name in names if ParaconsistentLogic(name).entails(["p", "p -> q"], "q")]
['RM3', 'LFI1', 'P1', 'mbC', 'bC', 'Ci', 'C1']
>>> [name for name in names if ParaconsistentLogic(name).is_equivalent("not (p and q)", "not p or not q")]
['LP', 'FDE', 'RM3', 'LFI1']

proof shows why something follows, and ``p.draw`` draws it as a tree. It assumes that the conclusion doesn't hold, and looks at all cases, which are further
in:

>>> mbc.proof(["p or q", "not p", "@p"], "q")
holds: p or q               premise
holds: not p                premise
holds: @p                   premise
does not hold: q            the opposite
  holds: p                  from p or q
    does not hold: p        from @p
    contradiction           p
    does not hold: not p    from @p
    contradiction           not p
  holds: q                  from p or q
  contradiction             q

Reasons that matter: relevant logic
-----------------------------------

"If the moon is made of cheese, then 2 + 2 = 4" is true in ordinary logic, as 2 + 2 is 4 anyway. But the cheese isn't a reason for it. A `RelevantFormula` with "p -> q" only holds if p is
really used to get q:

>>> RelevantFormula("p -> (q -> p)").is_valid(), RelevantFormula("p and not p -> q").is_valid()
(False, False)
>>> RelevantFormula("(p -> q) -> ((q -> r) -> (p -> r))").is_valid()
True

What holds has a proof, and what doesn't often has a small `RoutleyMeyerModel` that shows it:

>>> f = RelevantFormula("p -> (q -> p)")
>>> m = f.countermodel()
>>> m.holds(f), m.problems()
(False, [])

Things that are used up: linear logic
-------------------------------------

In a `LinearSequent` everything on the left must be used exactly once, like money. ``A -o B`` uses up A and gives B:

>>> LinearSequent("coin, coin -o coffee |- coffee").is_provable()
True
>>> LinearSequent("coin, coin -o coffee, coin -o tea |- coffee * tea").is_provable()
False

So there are two kinds of "and". ``A * B`` is both together, and ``A & B`` is one of them, as you like. A machine that gives coffee or tea
for a coin has the second. With ``!`` something can be used as often as you like, as in ordinary logic:

>>> LinearSequent("coin, coin, !(coin -o coffee & tea) |- coffee * tea").is_provable()
True

This is good for recipes. Four hydrogen atoms and two oxygen atoms make two molecules of water:

>>> LinearSequent("h, h, h, h, o, o, !(h * h * o -o water) |- water * water").is_provable()
True

proof() shows the steps, and ``p.draw`` draws them as a tree. Each line comes from those below it that are further in:

>>> LinearSequent("A & B, A -o C |- C").proof()
A -o C, A & B |- C    & left
  A, A -o C |- C      -o left
    A |- A            same
    C |- C            same

.. note::

   Without ``!`` and ``?``, is_provable always finds out. With them no method can always do so, and then the answer can be None. ``uses``
   says how often it tries to use such things. The same goes for relevant logic. For all others here
   there is always an answer, but some long formulas take very long.
