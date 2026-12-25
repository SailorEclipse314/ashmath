"For all" and "there exists"
============================

.. currentmodule:: ashmath

A `Proposition` can only join statements with "and", "or" and so on. First-order logic can also say "for all" and
"there exists". A `FirstOrderFormula` is such a statement, and a `Structure` is a finite set where it is true or false.

>>> f = FirstOrderFormula("forall x: x != 0 -> exists y: x*y = 1")
>>> f.symbols()
'∀x: x ≠ 0 → (∃y: x*y = 1)'

This says that everything but 0 can be divided by. It isn't true or false by itself, because that depends on what
``*`` means and which numbers there are.

Structures
----------

A `Structure` has a set, and a meaning for each sign. These are the whole numbers mod 5 and mod 6:

>>> Z5 = Structure(range(5), {"+": lambda a, b: (a + b) % 5, "*": lambda a, b: a*b % 5})
>>> Z6 = Structure(range(6), {"+": lambda a, b: (a + b) % 6, "*": lambda a, b: a*b % 6})
>>> Z5.holds(f), Z6.holds(f)
(True, False)

Everything that takes a formula also takes its text. counterexample shows why "for all" fails, and example why "there
exists" holds:

>>> Z6.counterexample("forall x: x != 0 -> exists y: x*y = 1")
{'x': 2}
>>> Z5.example("exists x: x*x = 4")
{'x': 2}

find gives all values of the free variables, those without "for all" or "there exists":

>>> Z5.find("exists y: y*y = x")                    # the squares
[{'x': 0}, {'x': 1}, {'x': 4}]
>>> Z5.holds("x + y = 0", x=2, y=3)
True

The meaning of a sign can be a function, a dict, a set of tuples, a `Relation` or a `Poset`. Other values are
constants:

>>> D = Structure([1, 2, 3, 6], {"<=": Poset.divisors(6), "top": 6})
>>> D.holds("forall x: x <= top"), D.holds("forall x, y: x <= y or y <= x")
(True, False)

.. note::

   A structure must be finite, because it goes through all cases. No program can decide every such statement about the
   whole numbers.

Writing formulas
----------------

================================  ==========================================
Text                              Meaning
================================  ==========================================
``forall x: ...``, ``∀x: ...``    for all x
``exists x: ...``, ``∃x: ...``    there is at least one x
``exists! x: ...``                there is just one x
``forall x, y: ...``              for all x and y
``forall x in A: ...``            for all x where ``x in A`` is true
``= != < <= > >= in``             comparisons
``P(x, y)``                       a relation with a name
``x + y``, ``f(x)``               operations
================================  ==========================================

A "for all" goes as far to the right as it can. The rest is as in :doc:`logic`.

Other forms
-----------

The opposite of "for all" is "there exists ... not":

>>> f.negation()
FirstOrderFormula('exists x: x != 0 and (forall y: x*y != 1)')

prenex moves everything like that to the front, and replace puts a term in place of a free variable:

>>> f.prenex()
FirstOrderFormula('forall x: exists y: x = 0 or x*y = 1')
>>> FirstOrderFormula("exists y: x < y").replace(x="y + 1")
FirstOrderFormula('exists y1: y + 1 < y1')

There y became y1, because the y in ``y + 1`` is another one.
