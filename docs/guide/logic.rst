Logic
=====

.. currentmodule:: ashmath

A `Proposition` is a statement made of variables that are true or false. You write it as text:

>>> p = Proposition("p and q -> r")
>>> p(p=True, q=True, r=False)
False

========================  ==============================  ======================================
Text                      Also                            True when
========================  ==============================  ======================================
``not p``                 ``~p``, ``¬p``                  p is false
``p and q``               ``p & q``, ``p ∧ q``            both are true
``p xor q``               ``p ^ q``, ``p ⊕ q``            one is true and the other isn't
``p or q``                ``p | q``, ``p ∨ q``            at least one is true
``p -> q``                ``p => q``, ``p → q``           p is false or q is true
``p <-> q``               ``p <=> q``, ``p ↔ q``          both are true or both are false
========================  ==============================  ======================================

The ones higher up go first, so ``p and q -> r`` is ``(p and q) -> r``. ``p -> q -> r`` is ``p -> (q -> r)``.

Statements can be joined with ``~``, ``&``, ``|`` and ``^``, and with the methods implies and iff:

>>> rain, wet = Proposition("rain"), Proposition("wet")
>>> rain.implies(wet) & ~wet
Proposition('(rain -> wet) and not wet')

.. note::

   Outside of the text, Python's own ``and``, ``or`` and ``not`` raise an error, because Python doesn't let a
   library change what they do.

Truth tables
------------

>>> Proposition("p -> q").truth_table()
p  q  p -> q
T  T  T
T  F  F
F  T  T
F  F  T

With ``steps=True`` each part gets a column:

>>> Proposition("(p -> q) and p").truth_table(steps=True)
p  q  p -> q  (p -> q) and p
T  T  T       T
T  F  F       F
F  T  T       F
F  F  T       F

A `TruthTable` works like a list of rows, and count() says how many of them are true.

Questions
---------

>>> Proposition("p or not p").is_tautology()             # always true
True
>>> Proposition("p and not p").is_contradiction()        # never true
True
>>> Proposition("p -> q").is_equivalent("not q -> not p")
True
>>> Proposition("p -> q").is_equivalent("q -> p")
False

An argument is valid if its conclusion holds whenever all the premises do. That is what entails checks:

>>> Proposition.all_of(["rain -> wet", "rain"]).entails("wet")
True
>>> Proposition.all_of(["rain -> wet", "wet"]).entails("rain")
False

For the second one, solve finds a case that shows why:

>>> Proposition("(rain -> wet) and wet and not rain").solve()
{'rain': False, 'wet': True}

Solving
-------

solve gives values that make a statement true, or None if there are none. solutions goes through all of them:

>>> for values in Proposition("(p or q) and not (p and q)").solutions():
...     print(sorted(name for name in values if values[name]))
['q']
['p']

They don't come in any special order.

A table has twice as many rows with each new variable, so it stops at 20 variables. solve and the questions above
don't use one. They have a SAT solver, which learns from each dead end, so hundreds of variables are often quick:

>>> chain = Proposition.all_of([f"x{i} -> x{i + 1}" for i in range(500)])
>>> chain.entails("x0 -> x500")
True

.. warning::

   No known method is quick for every statement. Some with only a hundred variables can run for hours.

Here is a puzzle. On an island, knights always tell the truth and knaves always lie. A says "B is a knave", and
B says "A and C are of the same kind". What is C? Each letter is true for a knight, so "A says X" is ``A <-> X``:

>>> island = Proposition("(A <-> not B) and (B <-> (A <-> C))")
>>> island.entails("C"), island.entails("not C")
(False, True)

So C is a knave, even though A and B can't be settled.

`solve_clauses` is the solver alone, for large puzzles such as sudoku. It takes numbers in place of names, where -3 is
the opposite of 3, and each list needs at least one that is true:

>>> solve_clauses([[1, 2], [-1, 2], [-2, 3]])
[-1, 2, 3]

Conditions about numbers
------------------------

`solve_conditions` does the same when the statements are about numbers. It finds numbers for which everything holds, or None if
it is certain that there are none:

>>> solve_conditions("x + 2*y = 7 and (x > 4 or y > 3) and x > y")
{'x': 7, 'y': 0}
>>> print(solve_conditions("x < y and y < x + 1", integers="x, y"))
None

A number that isn't whole comes as an exact fraction. It can also use functions that it knows nothing about. If f(x) is always the
same for the same x, can f(f(x)) = x and f(f(f(x))) = x hold when f(x) isn't x?

>>> print(solve_conditions(["f(f(x)) = x", "f(f(f(x))) = x", "f(x) != x"]))
None

So to show that something always follows, ask for a case where it doesn't. Only sums and multiples such as ``3*x`` work here, not x*y. For
"for all" and "there exists", see :doc:`automatic_proofs`.

Other forms
-----------

>>> Proposition("(p and q) or (p and not q)").simplify()
Proposition('p')
>>> Proposition("p -> q and r").cnf()                    # "and" of "or"s
Proposition('(not p or q) and (not p or r)')
>>> Proposition("p xor q").dnf()                         # "or" of "and"s
Proposition('(p and not q) or (not p and q)')

simplify never gives a longer statement, but there can be a shorter one that it doesn't find.

>>> Proposition("p and not q -> r").symbols()
'p ∧ ¬q → r'

There are also logics where statements can be known, unknown or used up, see :doc:`nonclassical_logic`.
