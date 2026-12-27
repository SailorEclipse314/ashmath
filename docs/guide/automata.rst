Automata and languages
======================

.. currentmodule:: ashmath

A language is a set of words. This page has machines and rules for languages, from simple to more powerful. A word is a text, or a list
of letters, which can be anything.

Finite automata
---------------

A `FiniteAutomaton` has states, and reads one letter after the other. This one accepts words with an even number of a's:

>>> even = FiniteAutomaton({("even", "a"): "odd", ("odd", "a"): "even", ("even", "b"): "even", ("odd", "b"): "odd"},
...                        start="even", accept="even")
>>> even.accepts("abab"), "ab" in even, even.run("ab")
(True, False, [{'even'}, {'odd'}, {'odd'}])
>>> even.words(5), even.count_words(10)
(['', 'b', 'aa', 'bb', 'aab'], 512)

Several arrows can have the same letter, and the letter "" is a step that reads nothing. minimal() finds the one smallest automaton
without such choices. ``p.draw(even)`` shows it in a plot.

Automata work like sets, and also with regular expressions as text:

>>> both = even & "(a|b)*bb"                                  # an even number of a's, and bb at the end
>>> both.words(3), (~both).accepts("bb"), both <= even
(['bb', 'bbb', 'aabb'], False, True)
>>> both.is_equivalent(even), both.difference_word(even)
(False, '')

The number of words of each length has a simple generating function. Without two 1s in a row, these are Fibonacci's numbers:

>>> fib = RegularExpression("(0|10)*1?").automaton()
>>> [fib.count_words(n) for n in range(8)]
[1, 2, 3, 5, 8, 13, 21, 34]
>>> fib.generating_function()
(x + 1, -x**2 - x + 1)

There are also syntactic_monoid, is_star_free, and pumping for the pumping lemma.

Regular expressions
-------------------

A `RegularExpression` is a short text for the same languages, and each form turns into the other:

>>> r = RegularExpression("[ab]*abb")
>>> r.matches("aabb"), len(r.automaton().minimal().states)
(True, 4)
>>> FiniteAutomaton.divisible_by(3, base=2).regex()           # numbers in base 2
RegularExpression('(0|1(01*0)*1)*')
>>> RegularExpression("(a|b)*").is_equivalent("(a*b)*a*")
True

Unlike in Python's re, a word must match as a whole, and only what is regular is allowed.

Grammars
--------

No finite automaton can count brackets, but a `Grammar` can describe them:

>>> brackets = Grammar("S -> ( S ) S | ε")
>>> brackets.generates("(()())"), brackets.generates("(()")
(True, False)
>>> [brackets.count_words(2*n) for n in range(6)]             # Catalan's numbers
[1, 1, 2, 5, 14, 42]

A `ParseTree` says how a word is made. With two trees for a word, a grammar is ambiguous:

>>> sums = Grammar("E -> E + E | E * E | x")
>>> sums.count_parses("x+x*x")
2
>>> better = Grammar("""
...     E -> E + T | T
...     T -> T * F | F
...     F -> ( E ) | x""")
>>> better.count_parses("x+x*x"), better.parse("x*x")
(1, E(T(T(F(x)) * F(x))))
>>> sums.difference_word(better), better.ambiguous_word(7)    # better also has brackets
('(x)', None)

No method can decide for every grammar if it is ambiguous, so ambiguous_word only looks at words up to some length. is_empty and
is_finite are always exact. For parsers there are chomsky_normal_form, first, follow and is_ll1.

A `PushdownAutomaton` is a machine for these languages: a finite automaton with a stack. Grammar.pushdown and
PushdownAutomaton.grammar go from one to the other:

>>> brackets.pushdown().accepts("(())"), brackets.pushdown().grammar().words(3)
(True, ['', '()', '(())'])

Cellular automata
-----------------

In a `CellularAutomaton` all cells of a row change at once, and each looks only at its neighbors:

>>> for row in CellularAutomaton(110).run([0, 0, 0, 0, 0, 0, 1], steps=4):
...     print("".join("-#"[c] for c in row))
------#
-----##
----###
---##-#
--#####

What can come out of a step is a regular language, so an automaton can decide if every row can:

>>> CellularAutomaton(110).garden_of_eden(), CellularAutomaton(90).is_surjective()
('01010', True)
>>> [k for k in range(256) if CellularAutomaton(k).is_reversible()]
[15, 51, 85, 170, 204, 240]

Text such as "B3/S23" is a rule for a grid. That one is Conway's game of life, also called "life".

Machines with a tape are on the page :doc:`computability`.
