Computability
=============

.. currentmodule:: ashmath

What can a program compute, and what can't it? There are several very simple kinds of programs, and all of them can do the same. This page
goes on from :doc:`automata`.

Turing machines
---------------

A `TuringMachine` has a tape. In each step it reads a sign, writes one, and moves:

>>> add_one = TuringMachine({("right", "0"): ("0", "R", "right"), ("right", "1"): ("1", "R", "right"),
...                          ("right", "_"): ("_", "L", "carry"), ("carry", "1"): ("0", "L", "carry"),
...                          ("carry", "0"): ("1", "N", "done"), ("carry", "_"): ("1", "N", "done")})
>>> run = add_one.run("1011")
>>> run.tape, run.steps, run.halted
('1100', 8, True)

history gives every step. There are three ways to see a machine:

.. code-block:: python

   add_one.animate("1011").show()           # it runs: press Play, or move the slider to any step

   p = Plot()
   p.tape(add_one, "1011")                  # all steps below each other, with the head in orange
   p.show()

   p = Plot()
   p.draw(add_one)                          # the states, with an arrow for each rule
   p.show()

.. image:: ../_static/gallery/turing_steps.png
   :alt: Nine rows of cells with 0 and 1, one for each step, with an orange frame around the head

The page saves an animation as a GIF or a video.

There is no limit to the steps. ``p.tape(busy_beaver(5))`` starts with the first 100, and works out more when you move down or
zoom out. ``p.tape(busy_beaver(5), steps=50_000_000)`` shows the whole run until it halts. The cells get small then, but they stay
sharp when you zoom in, and show their signs as soon as there is room. ``busy_beaver(5).animate()`` goes on for as long as it
plays, and the slider gets longer when it is at its end. Choose a higher speed, or type a step such as 47176860 into the box beside
the slider to go there at once. ``animate(steps=50)`` starts again after 50 steps, until you choose "keep growing" below the slider.
Only a machine that halts has a last step.

While it runs you see 19 cells of a long tape, with the head in the middle. There can be more of them, or all that were ever used:

.. code-block:: python

   p = busy_beaver(5).animate(full=True)    # the whole tape, in smaller cells the longer it gets
   p = busy_beaver(5).animate(cells=51)     # 51 cells around the head
   p.layers[0].style(full=False, cells=31)  # or later

In the page these are "Whole tape" and "Cells in view" under Style.

.. image:: ../_static/gallery/turing_whole_tape.png
   :alt: Circles for the states with arrows, and below them the whole tape in 53 small cells with a marker at the head

Does it halt?
-------------

>>> TuringMachine("1RB1LZ_1LA1RB").halts(), TuringMachine("1RB1LZ_1RA0LB").halts()
(True, False)

False is a proof: the machine repeats itself, or can't get to a missing rule. If neither is found, the answer is None. It can't be
better for all machines. Suppose that some program H always knew it. Then make a program that asks H about itself, and does the
opposite: it runs forever if H says that it halts, and halts otherwise. H is wrong about that one. This is Turing's
theorem.

A busy beaver is the machine that runs the longest and still halts, among all with so many states:

>>> [busy_beaver(n).run().steps for n in range(1, 5)]
[1, 6, 21, 107]
>>> found = busy_beaver_search(2)                         # looks at all of them
>>> found.steps, found.undecided
(6, [])

With 5 states it is 47176870 steps, which took until 2024 to prove. For 3 states the search finds the right machine, but its list
undecided isn't empty, because some machines that never halt don't simply repeat themselves.

Lambda calculus
---------------

In a `LambdaTerm` everything is a function. ``\x. x`` gives back its input, and numbers are functions that do something so many
times:

>>> LambdaTerm(r"(\x y. y x) a b").normal_form()
LambdaTerm('b a')
>>> LambdaTerm("2"), LambdaTerm("TIMES 6 7").to_int(), LambdaTerm("FACTORIAL 5").to_int()
(LambdaTerm('λf x. f (f x)'), 42, 120)
>>> LambdaTerm(r"\x y. y x").combinators()                # S, K and I are enough
'S (K (S I)) K'

steps() shows how it goes. Some terms never end, such as OMEGA. Those with a type always do:

>>> LambdaTerm("OMEGA").step() == LambdaTerm("OMEGA"), LambdaTerm("OMEGA").type()
(True, None)
>>> LambdaTerm("S").type()
'(a -> b -> c) -> (a -> b) -> a -> c'

:doc:`type_theory` goes on from there.

Recursive functions
-------------------

A `RecursiveFunction` comes from 0, adding 1, and choosing an input, by putting functions into each other and by recursion:

>>> R = RecursiveFunction
>>> double = R.recursion(0, R.successor().of(R.successor().of(R.projection(2, 2))))
>>> double(21), double.is_primitive
(42, True)
>>> R("remainder")(17, 5), R("power")(2, 8)
(2, 256)

These always end, so they can't be everything: `ackermann` isn't one of them. With smallest(), which looks for the first n where a
function is 0, you get everything that can be computed, but it may look forever.

Counting and numbers
--------------------

A `RegisterMachine` can only add 1 and take 1 away, and that is enough too:

>>> add = RegisterMachine("""
...     loop: dec a else end
...           inc b
...           goto loop
...     end:  halt""")
>>> add.run(a=3, b=4)["b"], add.number()
(7, 860067201024)
>>> RegisterMachine.from_number(860067201024).run(r0=3, r1=4)["r1"]
7

Every program has a number, and every number is a program. `encode_list` and `cantor_pair` do that for lists and pairs. So there are only
as many programs as whole numbers, but more functions, and most functions have no program.

`fractran` runs programs that are only a list of fractions, and `post_correspondence` looks for solutions of a puzzle with
dominoes that no program can always solve:

>>> post_correspondence([("a", "baa"), ("ab", "aa"), ("bba", "bb")])
[2, 1, 2, 0]
