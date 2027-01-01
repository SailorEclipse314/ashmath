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

Several tapes
-------------

A `MultitapeTuringMachine` has several tapes, each with its own head. That doesn't make it stronger, but programs get shorter and faster. This one adds two
binary numbers that start with their last digit. Its state is what to carry, and the third tape gets the sum:

>>> rules = {}
>>> for carry in "01":
...     for a in "01_":
...         for b in "01_":
...             ones = (a + b + carry).count("1")
...             if a + b != "__" or carry == "1":
...                 rules[carry, a + b + "_"] = a + b + str(ones % 2), "RRR", str(ones // 2)
>>> add = MultitapeTuringMachine(rules, start="0", accept="0")
>>> add.run("1101", "11").tapes[2]                            # 11 + 3 = 14
'0111'

With ``heads=[0, 0]`` it has two heads on one tape, and other lists are possible too.

Many ways at once
-----------------

A `NondeterministicTuringMachine` can have several rules for the same case. It accepts if one of its ways does. So it can guess, and then only has to check. This one
looks for a 1 that is the third sign from the end:

>>> third = NondeterministicTuringMachine([("look", "0", "0", "R", "look"), ("look", "1", "1", "R", "look"), ("look", "1", "1", "R", "two"),
...                                        ("two", "0", "0", "R", "one"), ("two", "1", "1", "R", "one"),
...                                        ("one", "0", "0", "R", "end"), ("one", "1", "1", "R", "end"), ("end", "_", "_", "N", "yes")], accept="yes")
>>> third.accepts("0010110"), third.accepts("0011010")
(True, False)
>>> [state for state, head, tape in third.way("0100")]
['look', 'look', 'two', 'one', 'end', 'yes']

An ordinary machine can go through all the ways, but there can be very many of them. Whether a clever program can always do without that is the question if
P = NP, which nobody can answer yet.

Chance
------

In a `ProbabilisticTuringMachine` each rule has a probability. after() gives the exact chances, not only those of a few tries. Here a player has 1 coin and wins or
loses one each time, until there are none or 4:

>>> game = ProbabilisticTuringMachine({(k, "_"): [("1/2", "_", "N", k - 1), ("1/2", "_", "N", k + 1)] for k in (1, 2, 3)}, start=1, accept=[4])
>>> end = game.in_the_long_run()
>>> print(end.accepted, end.rejected, end.steps)              # wins, loses, and how long it takes on average
1/4 3/4 3

Quantum machines
----------------

In a `QuantumTuringMachine` each rule has an amplitude, which can be negative or complex. Its square is the probability. Ways that lead to the same place add up or
cancel. In a quantum walk, a coin that is kept as the state says where to go:

>>> h = 1/sqrt(2)
>>> walk = QuantumTuringMachine([("right", "_", h, "_", "R", "right"), ("right", "_", h, "_", "L", "left"),
...                              ("left", "_", h, "_", "R", "right"), ("left", "_", -h, "_", "L", "left")])
>>> walk.after(3).places()
{-3: 0.125, -1: 0.125, 1: 0.625, 3: 0.125}

An ordinary walk would have 3/8 at 1 and at -1. After many steps the quantum walk is much further away from the start:

.. image:: ../_static/gallery/quantum_walk.png
   :alt: A narrow hill around 0 for the ordinary walk, and a wide line with a high peak on the right for the quantum walk

Not all rules are allowed: the sum of all probabilities must stay 1 whatever is on the tape. ashmath checks that, and says which rules are wrong.

Asking an oracle
----------------

What if there were a box that knows the answers to questions that no program can answer? An `OracleTuringMachine` writes a question on its last tape and goes to the
state "ask". Then it is in "yes" or "no":

>>> copy_and_ask = [("start", sign + "_", sign*2, "RR", "start") for sign in "01"] + [("start", "__", "__", "NN", "ask")]
>>> m = OracleTuringMachine(copy_and_ask, lambda text: isprime(int(text, 2)), start="start", accept="yes")
>>> m.accepts("1101"), m.accepts("1111"), m.run("1101").questions
(True, False, [('1101', True)])

With a box that knows which machines halt, a machine can answer more, but not whether machines with such a box halt. So there is always something
harder.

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

normal_form works out a function before its inputs. Most programming languages do it the other way: first the input, and nothing inside a function that isn't used yet.
evaluate does that, and ``order="name"`` also leaves the inputs as they are. So "K a OMEGA" ends with the second, but not with the first:

>>> LambdaTerm("K a OMEGA").evaluate("name")
LambdaTerm('a')
>>> LambdaTerm(r"(\x. f x x) ((\y. y) a)").step("value"), LambdaTerm(r"(\x. f x x) ((\y. y) a)").step("name")
(LambdaTerm('(λx. f x x) a'), LambdaTerm('f ((λy. y) a) ((λy. y) a)'))

:doc:`type_theory` goes on with types.

Jumps and proofs by contradiction
---------------------------------

A `LambdaMuTerm` can also give names to places. ``mu a. ...`` calls this place a, and ``[a] t`` jumps there with t. A program can stop with an answer right in the
middle of something:

>>> LambdaMuTerm("mu a. [a] ((mu b. [a] x) y z)").normal_form()       # it is out before y and z are used
LambdaMuTerm('x')

With types, the terms of the lambda calculus are the proofs of intuitionistic logic. With mu they are those of ordinary logic, and this is "((p -> q) -> p) -> p":

>>> LambdaMuTerm(r"\f. mu a. [a] (f (\x. mu b. [a] x))").type()
'((a -> b) -> a) -> a'

Programs that talk to each other
--------------------------------

In the pi-calculus several processes run side by side and send each other names. ``a<x>`` sends x on the channel a, and ``a(y)`` waits for something there. A
`PiProcess` shows what can come next:

>>> PiProcess("a<x> | a(y).y<b>").next()
[PiProcess('x<b>')]
>>> PiProcess("a<x> | a(y).y<b> | a(z).z<c>").ends()          # only one of them gets it
[PiProcess('x<b> | a(z).z<c>'), PiProcess('x<c> | a(y).y<b>')]

The names can be channels too. So a phone can get its number first, and then be called. ``new x`` makes a name that nobody else knows, and with ``!`` there are as many
of a process as needed. Two processes are bisimilar if nobody who talks to them can find a difference:

>>> PiProcess("new secret. (secret<x> | secret(y).a<y>)").is_bisimilar("a<x>", weak=True)
True
>>> PiProcess("a().(b() + c())").is_bisimilar("a().b() + a().c()")           # the second one decides too early
False

``weak=True`` doesn't count the steps that nobody sees.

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
