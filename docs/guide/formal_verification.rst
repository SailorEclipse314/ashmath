Formal verification
===================

.. currentmodule:: ashmath

A test shows that something works for the inputs that you tried. This page shows how to be certain for all of them. There are two ways:

* A `TransitionSystem` is anything with states and steps, such as a traffic light, a protocol or two programs at once. ashmath looks at
  every state, and says if a statement about time holds. This is called model checking.
* A `Program` works with whole numbers and lists, so it has no end of states. You write what it needs and what it promises, and
  ashmath proves that it keeps its promises. This is called Hoare logic.

Systems with states
-------------------

Give the start, the steps, and what the names in your statements mean:

>>> light = TransitionSystem("red", [("red", "green"), ("green", "green"), ("green", "yellow"), ("yellow", "red")],
...                          {"red": ["red"], "green": ["green"]})
>>> light
<TransitionSystem with 3 states and 4 steps>
>>> light.holds("G (red -> X green)")
True

``G`` is "always" and ``X`` is "in the next state". These are all the signs:

====================  =======================================================
``X p``               p holds in the next state
``F p``               p holds now or later
``G p``               p holds now and always
``p U q``             q comes at some time, and p holds until then
``p W q``             the same, but q may never come if p always holds
``p R q``             q holds until p does, also at that time, or forever
``A`` and ``E``       for all ways to go on, and for at least one
====================  =======================================================

Without an A or E, a statement is about everything that can happen. Will the light always get red again?

>>> light.holds("G F red")
False
>>> print(light.counterexample("G F red"))
0. red
1. green
and it stays there forever

Nothing in the system says that it can't stay green. But it is always *possible* to get to red:

>>> light.holds("AG EF red")
True

``AG EF red`` is a formula of the logic CTL and ``G F red`` one of LTL. Neither can say what the other one does. A `TemporalFormula` can have
both in one, and ``logic`` says what it is:

>>> TemporalFormula("AG EF red").logic, TemporalFormula("G F red").logic, TemporalFormula("E (G F red and F G green)").logic
('CTL', 'LTL', 'CTL*')

Several things at once
----------------------

Most mistakes in programs that run at the same time come from an order that nobody thought of. Here a state is a tuple, and each
program has steps of its own. Both want to use a printer, and each one first looks if it is free, and then takes it:

>>> def careless(me):
...     def steps(state):
...         mine, other = state[me], state[1 - me]
...         if mine == "looks":
...             new = "takes" if other != "prints" else "looks"
...         else:
...             new = {"idle": "looks", "takes": "prints", "prints": "idle"}[mine]
...         return [(new, other) if me == 0 else (other, new)]
...     return steps
>>> both = {"clash": [("prints", "prints")]}
>>> S = TransitionSystem(("idle", "idle"), {"one": careless(0), "two": careless(1)}, both)
>>> print(S.counterexample("G not clash"))
0. ('idle', 'idle')       then one
1. ('looks', 'idle')      then one
2. ('takes', 'idle')      then two
3. ('takes', 'looks')     then two
4. ('takes', 'takes')     then one
5. ('prints', 'takes')    then two
6. ('prints', 'prints')

There is no shorter way to a clash. Peterson found out how to do it right: say that you wait, and let the other one go first if it waits too.

>>> def polite(me):
...     def steps(state):
...         mine, other, last = state[me], state[1 - me], state[2]
...         if mine == "waits" and other != "idle" and last == me:
...             return []
...         if mine == "idle":
...             last = me
...         new = {"idle": "waits", "waits": "prints", "prints": "idle"}[mine]
...         return [(new, other, last) if me == 0 else (other, new, last)]
...     return steps
>>> names = {"clash": lambda s: s[:2] == ("prints", "prints"), "waits": lambda s: s[0] == "waits", "prints": lambda s: s[0] == "prints"}
>>> programs = {"one": polite(0), "two": polite(1)}
>>> P = TransitionSystem(("idle", "idle", 0), programs, names)
>>> P.holds("G not clash"), P.holds("G (waits -> F prints)"), P.holds("F prints")
(True, True, False)

The last one is False because the first program may never get a turn, if the second one is always quicker. With ``fair`` a step that stays possible
is taken at some time:

>>> TransitionSystem(("idle", "idle", 0), programs, names, fair=["one", "two"]).holds("F prints")
True

`TransitionSystem.deadlocks` gives the states where nothing can happen anymore, `TransitionSystem.example` a way in which something does
happen (so it also solves puzzles), and ``Plot().draw(P)`` shows the states and steps.

Programs
--------

A `Program` is written like Python. ``requires`` says what it needs, and ``ensures`` what it promises:

>>> P = Program("""
... def largest(a):
...     requires len(a) > 0
...     ensures forall k: 0 <= k < len(a) -> a[k] <= result
...     ensures exists k: 0 <= k < len(a) and a[k] = result
...     m = a[0]
...     for i in range(1, len(a)):
...         if a[i] > m:
...             m = a[i]
...     return m
... """)
>>> P([3, 9, 2])
9
>>> v = P.verify()
>>> print(v)
largest is right, and always ends
Found for the loop in line 7:
    invariant forall k: 0 <= k < i -> a[k] <= m
    invariant exists k: 0 <= k < i and a[k] = m

So it is right for every list that isn't empty. That ``a[i]`` is always there is a part of the proof, and so is that nothing is divided by 0. Each part is a
`Theorem` in ``v.theorems``:

>>> len(v.theorems) > 10, all(t.check() for t in v.theorems)
(True, True)

If a program is wrong, you get inputs that show it:

>>> print(Program(P.text.replace("range(1, len(a))", "range(1, len(a) - 1)")).verify())
largest is wrong: line 4: forall k: 0 <= k < len(a) -> a[k] <= result doesn't hold at the end, for a = [1, 2]

Loops
-----

Nobody knows how often a loop goes around, so a proof needs an *invariant*: something that holds each time the loop looks if it goes on. ashmath runs the
program for small inputs, guesses equations and bounds that hold each time, makes others out of what the function promises, and keeps those that it can prove:

>>> print(Program("""
... def times(x, y):
...     requires y >= 0
...     ensures result = old(x)*old(y)
...     z = 0
...     while y > 0:
...         if y % 2 = 1:
...             z += x
...         x = 2*x
...         y = y // 2
...     return z
... """).verify())
times is right, and always ends
Found for the loop in line 6:
    invariant x*y + z = old(x)*old(y)
    invariant 0 <= y
    decreases y

``old(x)`` is the x at the start. ``decreases`` is what gets smaller each time but never goes below 0, which shows that the loop ends.

If the proof doesn't work, the answer says what is open. Then write the missing invariant yourself, as the first lines of the loop:

>>> search = Program("""
... def search(a, x):
...     requires forall i, j: 0 <= i < j and j < len(a) -> a[i] <= a[j]
...     ensures result >= 0 -> result < len(a) and a[result] = x
...     ensures result < 0 -> forall k: 0 <= k < len(a) -> a[k] != x
...     low = 0
...     high = len(a)
...     while low < high:
...         invariant 0 <= low <= high <= len(a)
...         invariant forall k: 0 <= k < low -> a[k] < x
...         invariant forall k: high <= k < len(a) -> a[k] > x
...         middle = (low + high) // 2
...         if a[middle] < x:
...             low = middle + 1
...         elif a[middle] > x:
...             high = middle
...         else:
...             return middle
...     return -1
... """)
>>> print(search.verify())
search is right, and always ends
Found for the loop in line 8:
    decreases high - low

Functions that call others
--------------------------

A function only knows what another one promises, and not how it does it. So each one is proven by itself. That works for functions that call themselves too:

>>> print(Program("""
... def fac(n):
...     requires n >= 0
...     ensures result = factorial(n) and result >= 1
...     if n = 0:
...         return 1
...     return n*fac(n - 1)
...
... def binomial(n, k):
...     requires 0 <= k <= n
...     return fac(n) // (fac(k)*fac(n - k))
... """).verify())
fac, binomial are right, and always end
Found for fac: decreases n

Without ``result >= 1`` it couldn't know that binomial never divides by 0.

Your own words
--------------

What a program should do can also have signs of your own. Say in a `Theory` what they mean, and prove what the programs need:

>>> T = Theory.integers().extend("Triangles", {"none": "t(0) = 0", "next": "forall n: n > 0 -> t(n) = t(n - 1) + n"})
>>> T.prove("triangle", "forall n: 0 <= n -> 2*t(n) = n*(n + 1)")
<theorem triangle: ∀n: 0 ≤ n → 2*t(n) = n*(n + 1)>
>>> bool(Program("""
... def triangle(n):
...     requires n >= 0
...     ensures result = t(n)
...     return n*(n + 1) // 2
... """, T).verify())
True

How it works
------------

For A and E, ashmath works from the inside out, with the set of all states where each part holds. A statement about one way to go on becomes an automaton that reads
states, and the question is if the system and the automaton can go around forever together.

A program is followed from the top with names instead of numbers, in each way through its "if"s. That gives statements like "if all this is known, then
a[i] is there", which `Theory.integers` proves. :doc:`automatic_proofs` says how.

.. note::

   * A system can have about 200,000 states, or more with a larger ``most``. Each thing that you add multiplies their number.
   * A proof is about the program as it is written here: whole numbers of any size, and lists that are copied and never shared. It isn't about
     the same lines in a Python file.
   * The axioms of a `Program` are about numbers, lists, and the built-in words such as gcd. ``rests_on`` of each theorem says which it used. ``arithmetic``
     is one of them: every statement that `decide_arithmetic` finds to be true. `Theorem.check` decides those again.
   * No program can prove everything. This one is good at loops with sums and comparisons. Products of several unknowns are hard for it, and so are loops
     inside loops over lists, which need invariants from you.
