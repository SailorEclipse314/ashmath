Answers that are proven
=======================

.. currentmodule:: ashmath

Most functions here, as in any numerical library, give an answer that is almost surely right to
all its digits. The functions on this page give one that is proven. They work with an `Interval`,
which always holds the true value. To prove theorems from axioms, see :doc:`proof_system`.

Why it matters
--------------

`find_root` finds one root, close to where you start. `proven_roots` finds all of them between two
ends, and shows that there are no others:

>>> found = proven_roots(lambda x: x**3 - 3*x + 1, -3, 3, precision=10)
>>> found.proven
[Interval('-1.879385242', '-1.879385241'), Interval('0.3472963553', '0.3472963554'), Interval('1.532088886', '1.532088887')]
>>> found.possible
[]

``proven`` are places with exactly one root. ``possible`` are places where it couldn't decide, for
example because the function only touches 0 there. If that is empty, you have them all.

Integrals and extremes
----------------------

>>> proven_integral(0, 1, lambda x: exp(-x**2))
Interval('0.74682413281242702', '0.74682413281242703')
>>> proven_minimum(lambda x: x**4 - 3*x**2 + x, -3, 3, precision=10).value
Interval('-3.513905039', '-3.513905038')

`minimize` could have ended in the higher one of the two valleys of this function. This one can't.

Single numbers
--------------

`proven_value` takes as many digits as it needs until all that you want are sure:

>>> proven_value(lambda: exp(pi()*sqrt(163)), 40)
Num('262537412640768743.9999999999992500725972')

Intervals by hand
-----------------

An interval doesn't know that both sides of a minus are the same number:

>>> x = Interval(1, 2)
>>> x - x
Interval('-1', '1')

So the answer is right, but wider than it needs to be. Write a formula with each variable as few
times as you can:

>>> x**2 - 2*x
Interval('-3', '2')
>>> (x - 1)**2 - 1
Interval('-1', '0')

In the complex plane
--------------------

`proven_zeros`, `proven_poles`, `count_zeros`, `proven_residue` and a few others do the same for
complex functions. They need the C++ core.
