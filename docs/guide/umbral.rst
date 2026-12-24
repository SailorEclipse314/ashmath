Umbral calculus
===============

.. currentmodule:: ashmath

Many sequences behave like the powers 1, x, x\ :sup:`2`, ... Umbral calculus uses that. It began as a
trick, where an index is written as a power, and it became a theory of polynomials and operators.
It all works with exact fractions.

The trick
---------

`umbral` takes a polynomial and puts a_k in place of ``x**k``. With the Bernoulli numbers,
``(B + 1)**n - B**n`` is 0 for every n above 1:

>>> umbral(lambda B: (B + 1)**5 - B**5, bernfrac)
Num('0')

For the Bell numbers, ``(B + 1)**n`` is the next one:

>>> umbral(lambda B: (B + 1)**6, bell), bell(7)
(Num('877'), 877)

Operators
---------

A `ShiftInvariantOperator` is a power series in the derivative D, for polynomials. By Taylor's formula
``exp(D)`` is the shift p(x + 1), so this one is the difference p(x + 1) - p(x):

>>> delta = ShiftInvariantOperator(lambda D: exp(D) - 1)
>>> delta(lambda x: x**3)
3*x**2 + 3*x + 1

You can calculate with operators. One in terms of another gives formulas for numerical work, such as
the derivative from differences, where P stands for ``delta``:

>>> delta.expand(lambda D: D)
P - P**2/2 + P**3/3 - P**4/4 + P**5/5 - P**6/6 + ...

Sequences
---------

The derivative takes ``x**n`` to ``n*x**(n - 1)``. For the difference, the falling factorials do the
same. Each operator that starts at D has such a sequence, which `binomial_sequence` finds:

>>> S = binomial_sequence(delta)
>>> S
<binomial sequence 1, x, x**2 - x, x**3 - 3*x**2 + 2*x, ...>
>>> delta(S[4]) == 4*S[3]
True

They are called binomial, because the binomial formula for ``(x + y)**n`` holds for them too. In an
`appell_sequence` the derivative of s_n is n s_(n-1), as for the Bernoulli polynomials:

>>> B = appell_sequence(lambda t: (exp(t) - 1)/t)
>>> B[3], bernpoly(3)
((2*x**3 - 3*x**2 + x)/2, (2*x**3 - 3*x**2 + x)/2)

Both are kinds of `ShefferSequence`, which has two power series g and f. `umbral_sequence` has
fourteen well-known ones:

>>> umbral_sequence("abel")[3]
x**3 - 6*x**2 + 9*x
>>> umbral_sequence("laguerre")
<Sheffer sequence 1, -x + 1, x**2 - 4*x + 2, -x**3 + 9*x**2 - 18*x + 6, ...>

From one sequence to another
----------------------------

``expand`` writes a polynomial with the polynomials of a sequence. Here ``x**4`` is written with Hermite
polynomials:

>>> umbral_sequence("hermite").expand(lambda x: x**4)
[3/4, 0, 3/4, 0, 1/16]

``compose`` puts one sequence in place of the powers in another, and ``inverse`` undoes that. The falling
factorials and the Touchard polynomials undo each other. Their coefficients are the two kinds of
Stirling numbers:

>>> umbral_sequence("falling").inverse().agrees(umbral_sequence("touchard"))
True
>>> umbral_sequence("touchard").matrix(5)
Matrix([[1, 0, 0, 0, 0],
        [0, 1, 0, 0, 0],
        [0, 1, 1, 0, 0],
        [0, 1, 3, 1, 0],
        [0, 1, 7, 6, 1]])
