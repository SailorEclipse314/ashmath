Number theory
=============

.. currentmodule:: ashmath

These functions work with whole numbers, and the answers are exact.

Primes
------

>>> isprime(2**61 - 1)
True
>>> factorint(2**32 + 1)
{641: 1, 6700417: 1}
>>> nextprime(10**12)
1000000000039
>>> list(sieve(30))
[2, 3, 5, 7, 11, 13, 17, 19, 23, 29]

How many primes are there up to a million? Next to it, the estimate x / ln(x):

>>> primepi(10**6)
78498
>>> print(round(10**6 / ln(10**6)))
72382

Functions of the divisors
-------------------------

>>> divisors(28)
[1, 2, 4, 7, 14, 28]
>>> divisor_sigma(28) - 28
28
>>> totient(28), mobius(30)
(12, -1)

28 is a perfect number, because its divisors below 28 add up to it. These are the others below
10000:

>>> [n for n in range(2, 10000) if divisor_sigma(n) == 2*n]
[6, 28, 496, 8128]

Fractions that come close
-------------------------

A continued fraction gives the best fractions for a number:

>>> continued_fraction(pi(), 5)
[3, 7, 15, 1, 292]
>>> convergents([3, 7, 15, 1])
[(3, 1), (22, 7), (333, 106), (355, 113)]
>>> best_approximation(pi(), 1000)
(355, 113)

For a square root it repeats, and that solves Pell's equation, here ``x**2 - 13*y**2 = 1``:

>>> periodic_continued_fraction(13)
([3], [1, 1, 1, 1, 6])
>>> pell(13)
(649, 180)

Counting
--------

>>> binomial(5, 2), factorial(20)
(10, 2432902008176640000)
>>> [fibonacci(n) for n in range(10)]
[0, 1, 1, 2, 3, 5, 8, 13, 21, 34]
>>> [catalan(n) for n in range(8)]
[1, 1, 2, 5, 14, 42, 132, 429]

`partition` counts the ways to write n as a sum, and `partitions` lists them:

>>> partition(100)
190569292
>>> partitions(4)
[(4,), (3, 1), (2, 2), (2, 1, 1), (1, 1, 1, 1)]

:doc:`q_series` is about their generating functions, and finds identities for them.

.. _bases:

Bases and digits
----------------

`Base` writes numbers in any base, and reads them:

>>> Base(2).write(10), Base(16).read("ff")
('1010', 255)
>>> Base(60).write(3661)
'1:1:1'

Fractions are exact, with the part that repeats in brackets. For other numbers say how many digits
you want after the point:

>>> Base(2).write(QQ(1, 10))
'0.0(0011)'
>>> Base(2).write(pi(), places=20)
'11.00100100001111110111'

You can choose the digits. With -1, 0 and 1 in base 3, written as T, 0 and 1, negative numbers need no
sign:

>>> B = Base(3, {"T": -1, "0": 0, "1": 1})
>>> [B.write(n) for n in range(-4, 5)]
['TT', 'T0', 'T1', 'T', '0', '1', '1T', '10', '11']

The base can be negative, complex, or not whole. In base golden ratio 2 is 10.01:

>>> Base(-10).write(-15), Base(-1 + I).write(I), Base(golden_ratio()).write(2)
('25', '11', '10.01')

The places can also have different sizes: seconds, minutes and hours, or 2, 3, 4, ... from the right,
which gives sums of factorials.

>>> Base([24, 60, 60]).write(100000)
'1:3:46:40'
>>> Base(lambda place: place + 2).write(463)
'3:4:1:0:1'

Modulo n
--------

`chinese_remainder`, `sqrt_mod`, `discrete_log` and so on are with
:doc:`abstract algebra <abstract_algebra>`:

>>> chinese_remainder([2, 3], [5, 7])
(17, 35)

Counting
--------

Recurrences, generating functions and inclusion-exclusion have their own page, :doc:`discrete mathematics <discrete_mathematics>`.
