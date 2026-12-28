Sums of divergent series
========================

.. currentmodule:: ashmath

1 - 1 + 1 - 1 + ... never settles down, but there are good reasons to say that its sum is 1/2. Summability theory has methods that give such series a value. Each of
them gives a series that converges its ordinary sum.

Which methods work
------------------

`summability` tries them all. It takes a function that gives the n-th term:

>>> summability(lambda n: (-1)**n)
<diverges, but has the sum 0.5 by (C, 1), Abel, Euler, Borel>
>>> summability(lambda n: (-1)**n*(n + 1)**2)
<diverges, but has the sum 0 by (C, 3), Abel, Euler, Borel>
>>> summability(lambda n: (-1)**n*factorial(n))
<diverges, but has the sum 0.5963473623 by Borel>
>>> summability(lambda n: 1/(n + 1))
<diverges, and no method here gives it a sum>

``.methods`` has the values, and ``.problems`` tells why the other methods failed.

Averages
--------

`cesaro_sum` takes the averages of the running totals 1, 0, 1, 0, ..., which go to 1/2. If they don't settle down either, averages of averages may. The order says how
often:

>>> cesaro_sum(lambda n: (-1)**n, order=1)
Num('0.5')
>>> cesaro_sum(lambda n: (-1)**n*(n + 1), order=1)
Traceback (most recent call last):
    ...
ArithmeticError: the terms are too large for (C, 1). This series needs at least (C, 2)
>>> cesaro_sum(lambda n: (-1)**n*(n + 1))
Num('0.25')

`euler_sum` averages neighbors in another way, and can also do terms that grow like powers:

>>> euler_sum(lambda n: (-2)**n)
Num('0.333333333333333')

Power series
------------

`abel_sum` asks where the sum of f(n)*x**n goes as x goes up to 1. It works for every series with a Cesaro sum, and for more:

>>> abel_sum(cos), abel_sum(sin) - sin(1)/(2 - 2*cos(1)) < 1e-14
(Num('0.5'), True)

Terms that grow like n!
-----------------------

Such series come up in physics, and in :doc:`series for large x <asymptotic_analysis>`. `borel_sum` divides each term by n!, sums that, and undoes the division with an
integral:

>>> borel_sum(lambda n: (-1)**n*factorial(n))
Num('0.596347362323194')
>>> x = Num("0.1")
>>> borel_sum(lambda n: (-1)**n*factorial(n)*x**n) - integral(0, inf, lambda t: exp(-t)/(1 + x*t)) < 1e-14
True

If all terms have the same sign, the function in the integral is usually infinite somewhere, and you have to choose on which side to go around that place:

>>> borel_sum(factorial, side=1)
Num('0.697174883235066 + 1.15572734979092i')
>>> borel_sum(factorial, side=-1)
Num('0.697174883235066 - 1.15572734979092i')

1 + 2 + 3 + ...
---------------

None of these methods can do that. `ramanujan_sum` takes the integral away from the running totals, and gives the constant that is left:

>>> ramanujan_sum(lambda n: n)
Num('-0.0833333333333333')
>>> ramanujan_sum(lambda n: n**3) - zeta(-3) < 1e-15
True

This is -1/12, the famous value of the zeta function at -1. It isn't a sum in the usual sense, so `summability` doesn't try it.

Methods as matrices
-------------------

Each average is a sum of the totals times numbers in a row of an infinite matrix. A `SummationMethod` is such a matrix:

>>> C = SummationMethod.cesaro(1)
>>> [[str(v) for v in row] for row in C.matrix(4).entries][3]
['0.25', '0.25', '0.25', '0.25']
>>> [round(v, 3) for v in C.series_means(lambda n: (-1)**n, 5)]
[Num('1'), Num('0.5'), Num('0.667'), Num('0.5'), Num('0.6')]

There are also `SummationMethod.holder`, `SummationMethod.euler`, `SummationMethod.riesz`, `SummationMethod.norlund` and `SummationMethod.hausdorff`, or give your own
numbers. A method is regular if sequences that converge keep their limits, and one method can do everything that another can:

>>> SummationMethod.riesz(lambda k: 2.0**-k).why_not_regular()
"column 0 doesn't go to 0"
>>> SummationMethod.cesaro(2).includes(SummationMethod.cesaro(1))
True
>>> SummationMethod.cesaro(1).includes(SummationMethod.euler(1))
False

What to watch out for
---------------------

- `nsum` is for series that converge, and gives more digits.
- The answers come from finitely many terms, so they are evidence and not a proof. The same is true for ``is_regular`` and ``includes``.
- `abel_sum` and `cesaro_sum` get slow or give up if the terms make very slow waves, such as cos(n/100).
- For `borel_sum` the terms must be exact: write ``1/Num(3)`` and not ``1/3``.
