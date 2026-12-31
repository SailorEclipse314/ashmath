Large numbers
=============

.. currentmodule:: ashmath

Some numbers are so large that nobody can write out their digits, or even the number of their digits.
A `LargeNumber` keeps the definition of such a number instead. That is exact, and it is enough to compare
numbers and to go from one notation to another.

Hyperoperations
---------------

Multiplying again and again gives powers. Taking powers again and again gives tetration, ``a^^b``: a tower
of b powers of a. The next step is pentation ``a^^^b``, and it goes on like that. `hyperoperation` counts them from
exponentiation, so its first input is the number of arrows in Knuth's notation:

>>> hyperoperation(1, 2, 4), hyperoperation(2, 2, 4), hyperoperation(3, 2, 3)
(16, 65536, 65536)

.. note::

   Many books call exponentiation number 3, because they start with addition. Take 2 off their numbers.

The answer is an ordinary number if it has at most 100,000 digits, and otherwise a `LargeNumber`:

>>> tetration(3, 3), tetration(3, 5)
(7625597484987, LargeNumber('3^^5'))

a and b can be real numbers above 0. There is no single accepted way to do that. These use the common linear
approximation, where ``a^^b`` is ``a**b`` for b from 0 to 1, and ``a^^b = a**(a^^(b - 1))`` above that. It
is the same for more arrows:

>>> tetration(2, 1.5)                     # 2**(2**0.5)
Num('2.6651441426902251886502972498731398482742113137147')
>>> hyperoperation(3, 2.5, 1.5)
Num('4.761678802439470320104035768084365189328327286361')

Going back
----------

`super_log` finds the height of a tower, `iterated_log` counts how many logs it takes to get to 1 or less, and
`super_sqrt` solves ``y**y = x``:

>>> super_log(65536, 2), iterated_log(65536, 2), super_sqrt(27)
(Num('4'), 4, Num('3'))
>>> super_log(LargeNumber("3^^^3"))
Num('7625597484986.0410059314676789041667459695105388296')

So ``3^^^3`` is a tower of more than 7 trillion tens.

Reading notations
-----------------

`LargeNumber` reads text in several notations, which can be inside each other:

========================  ======================================================================
``"3^4"``                 a power, 81
``"3^^4"``, ``"3^^^4"``   tetration, pentation, and so on. ``"3{7}4"`` has 7 arrows
``"{3, 4, 2}"``           a linear array in Bowers' notation (BEAF), here the same as ``3^^4``
``"E100#100##100"``       extended Hyper-E notation. ``"E[3]4#5"`` has base 3 instead of 10
``"f_{w+1}(64)"``         the fast-growing hierarchy, where w is the ordinal omega
``"G"``, ``"g_2"``        Graham's number, and a step on the way to it
``"A(4, 3)"``             the Ackermann function
``"(10^^10)!"``           a factorial. ``"2^5!"`` is ``"2^(5!)"``
========================  ======================================================================

Arrows are worked out from right to left, so ``2^3^2`` is ``2^(3^2)``:

>>> LargeNumber("2^3^2") == 512
True

There are functions for them as well: `beaf`, `fast_growing`, `ackermann` and `graham_number`.

Comparing
---------

>>> LargeNumber("E100#100") < LargeNumber("3^^^3") < LargeNumber("{10, 10, 10}")
True
>>> LargeNumber("{3, 65, 1, 2}") < graham_number() < LargeNumber("{3, 66, 1, 2}")
True
>>> graham_number() < fast_growing(omega + 1, 64)
True

Each `LargeNumber` works out two bounds for its size that hold for sure. If the bounds of two numbers overlap
and no rule decides, you get an error and not a guess:

>>> G = graham_number()
>>> G + 1 > G
True
>>> G + 1 < G + 2
Traceback (most recent call last):
    ...
ValueError: can't tell which is larger, G + 1 or G + 2: their bounds overlap

Converting
----------

`convert_notation` writes a number in another notation: "beaf", "hyper-e", "arrows" or "fgh".

>>> convert_notation("3^^^4", "beaf"), convert_notation("3^^^4", "hyper-e")
(<{3, 4, 3}>, <E[3]1#1#4>)

Those are exact. Most numbers have no exact form in another notation. Then you get a number that is about the
same, or two that it lies between:

>>> convert_notation("E100#100", "arrows")
<about 10^^101.30103>
>>> convert_notation(G, "beaf"), convert_notation(G, "fgh")
(<between {3, 65, 1, 2} and {3, 66, 1, 2}>, <between f_{w + 1}(63) and f_{w + 1}(64)>)

The two bounds are in a form that is short enough to read, also for numbers that take many steps to work out:

>>> convert_notation("f_{w^2}(4)", "beaf")
<between {10, 4, 4, 4} and {10, 5, 4, 4}>
>>> convert_notation("f_{w^2}(4)", "hyper-e")
<between E10##10##10##10#10#10#10#3 and E10##10##10##10#10#10#10#4>

The answer has ``.lower``, ``.upper``, ``.nearest`` and ``.exact``:

>>> answer = convert_notation("E100##100", "fgh")
>>> answer.exact, answer.lower <= LargeNumber("E100##100") <= answer.upper
(False, True)

Arrows can't go as far as the others, so numbers like Graham's raise a ValueError there.

The fast-growing hierarchy
--------------------------

``f_0(n)`` is n + 1, and each level does the one before it n times. After all the whole numbers comes the level
w, where ``f_w(n)`` is ``f_n(n)``, and it goes on with w + 1. These levels are :doc:`ordinals <ordinals>`:

>>> [fast_growing(k, 3) for k in range(3)]
[4, 6, 24]
>>> omega**2 * 3 + omega + 1
Ordinal('w^2*3 + w + 1')
>>> fast_growing(omega**2, 5) > fast_growing(omega * 4, 5)
True

Levels can be any `Ordinal`, also epsilon_0 and larger ones from `veblen`. Linear arrays and extended Hyper-E both get about as far as w^w. From there on
a number often has only a lower bound, so it can be compared with smaller numbers, but not always with others
like it.

Factorials
----------

`factorial` takes numbers of any size. Above a million the answer is a `LargeNumber`, and text can have a ``!`` too:

>>> factorial(10**100) > LargeNumber("10^10^100")
True
>>> x = LargeNumber("(10^^10)!")
>>> LargeNumber("10^^11") < x < LargeNumber("(10^^10)^(10^^10)")
True
>>> x.convert("arrows"), graham_number().factorial()
(<about 10^^11>, LargeNumber('G!'))

``3!!`` is an error, because it can mean two things. Write ``(3!)!`` for the factorial of a factorial.

Superfactorials
---------------

`superfactorial` is the one of Sloane and Plouffe, the product of the first n factorials. `hyperfactorial` is
``1**1 * 2**2 * ... * n**n``. Both take real numbers too:

>>> superfactorial(4), 1 * 2 * 6 * 24, hyperfactorial(3), 1 * 4 * 27
(288, 288, 108, 108)

What to watch out for
---------------------

- There is no ``-`` or ``/`` for a `LargeNumber`. G and G - 1 have the same bounds, so the difference would tell nothing.
- Tetration with a base up to e\ :sup:`1/e`, about 1.4447, never gets large: ``tetration(sqrt(2), 1000)`` is almost 2. Bases just
  above that grow so slowly that some raise a ValueError.
- Arrays with more than three entries, and most entries of Hyper-E, need whole numbers.
- Only linear arrays are here. Bowers' later arrays have no agreed definition.
