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
2.6651441426902251886502972498731398482742113137147
>>> hyperoperation(3, 2.5, 1.5)
4.761678802439470320104035768084365189328327286361

Going back
----------

`super_log` finds the height of a tower, `iterated_log` counts how many logs it takes to get to 1 or less, and
`super_sqrt` solves ``y**y = x``:

>>> super_log(65536, 2), iterated_log(65536, 2), super_sqrt(27)
(4, 4, 3)
>>> super_log(LargeNumber("3^^^3"))
7625597484986.0410059314676789041667459695105388296

So ``3^^^3`` is a tower of more than 7 trillion tens.

Reading notations
-----------------

`LargeNumber` reads text in several notations, which can be inside each other:

========================  ======================================================================
``"3^4"``                 a power, 81
``"3^^4"``, ``"3^^^4"``   tetration, pentation, and so on. ``"3{7}4"`` has 7 arrows
``"{3, 4, 2}"``           a linear array in Bowers' notation (BEAF), here the same as ``3^^4``
``"{10, 10 (1) 2}"``      an array with two rows. ``(2)`` starts a new plane, and ``(w)`` or ``(0, 1)`` is tetrational
``"E100#100##100"``       extended Hyper-E notation. ``"E[3]4#5"`` has base 3 instead of 10
``"E10#^{8}10"``          Hyper-E with 8 hyperions (#) in a row
``"E100#^#^#100"``        Cascading-E
``"f_{w+1}(64)"``         the fast-growing hierarchy, where w is the ordinal omega
``"f_{e_0}(5)"``          the same with a larger level. ``e_0``, ``epsilon_0`` and ``veblen(w, 0)`` work too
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

This goes on up to the small Veblen ordinal:

>>> LargeNumber("E100#^#^#100") < LargeNumber("{10, 10 (w^w) 2}") < LargeNumber("f_{e_0}(6)")
True
>>> LargeNumber("f_{e_0}(6)") < LargeNumber("f_{veblen(w, 0)}(5)") < LargeNumber("f_{veblen(1, 0, 0, 0)}(5)")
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

It also works between arrays with more rows, Cascading-E and levels from w^w on:

>>> convert_notation("E100#^#^#100", "fgh")
<between f_{w^(w^w)}(98) and f_{w^(w^w)}(102)>
>>> convert_notation("{10, 10 (2) 2}", "cascading-e")
<between E10#^##5 and E10#^##14>

The answer has ``.lower``, ``.upper``, ``.nearest`` and ``.exact``:

>>> answer = convert_notation("E100##100", "fgh")
>>> answer.exact, answer.lower <= LargeNumber("E100##100") <= answer.upper
(False, True)

Arrows can't go as far as the others, so numbers like Graham's raise a ValueError there. Cascading-E and the arrays here end before
level epsilon_0, so they can't write ``f_{e_0}(6)``.

Cascading-E
-----------

Extended Hyper-E has rows of #. Cascading-E, by Sbiis Saibian, goes on with powers of them: ``#^#``, ``#^##``, ``#^#^#`` and products such as ``#^#*#``.
``#^{8}`` in brackets is a row of 8, and so is ``#^8``, which needs a space before the next number. These are the rules, where the last
part is ``x & n``:

- A 1 at the end can go, and ``... x#n`` is ``... (... x#(n-1))``.
- If & ends with ``*#``, or is a row of #, it stands for n times x, with one # less between them.
- Otherwise the last power goes down. ``#^#`` becomes ``#^{n}``, and ``#^(X*#)`` becomes n times ``#^X`` with ``*`` between them. The last entry becomes x.

In a product, no part can be below the one after it. So ``#^#*##`` is fine, and ``##*#^#`` is an error.

>>> LargeNumber("E3#^#3") == LargeNumber("E3###3"), LargeNumber("E3##4#^#3") == LargeNumber("E3##4###4")
(True, True)

With level L for what is in front of n, such a number is between ``f_L(n - 2)`` and ``f_L(n + 2)``. A row of k # adds w^(k - 1) to L, and ``#^X``
adds w^X, with w in the place of each # in X.

Arrays with more dimensions
---------------------------

After the first row, ``(1)`` starts the next row, ``(2)`` the next plane, ``(3)`` the next space, and so on. So positions are ordinals: 0, 1, 2, ... in the
first row, w, w + 1, ... in the second one, and w^2 in the next plane. ``(k)`` goes on by w^k. ``(0, 1)`` is the same as ``(w)``, which comes after all
dimensions. These are the rules for ``{a, b, ...}``:

- If b is 1, the array is a. Entries that are 1 can go.
- Otherwise, take the first entry after b that isn't 1. It goes down by 1.
- If it isn't the first in its row, the one before it becomes the whole array with b - 1.
- All others before it in its prime block become a, and so does b. This block has b entries of each endless row, b rows of each endless plane, and
  so on. b is also in the place of w in the exponents, so a block below w^w has b dimensions.

>>> LargeNumber("{5, 5 (1) 2}") == beaf(5, 5, 5, 5, 5), beaf(10, 10, "(1)", 2) < beaf(10, 10, "(w)", 2)
(True, True)

.. note::

   Jonathan Bowers only described tetrational arrays, those with ``(w)`` or more, with examples. Other people read them in other ways,
   so what you find elsewhere can differ from these rules.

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

Levels can be any `Ordinal`, also epsilon_0 and larger ones from `veblen`. Linear arrays and extended Hyper-E both get about as far as w^w,
and arrays with more dimensions to w^(w^w). Cascading-E and tetrational arrays go on to epsilon_0.

From w^w on, two such numbers are compared with one rule: ``f_b(n)`` is at least ``f_a(n)`` if b leads to a, where each limit takes its step n. That
decides almost everything, but a few pairs still raise a ValueError, mostly if the numbers are 5 or less.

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
- Arrays stop before epsilon_0, where Bowers' notation has no agreed definition anymore. Levels of the fast-growing hierarchy
  stop below the small Veblen ordinal.
