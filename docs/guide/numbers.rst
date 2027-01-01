Numbers
=======

.. currentmodule:: ashmath

Exact input
-----------

Python rounds a decimal like 0.1 before ashmath sees it. ashmath takes the short number you typed,
but it can't bring back digits that Python has already dropped. So put long decimals in quotes, and
make fractions from whole numbers:

>>> Num("0.12345678901234567890123")
0.12345678901234567890123
>>> Num(1) / 7
0.14285714285714285714285714285714285714285714285714

A `Fraction` stays exact, and turns into digits when it meets a `Num`:

>>> Fraction(1, 3) + Fraction(1, 6)
Fraction(1, 2)
>>> Fraction(1, 7) * Num(1)
0.14285714285714285714285714285714285714285714285714

``1 / 7`` without `Num` is an ordinary Python division, with only about 16 right digits:

>>> Num(1 / 7)
0.14285714285714285

How many digits
---------------

``Num.precision`` is the number of significant digits for everything. It is 50 unless you change
it. Many functions also take ``precision=`` for just one answer.

>>> Num.precision = 20
>>> sqrt(2)
1.4142135623730950488
>>> Num.precision = 50
>>> integral(0, 1, lambda x: exp(-x**2), precision=30)
0.746824132812427025399467436132

If you need speed more than digits, `use_floats` makes the functions give ordinary floats. :doc:`parallel_computing` shows how.

Integrals and differential equations give 15 digits if you don't ask for more, because each
extra digit takes time.

Subtracting two numbers that are almost equal loses digits, as with any decimals. The cure is
more precision:

>>> x = Num("1e-30")
>>> (1 - cos(x)) / x**2
0
>>> Num.precision = 100
>>> print(round((1 - cos(x)) / x**2, 30))
0.5
>>> Num.precision = 50

Complex numbers
---------------

`I` is the square root of -1. All functions take complex numbers where that makes sense, and the
square root or logarithm of a negative number is complex:

>>> z = 3 + 4*I
>>> abs(z), conjugate(z), real(z)
(5, 3 - 4i, 3)
>>> ln(-1)
3.1415926535897932384626433832795028841971693993751i
>>> z**2
-7 + 24i

Numbers with an error
---------------------

An `Interval` is every number between two ends. What you calculate with it always holds the true
answer, so it is right for measurements:

>>> length, width = Interval("2.9", "3.1"), Interval("4.9", "5.1")
>>> length * width
Interval('14.21', '15.81')

:doc:`proofs` shows how the same idea proves things.

Constants
---------

Mathematical constants are functions, so that they follow the precision:

>>> pi()
3.1415926535897932384626433832795028841971693993751
>>> golden_ratio()
1.6180339887498948482045868343656381177203091798058

If you have a number and want to know what it is, see :doc:`high-precision mathematics <high_precision>`.

Physical constants have a unit, and know how well they have been measured:

>>> speed_of_light()
Quantity('299792458 m/s')
>>> electron_mass
<electron_mass: 9.1093837139e-31 +- 2.8e-40 kg>
>>> speed_of_light.value                           # the plain number
299792458

You can calculate with them and convert them, like every `Quantity`. See :doc:`Physics <physics>`:

>>> astronomical_unit.to("km")
Quantity('149597870.7 km')
