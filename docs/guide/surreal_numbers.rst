Surreal numbers
===============

.. currentmodule:: ashmath

John Conway found a field that has all real numbers and all ordinals at once. So omega isn't the end: there are also omega - 1, omega/2,
its square root, and 1/omega, which is above 0 and below every fraction. A `Surreal` is one of these numbers.

>>> w = Surreal("w")
>>> w - 1 < w, w/2 < w - 1000, 0 < 1/w < Fraction(1, 10**100)
(True, True, True)
>>> (w + 1)**2, (w**2 - 1)/(w - 1), w**Fraction(1, 2) * w**Fraction(1, 2)
(Surreal('w^2 + 2*w + 1'), Surreal('w + 1'), Surreal('w'))

Here the order doesn't matter, so 1 + w is w + 1. For ordinals, ``+`` and ``*`` are the natural sum and product, not the usual ones
of `Ordinal`:

>>> 1 + omega, 1 + Surreal(omega), Surreal("e_0") - 1
(Ordinal('w'), Surreal('w + 1'), Surreal('e_0 - 1'))

Left and right sets
-------------------

Conway makes each number from two sets of earlier ones: ``{left | right}`` is the simplest number above all on the left and below all on
the right. You can write that as text, or use between:

>>> Surreal("{ | }"), Surreal("{0 | }"), Surreal("{0 | 1}"), Surreal("{1, 2 | 5/2}")
(Surreal('0'), Surreal('1'), Surreal('1/2'), Surreal('9/4'))
>>> Surreal.between(0, 1/w), Surreal.between(5, w), Surreal.between(w, [])
(Surreal('1/2*w^(-1)'), Surreal('6'), Surreal('w + 1'))

The sets here are finite. For endless ones, give their limit in another way: ``{0, 1, 2, ... | }`` is ``Surreal("w")``. options goes back, and
gives the earlier numbers that lead to one:

>>> Surreal("5/8").options()
([Surreal('0'), Surreal('1/2')], [Surreal('1'), Surreal('3/4')])

Signs and birthdays
-------------------

Start at 0. Each + goes up to the simplest number that is still possible, and each - goes down to it. That way leads to every surreal number, and
the number of steps is its birthday:

>>> Surreal("5/8").signs(), Surreal.from_signs("+-+-")
('+-+-', Surreal('5/8'))
>>> w.sign_expansion(), (w - 1).sign_expansion(), (1/w).sign_expansion()
([('+', Ordinal('w'))], [('+', Ordinal('w')), ('-', Ordinal('1'))], [('+', Ordinal('1')), ('-', Ordinal('w'))])
>>> [str(Surreal(x).birthday()) for x in ("5/8", "1/3", "w - 1", "w/2", "1/w", "w^(1/2)")]
['4', 'w', 'w + 1', 'w*2', 'w', 'w^2']

born_by gives all numbers up to a day. The :doc:`gallery <../gallery>` has a picture of them:

>>> [str(x) for x in Surreal.born_by(2)]
['-2', '-1', '-1/2', '0', '1/2', '1', '2']

Infinitely large and small
--------------------------

>>> x = Surreal("w/2 + 5/3 - 1/w")
>>> x.is_infinite(), (1/w).is_infinitesimal(), x.real_part(), x.floor()
(True, True, Fraction(5, 3), Surreal('1/2*w + 1'))

For a number that isn't infinite, real_part is the closest real number. So you can find a slope without a limit:

>>> h = 1/w
>>> (((3 + h)**2 - 9)/h).real_part()
Fraction(6, 1)

What to watch out for
---------------------

- Each number is a finite sum of ``w^y * r`` with fractions r, and y is such a number again. So there is no pi or sqrt(2), and no endless sum.
- A quotient that never ends raises a ValueError. divide gives its first terms:

  >>> Surreal(1).divide(w - 1, 4)
  Surreal('w^(-1) + w^(-2) + w^(-3) + w^(-4)')

- Only a single term can have a power that isn't whole, and its coefficient must stay a fraction.
- ``w^(1/3)`` has no sign expansion here, because the one of 1/3 itself never ends. ``w^(1/4)`` has one.
- Ordinals stop below the small Veblen ordinal, as in :doc:`ordinals`.
