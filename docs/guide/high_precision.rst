High-precision mathematics
==========================

.. currentmodule:: ashmath

With 16 digits you can work out a number. With 50 or 500 you can find out what it is. This page is about that, about sums to very many digits, and about digits that are
sure to be right. The page about :doc:`numbers <numbers>` shows how to set the precision.

What could this number be?
--------------------------

Here is an integral, worked out with 50 digits. `identify` finds a formula for it:

>>> x = integral(0, 1, lambda x: ln(1 + x)**2, precision=50)
>>> print(f"{x:.20f}")
0.18831730559662161167
>>> identify(gamma(Num(1)/3)*gamma(Num(2)/3))
'2*pi()/sqrt(3)'
>>> identify(polygamma(1, Num(1)/4))
'pi()**2 + 8*catalan_constant()'

It is a guess, but a good one: the formula must fit at least 8 digits more than it takes to write it down. The integral above needs three constants at once, which are more
than `identify` tries. If you have an idea which numbers could be in it, `integer_relation` takes any list:

>>> integer_relation([x, 1, ln(2), ln(2)**2])
[1, -2, 4, -2]

So x - 2 + 4 ln(2) - 2 ln(2)**2 = 0. The method is the PSLQ algorithm. When it finds nothing, that says something too: there is no relation with whole numbers up to this size.

>>> print(integer_relation([euler_gamma(), pi(), ln(2), 1], largest=10**8))
None

For the roots of a polynomial there is `find_polynomial`. It also takes complex numbers:

>>> find_polynomial(sqrt(2) + sqrt(5))
x**4 - 14*x**2 + 9
>>> find_polynomial(cos(2*pi()/9))
8*x**3 - 6*x + 1

Larger numbers and longer lists take more digits. For n numbers with d digits each, that is about n*d. Set ``Num.precision`` before you work the numbers out.

`lattice_reduction` is a relative of these. It finds short vectors in a lattice with the LLL algorithm:

>>> lattice_reduction([[1, 0, 1234], [0, 1, 5678]])
Matrix([[ 23, -5,   -8],
        [-83, 18, -218]])

Many digits, quickly
--------------------

If each term of a sum is the one before times a fraction p(k)/q(k), `split_sum` can put the terms together in such an order that there is only one long division. This is the sum of
1/k!, and one for pi:

>>> split_sum(1, lambda k: k)
Num('2.7182818284590452353602874713526624977572470937')
>>> split_sum(lambda k: k, lambda k: 2*k + 1, 2)
Num('3.1415926535897932384626433832795028841971693993751')

The constants zeta(3), `catalan_constant` and `euler_gamma` use this, so even 10000 digits take less than a second.

`bbp_digits` has digits of pi in base 16 from any place on, without those before:

>>> bbp_digits(100000, 10)
'35ea16c406'

Digits that are proven
----------------------

`proven_value` works a number out with intervals, and takes more digits until all that you want are sure. These two numbers are the same in their first
30 digits, which cancel:

>>> proven_value(lambda: exp(pi()*sqrt(163)) - 262537412640768744, 10)
Num('-7.499274028e-13')

`digits_lost` shows how many digits a formula loses with ordinary rounding. These two are the same function:

>>> x = Num("3e20")
>>> digits_lost(lambda x: sqrt(x + 1) - sqrt(x), x), digits_lost(lambda x: 1/(sqrt(x + 1) + sqrt(x)), x)
(20, 0)

More functions for intervals and proofs are on the page about :doc:`answers that are proven <proofs>`. `lambertw`, `erfinv`, `agm` and `nome` take an `Interval` too, and
constants such as `omega_constant` can be used in proofs:

>>> lambertw(Interval(1, 2))
Interval('0.56714329040978387299996866221035554975381578718651', '0.85260550201372549134647241469531746689845330015141')

What to watch out for
---------------------

- `identify`, `integer_relation` and `find_polynomial` need numbers that are right to all ``Num.precision`` digits. Integrals and solutions of differential equations give 15 digits unless
  you ask for more with ``precision=``.
- What they find isn't proven. Work the numbers out with twice as many digits and see if it still holds.
- `split_sum` needs whole numbers for p and q, and terms that get smaller at a steady pace. For others there is `nsum`.
- `proven_value` can't settle a number that is exactly 0 in a hidden way, such as ``sin(pi())``.
