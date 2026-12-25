Special functions
=================

.. currentmodule:: ashmath

These have as many digits as you like, and many of them take complex numbers.

Gamma and its relatives
-----------------------

`gamma` goes on where `factorial` stops: gamma(n + 1) is n!.

>>> gamma(6)
Num('120')
>>> print(round(gamma(Num("0.5"))**2 / pi(), 40))
1
>>> beta(2, 3)
Num('0.083333333333333333333333333333333333333333333333333')

Zeta
----

>>> zeta(2) * 6 / pi()**2
Num('1')
>>> zeta(-1)
Num('-0.083333333333333333333333333333333333333333333333333')
>>> find_zeta_zeros(30)
[Num('14.13472514'), Num('21.02203964'), Num('25.01085758')]

Those three numbers are the heights of the zeros on the line where the real part is 1/2:

>>> print(round(abs(zeta(Num("0.5") + find_zeta_zeros(15, precision=40)[0] * I)), 30))
0

Errors, Bessel and Airy
-----------------------

`erf` says how much of a normal distribution is close to its middle:

>>> print(round(erf(1 / sqrt(2)), 10))
0.6826894921

`besselj` describes, among other things, how a drum moves. Its first zero gives the lowest tone:

>>> find_root(lambda x: besselj(0, x), (2, 3))
Num('2.404825557695772768621631879326454643124244909146')

Elliptic integrals
------------------

How long does a pendulum of 1 meter take if you let it go at 90 degrees? The simple formula
``2*pi*sqrt(L/g)`` is only right for small swings.

>>> L, g = 1, Num("9.81")
>>> print(round(4 * sqrt(L/g) * ellipk(sin(pi()/4)**2), 6))
2.367842
>>> print(round(2 * pi() * sqrt(L/g), 6))
2.006067

Polynomials
-----------

`legendre`, `hermite`, `laguerre` and the Chebyshev polynomials give values:

>>> legendre(2, Num("0.5"))
Num('-0.125')
>>> print(round(chebyt(5, cos(1)) / cos(5), 40))
1

q-series
--------

q-Pochhammer symbols, basic hypergeometric series and the expansions of modular forms have
:doc:`their own page <q_series>`.

Formulas know these functions
-----------------------------

>>> derivative(erf)
lambda x: 2*exp(-x**2)/sqrt(pi())
>>> antiderivative(lambda x: sin(x) / x)
lambda x: si(x)
