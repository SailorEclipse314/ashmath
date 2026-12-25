q-series
========

.. currentmodule:: ashmath

A q-series is a series in q made of factors such as 1 - q, 1 - q\ :sup:`2` and 1 - q\ :sup:`3`. They
count partitions, they are the expansions of modular forms, and they are full of sums that are equal to
products. ashmath works them out exactly, and helps to find such identities.

Series and numbers
------------------

`q_pochhammer` is what everything is made of. (a; q)\ :sub:`n` is the product
(1 - a)(1 - aq)(1 - aq\ :sup:`2`)... with n factors, or with infinitely many if you leave n out. For numbers it
gives a number:

>>> q_pochhammer(0.5, 0.5)
Num('0.28878809508660242127889972192923078008891190484069')

For the series q it gives a series, with exact coefficients and no last term:

>>> q = q_series()
>>> q_pochhammer(q, q)
1 - q - q**2 + q**5 + q**7 - q**12 + ...
>>> s = 1/q_pochhammer(q, q)
>>> s
1 + q + 2*q**2 + 3*q**3 + 5*q**4 + 7*q**5 + ...
>>> s[1000] == partition(1000)
True

The other functions here also take both. A series that you put in has to be a number times a power of q,
such as ``-q**2`` or ``q/3``. What comes out is a :py:obj:`PowerSeries`, so you can calculate with it.

Sums and products
-----------------

`q_sum` adds up any terms whose lowest powers go up. This is a sum of Rogers and Ramanujan:

>>> s = q_sum(lambda n: q**(n**2)/q_pochhammer(q, q, n))
>>> s
1 + q + q**2 + q**3 + 2*q**4 + 2*q**5 + ...

`QProduct` turns a series into a product, and looks for a pattern in it. That finds their identity:

>>> P = QProduct(s)
>>> P
1/(q_pochhammer(q, q**5)*q_pochhammer(q**4, q**5))

The pattern was found from 200 factors. More coefficients make it more certain, though they never prove it:

>>> P.series().agrees(s, 1000)
True

If there is no pattern, you still see the powers. The mock theta functions of Ramanujan are such a case:

>>> f = q_sum(lambda n: q**(n**2)/q_pochhammer(-q, q, n)**2)
>>> QProduct(f)
<(1 - q)**-1*(1 - q**2)**3*(1 - q**3)**-5*(1 - q**4)**9*(1 - q**5)**-21*..., without a pattern>

q-binomials
-----------

`q_number`, `q_factorial`, `q_binomial` and `q_multinomial` become the usual ones for q = 1. Without a q
they are polynomials:

>>> q_binomial(4, 2)
q**4 + q**3 + 2*q**2 + q + 1

Over the field with q elements, that is the number of planes through 0 in a space of 4 dimensions:

>>> q_binomial(4, 2, 1), q_binomial(4, 2, 2), q_binomial(4, 2, 3)
(6, 35, 130)

`q_gamma` is for values between whole numbers.

Basic hypergeometric series
---------------------------

`q_hyper` is for q what `hyper` is without it. Heine found the sum of this one:

>>> a, b, c, h = Num("0.3"), Num("0.4"), Num("0.05"), Num("0.5")
>>> left = q_hyper([a, b], [c], h, c/(a*b))
>>> right = q_pochhammer(c/a, h)*q_pochhammer(c/b, h)/(q_pochhammer(c, h)*q_pochhammer(c/(a*b), h))
>>> print(round(left - right, 45))
0

Modular forms
-------------

`eta_quotient` multiplies powers of Dedekind's eta function, `ramanujan_theta` is a general theta
function, and `eisenstein_series` and `lambert_series` are sums over divisors:

>>> eta_quotient({1: 24})
q - 24*q**2 + 252*q**3 - 1472*q**4 + 4830*q**5 - 6048*q**6 + ...
>>> eisenstein_series(4)
1 + 240*q + 2160*q**2 + 6720*q**3 + 17520*q**4 + 30240*q**5 + ...

`find_series_relations` looks for polynomials in series that are 0. Here it writes the first one with
Eisenstein series:

>>> E4, E6, D = eisenstein_series(4), eisenstein_series(6), eta_quotient({1: 24})
>>> find_series_relations([E4, E6, D], degree=3, names=["E4", "E6", "D"])
[E4**3 - E6**2 - 1728*D]

For values at one point tau there are `dedekind_eta`, `eisenstein` and `jtheta`, on the page
about :doc:`special functions <special_functions>`.

Congruences
-----------

Ramanujan saw that p(5n + 4) is always a multiple of 5. `find_congruences` looks for such patterns. In each
answer (m, r, d), the coefficients of ``q**(m*n + r)`` are multiples of d:

>>> find_congruences(partition_series())
[(5, 4, 5), (7, 5, 7), (11, 6, 11)]

``sift`` takes those coefficients out. For the first one, Ramanujan had a product:

>>> QProduct(partition_series().sift(5, 4))
5*q_pochhammer(q**5, q**5)**5/q_pochhammer(q, q)**6

What it can't do
----------------

* A series has only q as its variable. In (z; q)\ :sub:`n`, z can be a number or a number times a power of q, but
  not a second variable.
* The powers of q are whole numbers. For q\ :sup:`1/2`, use ``q**2`` as the base and q in its place.
* What `QProduct`, `find_series_relations` and `find_congruences` find holds for all the coefficients
  they looked at. It is not a proof.

The :doc:`gallery <../gallery>` has a picture of Euler's product for complex q.
