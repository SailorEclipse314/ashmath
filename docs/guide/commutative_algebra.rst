Commutative algebra
===================

.. currentmodule:: ashmath

Equations in several variables describe points, curves and surfaces. Commutative algebra studies them through their ideal: all polynomials that follow from
them. The page about :doc:`abstract algebra <abstract_algebra>` shows how to make one, and what a Groebner basis is.

Taking a set of equations apart
-------------------------------

Where are ``x*z = y**2`` and ``x**3 = y*z`` both true? On a line, and on a curve:

>>> R = PolynomialRing(QQ, "x", "y", "z")
>>> x, y, z = R.variables
>>> I = R.ideal(x*z - y**2, x**3 - y*z)
>>> I.minimal_primes()
[(x, y), (x**3 - y*z, x**2*y - z**2, y**2 - x*z)]

Each of these ideals is a prime one, so its set is a single piece. The second is the curve (t^3, t^4, t^5): put it in and all three are 0.

Factoring is the case of one equation, and works with several variables too:

>>> (x**4 - y**2*z**2 + 2*y*z - 1).factor()
(1, [(x**2 + y*z - 1, 1), (x**2 - y*z + 1, 1)])

``primary_decomposition`` also tells how often a piece counts, and finds points inside of a curve that count more. The ideal is the intersection of all
parts:

>>> I = R.ideal(x**2, x*y)
>>> I.primary_decomposition(), I.associated_primes()
([(x), (x**2, y)], [(x), (x, y)])
>>> I.radical(), I.is_radical()
((x), False)

``I.saturation(J)`` leaves out what is on the set of J. ``is_prime``, ``is_maximal`` and ``is_primary`` answer yes or no.

How often, and where it isn't smooth
------------------------------------

The line y = 0 touches the circle around (0, 1) at one point, which counts twice. ``multiplicity`` counts at one point, and ``degree`` all together:

>>> I = R.ideal(x**2 + (y - 1)**2 - 1, y, z)
>>> I.multiplicity(0, 0, 0), I.degree()
(2, 2)

``singular_locus`` finds corners, crossings and tips:

>>> R.ideal(x**2*z - y**2).singular_locus().radical()
(x, y)

This surface, Whitney's umbrella, crosses itself along the line x = y = 0.

Relations between polynomials
-----------------------------

A syzygy is a relation between polynomials, with polynomials in front:

>>> syzygies(x*y, y*z, z*x).generators
[[z, 0, -y], [0, x, -y]]

So z*(x*y) - y*(z*x) = 0 and x*(y*z) - y*(z*x) = 0, and all others are made of these two. They are a `Submodule`, for which most of what ideals can do works too:

>>> M = Submodule(R, [x, y], [y, z])
>>> [x + y, y + z] in M
True
>>> M.annihilator()
(y**2 - x*z)

`algebraic_relations` also allows products. The sum, the product and the sum of the squares of two numbers belong together:

>>> algebraic_relations(x + y, x*y, x**2 + y**2, names="s p q")
(s**2 - 2*p - q)

Resolutions
-----------

The relations have relations too, and so on. Hilbert proved that this ends after as many steps as there are variables. For the points (s^3, s^2 t, s t^2, t^3):

>>> S = PolynomialRing(QQ, "a", "b", "c", "d")
>>> a, b, c, d = S.variables
>>> I = S.ideal(a*c - b**2, b*d - c**2, a*d - b*c)
>>> F = I.free_resolution()
>>> print(F.betti_table())
       0 1 2
total: 1 3 2
    0: 1 . .
    1: . 3 2
>>> F.matrices[1]
[[c, d], [a, b], [-b, -c]]

So there are 3 equations of degree 2, and 2 relations between them whose coefficients have degree 1.

Counting polynomials
--------------------

The Hilbert series counts, for each degree, how many polynomials are different on the set. For large degrees the count is a polynomial, which knows the
dimension of the set and its degree:

>>> H = I.hilbert_series()
>>> H, [H[k] for k in range(5)]
((1 + 2*t)/(1 - t)**2, [1, 4, 7, 10, 13])
>>> H.polynomial(), H.degree, H.arithmetic_genus()
(3*k + 1, 3, 0)

A curve of degree 4 in the plane has 3 holes if it is smooth:

>>> R.ideal(x**4 + y**4 + z**4).hilbert_series().arithmetic_genus()
3

Fractions
---------

`FractionField` has all fractions of polynomials, so you can calculate with letters:

>>> K = FractionField(PolynomialRing(QQ, "p", "q"))
>>> p, q = K.variables
>>> 1/(p - q) - 1/(p + q)
2*q/(p**2 - q**2)
>>> MatrixRing(K, 2)([[p, q], [1, p]]).inverse()
[[p/(p**2 - q), -q/(p**2 - q)], [-1/(p**2 - q), p/(p**2 - q)]]

In a `Localization` only some denominators are allowed. At a prime ideal, they are what isn't 0 on its set. Then you look only at what happens close to a
point:

>>> L = Localization(R, R.ideal(x, y, z))
>>> L(1) / (1 + x), L(x).is_unit(), L(1 + x).is_unit()
(1/(x + 1), False, True)

What to watch out for
---------------------

The numbers in front must come from a field, such as QQ, GF(p) or a `NumberField`. The pieces are those over that field: over QQ, ``x**2 - 2*y**2`` is a single one, though it is two lines with the
root of 2. Groebner bases can get very large, and a decomposition needs many of them. So a few variables and small degrees are fine, but large systems can take very long.
