Approximation theory
====================

.. currentmodule:: ashmath

How does a calculator know the sine? It has a polynomial that is close enough. This page shows how to find such simple functions, and how to be sure how
close they are.

The best polynomial
-------------------

`best_polynomial` makes the largest error on an interval as small as possible:

>>> best = best_polynomial(sin, 5, 0, pi()/2)
>>> best
<best polynomial of degree 5 on [0, 1.5708], error 0.00000706852>
>>> [f"{c:.6}" for c in best.numerator.coefficients]
['0.00000706852', '0.99969', '0.00219372', '-0.172239', '0.00609738', '0.00572172']

Chebyshev found out how to recognize it: the error reaches its largest size again and again, with changing signs, at two more places than the degree:

>>> [f"{(sin(x) - best(x))*10**6:.4}" for x in best.points]
['-7.069', '7.069', '-7.069', '7.069', '-7.069', '7.069', '-7.069']

A Taylor polynomial is good near one point only. On the whole interval it is much worse:

>>> f"{abs(sin(pi()/2) - taylor(sin)(pi()/2)):.3}"
'0.00452'

The error of the best one can be proven, for its real coefficients:

>>> best.proven_error()
Interval('0.0000070685', '0.0000070686')

With ``weight=lambda x: 1/f(x)`` the relative error is made small instead.

Fractions are often better
--------------------------

`best_rational` allows a polynomial below the line too. For functions with a corner the difference is huge:

>>> best_polynomial(abs, 8)
<best polynomial of degree 8 on [-1, 1], error 0.0346897>
>>> best_rational(abs, 4, 4)
<best fraction of degrees 4/4 on [-1, 1], error 0.00850148>

You don't have to know the degrees. `rational_approximation` goes on until the digits are right. It also finds the poles of the function, even outside the
interval:

>>> r = rational_approximation(tan, -1, 1)
>>> r
<rational approximation of degree 7, error 1.95e-15>
>>> [f"{p:.8}" for p in r.poles() if abs(p) < 2]
['-1.5707963', '1.5707963']

A series to calculate with
--------------------------

A `ChebyshevSeries` stands for a smooth function on an interval. Once you have it, sums, products, derivatives, integrals and roots are quick:

>>> s = ChebyshevSeries(lambda x: exp(-x)*sin(x**2), 1, 4)
>>> s
<Chebyshev series of degree 82 on [1, 4]>
>>> [f"{x:.10}" for x in s.roots()]
['1.772453851', '2.506628275', '3.069980124', '3.544907702', '3.963327298']
>>> f"{s.integral():.20}"
'0.12182979933216743037'
>>> s.maximum().x
Num('1.0636607907478406611263789504422078488812508641803')

The terms get small very fast for smooth functions, so it has nearly all digits. What is cut off, `.tail` adds up:

>>> f"{s.tail(20):.2}"
'0.00000012'

Small on average
----------------

`least_squares_approximation` makes the integral of the squared error as small as possible. It takes a degree, or a list of functions to add up:

>>> least_squares_approximation(lambda x: x**3, 1, 0, 1).polynomial
(9*x - 2)/10
>>> least_squares_approximation(exp, [cos, sin], 0, 1)
<least squares approximation with 2 functions on [0, 1], error 0.128498>

Pieces
------

One polynomial for a long curve isn't a good idea. A `BSpline` has a piece for each stretch, joined smoothly. `BSpline.fit` finds one through many points, and with
points instead of numbers it is a curve, as in drawing programs:

>>> curve = BSpline.bezier([(0, 0), (1, 2), (3, 2), (4, 0)])
>>> curve("0.5"), curve.derivative()(0)
(Vector(2, 1.5), Vector(3, 6))

`hermite_interpolate` gives a polynomial with the values and slopes that you want:

>>> hermite_interpolate([0, 1], [[0, 0], [1, 0]])
-2*x**3 + 3*x**2

Where to look, and how far off
------------------------------

If you put a polynomial through values at equal steps, it swings wildly near the ends. At Chebyshev's places it doesn't. The Lebesgue constant measures this: it
says how much an error in the values can grow.

>>> f"{lebesgue_constant(interpolation_points(20)):.4}"
'2.448'
>>> f"{lebesgue_constant(interpolation_points(20, kind='even')):.5}"
'5889.6'

Three kinds of bounds say how close things must be, without a look at the approximation:

>>> interpolation_error_bound(exp, interpolation_points(6, 0, 1), 0, 1)
Num('0.0000018435')
>>> f"{jackson_bound(abs, 10):.4}"
'0.2856'
>>> modulus_of_continuity(sqrt, "0.01", 0, 4)
Num('0.1')

The first is proven, and is for a polynomial through values of a smooth function. Jackson's is for the best polynomial, also if the function has corners. The last
is how much the function itself changes over a small distance.

What to watch out for
---------------------

- All of these are for one interval. Outside of it, an approximation can be far away.
- `best_rational` can fail for high degrees or odd intervals. `rational_approximation` hardly ever does, and has about twice the error of the best one.
- `rational_approximation` now and then has a pole inside the interval that doesn't belong there. Look at ``.poles()``.
- A `ChebyshevSeries` needs a smooth function. For one with a corner give a fixed ``degree``, or cut the interval at the corner.
- If you have points instead of a function, see `polyfit`, `spline` and `interpolate`.
