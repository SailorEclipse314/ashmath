Calculus
========

.. currentmodule:: ashmath

You write a function as a ``lambda`` or a ``def``, with the functions of ashmath inside it. ashmath
calls it with symbols to find its formula. That is why answers can be formulas too.

Derivatives
-----------

>>> f = lambda x: x**3 * exp(-x)
>>> derivative(f)
lambda x: exp(-x)*(3*x**2 - x**3)
>>> derivative(f, 2)(1)
0.36787944117144232159552377016146086744581113103177

With more variables, say which one you mean:

>>> g = lambda x, y: x**2 * y + sin(y)
>>> partial(g, "y")
lambda x, y: x**2 + cos(y)
>>> gradient(g)
lambda x, y: Vector(2*x*y, x**2 + cos(y))
>>> hessian(g)(1, 0)
Matrix([[0, 2],
        [2, 0]])

Integrals
---------

`integral` with limits gives a number, and without them a formula:

>>> integral(0, 1, lambda x: x * exp(x))
1
>>> integral(lambda x: x * exp(x))
lambda x: exp(x)*(x - 1)

Infinite limits work, and so do several variables. Here the inner limit depends on x:

>>> integral(0, inf, lambda x: x**2 * exp(-x))
2
>>> integral([0, 0], [1, lambda x: x], lambda x, y: x + y, n=2)
0.5

Limits and functions can have units, and derivatives can too. See :doc:`Physics <physics>`.

Limits, sums and series
-----------------------

>>> limit(lambda x: (1 - cos(x)) / x**2, 0)
0.5
>>> nsum(lambda n: 1 / n**2, 1, inf)
1.6449340668482264364724151666460251892189499012068
>>> taylor(cos, 0, 6)
lambda x: 1 - x**2/2 + x**4/24 - x**6/720

`power_series` has exact fractions, as many as you ask for:

>>> s = power_series(tan)
>>> s
x + x**3/3 + 2*x**5/15 + 17*x**7/315 + 62*x**9/2835 + 1382*x**11/155925 + ...
>>> s[15]
929569/638512875

For a series that doesn't converge, such as 1 - 2 + 3 - 4 + ..., see :doc:`sums of divergent series <summability_theory>`.

Exact sums and differences
--------------------------

`nsum` gives a number. `exact_sum` gives a formula in n, for the sum up to n:

>>> exact_sum(lambda k: k**2)
lambda n: n*(n + 1)*(2*n + 1)/6
>>> exact_sum(lambda k: k * 2**k)
lambda n: (n - 1)*2**(n + 1) + 2
>>> exact_sum(lambda k: 1 / (4*k**2 - 1))
lambda n: n/(2*n + 1)

With an end it gives the sum. It uses the formula, so the number of terms doesn't matter:

>>> exact_sum(lambda k: k, 1, 10**12)
500000000000500000000000

Sums and differences work like integrals and derivatives, but with whole steps. `difference` is
``f(x + 1) - f(x)``, and `antidifference` goes back:

>>> difference(lambda x: x**3)
lambda x: 3*x**2 + 3*x + 1
>>> F = antidifference(lambda k: k**3)
>>> F
lambda k: k**2*(k - 1)**2/4
>>> F(11) - F(1)                   # 1 + 8 + 27 + ... + 1000
3025

`falling_factorial` takes the place of powers, because its difference follows the same rule as
the derivative of ``x**n``. `falling_powers` writes a polynomial with them:

>>> difference(lambda x: falling_factorial(x, 3))
lambda x: 3*x*(x - 1)
>>> falling_powers(lambda x: x**3)    # x**3 = x + 3*x*(x - 1) + x*(x - 1)*(x - 2)
[0, 1, 3, 1]

When you only have values of a function, `difference_weights` turns them into a derivative. Here
is the second derivative from three values, at -1, 0 and 1:

>>> difference_weights([-1, 0, 1], 2)
[1, -2, 1]

Factorials come out as gamma, where ``gamma(n + 1)`` is n!. Many sums have no formula, such as that of
``1/k**2``. Then you get a ``ValueError``, and `nsum` still gives the value.

:doc:`umbral` goes further, with other polynomials in place of the falling factorials.

Equations
---------

`find_root` starts from a guess, or takes two places with a root in between:

>>> find_root(lambda x: cos(x) - x, 1)
0.73908513321516064165531208767387340401341175890076
>>> find_root(lambda x: x**3 - 2, (1, 2))
1.2599210498948731647672106072782283505702514647015

It finds one root. For a polynomial, `polyroots` finds them all:

>>> polyroots([1, -6, 11, -6])
[1, 2, 3]

Several equations go in a list:

>>> find_root(lambda x, y: [x**2 + y**2 - 25, x - y - 1], [3, 3])
Vector(4, 3)

Smallest and largest
--------------------

>>> minimize(lambda x: x**2 - 4*x, 1)
Extremum(x=2, value=-4)

Which point on the circle around 0 with radius 5 has the largest 3x + 4y? The condition is
something that has to be 0:

>>> maximize(lambda x, y: 3*x + 4*y, [1, 1], zero=lambda x, y: x**2 + y**2 - 25)
Extremum(x=Vector(3, 4), value=25)

`find_root` and `minimize` can miss a better answer that is far from where you start. The
functions in :doc:`proofs` look everywhere. The page about :doc:`optimization theory <optimization_theory>` has linear programs, whole numbers, and
ways to see if a point really is a minimum.

The answers of `find_root`, `minimize`, `integral` and `nsum` can depend on a number in their equation. `derivative` works through them. This is how the root of x**3 + a*x = 2
moves with a:

>>> derivative(lambda a: find_root(lambda x: x**3 + a*x - 2, 1))(1)
-0.25

For functions of very many variables there is :doc:`automatic differentiation <automatic_differentiation>`.

In the complex plane
--------------------

An integral along a path, here around the point 0:

>>> contour_integral(lambda z: exp(z) / z, circle(0, 1))
6.28318530717959i

By the residue theorem that is ``2*pi*i`` times the value of ``exp`` at 0.

For large x, and for integrals with a large number in them, see :doc:`asymptotic_analysis`.
For polynomials that are close to a function on a whole interval, see :doc:`approximation theory <approximation_theory>`.
Integrals over many variables are easiest with :doc:`Monte Carlo methods <monte_carlo>`.

Functions you don't know yet
----------------------------

An `UnknownFunction` is a name for any function. It shows you a rule:

>>> u, v = UnknownFunction("u"), UnknownFunction("v")
>>> derivative(lambda x: u(x) * v(x))
lambda x: derivative(u)(x)*v(x) + u(x)*derivative(v)(x)
