Asymptotic analysis and perturbation methods
============================================

.. currentmodule:: ashmath

What does a function do for very large x, or close to a point where it blows up? And what does a tiny extra term change in an equation?
In both cases a few terms of a series often say more than many digits.

Series for large x
------------------

`asymptotic_series` works for formulas and for many special functions:

>>> asymptotic_series(lambda x: sqrt(x**2 + x), terms=4)
x + 1/2 - 1/(8*x) + 1/(16*x**2) + O(1/x**3)
>>> asymptotic_series(lambda x: gamma(x + 1), terms=3)
sqrt(2*pi())*exp(x*ln(x) - x)*sqrt(x)*(1 + 1/(12*x) + 1/(288*x**2) + O(1/x**3))
>>> s = asymptotic_series(erfc, terms=3)
>>> s
exp(-x**2)/(sqrt(pi())*x)*(1 - 1/(2*x**2) + 3/(4*x**4) + O(1/x**6))

With ``at=`` it goes to another point, and ``side=-1`` comes from the left:

>>> asymptotic_series(lambda x: x**x, at=0, terms=3)
1 + x*ln(x) + x**2*ln(x)**2/2 + O(x**3*ln(x)**3)
>>> asymptotic_series(acos, at=1, side=-1, terms=2)
sqrt(2)*sqrt(1 - x) + sqrt(2)*(1 - x)**(3/2)/12 + O((1 - x)**(5/2))

You can call a series, calculate with it, and differentiate it. Many of them never settle: more terms make them better only up to a
point. ``best`` stops there, and also says how large the error is about:

>>> round(s(10)/erfc(10), 5)
Num('1')
>>> value, error = s.best(5)
>>> abs(value - erfc(5)) < error
True

`compare_growth` tells which of two functions wins in the end:

>>> compare_growth(lambda x: x**100, exp)
'smaller'
>>> compare_growth(loggamma, lambda x: x*ln(x))
'equal'

Integrals and sums with a large number
--------------------------------------

For large x, the integral of ``exp(x*f(t))`` only depends on what happens close to where f is highest. `laplace_method` uses that. Here it
finds Stirling's formula for ``gamma(x + 1)/x**(x + 1)``:

>>> laplace_method(lambda t: ln(t) - t, lower=0, terms=2)
sqrt(2*pi())*exp(-x)/sqrt(x)*(1 + 1/(12*x) + O(1/x**2))

`stationary_phase` is for ``exp(i*x*f(t))``, where quick waves cancel each other except at places where f is flat, and at the ends. This
is pi times the Bessel function J0:

>>> s = stationary_phase(sin, lower=0, upper=pi(), terms=2)
>>> abs(s.real(100) - pi()*besselj(0, 100)) < 0.001
True

`saddle_points` and `saddle_point_method` do the same for ways through the complex plane:

>>> saddle_points(lambda z: z**3/3 - z)
[Num('-1'), Num('1')]
>>> saddle_point_method(lambda z: z**3/3 - z, 1, terms=2, direction=I) / (2*pi()*I)
exp(-2*x/3)/(2*sqrt(pi())*sqrt(x))*(1 - 5/(48*x) + O(1/x**2))

That is Airy's function, up to a power of x. `asymptotic_sum` finds what a sum up to n is for large n, together with its constant:

>>> asymptotic_sum(lambda k: 1/k, terms=4)
ln(n) + euler_gamma() + 1/(2*n) - 1/(12*n**2) + O(1/n**4)

Equations with a small number
-----------------------------

`perturbed_roots` gives each root as a series in eps, also with fractions as powers, and those that run away to infinity:

>>> for root in perturbed_roots(lambda x, eps: eps*x**2 + x - 1, terms=3):
...     print(root)
-1/eps - 1 + eps + O(eps**2)
1 - eps + 2*eps**2 + O(eps**3)

`perturbed_ode` does it for differential equations:

>>> perturbed_ode(lambda t, y, eps: -y + eps*y**2, 0, 1, order=1)
exp(-t) + eps*(exp(-t) - exp(-2*t)) + O(eps**2)

For vibrations such a series goes wrong after a while, because the frequency changes. `lindstedt_series` finds the frequency along with
the solution. This is for ``x'' + x + eps*x**3 = 0`` with the amplitude a:

>>> lindstedt_series(lambda x: x**3, order=2).frequency
lambda a, eps: 1 + 3*a**2*eps/8 - 21*a**4*eps**2/256

`multiple_scales` is for ``x'' + x + eps*f(x, x') = 0`` with friction or a drive. It says how the amplitude changes slowly. Van der Pol's
equation always ends up with the amplitude 2:

>>> v = multiple_scales(lambda x, dx: (x**2 - 1)*dx)
>>> v
<vibration that changes slowly: a' = eps*(a/2 - a**3/8), phase' = 0>
>>> v.limit_cycles()                                 # (amplitude, is it stable?)
[(Num('2'), True)]

Boundary layers
---------------

If the small number stands at the highest derivative, the solution can change quickly in a thin layer. `boundary_layer_solution` finds the
smooth part and the layer, and puts them together:

>>> s = boundary_layer_solution(1, 1, 0, left=0, right=1, eps=0.01)
>>> s
<solution with a layer at the left, 0.01 wide>
>>> round(s(0.5), 4), round(s.outer(0), 4), s(0)
(Num('1.657'), Num('2.7455'), Num('0'))

Waves in a slowly changing world
--------------------------------

`wkb` solves ``eps**2*y'' = Q(x)*y``. Where Q is below 0 the solutions swing, and elsewhere they grow or die out. At a place where Q is 0 the
simple formula blows up, but ``uniform`` doesn't:

>>> s = wkb(lambda x: x)
>>> abs(s.uniform(0)[0] - airyai(0)) < 1e-14
True

In quantum physics this gives energy levels, here those of an oscillator, and how likely a particle gets through a barrier:

>>> bohr_sommerfeld(lambda x: x**2/2, 3)
Num('3.5')
>>> tunneling_probability(lambda x: 5 - x**2/2, 3, (-5, 5))
Num('0.0000034873301946947')

What to watch out for
---------------------

- `asymptotic_series` needs a formula, and a leading term with powers, logarithms and exponentials. ``exp(sin(x))`` has none.
- A series in a small number says nothing about a large one. Compare the last terms, or solve the equation with `solve_ode`.
- `boundary_layer_solution` is for linear equations whose layers are at the ends.
- `borel_sum` can give the whole function back from a series whose terms grow like n!. See :doc:`sums of divergent series <summability_theory>`.
