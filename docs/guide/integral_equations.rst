Integral equations and Green's functions
========================================

.. currentmodule:: ashmath

In an integral equation the function you look for stands inside an integral. Green's functions turn differential equations into such
integrals.

Fixed limits
------------

`solve_fredholm` solves f(s) = g(s) + z * (the integral of kernel(s, t)*f(t) from 0 to 1). If the kernel is a sum of functions of s times
functions of t, there is a formula:

>>> solve_fredholm(lambda s, t: s*t, lambda s: s)
<solution f(s) = 1.5*s>
>>> solve_fredholm(lambda s, t: cos(s - t), sin, z=1/pi(), on=(0, pi()))
<solution f(s) = 2*sin(s)>

Otherwise you get numbers. ``residual`` puts them back into the equation:

>>> f = solve_fredholm(lambda s, t: exp(-abs(s - t)), 1, z=0.5)
>>> round(f(0.5), 12), abs(f.residual(0.3)) < 1e-12
(Num('1.625'), True)

A kernel with three variables makes an equation that isn't linear. This one has two solutions, s and 3*s, and ``start`` chooses one:

>>> K = lambda s, t, f: s*t*f**2
>>> round(solve_fredholm(K, lambda s: 3*s/4)(1), 10)
Num('1')
>>> round(solve_fredholm(K, lambda s: 3*s/4, start=lambda s: 4*s)(1), 10)
Num('3')

For some z the equation has no solution, or many:

>>> solve_fredholm(lambda s, t: 1, lambda s: s - 0.5)
<solution f(s) = s - 1/2 + c*(1) for any c>

With ``kind=1`` f only stands inside the integral. Then a tiny error in g can change f a lot, so set ``noise`` to how exact g is.

Limits that move
----------------

`solve_volterra` is for integrals from the start to s. If the kernel depends only on s - t, the Laplace transform gives formulas:

>>> solve_volterra(lambda s, t: t - s, lambda s: s)
<solution f(s) = sin(s)>
>>> solve_volterra(lambda s, t: 1/sqrt(s - t), 1, z=-1)
<solution f(s) = exp(pi()*s)*erfc(sqrt(pi())*sqrt(s))>
>>> solve_volterra(lambda s, t: cos(s - t), sin, kind=1)
<solution f(s) = 1>

Others are solved step by step, also when they aren't linear:

>>> f = solve_volterra(lambda s, t, f: 1 + f**2, 0)
>>> round(f(1) - tan(1), 12)
Num('0')

`solve_abel` is for the kernel ``1/(s - t)**alpha``, which comes up for balls that roll down a curve:

>>> solve_abel(lambda s: s)
<solution f(s) = 2*sqrt(s)/pi()>

`resolvent_kernel` solves an equation for all g at once, and `iterated_kernel` gives the terms of its series:

>>> resolvent_kernel(lambda s, t: 1, volterra=True)
lambda s, t: exp(s - t)
>>> iterated_kernel(lambda s, t: 1, 3, volterra=True)
lambda s, t: (s - t)**2/2

Green's functions with formulas
-------------------------------

G(x, s) is the solution for a spike at s. With it, the solution for any f is the integral of G(x, s)*f(s). `green_function` takes the
equation as a polynomial in D, here for a string that is held at both ends:

>>> G = green_function(lambda D: -D**2)
>>> G
<Green's function of x and s: x*(1 - s) for x < s, (1 - x)*s for x > s>
>>> G.solve(1)(0.5)                                  # pushed everywhere
Num('0.125')

The conditions at the ends have names, or are functions of D. An end can be infinite:

>>> green_function(lambda D: D**4, left="clamped", right="free")
<Green's function of x and s: x**2*s/2 - x**3/6 for x < s, x*s**2/2 - s**3/6 for x > s>
>>> green_function(lambda D: -D**2, left=lambda D: 1 - 2*D)
<Green's function of x and s: (x + 2)*(1 - s)/3 for x < s, (1 - x)*(s + 2)/3 for x > s>
>>> green_function(lambda D: 1 - D**2, on=(-inf, inf))
<Green's function of x and s: exp(x - s)/2 for x < s, exp(s - x)/2 for x > s>

If there are functions in front of the derivatives, use ``green_function`` of a `SturmLiouvilleOperator`.

Mirror images
-------------

A wall that keeps a potential at 0 acts like a source of the opposite sign behind it. `method_of_images` works that out for walls along the
axes, wedges, discs and balls. Here is a charge over a plate:

>>> G = method_of_images("laplace", [None, (0, None)])
>>> G.images((0, 1))
[((Num('0'), Num('1')), Num('1')), ((Num('0'), Num('-1')), Num('-1'))]
>>> G.formula((0, 1))
lambda x, y: ln((x**2 + (y + 1)**2)/(x**2 + (y - 1)**2))/(4*pi())

Between two walls there are infinitely many images. Here is heat in a rod with cold ends and in one that is wrapped up, after the times
0.01 and 1:

>>> cold = method_of_images("heat", (0, 1))
>>> wrapped = method_of_images("heat", (0, 1), "neumann")
>>> [round(G(0.5, 0.5, t), 6) for G in (cold, wrapped) for t in (0.01, 1)]
[Num('2.820948'), Num('0.000103'), Num('2.820948'), Num('1')]

A table
-------

`known_green_functions` is a table of 30 Green's functions, and `known_green_function` finds one by its name:

>>> known_green_function("yukawa space")
<yukawa space: -(the Laplacian of u) + k**2*u = f for space, bounded: G = exp(-k*r)/(4*pi()*r), r = |x - s|>
>>> known_green_function("heat line")(0, 0, 1) == round(1/sqrt(4*pi()), 15)
True
>>> [G.name for G in known_green_functions("wave")]
['wave line', 'wave plane']

What to watch out for
---------------------

- Books use different signs. Here the operator that you give turns G into the spike: ``-D**2`` for a string, and minus the Laplacian for
  "laplace".
- Numbers without a formula have about 13 to 15 digits, and need kernels that are smooth, except where s = t.
- `solve_volterra` can't do kernels that blow up at s = t, unless they depend only on s - t.
- If the equation also has a derivative of the unknown function, use `solve_ide`. See :doc:`integro-differential equations <integro_differential_equations>`.
