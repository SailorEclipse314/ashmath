Integro-differential equations
==============================

.. currentmodule:: ashmath

Some things remember their past: how fast they change depends on all that was before. Their equations have both a derivative and an integral of the unknown function.
`solve_ide` solves them.

The equation
------------

``solve_ide(f, kernel, t0, start)`` solves y'(t) = f(t, y, z), where z is the integral of kernel(t, s)*y(s) from t0 to t. Here y' = 1 - z, and the kernel is 1:

>>> solve_ide(lambda t, y, z: 1 - z, 1, 0, 0)
<solution y(t) = sin(t)>

A memory that fades has a kernel like exp(-(t - s)):

>>> y = solve_ide(lambda t, y, z: -z, lambda t, s: exp(s - t), 0, 1)
>>> y
<solution y(t) = exp(-t/2)*(cos(t*sqrt(3)/2) + sqrt(3)*sin(t*sqrt(3)/2)/3)>
>>> y(2)
0.150574365145888

There is a formula if the equation is linear with constant numbers and the kernel depends only on t - s. Then ``rates`` says how the solution behaves in the long run. It
is made of exp(r*t) for these r, so this one dies out, with waves:

>>> [f"{r.real:.3f} {r.imag:.3f}" for r in y.rates]
['-0.500 -0.866', '-0.500 0.866']

Without a formula
-----------------

Otherwise you get numbers. This is Volterra's equation for a population that is poisoned by its own waste:

>>> y = solve_ide(lambda t, y, z: y*(1 - y - z), 1, 0, 0.1)
>>> [round(y(t), 6) for t in (1, 3, 10)]
[0.217656, 0.347874, 0.009207]

``residual`` puts the solution back into the equation. It must be about 0:

>>> abs(y.residual(3)) < 1e-11
True

If y isn't just multiplied with something in the integral, give a kernel with three inputs. It is then all that is integrated:

>>> y = solve_ide(lambda t, y, z: -y + z, lambda t, s, y: exp(-t*s)*y**2, 0, 1)
>>> round(y(1), 10)
0.5509284924

Higher derivatives and systems
------------------------------

As for `solve_ode`, f takes y, then y' and so on, and ``initial`` is a list. A spring with friction that remembers:

>>> y = solve_ide(lambda t, y, dy, z: -y - z, lambda t, s, y, dy: exp(s - t)*dy, 0, [1, 0])
>>> round(y(5), 10), [round(v, 6) for v in y.state(5)]
(0.241773918, [0.241774, -0.006748])

Several functions make a Vector, and several integrals a list of kernels:

>>> two = solve_ide(lambda t, x, y, u, v: Vector(-u, x - v), [lambda t, s, x, y: y, lambda t, s, x, y: exp(s - t)*x], 0, [1, 0])
>>> round(two(1)[0], 10)
0.8689340684

Fixed ends
----------

If the integral goes over a fixed interval, give it as ``on``. Then every place depends on every other one:

>>> y = solve_ide(lambda t, y, z: 1 - z, lambda t, s: t*s, 0, 0, on=(0, 1))
>>> round(y(1), 12)
0.851851851852

Here ``conditions`` can be used as for `solve_bvp`, and ``initial`` is a first guess:

>>> y = solve_ide(lambda t, y, dy, z: z - y, lambda t, s: exp(-abs(t - s)), 0, [0, 0], on=(0, 1),
...               conditions=lambda a, b: [a[0], b[0] - 1])
>>> round(y(0.5), 10)
0.5154986115

What to watch out for
---------------------

- Numbers without a formula have about 13 to 15 digits. The kernel must be smooth for s below t, so 1/sqrt(t - s) needs a formula. If that isn't found, there is an error.
- Each step goes over the whole past again, so long times get slow. If the kernel is a sum of functions of t times functions of s, the integrals can be new unknowns
  for `solve_ode`, which is much faster.
- A linear equation with fixed ends can have no solution or many. Then there is a ZeroDivisionError.

If the integral goes over a time of fixed length, such as from t - 1 to t, or back forever, use `solve_functional`. See
:doc:`functional differential equations <functional_differential_equations>`.

Equations with only an integral are on the page about :doc:`integral equations <integral_equations>`, and fractional derivatives, which are such integrals too, on the page
about :doc:`fractional calculus <fractional>`.
