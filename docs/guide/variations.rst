Calculus of variations
======================

.. currentmodule:: ashmath

Here the unknown is a whole function, and you want the one that makes an integral smallest.

The equation
------------

Write what is under the integral with an `UnknownFunction`. For a mass m on a spring that is the
kinetic energy minus the potential energy:

>>> q = UnknownFunction("q", "t")
>>> L = lambda t, m, k: m*derivative(q)(t)**2/2 - k*q(t)**2/2
>>> euler_lagrange(L)
lambda t, m, k: -(m*derivative(q, 2)(t) + k*q(t))

That is 0 for the real motion: m q'' = -k q.

What stays the same
-------------------

By Noether's theorem, each symmetry gives something that doesn't change. L doesn't depend on t,
and that gives the energy:

>>> noether(L, t=1)
lambda t, m, k: (m*derivative(q)(t)**2 + k*q(t)**2)/2

`conserved_quantities` finds them by itself:

>>> conserved_quantities(L)
[lambda t, m, k: (m*derivative(q)(t)**2 + k*q(t)**2)/2]

For mechanics, a `Lagrangian` does all of this and more, such as friction, constraints and the motion itself. See
:doc:`analytical_mechanics`.

The function itself
-------------------

`extremal` finds it as numbers. The path from (0, 0) to (1, 2) that is shortest:

>>> y = UnknownFunction("y")
>>> best = extremal(lambda x: sqrt(1 + derivative(y)(x)**2), 0, 1, left=0, right=2, precision=8)
>>> best(0.25)
Num('0.5')
>>> best.value
Num('2.236068')
