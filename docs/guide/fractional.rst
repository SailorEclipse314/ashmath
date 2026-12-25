Fractional calculus
===================

.. currentmodule:: ashmath

You can take one derivative, or two. Can you take half of one? Yes: there is an operation that gives
the usual derivative when you do it twice.

Half a derivative
-----------------

`fractional_derivative` takes a function and any order:

>>> half = fractional_derivative(lambda x: x**2, 0.5)
>>> half
lambda x: 8*x*sqrt(x)/(3*sqrt(pi()))
>>> fractional_derivative(half, 0.5)
lambda x: 2*x

`fractional_integral` is the opposite:

>>> fractional_integral(half, 0.5)
lambda x: x**2

You get a formula for sums of powers, exp, sin and cos. For other functions you get something you can
call, with 15 digits or as many as ``precision`` says:

>>> fractional_integral(lambda x: 1/(1 + x**2), 0.5)(2)
Num('0.673283687527607')

Where it starts
---------------

A usual derivative only looks at f close to x. A fractional one depends on all values of f from a starting
point up to x. That point is ``lower``, and it is 0 if you leave it out. From ``-inf``, waves are only shifted, by a
quarter of pi for half a derivative:

>>> fractional_derivative(sin, 0.5, lower=-inf)
lambda x: sin(x + pi()/4)

Three kinds
-----------

There is more than one way to define it. The usual one is by Riemann and Liouville, where a constant has a
derivative that isn't 0. In Caputo's it is 0:

>>> fractional_derivative(lambda x: 1, 0.5)
lambda x: 1/(sqrt(pi())*sqrt(x))
>>> fractional_derivative(lambda x: 1, 0.5, kind="caputo")
lambda x: 0

``kind="hadamard"`` is the one for functions of ln(x). It starts at 1:

>>> fractional_derivative(lambda x: ln(x)**2, 0.5, kind="hadamard")
lambda x: 8*ln(x)*sqrt(ln(x))/(3*sqrt(pi()))

The Mittag-Leffler function
---------------------------

exp is its own derivative. `mittag_leffler` does that for other orders. It has a parameter for the order, and
for 1 it is exp:

>>> mittag_leffler(1, 1)
Num('2.7182818284590452353602874713526624977572470937')
>>> fractional_derivative(exp, 0.5, kind="caputo")
lambda x: sqrt(x)*mittag_leffler(x, 1, 1.5)

Fractional differential equations
---------------------------------

`solve_fde` works like `solve_ode`, with the order as one more input. The derivatives are Caputo's, so the
starting values are ordinary ones. Something that dies out, with order 1/2:

>>> sol = solve_fde(lambda t, y: -2*y, 0.5, 0, 1)
>>> sol(1)
Num('0.255395676310506')

For a linear equation like this one there is a formula:

>>> sol.formula
lambda t: mittag_leffler(-2*sqrt(t), 0.5)

Other equations work too. This is logistic growth with order 0.8. A string keeps the 0.8 exact, although a short
number like this one is safe without:

>>> solve_fde(lambda t, y: y*(1 - y), "0.8", 0, 0.1)(5)
Num('0.842661969980829')

Above order 1 you also give y' at the start, and above 2 also y''. With an order between 1 and 2, something
that swings also dies out by itself:

>>> wave = solve_fde(lambda t, y: -y, 1.5, 0, [1, 0])
>>> wave(3)
Num('-0.299915515442743')

Several derivatives and several unknowns
----------------------------------------

``also`` has the orders of lower derivatives that the function takes too. A plate that moves in a thick liquid follows
y'' + D\ :sup:`1.5` y + y = 1:

>>> plate = solve_fde(lambda t, y, d: 1 - d - y, 2, 0, [0, 0], also=1.5)
>>> plate(3)
Num('1.32311934909877')

For a system, return a `Vector`. Each unknown can have its own order:

>>> solve_fde(lambda t, x, y: Vector(-y, x), [0.9, 0.8], 0, [1, 0])(2)
Vector(-0.272519374218805, 0.641823105307918)

What to watch out for
---------------------

* The solution depends on the whole past, so you can't stop at some t and start again from there.
* Every digit is checked, which takes about a second for 15 digits and much longer for 50. Very small orders are slow
  too.
* The function has to be smooth. If it has an ``if``, the solution ends where that changes.

The :doc:`gallery <../gallery>` has pictures of a fractional derivative and of a fractional equation.
