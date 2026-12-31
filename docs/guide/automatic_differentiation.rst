Automatic differentiation
=========================

.. currentmodule:: ashmath

`derivative` gives a formula, and `partial` does so for one variable. This page is about functions that are more like a program: with thousands of inputs, loops, matrices and
solvers. For these a formula would be endless, but the derivatives at one place are quick to get, with all digits.

All slopes at once
------------------

`value_and_gradient` runs the function once, remembers each step, and goes through the steps backwards. That takes a few times as long as the function itself, however many
inputs there are:

>>> value_and_gradient(lambda x, y: x**2*y + sin(y), 3, 0)
(0, (0, 10))
>>> value, slopes = value_and_gradient(lambda v: sum(x**2 for x in v)/2, Vector(list(range(1000))))
>>> value, slopes[7]
(166416750, 7)

`reverse_gradient` leaves the value out. Inputs can be numbers, Vectors, matrices, or lists of these, and the slopes come back in the same form:

>>> reverse_gradient(det, Matrix([[1, 2], [3, 4]]))
Matrix([[ 4, -3],
        [-2,  1]])

Loops and an ``if`` work as in any Python function. The slopes belong to the way that the program took:

>>> def compound(start, rate):
...     for year in range(30):
...         start = start*(1 + rate) - (50 if start > 1500 else 0)
...     return start
>>> [round(v, 4) for v in reverse_gradient(compound, 1000, Num("0.03"))]
[2.4273, 63576.5099]

Through solvers
---------------

The answer of a solver depends on the numbers in its equation. ashmath doesn't go through all steps of the solver, but uses the equation itself, so the slopes have all digits
too. This works for `find_root`, `minimize`, `integral`, `nsum`, `polyroots`, `solve`, `inverse`, `det`, `eigenvalues` and `fft`, and also inside `derivative` and `partial`:

>>> reverse_gradient(lambda a, b: find_root(lambda x: x**3 + a*x - b, 1), 1, 2)
(-0.25, 0.25)
>>> round(reverse_gradient(lambda a: integral(0, a, lambda x: exp(-a*x)), 1), 14)
0.10363832351433
>>> reverse_gradient(lambda a: minimize(lambda x: x**4 - a*x, 1).x, 4)
0.083333333333333333333333333333333333333333333333333

For a differential equation there is `ode_gradient`. It solves a second equation, backwards in time. A pendulum starts at an angle of 1 and swings for 2 seconds:

>>> swing = ode_gradient(lambda t, angle, speed, k: Vector(speed, -k*sin(angle)), 0, [1, 0], 2, [9], loss=lambda angle, speed: angle)
>>> swing.value, swing.initial
(0.798638419385099, Vector(0.367492867112575, -0.222244003505117))

Many answers
------------

With many inputs and many answers the full table of slopes is large, but often you only need its product with a vector. There are two directions:

- `pushforward` moves the input, and says how the answers move.
- `pullback` takes slopes by the answers, and gives those by the inputs.

>>> pushforward(lambda v: Vector(v[0]*v[1], v[0] + v[1]), Vector(3, 5), Vector(1, 0))
(Vector(15, 8), Vector(5, 1))
>>> value, back = pullback(lambda x, y: Vector(x*y, x + y, x**2), 3, 5)
>>> back(Vector(1, 0, 0))
(5, 3)

`hessian_times` does the same for second derivatives. This is what Newton's method needs, together with `conjugate_gradient`:

>>> f = lambda v: sum(exp(x) - 2*x for x in v) + sum(v)**2/2
>>> x = Vector([0]*200)
>>> step = conjugate_gradient(lambda d: hessian_times(f, x, d), -reverse_gradient(f, x))
>>> step.steps
1

If each answer depends on only a few inputs, `sparse_jacobian` finds out which ones, and needs only a few runs for the whole table:

>>> J = sparse_jacobian(lambda v: [v[i]**2 - v[i - 1] if i else v[0]**2 for i in range(len(v))], Vector(list(range(1000))))
>>> J
<1000x1000 sparse matrix with 1998 numbers that aren't 0>

Your own rules
--------------

`with_slopes` gives a function its derivative by hand. You need it for functions that turn a Num into a float, or that ask another program:

>>> import math
>>> f = with_slopes(lambda x: Num(math.erf(float(x))), lambda x: 2*exp(-x**2)/sqrt(pi()))
>>> reverse_gradient(lambda x, y: f(x)*y, 0, 3)
(3.385137501286537721688476709364635515064303775974, 0)

`check_gradient` compares slopes with small changes of the input. If the answer isn't tiny, a rule is wrong:

>>> check_gradient(with_slopes(lambda x: x**3, lambda x: 2*x**2), 2)
0.5

What to watch out for
---------------------

- A slope through `integral` has 15 digits, as the integral itself, unless you give it ``precision=``. More digits may be shown, but they mean nothing.
- Going backwards keeps all steps in memory. For very long loops wrap a part of them in `checkpointed`: it only remembers where the part began, and works it out again.
- ``float(x)``, ``int(x)`` and Python's own ``math`` lose the slopes, and so they raise an error. Use the functions of ashmath.
- At a corner, such as abs at 0, there is no derivative, and at a double root or a repeated eigenvalue there is none either. Then you get an error.
- `solve_ode` doesn't work inside `derivative`. Use `ode_gradient`.
- `minimize` with constraints doesn't work inside a derivative either.
- For few inputs and many answers, `pushforward` is quicker, and for a formula to read take `derivative`.
