Functional differential equations
=================================

.. currentmodule:: ashmath

In these equations y stands as a whole function: how fast it changes can depend on all values of the past, on their average, on earlier slopes, or even on the future. If there are
only values at some delays, `solve_dde` from the page about :doc:`delay differential equations <delay_differential_equations>` is simpler.

The equation
------------

`solve_functional` takes a function of t and y, and here y is a function too. So write y(t) for the value now, and y(t - 1) for the one before:

>>> y = solve_functional(lambda t, y: -y(t) + y(t - 1)/2, 0, 1)
>>> y(2)
0.501607362204028

After f come the start t0 and the history, a number or a function of t.

Integrals over the past
-----------------------

``y.integral(a, b)`` is the integral of y. A third input is a weight, a function of s:

>>> y = solve_functional(lambda t, y: -y.integral(t - 1, t), 0, 1)
>>> y(3)
-0.0196699395212722
>>> y = solve_functional(lambda t, y: -y.integral(t - 1, t, lambda s: exp(s - t)), 0, 1)
>>> y(3)
0.0628774052873786

If y isn't just multiplied, use a function of s and y(s). And a memory can go back forever, if it fades:

>>> y = solve_functional(lambda t, y: -y.integral(t - 1, t, lambda s, v: v**3), 0, 1)
>>> y(3)
0.205093797702941
>>> y = solve_functional(lambda t, y: -y.integral(-inf, t, lambda s: exp(s - t)), 0, 1)
>>> y(3)
-0.257597411426453

`solve_ide` is for integrals that begin at t0. It finds a formula for some of them.

Earlier slopes
--------------

``y.slope(s)`` is the derivative at s. Equations with it are called neutral:

>>> y = solve_functional(lambda t, y: y.slope(t - 1)/2 - y(t), 0, lambda t: 1 + t)
>>> y(1), (1 + exp(-1))/2
(0.683939720585721, 0.6839397205857211607977618850807304337229055655159)

With a delay, corners get weaker and weaker. Here they don't, because a jump in the slope makes the next one:

>>> y.corners(3)
[(0, 1), (1, 1), (2, 1), (3, 1)]

The pantograph equation
-----------------------

In y'(t) = a*y(t) + b*y(q*t) the delay gets longer and longer. It came up for the arm on the roof of a train that takes current from a wire. `pantograph` has its solution with
all digits, and `solve_functional` solves it like any other:

>>> pantograph(0, -1, "0.5", 5)
0.027957978290479557372355564432891256416163445560338
>>> solve_functional(lambda t, y: -y(t/2), 0, 1)(5)
0.0279579782904796

Looking ahead
-------------

If the equation only looks ahead, start from the future and go back. Give what y is from t0 on:

>>> y = solve_functional(lambda t, y: y(t + 1), 0, future=1)
>>> y
<solution of a functional differential equation up to t = 0>
>>> y(-1.5)
-0.375

If it looks both ways, everything depends on everything. Then give what was before t0, what comes after ``end``, and `solve_functional` finds all in between at once:

>>> y = solve_functional(lambda t, y: y(t - 1) - 2*y(t) + y(t + 1), 0, history=0, future=1, end=3)
>>> y(1), y(2), y(3)
(0.0766350734994193, 0.23320366578311, 0.540528116041686)

At the end y jumps to 1, since the future is what you gave and not a result:

>>> y.corners()
[(0, 1), (1, 2), (2, 1), (3, 0)]

Second derivatives
------------------

With ``order=2``, f gives y''. The history has y and y', and y.slope(t) is the slope now:

>>> y = solve_functional(lambda t, y: -y(t) - y.slope(t - 1)/3, 0, [1, 0], order=2)
>>> y(4), y.slope(4)
(-0.18322465198101, 0.754003643235716)

Is it right?
------------

``residual`` puts the solution back into the equation. It must be about 0:

>>> abs(y.residual(3.3)) < 1e-13
True

What to watch out for
---------------------

- In f, use y only as y(s), y.slope(s) and y.integral(a, b, g). What it gives are numbers, or a `Vector` for several unknown functions.
- The weights in integrals must be smooth. One like 1/sqrt(t - s) isn't, and then the steps get too short. `solve_fde` is for some equations of that kind.
- An equation that looks both ways can have no solution, or many. Then there is a ZeroDivisionError. It must be over a short time, since all pieces are found together.
- Integrals from -inf need a weight that gets small quickly, such as exp(s - t).
