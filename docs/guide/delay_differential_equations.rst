Delay differential equations
============================

.. currentmodule:: ashmath

Many things react late: animals need time to grow up, a driver to brake, and a shower to get warm. Then the change depends on what was some time ago,
as in y'(t) = -y(t - 1). `solve_dde` solves such equations, and `DelaySystem` says what happens in the long run.

The equation
------------

``solve_dde(f, delay, t0, history)`` solves y'(t) = f(t, y(t), y(t - delay)). A value at the start isn't enough here. The history says what y was before t0, as a number or as a
function:

>>> y = solve_dde(lambda t, y, late: -late, 1, 0, 1)
>>> y(1.5), y(10)
(-0.375, 0.0202411265432099)
>>> y = solve_dde(lambda t, y, late: -late, 1, 0, lambda t: 1 + t)
>>> y(1.5)
0.0208333333333333

You get something that you can call at any t, as from `solve_ode`. You can give it to `find_root`, `integral`, `derivative` and to a plot. For more digits, use ``precision``:

>>> solve_dde(lambda t, y, late: -late, 1, 0, 1, precision=30)(10)
0.0202411265432098765432098765432

Corners
-------

The history knows nothing of the equation, so at t0 the slope usually jumps. One delay later this makes the second derivative jump, then the third, and so on. The solver finds
all these places and ends its steps there. `DDESolution.corners` lists them with the number of the derivative that jumps:

>>> solve_dde(lambda t, y, late: -late, 1, 0, 1).corners(3)
[(0, 1), (1, 2), (2, 3), (3, 4)]

If y itself jumps at t0, say what it is then with ``start``. ``corners`` is for places where the history isn't smooth.

>>> y = solve_dde(lambda t, y, late: late, 1, 0, 1, start=0)
>>> y(-0.5), y(0), y(1)
(1, 0, 1)

Several and changing delays
---------------------------

For several delays give a list. Then f takes the values for each of them, one after the other:

>>> y = solve_dde(lambda t, y, a, b: a - b, [1, 1.5], 0, 1, start=0)
>>> y(2)
-0.5

A delay can be a function of t, or of t and y. This one has the solution t, until ln(y) gets to 1 and the equation sees the corner at the start:

>>> y = solve_dde(lambda t, y, late: y*late/t, lambda t, y: t - ln(y), 1, 1)
>>> y(2), y.corners(3)
(2, [(1, 1), (2.71828182845905, 2)])

Systems and higher derivatives
------------------------------

As for `solve_ode`, several functions make a `Vector`, and for a second derivative the history has y and y':

>>> z = solve_dde(lambda t, x, y, x1, y1: Vector(-y1, x1), 1, 0, [1, 0])
>>> z(2)
Vector(0.5, 2)
>>> swing = solve_dde(lambda t, x, v, x1, v1: -x - x1/2, 1, 0, [1, 0])
>>> swing.state(3)
[-1.60534523143224, 0.438508757317153]

Formulas
--------

On each piece as long as the delay, y(t - delay) is known already. So it is an ordinary equation there. That is the method of steps, and `delay_formulas` does it with formulas:

>>> for p in delay_formulas(lambda t, y, late: -late, 1, 0, 1):
...     print(p)
lambda t: 1 - t
lambda t: t**2/2 - 2*t + 1.5
lambda t: 1.5*t**2 - t**3/6 - 4*t + Num(17)/6

Does it die out?
----------------

x'(t) = -x(t) always goes to 0. If it reacts late, it swings, and if it is too late, the swings grow. `DelaySystem` takes the number or matrix for x(t), and those for each delay. Its
rates are the numbers s for which exp(s*t) is a solution. There are infinitely many, and the first ones decide:

>>> S = DelaySystem(0, {1: -1})
>>> S
<x'(t) = -1*x(t - 1)>
>>> S.rates()
[-0.31813150520476413531 + 1.3372357014306894089i, -0.31813150520476413531 - 1.3372357014306894089i]
>>> S.is_stable()
True

How long may the delay be? Here up to pi/2:

>>> S.stable_delays()
[(0, 1.5707963267948966192)]

Sometimes a longer delay helps again:

>>> spring = DelaySystem([[0, 1], [-4, "-0.1"]], {1: [[0, 0], ["0.5", 0]]})      # x'' = -4x - x'/10 + x(t - d)/2
>>> [(round(a, 3), round(b, 3)) for a, b in spring.stable_delays()]
[(0, 1.695), (3.136, 4.673), (6.477, 7.65), (9.818, 10.627), (13.159, 13.605), (16.5, 16.582)]

For an equation that isn't linear, `DelaySystem.near` looks at small changes around a point where nothing moves. Animals that need a time of 1 to grow up stay at the number 1 if
they multiply slowly, and swing if they multiply fast:

>>> [DelaySystem.near(lambda t, y, late: r*y*(1 - late), 1, 1).is_stable() for r in (1.5, 1.6)]
[True, False]

What to watch out for
---------------------

- The last one or two digits can be wrong after a long time. In chaos, small errors grow all the time, and then only a larger precision helps. Compare two of them.
- A very short delay makes no short steps: only the corners do, and those get too weak to matter after about 15 delays.
- If a delay gets negative on the way, the equation looks ahead, and there is an error. `solve_functional` can do some of these.
- `DelaySystem.stable_delays` is for one delay and up to 4 unknown functions.

If the equation has an integral over the past, or earlier slopes, go on with :doc:`functional differential equations <functional_differential_equations>`.
