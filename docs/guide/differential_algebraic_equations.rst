Differential-algebraic equations
================================

.. currentmodule:: ashmath

Often some equations say how things change, and others only what must hold at any time: a rod keeps its length, currents add up to 0, the amounts of all substances add up to 1.
Together these are differential-algebraic equations, or DAEs. `solve_dae` solves them, and `DAE` says what is hidden in them.

The equations
-------------

Write a function that gives a list of everything that must be 0, one for each unknown function. It takes t, then the unknown functions, then their derivatives. Here x' = z, and
x + z is always 1:

>>> y = solve_dae(lambda t, x, z, dx, dz: [dx - z, x + z - 1], 0, [0])
>>> y(1)
Vector(0.632120558828558, 0.367879441171442)

Only x has a free starting value. What z is at the start follows from the equations. The names are your own, and you can use them to look at one function or at everything:

>>> y["z"](1)
0.367879441171442
>>> y.state(1)
{'x': 0.632120558828558, 'z': 0.367879441171442, 'dx': 0.367879441171442}

You can give ``y["z"]`` to `integral`, `find_root`, `derivative` and to a plot. For more digits, use ``precision``.

The index
---------

A pendulum of length 1 hangs at the origin. In x and y, the rod pulls with a force L that nobody knows at first. All that is known is that the length stays 1:

>>> pendulum = lambda t, x, y, L, dx, dy, dL, ddx, ddy, ddL: [ddx + L*x, ddy + L*y + 9.81, x**2 + y**2 - 1]
>>> D = DAE(pendulum)
>>> D
<DAE for x, y, L: index 3, 2 free starting values>

No equation says how L changes. To find out, equations must be differentiated, and the index says how many times. An ordinary differential equation has the index 0. If the
equations without derivatives can be solved for the unknowns that have none, it is 1. Above that there are hidden conditions, which follow only when you differentiate:

>>> D.differentiated
[0, 0, 2]
>>> D.hidden_conditions()[0]
lambda x, y, dx, dy: 2*x*dx + 2*y*dy

So the speed must be along the circle, although no equation says so. `solve_dae` finds and uses all of that by itself, for any index:

>>> y = solve_dae(pendulum, 0, {"x": 1, "y": 0, "dy": 0})
>>> x, height, force = y(1)
>>> x, height
(-0.986291751131875, -0.165010853125541)
>>> round(x**2 + height**2 - 1, 14)
0

If you want to give the equations to another program, `DAE.reduced` turns them into some with the index 1.

Starting values that fit
------------------------

The start must obey the equations and the hidden conditions. Give as many values as are free, in a list in the order of the function, or by name. `DAE.consistent` finds the rest:

>>> D.consistent(0, {"x": 1, "y": 0, "dy": 2})
{'x': 1, 'y': 0, 'L': 4, 'dx': 0, 'dy': 2, 'ddx': -4, 'ddy': -9.81}

If there are several solutions, say with ``near`` where to look. If values contradict each other or some are missing, you are told:

>>> D.consistent(0, {"x": "0.6", "dx": 0}, near={"y": -1})["y"]
-0.8
>>> D.consistent(0, {"x": 1, "y": 1})
Traceback (most recent call last):
    ...
ValueError: the starting values don't obey the equations: x**2 + y**2 - 1 is 1, not 0

Stiff equations
---------------

Where some things settle a million times faster than others, most methods need tiny steps. The method here (Radau's) doesn't. In this reaction one substance reacts at once
with whatever it meets:

>>> reaction = lambda t, a, b, c, da, db, dc: [da + 0.04*a - 10**4*b*c, db - 0.04*a + 10**4*b*c + 3*10**7*b**2, a + b + c - 1]
>>> solve_dae(reaction, 0, [1, 0], precision=10)(4000)
Vector(0.1832022578, 0.0000008942371253, 0.816796848)

Mechanics
---------

`Lagrangian` writes down the equations of motion for things with constraints, and `DAE.from_lagrangian` takes them over. A bead slides on the parabola y = x**2:

>>> x, y = UnknownFunction("x", "t"), UnknownFunction("y", "t")
>>> L = Lagrangian(lambda t: (derivative(x)(t)**2 + derivative(y)(t)**2)/2 - 2*y(t), zero=lambda t: y(t) - x(t)**2)
>>> bead = solve_dae(DAE.from_lagrangian(L), 0, {"x": 1, "dx": 0})
>>> bead.start["mu"], bead.start["ddx"]
(0.4, -0.8)

Linear systems
--------------

For E x' = A x + push(t) with constant matrices, `LinearDAE` knows everything: the exact index, the rates, and Weierstrass' form, which takes the free part and the hidden part apart:

>>> S = LinearDAE([[1, 0], [0, 0]], [[-1, 1], [1, -2]], lambda t: [0, t])
>>> S
<E x' = A x + push(t) with 2 unknowns: index 1, 1 free starting value>
>>> S.rates(), S.is_stable()
([-0.5], True)
>>> S.solve([1, 0.5])(2)
Vector(1.10363832351433, 1.55181916175716)

What if a start doesn't fit, as when a switch is closed? `LinearDAE.consistent` says where everything jumps. Two equal capacitors with 6 V and 0 V, suddenly joined:

>>> LinearDAE([[1, 1], [0, 0]], [[0, 0], [1, -1]]).consistent([6, 0])
Vector(3, 3)

With a place too
----------------

`solve_pdae` is for unknowns that depend on t and x, if not all of them have a time derivative. The function gets D for derivatives. A wire gets hot from its own current, and
conducts less where it is hot. The temperature T changes in time, but the voltage v follows at once:

>>> def wire(t, x, T, v, D):
...     conducts = 1/(1 + T)
...     return [D(T, "t") - D(T, "x", "x") - conducts*D(v, "x")**2, D(conducts*D(v, "x"), "x")]
>>> s = solve_pdae(wire, (0, 1), [0, None], 1, {"T": 0, "v": {"left": 0, "right": 3}})
>>> round(s["T"](1, 0.5), 2), round(s["v"](1, 0.5), 6)
(0.8, 1.5)
>>> s.error < 0.001
True

An equation with four derivatives by x becomes two with two. A mixture that separates by itself (Cahn and Hilliard) has the concentration u and a potential w:

>>> def separates(t, x, u, w, D):
...     return [D(u, "t") - D(w, "x", "x"), w - u**3 + u + 0.01*D(u, "x", "x")]
>>> s = solve_pdae(separates, (0, 2), [lambda x: cos(pi()*x)/20, None], 5, {"u": periodic(), "w": periodic()}, error=0.01)
>>> s["u"](5, 0) > 0.9, s["u"](5, 1) < -0.9
(True, True)

What to watch out for
---------------------

- The function must be a formula, without if statements or comparisons, since it is differentiated.
- The index comes from the structure of the equations. In rare cases it is larger than by other definitions. `LinearDAE.index` is exact.
- If the equations stop saying how it goes on, the solution ends there with an error. An example is x' = -1/z with x = 2 z, when z gets to 0.
- If several solutions fit the start, you get the one that is found first. Look at ``y.start``, and use ``near`` to choose.
- `solve_pdae` works with floats and with one place variable. The equations must have index 1 on the grid, and the solution must be smooth.
- In chaos, small errors grow all the time. Compare two precisions.

If every equation says what a derivative is, `solve_ode` on the page about :doc:`differential equations <differential_equations>` is faster.
