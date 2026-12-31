Differential equations
======================

.. currentmodule:: ashmath

One equation
------------

`solve_ode` takes y' as a function of t and y, and where it starts. y' = -2y with y(0) = 3:

>>> sol = solve_ode(lambda t, y: -2*y, 0, 3)
>>> sol(1)
0.406005849709838
>>> 3 * exp(-2)
0.40600584970983807568199848491745321022289463772874

You get something you can call at any t, also before the start.

For a second derivative, the function takes y' as well, and you give y and y' at the start. A
pendulum that starts at angle 1:

>>> swing = solve_ode(lambda t, y, dy: -sin(y), 0, [1, 0])
>>> swing(2)
-0.306200957588524

Until something happens
-----------------------

``stop`` is a function that becomes 0 where it should end. When does a ball that is thrown up at
20 m/s hit the ground, if the air slows it down by 0.1 v?

>>> ball = solve_ode(lambda t, y, v: -9.81 - 0.1*v, 0, [0, 20], stop=lambda t, y, v: y)
>>> print(round(ball.end, 6))
3.833182

Several equations
-----------------

Return a `Vector`. Rabbits and foxes:

>>> hunt = solve_ode(lambda t, x, y: Vector(x - x*y/2, x*y/3 - y), 0, [5, 1])
>>> rabbits, foxes = hunt(3)
>>> print(round(rabbits, 5), round(foxes, 5))
1.23728 2.70746

Conditions at both ends
-----------------------

`solve_bvp` is for when you know something at each end. ``None`` is what you don't know, here the
slopes:

>>> sol = solve_bvp(lambda t, y, dy: -y, 0, 1, left=[0, None], right=[2, None])
>>> sol(0.5)
1.13949392732455
>>> 2 * sin(Num("0.5")) / sin(1)
1.139493927324549122313327768204949928423725246049

Derivatives of a fractional order
---------------------------------

`solve_fde` solves equations with derivatives of an order such as 1/2, which remember everything since the
start. :doc:`fractional` is about them:

>>> solve_fde(lambda t, y: -2*y, 0.5, 0, 3)(1)
0.766187028931517

Partial differential equations
------------------------------

`solve_pde` takes a function of the variables, u, and D for its derivatives. If it has a time, you
give what u_t is. Heat in a bar with both ends kept at 0:

>>> u = solve_pde(lambda t, x, u, D: D("x", "x"), (0, 1), precision=6,
...               boundary={"all": 0}, initial=lambda x: sin(pi()*x))
>>> u(0.1, 0.5)
0.372708
>>> print(round(exp(-pi()**2 / 10), 6))
0.372708

`dirichlet`, `neumann`, `robin` and `periodic` are other things that can happen at a side.

For other shapes than intervals and rectangles, and for shocks, see the page about
:doc:`numerical methods for partial differential equations <numerical_pdes>`.

If a small number stands in an equation, :doc:`perturbation methods <asymptotic_analysis>` often give a formula, also where there is a thin
layer or many swings. :doc:`Green's functions <integral_equations>` solve a linear equation for every right side at once.
What all solutions do in the long run is on the page about :doc:`dynamical systems <dynamical_systems>`: fixed points, limit cycles, chaos and bifurcations.
Equations with a random push all the time need :doc:`Itô calculus <stochastic_calculus>` for formulas, and the page about
:doc:`stochastic differential equations <stochastic_differential_equations>` for paths, jumps and data.

To see a solution, draw it: :doc:`plotting`. For a partial differential equation, that is
``Plot().pde(u)``, or ``Plot().pde(...)`` with the equation itself.

If the equation also has an integral over the past, see :doc:`integro-differential equations <integro_differential_equations>`.
If something reacts late, so that y'(t) depends on y(t - 1), see :doc:`delay differential equations <delay_differential_equations>`, and for everything else that
depends on the past or the future, :doc:`functional differential equations <functional_differential_equations>`.
If some equations have no derivatives, such as a rod that keeps its length, see :doc:`differential-algebraic equations <differential_algebraic_equations>`.
