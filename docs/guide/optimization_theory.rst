Optimization theory
===================

.. currentmodule:: ashmath

What is the best choice, if not everything is allowed? `minimize` walks to a low place of any function, as the page about :doc:`calculus <calculus>` shows.
This page is about more: exact answers, proofs that nothing is better, and what each condition costs you.

Linear programs
---------------

A workshop makes tables for 30 and chairs for 20. A table needs 2 boards and 1 hour, a chair 1 board and 2 hours. There are 40 boards and 60 hours. Write
the goal and the conditions as text:

>>> rules = ["2*table + chair <= 40", "table + 2*chair <= 60", "table >= 0", "chair >= 0"]
>>> s = linear_program("30*table + 20*chair", rules, maximize=True)
>>> s
<best value 2200/3 at table = 20/3, chair = 80/3>

The numbers are exact fractions. `.prices` says what one more board or hour would bring:

>>> s.prices
[Fraction(40, 3), Fraction(10, 3), 0, 0]

These prices are the answer of the dual program, which has the same best value. That is a proof that nothing is better, since the conditions times their
prices add up to the goal:

>>> P = LinearProgram("30*table + 20*chair", rules, maximize=True)
>>> print(P.dual())
minimize 40*p1 + 60*p2
  2*p1 + p2 >= 30
  p1 + 2*p2 >= 20
  p1 >= 0
  p2 >= 0
>>> P.dual().solve().value == s.value
True

A price stays the same only for a while. Another board is worth 40/3 as long as there are between 30 and 120:

>>> P.right_side_ranges()[0]
(30, 120)

If you can't make two thirds of a table, ask for whole numbers:

>>> linear_program("30*table + 20*chair", rules, maximize=True, integers="table, chair")
<best value 730 at table = 7, chair = 26>

If the conditions contradict each other, or the goal has no limit, it says so and gives the reason. Here once the first condition plus once the second
gives 0 <= -2:

>>> s = linear_program("x", ["x <= 1", "x >= 3"])
>>> s, s.reason
(<impossible: the conditions contradict each other>, [1, 1])

Packing and sharing out
-----------------------

Two whole-number problems have their own, much faster functions. `knapsack` packs what is worth the most, and `assignment` gives each worker a different job:

>>> knapsack([60, 100, 120], [10, 20, 30], 50)
(220, [0, 1, 1])
>>> assignment([[4, 1, 3], [2, 0, 5], [3, 2, 2]])
(5, [1, 0, 2])

Squares in the goal
-------------------

`quadratic_program` may have squares and products in its goal. That gives the closest point of a shape, or the shares with the least risk:

>>> quadratic_program("(x - 3)**2 + (y - 2)**2", ["x + y <= 2", "x >= 0", "y >= 0"])
<best value 9/2 at x = 3/2, y = 1/2>

Is it really a minimum?
-----------------------

For any smooth function, `check_optimum` looks at the slopes and the curvatures at a point. With conditions it finds the multipliers of Lagrange, and of
Karush, Kuhn and Tucker:

>>> check_optimum(lambda x, y: x**2 - y**2, [0, 0])
<saddle point at (0, 0), value 0>
>>> check = check_optimum(lambda x, y: (x - 2)**2 + y**2, [1, 0], nonnegative=lambda x, y: 1 - x**2 - y**2)
>>> check, check.multipliers
(<strict local minimum at (1, 0), value 1>, [Num('1')])

`critical_points` finds all such places in a box:

>>> critical_points(lambda x, y: x**3 - 3*x + y**2, (-2, 2), (-2, 2))
[<strict local minimum at (1, 0), value -2>, <saddle point at (-1, 0), value 2>]

Convex functions
----------------

If a function is convex, every local minimum is the lowest point of all. `is_convex` proves it with intervals:

>>> is_convex(lambda x, y: ln(exp(x) + exp(y)), (-3, 3), (-3, 3))
True
>>> is_convex(lambda x: x**4 - x**2, (-1, 1))
False

`convex_conjugate` is the Legendre transform. It turns a function of x into one of the slope, and back:

>>> g = convex_conjugate(exp)
>>> abs(g(2) - (2*ln(2) - 2)) < Num("1e-45")
True

Matrices as unknowns
--------------------

`semidefinite_program` looks for a matrix without negative eigenvalues. Many hard questions about graphs have such a program as an easy neighbor.
`lovasz_number` is one that lies between two numbers that are hard to find:

>>> G = Graph.petersen()
>>> lovasz_number(G), G.independence_number()
(Num('4'), 4)

Ways downhill
-------------

`descend` shows how the usual methods walk, step by step. Rosenbrock's banana valley is steep on both sides and almost level along the bottom:

>>> def banana(x, y):
...     return (1 - x)**2 + 100*(y - x**2)**2
>>> for method in ("gradient", "adam", "conjugate", "bfgs", "newton"):
...     print(descend(banana, [-1, 1], method))
<gradient: value 0.0116596 after 1000 steps, not there yet>
<adam: value 0.00000160958 after 1000 steps, not there yet>
<conjugate: value 3.42083e-18 after 30 steps>
<bfgs: value 1.08769e-17 after 38 steps>
<newton: value 6.3925e-26 after 20 steps>

The :doc:`gallery <../gallery>` has a picture of these ways. All of them end in the nearest dip. `global_minimum` starts at many places and looks for the
lowest dip of all:

>>> def bumpy(x, y):
...     return 20 + x**2 + y**2 - 10*cos(2*pi()*x) - 10*cos(2*pi()*y)
>>> global_minimum(bumpy, (-5, 4), (-5, 4), seed=1)
Extremum(x=Vector(0, 0), value=Num('0'))

What to watch out for
---------------------

- Unknowns may be negative unless you say ``x >= 0``.
- The answers are Python's fractions. To go on with one as a `Num`, write ``Num(a.numerator)/a.denominator``.
- Linear and quadratic programs are exact, and made for up to about a hundred unknowns, not for thousands.
- Whole numbers can make a program much harder. It then tries many cases.
- `global_minimum` can miss a very narrow dip. If you need a proof, use `proven_minimum` from the page about :doc:`proofs <proofs>`.
- `quadratic_program` needs a goal that is convex if you look for the lowest value.
