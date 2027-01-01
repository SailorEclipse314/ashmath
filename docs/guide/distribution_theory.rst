Distribution theory
===================

.. currentmodule:: ashmath

A distribution, also called a generalized function, is known by what it does to smooth test functions. In return it always has a
derivative, also where an ordinary function jumps, has a corner or blows up. Probability distributions are another subject. They are
on the page about :doc:`probability <probability>`.

Derivatives of everything
-------------------------

`Distribution` takes a formula. A corner turns into a jump, and a jump into a spike:

>>> T = Distribution(abs)
>>> T.derivative()
<distribution of x: -1 for x < 0, 1 for x > 0>
>>> T.derivative(2)
<distribution of x: 2*delta(x)>

With ``on=`` it is 0 outside of an interval, so it jumps at both ends:

>>> Distribution(lambda x: x**2, on=(0, 1)).derivative()
<distribution of x: 2*x for 0 < x < 1, -delta(x - 1)>

``Distribution.delta(a)`` is a spike at a, ``Distribution.step(a)`` jumps from 0 to 1 there, and functions from `piecewise` work
too. A spike with ``orders=1`` is the derivative of one: it gives minus the slope of the test function.

What it does to test functions
------------------------------

``pair`` gives the integral of the distribution times a function. The function must be smooth and die away quickly:

>>> T.derivative(2).pair(lambda x: exp(-x**2))
2
>>> Distribution.delta(1, orders=1).pair(lambda x: exp(-x**2)) == 2*exp(-1)
True

`bump` is the usual test function. It is smooth, and exactly 0 outside of an interval. `TestFunction` makes others.

>>> phi = bump(0, 2)
>>> phi(0), phi(2)
(0.36787944117144232159552377016146086744581113103177, 0)

The integral of 1/x around 0 isn't finite, so it isn't a distribution by itself. There are two ways out. `principal_value` leaves out
the same on both sides, and ``Distribution.power`` takes away the part that is infinite:

>>> P = Distribution(principal_value())
>>> P
<distribution of x: D(ln(abs(x)))>
>>> round(P.pair(lambda x: x*exp(-x**2)) - sqrt(pi()), 12)
0
>>> round(Distribution.power("-1.5").pair(lambda x: exp(-x)) - gamma(-0.5), 12)
0

``D(ln(abs(x)))`` is the derivative of ``ln(abs(x))``. It is written like this because its values alone, 1/x, don't say everything.

Products
--------

You can multiply by functions that are smooth where the other one is singular:

>>> Distribution(cos) * Distribution.delta(pi(), orders=1)
<distribution of x: -delta'(x - pi())>
>>> Distribution(lambda x: x) * P
<distribution of x: 1>

A spike times a jump or another spike at the same place has no meaning, and raises an error:

>>> Distribution.delta(0) * Distribution.step(0)
Traceback (most recent call last):
    ...
ValueError: a spike times a jump at the same place has no meaning

Convolutions
------------

``convolve`` gives formulas for functions made of powers, exp, sin and cos:

>>> square = Distribution(1, on=(0, 1))
>>> square.convolve(square)
<distribution of x: x for 0 < x < 1, 2 - x for 1 < x < 2>
>>> Distribution(lambda x: exp(-abs(x))).convolve(square)
<distribution of x: 0.6321205588*exp(x) for x < 0, 2 - 0.3678794412*exp(x) - exp(-x) for 0 < x < 1, 1.718281828*exp(-x) for x > 1>

With a spike it moves a distribution, and with a derivative of a spike it differentiates it. With a test function the result is
an ordinary smooth function, and ``smoothed`` uses a narrow bump for that:

>>> f = Distribution.step(0).smoothed(0.1)
>>> f(-0.2), round(f(0), 12), round(f(0.2), 12)
(0, 0.5, 1)

Fourier transforms
------------------

``fourier_transform`` works for powers, waves, steps and spikes, and functions cut off at both ends:

>>> Distribution(lambda x: x**2).fourier_transform()
<distribution of w: -2*pi()*delta''(w)>
>>> Distribution(1, on=(-1, 1)).fourier_transform()
<distribution of w: 2*sin(w)/w>

It is the integral of f times ``e**(-i w x)``, as for `GeneralizedFunction`, which can do less but is quicker.

Several variables
-----------------

A formula with several variables works the same way. ``derivative`` needs to know how often by each:

>>> T = Distribution(1, on=[(0, None), (0, None)])
>>> T.derivative(1, 0)
<distribution of x, y: delta(x) for y > 0>
>>> T.derivative(1, 1)
<distribution of x, y: delta(x)*delta(y)>

``Distribution.layer`` is spread along a curve or surface, and ``Distribution.delta_of`` is a spike where a function is 0. Here is a
charged ring:

>>> ring = Distribution.layer(lambda t: [cos(t), sin(t)], 0, 2*pi())
>>> ring.pair(lambda x, y: exp(-x**2 - y**2)), 2*pi()*exp(-1)
(2.3114546995818434358201863666253925982417020463288, 2.3114546995818434358201863666253925982417020463288)

The integral of ln(r) exp(-r\ :sup:`2`) over the plane, where ln(r) blows up in the middle, is -pi times Euler's constant over 2. Here it is
with 8 digits. Without the 8 you get all 50, if the C++ core is built:

>>> Distribution(lambda x, y: ln(sqrt(x**2 + y**2))).pair(lambda x, y: exp(-x**2 - y**2), 8)
-0.90668825
>>> -pi()*euler_gamma()/2
-0.9066882461958017498065672656355200095538320906863

``tensor`` puts two distributions in different variables together.

Solving equations with one spike
--------------------------------

`fundamental_solution` finds what an operator turns into a spike at 0. This is a weight on a spring that is hit once:

>>> E = fundamental_solution(lambda D: D**2 + 1)
>>> E
<distribution of x: sin(x) for x > 0>
>>> E.apply(lambda D: D**2 + 1)
<distribution of x: delta(x)>

Any other force is a sum of such hits, so the convolution with the force is the answer. Here it pushes from time 0 to 1:

>>> E.convolve(Distribution(1, on=(0, 1)))
<distribution of x: 1 - cos(x) for 0 < x < 1, 0.8414709848*sin(x) - 0.4596976941*cos(x) for x > 1>

In several variables there are heat, waves, potentials, and the Cauchy-Riemann equations:

>>> fundamental_solution(lambda Dx, Dy: Dx**2 + Dy**2)
<distribution of x, y: ln(x**2 + y**2)/(4*pi())>
>>> H = fundamental_solution(lambda Dt, Dx: Dt - Dx**2)
>>> H
<distribution of t, x: exp(-x**2/(4*t))/sqrt(4*pi()*t) for t > 0>
>>> fundamental_solution(lambda Dt, Dx: Dt**2 - Dx**2)
<distribution of t, x: [abs(x) < t]/2>

You can check that one of them is right by applying the operator again. What comes out must do the same as the spike:

>>> phi = TestFunction(lambda t, x: exp(-t**2 - x**2 - t*x))
>>> round(H.apply(lambda Dt, Dx: Dt - Dx**2).pair(phi) - phi(0, 0), 8)
0

With walls or conditions at the ends the answer is called Green's function. The page about :doc:`integral equations <integral_equations>` has
those.

What to watch out for
---------------------

- The function must be a formula, without if statements. Use `piecewise` or add pieces with ``on=``.
- ``==`` compares formulas. ``agrees`` compares what two distributions do to a few test functions, and works for all of them.
- ``pair`` has all ``Num.precision`` digits, or as many as you ask for. In one variable that takes a moment, and in two about a second.
  Three variables that belong together take from a second to several minutes for 50 digits, so there ``precision=10`` helps: then it is
  a few seconds at most. If not all digits can be made sure of, for example where the formula has corners along a complicated curve, you get
  fewer. A layer on a surface has 9 digits if the test function ends somewhere, as `bump` does. Without the
  C++ core, there are up to 9 digits for two such variables and 6 for three, and about 3 if
  there is a corner, like that of `abs(x - y)`.
