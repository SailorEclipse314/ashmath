Dynamical systems
=================

.. currentmodule:: ashmath

The page about :doc:`differential equations <differential_equations>` shows how to find one solution. Here the question is what all solutions do in the long
run: come to rest, go around forever, or never repeat.

Where a system rests
--------------------

Rabbits and foxes: rabbits get more unless foxes eat them, and foxes die out without rabbits. A `DynamicalSystem` takes the speeds:

>>> system = DynamicalSystem(lambda rabbits, foxes: [rabbits*(2 - foxes), foxes*(rabbits - 1)])
>>> system.fixed_points((-1, 3), (-1, 3))
[<saddle at (0, 0)>, <center at (1, 2)>]

Around the center the numbers go up and down forever. The proof is a quantity that stays the same along every path:

>>> system.is_conserved(lambda x, y: x - ln(x) + y - 2*ln(y))
True

A pendulum with friction ends at the bottom. A Lyapunov function proves it: it falls along every path nearby.

>>> pendulum = DynamicalSystem(lambda x, v: [v, -sin(x) - v/2])
>>> point = pendulum.fixed_point(0, 0)
>>> point, point.stable
(<stable spiral at (0, 0)>, True)
>>> pendulum.lyapunov_function(0, 0)
lambda x, v: 2.25*x**2 + 2*v**2 + x*v

If the first derivatives can't tell, the next ones decide. This looks like a center, but it is not:

>>> DynamicalSystem(lambda x, y: [-y - x**3, x]).fixed_point(0, 0)
<stable spiral at (0, 0)>

Going around
------------

Van der Pol's oscillator always ends in the same rhythm, wherever it starts. That closed path is a limit cycle:

>>> cycle = DynamicalSystem.van_der_pol().limit_cycle(1, 0)
>>> cycle
<stable limit cycle with period 6.66329>
>>> cycle.period
Num('6.66328685932313')

Its multipliers tell how fast others come closer: that much is left of a small distance after one turn.

>>> [f"{m:.3}" for m in cycle.multipliers]
['0.00086']

Chaos
-----

In Lorenz's system, small distances grow like exp(0.9 t). So a forecast loses a digit about every 2.5 units of time. The Lyapunov exponents are these rates:

>>> lorenz = DynamicalSystem.lorenz()
>>> [f"{x:.2f}" for x in lorenz.lyapunov_exponents(1, 1, 1)]
['0.91', '0.00', '-14.58']

The first is above 0: that is chaos. Their sum is below 0, so all paths end on a set without volume. From the exponents comes its dimension, and
`correlation_dimension` finds nearly the same from the points alone:

>>> f"{kaplan_yorke_dimension(lorenz.lyapunov_exponents(1, 1, 1)):.3}"
'2.06'

`DynamicalSystem.poincare_section` keeps only the places where the path goes through a plane, which shows layers that the path itself hides. The
:doc:`gallery <../gallery>` has a picture.

Repeating a map
---------------

An `IteratedMap` goes in steps. The logistic map is chaotic, but it has cycles of every length:

>>> logistic = IteratedMap.logistic(4)
>>> [len(logistic.cycles(n, (0, 1))) for n in range(1, 7)]
[2, 1, 2, 3, 6, 9]
>>> logistic.cycles(3, (0, 1))[0]
<unstable cycle of 3: 0.116978, 0.413176, 0.969846>

Each step doubles an error, so after 50 steps ordinary floats have nothing right. `IteratedMap.orbit` uses more digits inside, and every digit you see is right:

>>> logistic.orbit("0.3", 1000)[-1]
Num('0.33527482889054827598737507211480998404860885520867')

For maps with two numbers there are Lyapunov exponents, cycles and the curves of a saddle too:

>>> henon = IteratedMap.henon()
>>> henon.fixed_points((-2, 2), (-2, 2))
[<saddle at (-1.13135, -0.339406)>, <saddle at (0.631354, 0.189406)>]
>>> [len(path) > 1000 for path in henon.unstable_paths(["0.63", "0.19"], length=30)]
[True, True]

When everything changes
-----------------------

Turn a knob slowly, and at some point a fixed point appears, vanishes, or gives up its stability. `follow_fixed_points` follows it and finds these places:

>>> branch = follow_fixed_points(lambda r, x: r*x - x**3, 0, (-1, 1))
>>> branch.bifurcations
[<supercritical pitchfork at 0, x = 0>]

In Lorenz's system the point where the air rolls steadily gets unstable at 470/19. The Hopf bifurcation there is subcritical, so nothing small takes its
place, and the system jumps into chaos:

>>> rolling = lambda r, x, y, z: [10*(y - x), x*(r - z) - y, x*y - 8*z/3]
>>> hopf, = follow_fixed_points(rolling, [1, 1, 1], (2, 30)).bifurcations
>>> hopf, hopf.parameter == Num(470)/19
(<subcritical hopf at 24.7368, x = (7.95602, 7.95602, 23.7368)>, True)

The names are fold, transcritical, pitchfork and hopf, for maps also flip (the period doubles) and neimark-sacker (a circle appears).

Systems made of letters
-----------------------

Write down in which half a point is at each step, and an orbit becomes a sequence of letters. A `Subshift` is a set of such sequences, given by what may not
occur:

>>> golden = Subshift.without("11", letters="01")
>>> golden.words(3)
['000', '001', '010', '100', '101']
>>> abs(golden.entropy() - ln(golden_ratio())) < Num("1e-45")
True
>>> golden.zeta_function()
lambda t: 1/(1 - t**2 - t)

What to watch out for
---------------------

- Lyapunov exponents and dimensions are averages over a long but finite time. About two digits are right, more with a longer ``time`` or ``count``.
- `DynamicalSystem.fixed_points` looks in the box you give. Points that lie extremely close together can be missed.
- The speeds must not depend on time. Take time as one more unknown with the speed 1.
- A path in chaos is right only for a while, however many digits you ask for, but its averages and pictures are.
