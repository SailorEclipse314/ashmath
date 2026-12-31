Stochastic differential equations
=================================

.. currentmodule:: ashmath

The page about :doc:`Itô calculus <stochastic_calculus>` has the formulas for equations with random pushes, dX = drift dt + diffusion dW. This page is about numbers: single paths
that are right, equations that are stiff, sudden jumps, and how to find an equation from data. All of them begin with an `ItoProcess`.

One path, as exact as you want
------------------------------

`ItoProcess.simulate` makes as many steps as you say, and doesn't tell how wrong the path is. `solve_sde` takes the error that you want. It doubles the number of steps, always with
the same random pushes, until the path stays where it is:

>>> X = ItoProcess(lambda t, x: x - x**3, "0.5")
>>> path = solve_sde(X, 10, start=0, error="0.001", seed=1)
>>> path
<random path to t = 10 with 16384 steps (method: milstein), error about 0.0008>
>>> round(path(10), 2)
0.79

``path.points`` has all the points for a plot, and ``path.noise`` the Brownian motion behind it. For an equation with a formula you can compare:

>>> stock = ItoProcess.geometric("0.1", "0.4")
>>> path = solve_sde(stock, 1, start=1, error="0.001", seed=1)
>>> right = stock.solution(1)(1, path.noise(1))
>>> abs(path(1) - right) < 0.001
True

The noise
---------

A `BrownianPath` is one path of Brownian motion that you can look at as closely as you like. What you saw before never changes:

>>> W = BrownianPath(seed=1)
>>> end = W(1)
>>> middle = W(0.5)
>>> W(1) == end
True

Give one to `solve_sde` to use the same noise for two equations, or for several motions that belong together:

>>> two = ItoProcess(lambda t, x, y: [-x, -y], lambda t, x, y: [[1, 0], [0, 1]])
>>> path = solve_sde(two, 1, [0, 0], error="0.01", noise=BrownianPath(2, seed=1, correlation="0.95"))
>>> x, y = path(1)
>>> abs(x - y) < 0.5
True

Stiff equations
---------------

If something dies out very fast, the usual methods blow up unless their steps are tiny. `solve_sde` notices that and uses an implicit method:

>>> fast = ItoProcess(lambda t, x: -5000*(x - t), 1)
>>> path = solve_sde(fast, 1, 0, steps=100, seed=1)
>>> path.method, round(path(1), 1)
('implicit', 1.0)

The methods "implicit" and "tamed" work in `ItoProcess.simulate` and `ItoProcess.sample` too. "tamed" is quicker, and good for drifts like -x**3.

Jumps
-----

Prices crash, and machines break. A `JumpDiffusion` is an `ItoProcess` that also jumps at random times. This one is pulled back to 0, and gets a kick of 1 twice in a unit of time on
average:

>>> X = JumpDiffusion(ItoProcess(lambda t, x: -x, "0.5"), rate=2, size=1)
>>> X.mean(3, start=0), X.variance(3, start=0)
(1.9004258632642721140413151686998764467366008156232, 1.1222114038012503467740741866403312486220552104663)
>>> path = X.simulate(3, 0, seed=1)
>>> [round(t, 2) for t in X.jump_times(path)]
[0.07, 0.2, 0.53, 2.17, 2.46, 2.5]

The size of the jumps can be a `RandomVariable`, ``jump`` says what they do, and the rate can depend on the time and on X. `JumpDiffusion.merton` is a stock with crashes:

>>> stock = JumpDiffusion.merton("0.08", "0.2", rate="0.5", mean="-0.2", sd="0.1")
>>> ends = stock.sample(1, 100, count=4000, steps=10, seed=1)
>>> round(sum(ends)/4000), round(stock.mean(1, 100), 1)
(109, 108.3)

From data to an equation
------------------------

`fit_sde` finds the letters of an equation that make your data most likely. The data is a list of (time, value). Here it comes from known numbers, 2, 5 and 1:

>>> data = ItoProcess.ornstein_uhlenbeck(2, 5, 1).simulate(200, 5, steps=20000, seed=3)[::10]
>>> fit = fit_sde(ItoProcess.ornstein_uhlenbeck(), data, {"theta": 1, "m": 0, "sigma": 2})
>>> fit
<fit: theta = 1.94 +- 0.15, m = 4.966 +- 0.036, sigma = 0.993 +- 0.017>

Does the equation describe the data at all? ``chance`` looks at how normal the pushes were. It would be very small for a wrong one. And ``aic`` compares two equations, where less is
better:

>>> fit.chance() > 0.05
True
>>> simple = fit_sde(ItoProcess.brownian(), data, {"mu": 0, "sigma": 1})
>>> simple.aic > fit.aic
True

What to watch out for
---------------------

- Paths use floats. The error of `solve_sde` is an estimate from how much the last doubling changed, and no proof.
- If two motions push in ways that depend on their order, four times as many steps only halve the error. Then ask for 0.01 rather than 0.0001.
- For averages, don't make single paths very exact. `ItoProcess.expected` has formulas, and `multilevel_monte_carlo` is quicker.
- `fit_sde` is exact for `ItoProcess.brownian` and `ItoProcess.ornstein_uhlenbeck`. For others, the times between the data must be short. For a stock, fit the logarithm of the
  price to `ItoProcess.brownian`.
- What the drift is needs data over a long time. More rows in the same time only help for the noise.
