Itô calculus
============

.. currentmodule:: ashmath

A random path like that of `BrownianMotion` has a corner everywhere, so it has no derivative, and the usual rules of calculus fail. Itô calculus has rules that
work. They are used for prices, for particles in water, and wherever something is pushed at random all the time.

A random equation
-----------------

``dX = drift dt + diffusion dW`` says how X changes in a short time dt. The first part is what you expect, and dW is a random push, a normal variable with the variance dt. An
`ItoProcess` takes the two parts as functions of the time and of X. More inputs are letters for numbers that you don't know yet:

>>> X = ItoProcess(lambda t, X, mu, sigma: mu*X, lambda t, X, mu, sigma: sigma*X)
>>> X
<dX = X*mu dt + X*sigma dW>

This one is also `ItoProcess.geometric`, and there are `ItoProcess.ornstein_uhlenbeck`, `ItoProcess.square_root` and others.

The new rule
------------

How does a function of X change? The usual chain rule forgets something. Since a push dW has the size of ``sqrt(dt)``, its square is as large as dt and counts. So
Itô's formula has the second derivative too:

>>> X.ito(ln)
<dY = (mu - sigma**2/2) dt + sigma dW>
>>> ItoProcess.brownian(0, 1).ito(lambda W: W**2)
<dY = dt + 2*X dW>

Because ``ln(X)`` changes by numbers only, the equation can be solved:

>>> X.solution()
lambda t, W, x0, mu, sigma: x0*exp(t*mu - t*sigma**2/2 + W*sigma)

`ItoProcess.solution` finds such formulas on its own, also for others:

>>> ItoProcess(lambda t, x: x**3, lambda t, x: x**2).solution(1)
lambda t, W: -1/(W - 1)

If the part with dt is 0, the average never changes. That is a martingale, a fair game:

>>> ItoProcess.brownian(0, 1).is_martingale(lambda t, W: W**2 - t)
True

Integrals with dW
-----------------

`ito_integral` integrates from 0 to t. The usual rule would give ``W**2/2`` here:

>>> ito_integral(lambda W: W)
<integral of W dW = (W**2 - t)/2>

An integral like this is 0 on average, and its variance is an ordinary integral:

>>> J = ito_integral(lambda t, W: t*W)
>>> J.mean(), J.variance(2)
(0, 4)

Averages and densities
----------------------

Where is X after some time? For many equations the mean and the variance are exact, and for some you get the whole distribution:

>>> warm = ItoProcess.ornstein_uhlenbeck(pull=1, level=20, sd=2)          # a room that is kept at 20 degrees
>>> warm.mean(1, start=10)
16.321205588285576784044762298385391325541888689682
>>> warm.at(1, start=10)
<random variable: normal(16.3212, 1.31504)>
>>> warm.chance_before(22, 18, start=19)
0.313698952704013

The density changes by an ordinary partial differential equation, that of Fokker and Planck:

>>> ItoProcess(lambda t, x: x - x**3, 1).fokker_planck()
lambda t, x: x**3*partial(p, "x")(t, x) + 3*x**2*p(t, x) - x*partial(p, "x")(t, x) + partial(p, "x", "x")(t, x)/2 - p(t, x)

`ItoProcess.density` solves it with numbers, and `ItoProcess.stationary_density` is where it ends:

>>> ItoProcess(lambda t, x: x - x**3, 1).stationary_density()
lambda x: exp(x**2 - x**4/2)

Two rules for the same thing
----------------------------

In physics, equations are often meant in the sense of Stratonovich, for which the usual chain rule holds, but averages are harder. `ItoProcess.from_stratonovich` translates:

>>> ItoProcess.from_stratonovich(0, lambda t, x: x)
<dx = x/2 dt + x dW>

Prices of options
-----------------

A call lets you buy a stock later for a price that is fixed now. If the stock is `ItoProcess.geometric`, `black_scholes` tells what that is worth. Here for a stock of
100, a strike of 100, one year, 5 % interest and a volatility of 20 %:

>>> call = black_scholes(100, 100, 1, "0.05", "0.2")
>>> call
<option worth 10.4506, delta 0.6368>
>>> implied_volatility(12, 100, 100, 1, "0.05")          # what volatility gives the price 12?
0.24111689368216441635262629818152099128804657374427

`american_option` is for options that you can use at any time. It also has all ``Num.precision`` digits. For 50 that takes a few seconds, and minutes without the C++ core. Here
are 10:

>>> Num.precision = 10
>>> american_option(100, 100, 1, "0.05", "0.2")
6.090370591
>>> Num.precision = 50

Random paths
------------

`ItoProcess.simulate` draws a path, and `ItoProcess.sample` gives many values at one time:

>>> values = warm.sample(1, 10, count=5000, seed=1)
>>> round(sum(values)/5000, 1)
16.3

The :doc:`gallery <../gallery>` has pictures. For averages of anything else see :doc:`Monte Carlo methods <monte_carlo>`.
Paths with an error that you choose, stiff equations, jumps, and equations from data are on the page about
:doc:`stochastic differential equations <stochastic_differential_equations>`.

What to watch out for
---------------------

- `ItoProcess.brownian` and the others keep letters like mu and sigma for the numbers that you leave out. `ItoProcess.put` gives them numbers later.
- Most equations have no formula as a solution. Then `ItoProcess.solution` raises a ValueError, and you can still use averages, densities and paths.
- Paths and densities use floats, with about 3 right digits. `solve_sde` says how far off a path is.
- `black_scholes` takes the volatility as a constant. Real prices jump and change their volatility (`JumpDiffusion` has the jumps). This is mathematics, and no advice to buy anything.
