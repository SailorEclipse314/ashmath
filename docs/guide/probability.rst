Probability
===========

.. currentmodule:: ashmath

Random variables
----------------

A `RandomVariable` is a number that you don't know yet, but whose chances you know. You can calculate with
it like with a number. What comes out is a random variable again:

>>> a, b = RandomVariable.die().copies(2)
>>> total = a + b
>>> probability(total == 7)
Num('0.16666666666666666666666666666666666666666666666667')
>>> total.mean(), total.support()
(Num('7'), (Num('2'), Num('12')))

``copies`` makes independent ones. The same variable stays the same: ``a + a`` is twice one die, not two dice.

>>> (a + a).variance(), (a + b).variance()
(Num('11.666666666666666666666666666666666666666666666667'), Num('5.8333333333333333333333333333333333333333333333333'))

There are ready-made ones for the usual distributions, and you can give your own chances as a dict or your own
density as a function:

>>> X = RandomVariable.normal(100, 15)
>>> print(round(probability((X > 85) & (X < 115)), 6))
0.682689
>>> prize = RandomVariable({0: 0.9, 10: 0.09, 500: 0.01})
>>> prize.mean()
Num('5.9')
>>> T = RandomVariable(lambda x: 2*x, on=(0, 1))
>>> T.mean()
Num('0.666666666667')

If ashmath knows the distribution of a sum or another mix, the answer has all digits:

>>> Z = RandomVariable.normal().copies(3)
>>> sum(z**2 for z in Z)
<random variable: gamma(1.5, 2)>
>>> X + 2*RandomVariable.normal(10, 4)
<random variable: normal(120, 17)>

Else it works out integrals, and then you get about 12 digits:

>>> U, V = RandomVariable.uniform(), RandomVariable.exponential(1)
>>> probability(U * V > 1)
Num('0.148495506776')
>>> largest(U, V).mean()
Num('1.13212055883')

What a variable can tell you
----------------------------

Besides ``mean``, ``variance`` and ``standard_deviation`` there are ``quantile``, ``interval``, ``moment``,
``skewness``, ``kurtosis``, ``cumulant``, ``entropy``, ``pdf``, ``pmf``, ``cdf`` and ``sample``.

>>> wait = RandomVariable.exponential(5)
>>> print(round(wait.quantile(0.9), 6))
11.512925
>>> wait.moment(3)
Num('750')

A generating function holds all moments at once. Its derivatives at 0 are the moments:

>>> M = wait.moment_generating_function()
>>> M
lambda t: 1/(1 - 5*t)
>>> derivative(M, 3)(0)
Num('750')

A mean that doesn't exist gives an error rather than a wrong number:

>>> RandomVariable.cauchy().mean()
Traceback (most recent call last):
    ...
ArithmeticError: this mean is infinite, or there is none

If you know something
---------------------

``given`` says what you know. For a chance and for a mean:

>>> probability(a == 6, given=a + b >= 10)
Num('0.5')
>>> expectation(a, given=a + b >= 10)
Num('5.3333333333333333333333333333333333333333333333333')

``X.given`` gives a new variable. It also works for an exact value of a continuous one:

>>> X, Y = RandomVariable.normal().copies(2)
>>> X.given(X + Y == 2).mean()
Num('1')

An exponential waiting time doesn't remember how long you have waited already:

>>> probability(wait > 8, given=wait > 3) == probability(wait > 5)
True

Bayes
-----

`bayes` turns chances around. One person in 1000 has an illness, and the test for it is right for 99 % of the ill and
98 % of the healthy. It says ill. Are you?

>>> now = bayes({"ill": 0.001, "healthy": 0.999}, {"ill": 0.99, "healthy": 0.02})
>>> print(round(now["ill"], 4))
0.0472

`posterior` does the same for an unknown number. Here it is the chance that a coin shows heads, after 7 heads
in 10 throws:

>>> coin = posterior(RandomVariable.uniform(), [1]*7 + [0]*3, "coin")
>>> coin
<random variable: beta(8, 4)>
>>> probability(coin > 0.5)
Num('0.88671875')

Several variables at once
-------------------------

A `JointDistribution` has variables that depend on each other. Give it a dict, a density, or the means and
covariances of normal ones:

>>> X, Y = JointDistribution.normal([0, 0], [[1, 0.6], [0.6, 1]])
>>> X.correlation(Y)
Num('0.6')
>>> (X - Y).variance()
Num('0.8')
>>> Y.given(X == 2).mean()
Num('1.2')

A random point in a triangle. ``where`` says where the density is above 0:

>>> x, y = JointDistribution(lambda x, y: 2, on=[(0, 1), (0, 1)], where=lambda x, y: x + y < 1)
>>> x.covariance(y)
Num('-0.0277777777778')

If a density jumps, always say where, with ``where`` or ``breaks``. An integral over a jump that ashmath doesn't
know about is slow or fails.

What data says
--------------

`fit_distribution` finds the distribution of a kind that fits data best:

>>> data = [3, 8, 1, 12, 6]
>>> fit_distribution(data, "exponential")
<random variable: exponential(6)>

`maximum_likelihood` does it for any model with unknown numbers. It also says about how far they can be off:

>>> fit = maximum_likelihood(data, lambda x, rate: rate*exp(-rate*x), start=1)
>>> print(round(fit.values, 6), round(fit.errors, 6))
0.166667 0.074536

`confidence_interval` gives the numbers that fit with the data, and `bootstrap` does so for any number that you
work out from data:

>>> low, high = confidence_interval(data)
>>> print(round(low, 3), round(high, 3))
0.659 11.341
>>> set_seed(1)
>>> bootstrap(data, median, count=200).interval
(Num('1'), Num('12'))

`fisher_information` says how much one number of data can tell at most. The hypothesis tests are in
:doc:`statistics`, and measures without a density are in :doc:`measure_theory`.

Random things that go on in time, such as Markov chains, queues and Brownian motion, are on the page about :doc:`stochastic processes <stochastic_processes>`.
If a chance or an average is too hard to work out, :doc:`Monte Carlo methods <monte_carlo>` find it with random points.
