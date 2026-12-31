Monte Carlo methods
===================

.. currentmodule:: ashmath

Some numbers are too hard for formulas, but you can try something out many times and take the average. That works in any number of dimensions. The error goes down
slowly: for one more digit you need 100 times as many tries. This page is mostly about how to do better.

An answer with an error
-----------------------

Throw darts at a square, and count those in the circle:

>>> darts = 4*monte_carlo_integral(lambda x, y: 1, (0, 1), (0, 1), where=lambda x, y: x*x + y*y < 1, method="random", seed=1)
>>> darts
<3.1378 +- 0.0052 from 100000 points>

Every answer is a `MonteCarloEstimate`, which knows its error. In 95 of 100 cases the true number is in its `MonteCarloEstimate.interval`. A seed makes sure that you get the same
points again. Without one, `set_seed` decides.

Integrals
---------

`monte_carlo_integral` takes a range for each variable. By default it uses Sobol's points, which are not quite random but very even, so the error is much smaller:

>>> f = lambda x, y, z: exp(-x*y*z)
>>> monte_carlo_integral(f, (0, 1), (0, 1), (0, 1), method="random", seed=1)
<0.89101 +- 0.00037 from 100000 points>
>>> monte_carlo_integral(f, (0, 1), (0, 1), (0, 1), seed=1)
<0.8912123 +- 0.0000063 from 65536 points>

If the function is almost 0 nearly everywhere, ``method="vegas"`` learns where the points matter:

>>> peak = lambda x, y, z: exp(-500*((x - 0.3)**2 + (y - 0.6)**2 + (z - 0.5)**2))
>>> monte_carlo_integral(peak, *[(0, 1)]*3, method="random", seed=1)
<0.000465 +- 0.000040 from 100000 points>
>>> monte_carlo_integral(peak, *[(0, 1)]*3, method="vegas", seed=1)
<0.0004960 +- 0.0000029 from 70000 points>

Ranges may go to infinity. `sobol_points`, `halton_points` and `latin_hypercube` give the points alone, and `discrepancy` measures how even they are.

Averages of random things
-------------------------

`monte_carlo_mean` takes a `RandomVariable`, or a function that returns a random thing. If you know the average of something similar, use it as a ``control``:

>>> set_seed(1)
>>> X = RandomVariable.normal(0, "0.5")
>>> monte_carlo_mean(exp, X)
<1.1337 +- 0.0060 from 10000 points>
>>> monte_carlo_mean(exp, X, control=lambda x: x + x**2/2, control_mean="0.125")
<1.13193 +- 0.00054 from 10000 points>

Something rare would need billions of tries. `importance_sampling` lets it happen often, and corrects for that:

>>> set_seed(1)
>>> normal = RandomVariable.normal()
>>> importance_sampling(lambda x: 1 if x > 5 else 0, normal, RandomVariable.normal(5, 1))
<2.916e-07 +- 6.9e-09 from 10000 points>

For an `ItoProcess`, `multilevel_monte_carlo` uses many rough paths and few exact ones, and stops when the error is as small as you want.

Points with a given density
---------------------------

Often you know a density only up to a factor, as in Bayesian statistics. Then you can walk around in a way that comes to each place as often as it should. `metropolis`
needs only the logarithm of the density:

>>> data = [4.1, 5.2, 6.3, 4.8, 5.6, 5.0]
>>> def log_density(m, s):
...     if s <= 0:
...         return None                      # impossible
...     return -len(data)*ln(s) - sum((x - m)**2 for x in data)/(2*s**2)
>>> chain = metropolis(log_density, [5, 1], count=5000, seed=1)
>>> chain
<chain of 5000 points, worth 161 independent ones>
>>> [f"{x:.2f}" for x in chain.interval(f=0)]        # the mean behind the data, with 95 % chance
['4.08', '6.14']

Neighbors in a chain are alike, so it is worth fewer points than it has. The error takes care of that. `hamiltonian_sample` goes further each time, for densities that are
smooth, and `gibbs_sample` changes one variable after the other.

Did it walk for long enough? Start from different places and compare. `gelman_rubin` is close to 1 if the chains agree:

>>> chains = [metropolis(log_density, [m, 1], count=3000, seed=m) for m in (2, 5, 8)]
>>> gelman_rubin(chains, 0) < 1.05
True

Searching and following
-----------------------

`simulated_annealing` looks for the best of very many things, such as the shortest way through many towns. At first it often accepts something worse, and later less and
less, like metal that cools down slowly.

`particle_filter` follows something that moves and that you see only roughly. It keeps a cloud of guesses:

>>> def move(x, random):
...     return x + 1 + random.gauss(0, 0.3)
>>> def weight(y, x):
...     return exp(-(y - x)**2/8)
>>> particle_filter(move, weight, [2.5, 0.8, 4.1, 3.0, 6.2, 5.9, 8.4, 7.1], lambda random: random.gauss(0, 1), seed=1)
<track after 8 signals: now 8.1 +- 0.8>

What to watch out for
---------------------

- For many millions of points, take `FloatArray.random` and :doc:`all cores or a graphics card <parallel_computing>`. `parallel_monte_carlo` runs any random experiment on all cores.
- For a smooth function of many variables, `tensor_train_integral` can give many more digits.
- The points are floats, so no answer has more than 15 digits. For few dimensions `integral` is far better.
- An error can only tell about what the points have seen. A narrow peak that no point found is missing in the answer and in the error.
- A chain can stay at one of several peaks. `gelman_rubin` shows that only if the starts are far apart.
- `uniform_sample` and others in :doc:`statistics <statistics>` give plain random numbers.
