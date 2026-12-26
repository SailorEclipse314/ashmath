Measure theory
==============

.. currentmodule:: ashmath

A measure says how large a set is. `Measure` is one on the real numbers. It can have a density, single points with a weight,
and Cantor's strange part between the two:

>>> mu = Measure(lambda x: 2*x, "[0, 1]", atoms={3: 1})
>>> mu("[0, 0.5]"), mu(3), mu.total()
(Num('0.25'), Num('1'), Num('2'))
>>> mu.integral(lambda x: x)
Num('3.66666666666667')

Ready-made ones are `lebesgue_measure`, `dirac_measure`, `counting_measure`, `gaussian_measure` and `cantor_measure`, and
`stieltjes_measure` makes one from a function that goes up. They can be added and multiplied with numbers, and have the
methods ``cdf``, ``quantile``, ``moment``, ``pushforward``, ``convolve``, ``characteristic_function`` and more.

Lebesgue's integral
-------------------

`lebesgue_integral` can do functions that go to infinity, and says so if the integral is infinite:

>>> lebesgue_integral(lambda x: 1/sqrt(x), "(0, 1]")
Num('2')
>>> lebesgue_integral(lambda x: 1/x, "(0, 1]")
inf

It's built from `simple_approximation`, `level_set` and `distribution_function`, which you can use too. `essential_supremum`,
`decreasing_rearrangement` and `maximal_function` belong to the same family.

One measure and another
-----------------------

Lebesgue's decomposition splits a measure into a part with a density, single points, and the rest. ``radon_nikodym`` gives the
density of one measure to another:

>>> smooth, points, rest = (mu + cantor_measure()).lebesgue_decomposition()
>>> points, rest
(<measure: weight 1 at 3>, <measure: Cantor's measure on [0, 1]>)
>>> h = Measure(lambda x: x**2, "[0, 1]").radon_nikodym(lebesgue_measure("[0, 1]"))
>>> h(0.5)
Num('0.25')

`measure_distance` has four ways to say how far apart two measures are, and `relative_entropy` one more:

>>> measure_distance(dirac_measure(0), dirac_measure(3), "wasserstein")
Num('3')

Finitely many points
--------------------

On finitely many points all is exact. A `SigmaAlgebra` is made from some sets, and a `FiniteMeasure` has conditional
expectations, martingales, independence and entropy:

>>> algebra = SigmaAlgebra([1, 2, 3, 4], [[1], [1, 2]])
>>> len(algebra), [1, 2] in algebra, [3] in algebra
(8, True, False)
>>> die = FiniteMeasure.uniform(6)
>>> parity = SigmaAlgebra.from_function(6, lambda x: x % 2)
>>> die.conditional_expectation(lambda x: x, parity)[1]
Num('3')

`OuterMeasure` finds the measurable sets by Caratheodory's rule.

Fractals and maps
-----------------

>>> round(similarity_dimension([Num(1)/3, Num(1)/3]), 20)          # ln(2)/ln(3)
Num('0.6309297535714574371')
>>> Num(1)/4 in CantorSet()
True

`birkhoff_average` takes the mean along an orbit, and `transfer_operator` moves a density along with a map.

What to watch out for
---------------------

- Integrals are worked out to about 15 digits. If a function jumps or has a corner, name the place in ``breaks``.
- ``mu([a, b])`` isn't an interval. Write ``mu("[a, b]")`` or give a `RealSet`.
- All of the main theorems are in :doc:`functional_analysis`, under `analysis_theorem`.
