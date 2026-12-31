Statistics and fitting
======================

.. currentmodule:: ashmath

Describing data
---------------

>>> data = [2, 4, 4, 4, 5, 5, 7, 9]
>>> mean(data), median(data), mode(data)
(5, 4.5, 4)
>>> variance(data)
4.5714285714285714285714285714285714285714285714286

`variance` and `standard_deviation` divide by n - 1, as you do for a sample. Their help says how to
divide by n.

Distributions
-------------

The names say what they are: ``normal_pdf`` is the density, ``normal_cdf`` the chance to be at most
x, and ``normal_quantile`` goes back from a chance to x. The others work in the same way.

>>> print(round(normal_cdf(2) - normal_cdf(-2), 6))
0.9545
>>> print(round(normal_quantile(0.975), 6))
1.959964
>>> binomial_pmf(3, 10, 0.5)
0.1171875

Tests
-----

Do these two groups have the same mean? A small p-value says that it isn't likely:

>>> result = t_test([5, 7, 6, 8], [9, 8, 10, 11])
>>> print(round(result.p_value, 5))
0.01669

For more than two groups there is `anova`, for counts `chi_square_test`, `binomial_test` and `fisher_exact_test`,
for variances `variance_test`, and for two things that you measured together `correlation_test`.

These tests expect data that is about normal, or a lot of it. If it isn't, `mann_whitney_test`, `wilcoxon_test`
and `kruskal_wallis_test` only look at the order of the numbers. Their p-values are exact if there isn't very much data:

>>> mann_whitney_test([19, 22, 16, 290, 24], [20, 11, 17, 12]).p_value
0.11111111111111111111111111111111111111111111111111

`permutation_test` works for any number that says how different two groups are:

>>> permutation_test([12, 15, 14, 18], [9, 11, 13, 10], lambda a, b: median(a) - median(b)).p_value
0.057142857142857142857142857142857142857142857142857

`kolmogorov_smirnov_test` checks if data comes from a distribution:

>>> data = [-0.3, 1.2, 0.8, 2.1, 0.4, 1.7]
>>> print(round(kolmogorov_smirnov_test(data, RandomVariable.normal()).p_value, 5))
0.07631

If you do many tests, a few have a small p-value just by luck. `adjust_p_values` corrects for that:

>>> adjust_p_values([0.01, 0.04, 0.03])
[0.03, 0.06, 0.06]

To say how big a number can be instead of testing one value, use `confidence_interval`. It is in
:doc:`probability`, with random variables, Bayes and other estimators.

Random numbers
--------------

After `set_seed` you always get the same ones:

>>> set_seed(1)
>>> first = normal_sample(1000, 100, 15)
>>> set_seed(1)
>>> first == normal_sample(1000, 100, 15)
True

A line through points
---------------------

>>> fit = linear_regression([1, 2, 3, 4], [2, 4, 5, 9])
>>> fit
<linear regression: y = -0.5 + 2.2*x>
>>> fit(5)
10.5

Any formula
-----------

`curve_fit` takes a function whose first input is x and whose others are what you want to know. The
last list is a first guess:

>>> growth = curve_fit(lambda x, a, b: a * exp(b*x), [0, 1, 2, 3], [2, 3, 5, 7], [1, 1])
>>> a, b = growth.parameters
>>> print(round(a, 5), round(b, 5))
2.08007 0.40948

Through all the points
----------------------

`interpolate` gives one polynomial. With many points it swings wildly in between, and then a
`spline` is better:

>>> interpolate([0, 1, 2], [1, 2, 5])
x**2 + 1
>>> s = spline([0, 1, 2, 3], [0, 1, 0, 1])
>>> s(1.5)
0.5

Points with uncertainties, and a full report about the fit, are in :doc:`scientists_toolbox`. Columns of data from a file are in :doc:`data_tables`.

If you have a function instead of points, see :doc:`approximation theory <approximation_theory>`.
