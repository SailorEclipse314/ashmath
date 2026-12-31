Scientist's toolbox
===================

.. currentmodule:: ashmath

From planning an experiment to the formula in the paper. It builds on :doc:`measurements <error_propagation>` and :doc:`tables <data_tables>`.

Fits with a full report
-----------------------

`fit_report` fits a curve to points that have uncertainties. Here is the decay of a radioactive sample. For counts, the uncertainty is their square root:

>>> hours, counts = [0, 1, 2, 3, 4, 5], [1003, 705, 487, 361, 242, 180]
>>> fit = fit_report(lambda t, N, k: N*exp(-k*t), hours, counts, start=[1000, 0.5], y_errors=[sqrt(n) for n in counts])
>>> print(fit)
N = 998 +- 26
k = 0.348 +- 0.012
chi_square = 0.7934 for 4 degrees of freedom, p = 0.9393
R^2 = 0.999068
correlations: N, k: 0.7121

A p-value close to 0 would mean that the curve is wrong, or that the uncertainties are too small. The parameters are Measurements that know how they are correlated, so you can go on calculating:

>>> ln(2)/fit["k"]
Measurement('1.993 +- 0.069')
>>> fit.predict(6)
Measurement('123.9 +- 7.0')

Points can also have errors in x (``x_errors``), and columns of a Table work directly. Without any uncertainties the scatter of the points tells how sure the parameters are. A whole number in place of the function means a polynomial of that degree.

`FitReport.interval` tries out how far a parameter can really move. For curves that aren't straight in their parameters, one end can be further away than the other:

>>> [round(end, 4) for end in fit.interval("k")]
[0.3245, 0.3716]

`FitReport.plot` shows the points, the curve and the band that the true curve is in.

Which curve is the right one? More parameters always get closer to the points, and `compare_fits` makes up for that:

>>> xs, ys = [0, 1, 2, 3, 4, 5, 6, 7], [1.1, 1.9, 3.2, 3.9, 5.1, 6.1, 6.8, 8.1]
>>> compare_fits({"line": fit_report(1, xs, ys), "parabola": fit_report(2, xs, ys)})["fit", "aic", "weight"]
fit            aic      weight
line      -20.7834    0.990618
parabola  -11.4644  0.00938241

Planning an experiment
----------------------

How many measurements in each group does it take to find a difference of half a standard deviation?

>>> sample_size(difference=0.5, deviation=1)
64

Which runs should you do? `factorial_design` has every combination. With a ``seed`` they come in random order:

>>> plan = factorial_design({"T [degC]": (20, 80), "p [bar]": (1, 5)}, copies=2)
>>> len(plan)
8

Then add the results, and `factor_effects` says what matters. Here both do, and heat helps more at a high pressure:

>>> done = plan.with_column("yield", [50, 70, 54, 90, 52, 71, 55, 88], "%")
>>> factor_effects(done, "yield")["effect", "size", "uncertainty"]
effect  size [%]  uncertainty [%]
T             27         0.790569
p             11         0.790569
T*p          7.5         0.790569

With many factors that's too many runs:

- `fractional_design` does a half, a quarter and so on, and `design_aliases` says what you can't tell apart then.
- `plackett_burman_design` finds the few factors that matter, 11 of them in 12 runs.
- `latin_square_design` and `block_design` take care of things that get in the way, such as days and machines.
- `latin_hypercube_design` spreads runs over a box, and `optimal_design` chooses the best ones for a formula of yours.

To find the best conditions, the result has to be allowed to bend. `central_composite_design` and `box_behnken_design` are made for that, and `response_surface` finds the top:

>>> t = central_composite_design({"x": (0, 10), "y": (0, 2)}, distance="face", center=2)
>>> t = t.with_column("z", lambda x, y: 100 - (x - 6)**2 - 5*(y - 1)**2 + x*y/10)
>>> response_surface(t, "z")
<response surface with a maximum of 100.6 at x = 6.053, y = 1.061>

LaTeX
-----

`to_latex` writes numbers, formulas, matrices, tables and fits for a paper:

>>> print(to_latex(derivative(lambda x: sin(x)/x)))
\frac{x \cos\left(x\right) - \sin\left(x\right)}{x^{2}}
>>> print(to_latex(fit))
\begin{tabular}{lr}
\hline
parameter & value \\
\hline
$N$ & $998 \pm 26$ \\
$k$ & $0.348 \pm 0.012$ \\
\hline
$\chi^2/\mathrm{df}$ & $0.7934/4$ \\
\hline
\end{tabular}

Notebooks
---------

In Jupyter and other notebooks, tables and plots show up by themselves when they are the last line of a cell. Call `notebook_math` once, and formulas, matrices and numbers with units look like in a book.
