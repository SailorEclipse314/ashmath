Measurements and error propagation
==================================

.. currentmodule:: ashmath

Nothing that you measure is exact. A `Measurement` is a number with its uncertainty, and maybe a unit. You calculate with it as with any other number, and the uncertainty goes along.

>>> length, time = Measurement("1.204 +- 0.003 m"), Measurement("2.202 +- 0.008 s")
>>> g = 4*pi()**2 * length/time**2
>>> g
Measurement('9.803 +- 0.075 m/s^2')
>>> sqrt(length), sin(Measurement("30 +- 1 deg"))
(Measurement('1.0973 +- 0.0014 m^(1/2)'), Measurement('0.500 +- 0.015'))

The uncertainty is the standard one: the true value is about 68% sure to be this close. ``"9.81(2)"`` and ``Measurement(9.81, "2%")`` work too.

Is that the value from the textbook? Below 2 standard uncertainties there is no reason to doubt it:

>>> round(g.sigmas_from("9.81 m/s^2"), 2)
0.1

Where the uncertainty comes from
--------------------------------

A Measurement remembers what it was made from. So something minus itself is exactly 0, and things that share an input are correlated:

>>> length - length
Measurement('0 m')
>>> round(measurement_correlation(length*time, length/time), 2)
-0.36

Two measurements that you write separately are independent. If their errors do belong together, say so with `correlated_measurements`.

With names, `Measurement.budget` shows what to improve first. Here it is the clock:

>>> length, time = Measurement("1.204 +- 0.003 m", name="length"), Measurement("2.202 +- 0.008 s", name="time")
>>> for name, part, percent in (4*pi()**2 * length/time**2).budget():
...     print(f"{name}: {percent:.1f}%")
time: 89.5%
length: 10.5%

Constants of nature bring their own uncertainty along when you wrap them, or when they are next to a Measurement:

>>> Measurement(electron_mass)
Measurement('(9.1093837139 +- 0.0000000028)e-31 kg')

From readings to a measurement
------------------------------

Repeated readings give the uncertainty by themselves. The display has a last digit, and the instrument an error of its own, which more readings don't make smaller:

>>> t = Measurement.from_readings([20.1, 20.3, 19.9, 20.2, 20.0], "degC", resolution=0.1, instrument=0.05)
>>> t
Measurement('20.100 +- 0.091 degC')

If you only know the limits of something, use `Measurement.between`:

>>> Measurement.between(9, 11, unit="V")
Measurement('10.00 +- 0.58 V')

`Measurement.interval` gives the ends for any chance. It knows that a few readings say little about their own scatter, and uses Student's t distribution for them.

`weighted_mean` puts several results for the same thing together, and says if they agree:

>>> w = weighted_mean(["10.1 +- 0.1", "10.4 +- 0.1"])
>>> w.mean, round(w.p_value, 3)
(Measurement('10.250 +- 0.071'), 0.034)

Any function
------------

`propagate_errors` works with every function, also with those that solve an equation or work out an integral. It uses the derivatives by all inputs:

>>> a, b = Measurement("2.00 +- 0.05"), Measurement("5.0 +- 0.1")
>>> propagate_errors(lambda a, b: find_root(lambda x: x**3 + a*x - b, 1), a, b)
Measurement('1.328 +- 0.016')

This treats the function as straight over the size of the uncertainty. When that's wrong, take `propagate_randomly`, which tries out random inputs. The square of 0 +- 1 is a good example, because the slope at 0 is 0:

>>> Measurement("0 +- 1")**2
Measurement('0')
>>> spread = propagate_randomly(lambda x: x**2, "0 +- 1", count=20000, seed=1)
>>> 0.95 < spread.mean < 1.05
True

Reports
-------

A Measurement prints with two digits of its uncertainty, and the value to the same place. `Measurement.report` has other ways:

>>> m = Measurement("0.0123456 +- 0.0000871 m")
>>> print(m.report("±"), m.report("()", digits=1), m.report("latex"), sep="\n")
0.012346 ± 0.000087 m
0.01235(9) m
0.012346 \pm 0.000087\,\mathrm{m}

.value and .uncertainty always have all digits.

Whole columns of measurements are in :doc:`data_tables`, and curves through them in :doc:`scientists_toolbox`.
