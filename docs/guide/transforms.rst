Transforms
==========

.. currentmodule:: ashmath

A function as waves
-------------------

`fourier_series` is for a function that repeats. A square wave:

>>> S = fourier_series(lambda x: 1 if x > 0 else -1, terms=5)
>>> S
<Fourier series up to n = 5: lambda x: 4*(sin(x) + sin(3*x)/3 + sin(5*x)/5)/pi()>

`fourier_transform` is for one that doesn't. Without a number you get a function:

>>> fourier_transform(lambda t: exp(-abs(t)))
lambda w: 2/(w**2 + 1)

If a function jumps, say where with ``breaks``, or the integral loses digits:

>>> fourier_transform(lambda t: 1 if abs(t) < 1 else 0, 2, breaks=[-1, 1])
Num('0.909297426825682')
>>> sin(2)
Num('0.90929742682568169539601986591174484270225497144789')

Data
----

`fft` is for a list of numbers. Which wave is in this data? Entry k belongs to k waves over the
whole length:

>>> data = [sin(2*pi()*3*k/16) for k in range(16)]
>>> sizes = [round(abs(z), 6) for z in fft(data)]
>>> [k for k in range(16) if sizes[k] > 1]
[3, 13]

3 and also 16 - 3, which is always so for real numbers. `power_spectrum` does all this for you, and
:doc:`Fourier analysis <fourier_analysis>` has much more for data, also windows, filters and wavelets.

Convolution of two lists is what multiplying polynomials does: (1 + 2x)(3 + 4x).

>>> convolve([1, 2], [3, 4])
[Num('3'), Num('10'), Num('8')]

A wave such as cos(t) doesn't die away, so its transform is made of spikes. `GeneralizedFunction` has them:

>>> fourier_transform(GeneralizedFunction(cos))
<generalized function of w: pi()*delta(w - 1) + pi()*delta(w + 1)>

Laplace
-------

>>> laplace_transform(lambda t: t * exp(-2*t))
lambda s: 1/(s + 2)**2
>>> inverse_laplace_transform(lambda s: 1/(s**2 + 4))
lambda t: sin(2*t)/2

It turns a differential equation into algebra. For y' + y = 1 with y(0) = 0, the transform Y obeys
s Y + Y = 1/s, so:

>>> inverse_laplace_transform(lambda s: 1/(s*(s + 1)))
lambda t: 1 - exp(-t)

The rest
--------

There are also `mellin_transform`, `hankel_transform`, `hilbert_transform`, `sine_transform` and
`cosine_transform`, each with its inverse.
