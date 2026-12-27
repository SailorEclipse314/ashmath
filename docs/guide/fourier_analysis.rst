Fourier analysis
================

.. currentmodule:: ashmath

:doc:`Transforms <transforms>` has the basics: `fourier_series`, `fourier_transform` and `fft`. This page is about what you can do
with them, and about waves in places where those three don't go.

Which frequencies are in this data?
-----------------------------------

`power_spectrum` says how strong each one is. Here a wave of 5 Hz and a weaker one of 12 Hz were measured 100 times a second:

>>> data = [sin(2*pi()*5*k/100) + sin(2*pi()*12*k/100)/2 for k in range(100)]
>>> S = power_spectrum(data, rate=100)
>>> [(f, round(p, 10)) for f, p in S.peaks()]
[(Num('5'), Num('0.5')), (Num('12'), Num('0.125'))]

If the waves don't fit the length of the data, their peaks spill over. A `window` such as ``window="hann"`` stops that. With
``length=`` it takes the average over shorter stretches, which is good for noise.

`frequency_filter` keeps only some of them, here those below 8 Hz:

>>> slow = frequency_filter(data, high=8, rate=100)
>>> round(slow[7] - sin(2*pi()*5*7/100), 40)
Num('0')

If the frequencies change with time, `short_time_fourier_transform` looks at one stretch after the other. This sound gets higher:

>>> chirp = [sin(2*pi()*(Num(k)/64)**2*8) for k in range(128)]
>>> S = short_time_fourier_transform(chirp, 32, rate=64)
>>> [int(f) for f in S.strongest()[1:-1]]
[4, 8, 12, 16, 20, 24, 28]

``S.powers()`` is the picture of it, a spectrogram, and ``S.inverse()`` gives the data back, also after you changed ``S.values``.
`analytic_signal` finds how loud a wave is at each moment.

Between the points
------------------

`trigonometric_interpolation` finds the slowest waves that go through data that repeats, as a formula:

>>> trigonometric_interpolation([3, 1, 1, 1])
<Fourier series up to n = 2: lambda x: 1.5 + cos(x) + cos(2*x)/2>

`resample` gives its values at another number of steps. For data that doesn't repeat, `sinc_interpolation` is Shannon's theorem.

Other transforms of lists
-------------------------

`fftn` is for grids, such as pictures. `dct` and `dst` use only cosines or only sines, each in four kinds, and
`walsh_hadamard_transform` only the numbers 1 and -1:

>>> walsh_hadamard_transform([1, 0, 1, 0, 0, 1, 1, 0])
[Num('4'), Num('2'), Num('0'), Num('-2'), Num('0'), Num('2'), Num('0'), Num('2')]

`number_theoretic_transform` works with whole numbers modulo a prime, without any rounding. Multiplying the transforms of two lists
gives their convolution, as always:

>>> a, b = number_theoretic_transform([1, 2, 0, 0]), number_theoretic_transform([3, 4, 0, 0])
>>> inverse_number_theoretic_transform([u*v for u, v in zip(a, b)])
[3, 10, 8, 0]

`cross_correlation` finds where one list fits another best, and `deconvolve` undoes a convolution.

Sums that don't overshoot
-------------------------

Next to a jump, the sums of a Fourier series swing past the function by about 9% of the jump, however many waves there are:

>>> S = fourier_series(lambda x: 1 if x > 0 else -1, terms=9)
>>> S(0.3)
Num('1.18020450546331')

Fejér's averages of the sums never do that:

>>> S.smoothed()(0.3)
Num('0.751513491569026')

``S.smoothed("lanczos")`` follows the function more closely, and there are others. The averages come from `fejer_kernel`, the
sums themselves from `dirichlet_kernel`, and `poisson_kernel` solves Laplace's equation in a disk. ``S.energy()`` adds up the
squares of the waves, which by Parseval's theorem goes to the average of f squared.

`poisson_summation` adds up a function at equal steps, and its Fourier transform at equal steps, which gives the same:

>>> s = poisson_summation(lambda t: 1/(1 + t**2))
>>> round(s.direct - s.waves, 45), round(s.waves - pi()/tanh(pi()), 45)
(Num('0'), Num('0'))

Spikes and steps
----------------

The integral for the Fourier transform of cos(t) doesn't settle. As a `GeneralizedFunction` it has one anyway, made of two spikes
(Dirac's delta), one at each of its frequencies:

>>> GeneralizedFunction(cos).fourier_transform()
<generalized function of w: pi()*delta(w - 1) + pi()*delta(w + 1)>
>>> unit_step().fourier_transform()
<generalized function of w: -I/w + pi()*delta(w)>

:doc:`Distribution theory <distribution_theory>` goes on from here, with several variables, products and equations.

Everything here is exact, as nothing is integrated. You can add and multiply them, also with ordinary functions made of powers and
waves, and take derivatives, where a jump becomes a spike:

>>> (unit_step() * cos).derivative() + unit_step() * sin
<generalized function of t: delta(t)>
>>> dirac_delta(2).pair(lambda t: t**3)
Num('8')

`pulse` goes up and down again, and `principal_value` is 1/t.

In space, `radial_fourier_transform` is for functions of the distance, such as the potential of a charge that is shielded:

>>> radial_fourier_transform(lambda r: exp(-r)/r)
lambda k: 4*pi()/(k**2 + 1)

Wavelets
--------

A wave goes on forever, so a Fourier transform shows which frequencies there are, but not where. A wavelet is a short wave. Its
copies in all sizes and at all places are a basis too:

>>> C = wavelet_transform([5, 5, 5, 5, 9, 9, 9, 9])
>>> [[round(v, 6) for v in level] for level in C.details]
[[Num('0'), Num('0'), Num('0'), Num('0')], [Num('0'), Num('0')], [Num('-5.656854')]]
>>> C.inverse() == [5, 5, 5, 5, 9, 9, 9, 9]
True

Smooth data has small numbers in ``C.details``, which you can leave out with ``C.threshold(size)``. ``C.denoised()`` takes away noise
but keeps jumps. The usual one is Haar's, with steps. ``"db2"`` to ``"db20"`` are Daubechies' smoother ones, and a `Wavelet` has
their values:

>>> W = Wavelet("db2")
>>> round(W.scaling_function(1) - (1 + sqrt(3))/2, 45)
Num('0')

`continuous_wavelet_transform` works with a function, for any size and place.

Groups and spheres
------------------

On a finite group the characters take the place of the waves. `group_fourier_series` splits any function on the group into one part
for each. For the ways to order three things, the parts are the average, the difference between even and odd orders, and
the rest:

>>> G = symmetric_group(3)
>>> S = group_fourier_series(dict(zip(G, [10, 4, 7, 1, 5, 3])), G)
>>> [round(v, 6) for v in S.energies()]
[Num('25'), Num('0'), Num('8.333333')]

On a sphere the waves are the spherical harmonics:

>>> S = spherical_harmonic_series(lambda theta, phi: cos(theta)**2, 2)
>>> S.c(2, 0), S(pi()/3, 1)
(Num('1.0568872793616'), Num('0.25'))
