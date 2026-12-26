"""ashmath.fourier_analysis: lists, signals, sums, spikes and steps, wavelets, groups and spheres."""

from checks import close, raises, run

from ashmath import *

HALF = Num("0.5")


def wave(top, n):
    """e**(-2 pi i top/n)"""
    return exp(-2 * pi() * I * top / n)


# lists.py

def test_grids():
    x = [[Num(3 * i + j * j % 5, i * j) for j in range(5)] for i in range(4)]
    X = fftn(x)
    straight = [[sum((x[i][j] * wave(i * k, 4) * wave(j * l, 5) for i in range(4) for j in range(5)), Num(0))
                 for l in range(5)] for k in range(4)]
    close(X, straight)
    close(ifftn(X), x)
    cube = [[[i + 2 * j - k * k for k in range(3)] for j in range(2)] for i in range(4)]
    close(ifftn(fftn(cube)), cube)
    close(fftn([1, 2, 3, 4]), fft([1, 2, 3, 4]))
    assert fftn(Matrix([[1, 2], [3, 4]])) == [[10, -2], [-4, 0]]
    raises(ValueError, fftn, [[1, 2], [3]])
    raises(ValueError, fftn, [[]])
    raises(TypeError, fftn, 3)


def test_order_of_frequencies():
    assert fft_frequencies(5) == [0, Num("0.2"), Num("0.4"), Num("-0.4"), Num("-0.2")]
    for n in (1, 4, 5):
        f = fft_frequencies(n)
        assert fftshift(f) == sorted(f) and ifftshift(fftshift(f)) == f
    assert fftshift([[1, 2], [3, 4]]) == [[4, 3], [2, 1]]
    raises(ValueError, fft_frequencies, 0)
    raises(ValueError, fft_frequencies, 4, 0)


def test_cosines_and_sines():
    x = [Num(3), Num(-1, 2), Num("0.5"), Num(4), Num(1)]
    n = len(x)
    ends = lambda j, places: HALF if j in places else 1
    cosines = {1: lambda j, k: cos(pi() * j * k / (n - 1)) * ends(j, (0, n - 1)),
               2: lambda j, k: cos(pi() * (2 * j + 1) * k / (2 * n)),
               3: lambda j, k: cos(pi() * j * (2 * k + 1) / (2 * n)) * ends(j, (0,)),
               4: lambda j, k: cos(pi() * (2 * j + 1) * (2 * k + 1) / (4 * n))}
    sines = {1: lambda j, k: sin(pi() * (j + 1) * (k + 1) / (n + 1)),
             2: lambda j, k: sin(pi() * (2 * j + 1) * (k + 1) / (2 * n)),
             3: lambda j, k: sin(pi() * (j + 1) * (2 * k + 1) / (2 * n)) * ends(j, (n - 1,)),
             4: lambda j, k: sin(pi() * (2 * j + 1) * (2 * k + 1) / (4 * n))}
    for there, back, table in ((dct, idct, cosines), (dst, idst, sines)):
        for kind, f in table.items():
            close(there(x, kind), [sum((v * f(j, k) for j, v in enumerate(x)), Num(0)) for k in range(n)])
            close(back(there(x, kind), kind), x)
    assert all(v.is_real() for v in dct([1, 2, 3]))
    raises(ValueError, dct, [1, 2], 5)
    raises(ValueError, dct, [1], 1)


def test_convolutions():
    for n in (5, 40):
        a, b = [k * k % 7 - 2 for k in range(n)], [3 - k % 4 for k in range(n)]
        straight = [sum(a[j] * b[(k - j) % n] for j in range(n)) for k in range(n)]
        close(circular_convolution(a, b), straight)
    raises(ValueError, circular_convolution, [1, 2], [1])
    a, b = [1, I, 2], [3, 1 - I]
    c = cross_correlation(a, b)
    assert sorted(c) == [-1, 0, 1, 2]
    for k, v in c.items():
        close(v, sum((Num(a[j + k]) * Num(b[j]).conjugate() for j in range(2) if 0 <= j + k < 3), Num(0)))
    a, b = [2, -1, 0, 5], [4, 0, 3]
    assert deconvolve(convolve(a, b), b) == (a, [0] * 6)
    quotient, rest = deconvolve([1, 2, 3, 4], [1, 1])
    close([u + v for u, v in zip(convolve(quotient, [1, 1]), rest)], [1, 2, 3, 4])
    raises(ValueError, deconvolve, [1, 2], [0, 1])


def test_walsh_hadamard():
    x = [3, 1, -4, 1, 5, 9, 2, 6]
    assert walsh_hadamard_transform(x) == [
        sum((-1) ** bin(j & k).count("1") * v for j, v in enumerate(x)) for k in range(8)]
    assert inverse_walsh_hadamard_transform(walsh_hadamard_transform(x)) == x
    raises(ValueError, walsh_hadamard_transform, [1, 2, 3])


def test_number_theoretic():
    for n, p in ((12, 13), (8, 998244353), (7, 29)):
        x = [(5 * k * k + 1) % p for k in range(n)]
        r = pow(int(primitive_root(p)), (p - 1) // n, p)
        X = number_theoretic_transform(x, p)
        assert X == [sum(v * pow(r, j * k, p) for j, v in enumerate(x)) % p for k in range(n)]
        assert inverse_number_theoretic_transform(X, p) == x
    a, b = [1, 2, 3, 4, 0, 0, 0, 0], [5, 6, 7, 0, 0, 0, 0, 0]
    product = [u * v for u, v in zip(number_theoretic_transform(a), number_theoretic_transform(b))]
    assert inverse_number_theoretic_transform(product) == convolve(a[:4], b[:3]) + [0, 0]
    raises(ValueError, number_theoretic_transform, [1, 2, 3], 5)
    raises(ValueError, number_theoretic_transform, [1, 2], 9)


# signals.py

def test_windows():
    for name in ("rectangular", "triangular", "welch", "sine", "hann", "hamming", "blackman", "blackman-harris",
                 "gaussian", "kaiser"):
        w = window(name, 9, symmetric=True)
        close(w, w[::-1])
        close(w[4], 1)
        close(window(name, 8), w[:8])
    close(window("kaiser", 3, shape=2)[0], 1 / besseli(0, 2))
    raises(ValueError, window, "door", 4)
    raises(ValueError, window, "hann", 4, 3)


def test_power_spectrum():
    x = [Num(k * k % 11 - 4) for k in range(30)]
    for data in (x, x[:29], [v + I * k for k, v in enumerate(x)]):
        S = power_spectrum(data)                                      # Parseval
        close(S.total(), sum(abs(v) ** 2 for v in data) / len(data))
        assert S.frequencies == sorted(S.frequencies)
    # one-sided: the average of the square is a**2/2, with any window that fits
    data = [3 * sin(2 * pi() * 8 * k / 64) for k in range(64)]
    close(power_spectrum(data, rate=64).peaks()[0], (8, Num(9) / 2))
    close(power_spectrum(data, rate=64, window="hann").total(7, 9), Num(9) / 2)
    close(power_spectrum(data, rate=64, length=16).peaks(1)[0], (8, Num(9) / 2))
    up = power_spectrum([exp(-2 * pi() * I * 3 * k / 16) for k in range(16)], rate=16)
    close(up.peaks(1)[0], (-3, 1))
    raises(ValueError, power_spectrum, [1, 2], 0)
    raises(ValueError, power_spectrum, [1, 2], 1, "hann", 3)


def test_short_time():
    x = [Num(k * k % 13 - 6) for k in range(50)]
    for data in (x, [v * (1 + I) + k for k, v in enumerate(x)]):
        for length, step, name in ((8, None, "hann"), (9, 3, "hamming"), (7, 7, "rectangular")):
            close(short_time_fourier_transform(data, length, step, name).inverse(), data)
    S = short_time_fourier_transform([sin(2 * pi() * 4 * k / 32) for k in range(96)], 16, rate=32)
    assert S.strongest()[1:-1] == [4] * (len(S.times) - 2) and S.times[1] == Num("0.25")
    assert len(S.powers()) == len(S.frequencies) == 9 and len(S.powers()[0]) == len(S.times)
    raises(ValueError, short_time_fourier_transform, x, 8, 8, "hann")            # hann is 0 at its start


def test_changing_data():
    slow, fast = ([sin(2 * pi() * f * k / 40 + 1) for k in range(40)] for f in (3, 11))
    both = [a + b for a, b in zip(slow, fast)]
    close(frequency_filter(both, high=7, rate=40), slow)
    close(frequency_filter(both, low=7, rate=40), fast)
    close(frequency_filter(both, 10, 12, rate=40, stop=True), slow)
    raises(ValueError, frequency_filter, both)
    f = lambda t: 2 + cos(2 * pi() * t) - 3 * sin(4 * pi() * t)
    for n, m in ((6, 9), (9, 6), (5, 20), (12, 5), (8, 8), (7, 14)):
        close(resample([f(Num(k) / n) for k in range(n)], m), [f(Num(k) / m) for k in range(m)])
    for n in (4, 5):
        x = [Num(k * k % 5) for k in range(n)]
        close(resample(x, 3 * n)[::3], x)
    data = [cos(2 * pi() * 3 * k / 20) for k in range(20)]
    close(analytic_signal(data), [exp(2 * pi() * I * 3 * k / 20) for k in range(20)])
    raises(ValueError, analytic_signal, [I, 1])


def test_curves_between_points():
    for x, lower, upper in (([1, 4, 2, 8, 5, 7], 0, None), ([3, 1, 4, 1, 5], -1, 2), ([2], 0, 1), ([1, I, 2], 0, 3)):
        S = trigonometric_interpolation(x, lower, upper)
        period = 2 * pi() if upper is None else Num(upper - lower)
        close([S(lower + k * period / len(x)) for k in range(len(x))], x)
        close(S(lower + period), x[0])
        close(S.formula()(HALF), S(HALF), 40)
    assert repr(derivative(trigonometric_interpolation([1, 0, -1, 0]))) == "lambda x: -sin(x)"
    f = sinc_interpolation([1, 3, 2], spacing=2, start=1)
    close([f(1), f(3), f(5), f(7), f(-1)], [1, 3, 2, 0, 0])
    close(f(2), (1 + 3) * 2 / pi() - 2 * 2 / (3 * pi()))


# sums.py, and what is new in FourierSeries

def test_kernels():
    for n, x in ((0, 1), (4, 2), (7, Num("0.3"))):
        close(dirichlet_kernel(n, x), sin((n + HALF) * x) / sin(Num(x) / 2))
        close(fejer_kernel(n, x), sum((dirichlet_kernel(k, x) for k in range(n + 1)), Num(0)) / (n + 1))
    close(poisson_kernel(HALF, 1), 1 + 2 * sum((HALF ** k * cos(k) for k in range(1, 170)), Num(0)))
    raises(ValueError, dirichlet_kernel, -1, 0)


def test_smoothed_series():
    square = fourier_series(lambda x: 1 if x > 0 else -1, terms=9)
    top = max(square(Num(k) / 50) for k in range(1, 50))
    assert top > Num("1.17")                                          # Gibbs
    fejer = square.smoothed()
    assert all(0 < fejer(Num(k) / 10) < 1 for k in range(1, 31))
    # it is the average of f(x - t) times the kernel
    right = integral(1 - pi(), 1, lambda t: fejer_kernel(9, t)) - integral(1, 1 + pi(), lambda t: fejer_kernel(9, t))
    close(fejer(1), right / (2 * pi()), 13)
    t = Num(3) / 10
    b = square.b(3)
    close([square.smoothed(m).b(3) for m in ("fejer", "riesz", "lanczos", "vallee poussin")],
          [b * (1 - t), b * (1 - t * t), b * sin(pi() * t) / (pi() * t), b], 14)
    close(square.smoothed("abel", r=HALF).b(3), b / 8, 14)
    close(square.smoothed(terms=4).b(5), 0)
    raises(ValueError, square.smoothed, "abel")
    raises(ValueError, square.smoothed, "fejer", None, HALF)
    raises(ValueError, square.smoothed, "best")


def test_energy():
    S = fourier_series(lambda x: x, terms=3)                          # b_n**2/2 = 2/n**2
    close(S.energy(), 2 + HALF + Num(2) / 9, 14)
    close(pi() ** 2 / 3 - S.energy(12), 2 * (zeta(2) - sum(1 / Num(n) ** 2 for n in range(1, 13))), 13)


def test_poisson_summation():
    for f, period, shift in ((lambda t: exp(-t**2), 1, 0), (lambda t: exp(-t**2), 2, Num("0.3")),
                             (lambda t: 1 / (1 + t**2), 1, 0), (lambda t: exp(-abs(t)), 1, 0)):
        s = poisson_summation(f, period, shift)
        close(s.direct, s.waves, 40)
    close(s.direct, 1 / tanh(HALF), 40)                               # of exp(-abs(t))
    raises(ValueError, poisson_summation, exp, 0)


def test_radial():
    bell = lambda r: exp(-r**2)
    for n in (1, 2, 3, 5):
        close(radial_fourier_transform(bell, 1, n), sqrt(pi()) ** n * exp(-Num(1) / 4), 14)
    ball = lambda k: 4 * pi() * (sin(k) - k * cos(k)) / Num(k) ** 3
    close(radial_fourier_transform(lambda r: 1 if r < 1 else 0, 2, breaks=[1]), ball(2), 14)
    assert "k" in repr(radial_fourier_transform(bell))
    raises(ValueError, radial_fourier_transform, bell, 0)
    raises(ValueError, radial_fourier_transform, bell, 1, 0)


# generalized_functions.py

def g(f):
    return GeneralizedFunction(f)


def some():
    return [g(lambda t: (t - 1)**2 * cos(2 * t + 1)), g(lambda t: abs(t - 1) * abs(t + 2)), g(lambda t: 1 / (2 * t - 1)**2),
            dirac_delta(HALF, 2) * (2 + 3 * I), unit_step(1) * sin, pulse(-1, 2) * (lambda t: t**2), g(7),
            principal_value(2) * (lambda t: exp(3 * I * t)), dirac_delta(1, 3) * (lambda t: exp(2 * I * t) * t)]


def test_there_and_back():
    for G in some():
        F = G.fourier_transform()
        assert F.inverse_fourier_transform() == G, G
        assert G.derivative().fourier_transform() == F * (lambda w: I * w), G
        assert G.shift(2).fourier_transform() == F * (lambda w: exp(-2 * I * w)), G
        assert (G * (lambda t: exp(3 * I * t))).fourier_transform() == F.shift(3), G
        assert G.mirror().mirror() == G and G.mirror().fourier_transform() == F.mirror()


def test_pairing():
    """The integral of F times f must be that of G times the transform of f. This checks each formula by integrals."""
    f = lambda t: exp(-(t - HALF)**2)
    f_hat = lambda w: sqrt(pi()) * exp(-w**2 / 4 - I * w / 2)
    for G in (g(1), g(lambda t: t**2), dirac_delta(1), dirac_delta(1, 1), unit_step(1), g(abs), principal_value(),
              principal_value(1, 2), g(lambda t: t * cos(t)), pulse(0, 1)):
        close(G.fourier_transform().pair(f), G.pair(f_hat), 12)
        close(G.derivative().pair(f), -G.pair(derivative(f)), 12)     # integration by parts


def test_values():
    box = pulse(-1, 2) * (lambda t: t**2 + 1)
    close([box(-2), box(0), box(1), box(3), box(2)], [0, 1, 2, 0, HALF * 5])
    close(g(lambda t: abs(t - 1) * abs(t + 2))(-3), 4)
    assert dirac_delta(2)(1) == 0
    raises(ValueError, dirac_delta(2), 2)
    raises(ValueError, principal_value(), 0)
    close(pulse(-1, 1).fourier_transform()(3), fourier_transform(lambda t: 1 if abs(t) < 1 else 0, 3, breaks=[-1, 1]), 14)
    assert dirac_delta(3, 1).spikes() == [(3, 1, 1)]


def test_rules_of_spikes():
    t = g(lambda t: t)
    assert t * dirac_delta() == 0 and t * principal_value() == 1 and t * t * principal_value(0, 3) == principal_value()
    assert dirac_delta(1) * cos == cos(1) * dirac_delta(1)
    assert dirac_delta(1, 1) * sin == sin(1) * dirac_delta(1, 1) - cos(1) * dirac_delta(1)
    assert unit_step().derivative() == dirac_delta() and g(abs).derivative(2) == 2 * dirac_delta()
    assert unit_step(1) * dirac_delta(2) == dirac_delta(2) and unit_step(2) * dirac_delta(1) == 0
    assert unit_step(1) - unit_step(2) == pulse(1, 2) and pulse(0, 2) * pulse(1, 3) == pulse(1, 2)
    assert dirac_delta(1).convolve(dirac_delta(2)) == dirac_delta(3)
    assert dirac_delta(1, 1).convolve(sin) == g(lambda t: cos(t - 1))
    raises(ValueError, lambda: dirac_delta() * dirac_delta())
    raises(ValueError, lambda: dirac_delta() * unit_step())
    raises(ValueError, lambda: unit_step().convolve(unit_step()))
    raises(ValueError, GeneralizedFunction, exp)
    raises(ValueError, GeneralizedFunction, lambda t: exp(-t**2))


def test_in_fourier_transform():
    assert fourier_transform(g(cos)) == pi() * (dirac_delta(1) + dirac_delta(-1))
    close(fourier_transform(unit_step(), 2), -I / 2)
    assert repr(inverse_fourier_transform(dirac_delta(3))) == "<generalized function of t: 0.5*exp(3*I*t)/pi()>", \
        inverse_fourier_transform(dirac_delta(3))


# wavelets.py

def test_filters():
    close(Wavelet("haar").low, [1 / sqrt(2)] * 2)
    r = sqrt(3)
    close(Wavelet("db2").low, [c / (4 * sqrt(2)) for c in (1 + r, 3 + r, 3 - r, 1 - r)])
    a, b = sqrt(10), sqrt(5 + 2 * sqrt(10))                           # the known formula for db3
    close(Wavelet("db3").low, [c / (16 * sqrt(2)) for c in (1 + a + b, 5 + a + 3 * b, 10 - 2 * a + 2 * b,
                                                            10 - 2 * a - 2 * b, 5 + a - 3 * b, 1 + a - b)])
    for n in (5, 12, 20):
        W = Wavelet(f"db{n}")
        h, high = W.low, W.high
        assert len(h) == 2 * n
        for m in range(n):
            close(sum((h[k] * h[k + 2 * m] for k in range(2 * n - 2 * m)), Num(0)), 1 if not m else 0, 43)
        # its first moments are 0 (compared with the size of what is added up)
        for k in range(n):
            terms = [c * Num(j) ** k for j, c in enumerate(high)]
            assert abs(sum(terms, Num(0))) < Num("1e-40") * max(abs(v) for v in terms)
    own = Wavelet(Wavelet("db3").low)
    assert own.vanishing_moments() == 3
    raises(ValueError, Wavelet, "db21")
    raises(ValueError, Wavelet, [1, 1])


def test_wavelet_functions():
    W = Wavelet("db2")
    r = sqrt(3)
    close([W.scaling_function(k) for k in (0, 1, 2, 3)], [0, (1 + r) / 2, (1 - r) / 2, 0])
    h = W.low
    for x in (Num("0.3"), Num(5) / 4, Num("2.71")):                   # its equation, also between binary fractions
        close(W.scaling_function(x), sqrt(2) * sum((c * W.scaling_function(2 * x - k) for k, c in enumerate(h)), Num(0)), 40)
        close(sum((W.scaling_function(x + k) for k in range(-3, 4)), Num(0)), 1, 40)
    for level in (0, 3):
        for x, phi, psi in W.table(level):
            close([phi, psi], [W.scaling_function(x), W(x)], 40)
    close([Wavelet()(Num("0.2")), Wavelet()(Num("0.7")), Wavelet()(2)], [1, -1, 0])
    points = Wavelet("db4").table(7)                                  # orthonormal
    step = Num(1) / 128
    close([sum(p * p for _, p, _ in points) * step, sum(q * q for _, _, q in points) * step,
           sum(p * q for _, p, q in points) * step], [1, 1, 0], 4)


def test_wavelet_transform():
    x = [Num(k * k % 23 - 9, k % 3) for k in range(48)]
    for name, levels in (("haar", None), ("db2", None), ("db5", 1), ("db20", 4)):
        C = wavelet_transform(x, name, levels)
        close(C.inverse(), x, 42)
        close(sum(C.energies()), sum(abs(v) ** 2 for v in x), 42)
    assert len(wavelet_transform(range(16)).details) == 4
    line = wavelet_transform([3 * k + 1 for k in range(32)], "db2", 1).details[0]
    close(line[:-1], [0] * 15, 42)                                    # it doesn't see a line, but the jump at the end
    assert abs(line[-1]) > 1
    C = wavelet_transform([1, 2, 3, 4], levels=1)
    close(C.threshold(1).inverse(), [Num("1.5"), Num("1.5"), Num("3.5"), Num("3.5")])
    close(C.threshold(HALF, soft=True).details[0][0], HALF - 1 / sqrt(2))
    raises(ValueError, wavelet_transform, [1, 2, 3])
    raises(ValueError, wavelet_transform, [1, 2, 3, 4], "haar", 3)


def test_continuous_wavelets():
    # of a bell curve exp(-t**2/2) with the mexican hat of scale a: known from their Fourier transforms
    for a, b in ((1, 0), (2, 1)):
        s = 1 + Num(a) ** 2
        right = sqrt(a) * 2 / (sqrt(3) * root(pi(), 4)) * a**2 * sqrt(2 * pi()) / s ** (3 * HALF) \
            * (1 - Num(b)**2 / s) * exp(-Num(b)**2 / (2 * s))
        close(continuous_wavelet_transform(lambda t: exp(-t**2 / 2), a, b), right, 13)
    v = continuous_wavelet_transform(lambda t: exp(3 * I * t), 2, 1, "morlet")
    close(v, sqrt(2) * sqrt(2 * pi()) / root(pi(), 4) * exp(3 * I) * (1 - exp(Num(-36))), 13)
    step = continuous_wavelet_transform(lambda t: 1 if t > 0 else 0, 1, 1, breaks=[0])
    close(step, 2 / (sqrt(3) * root(pi(), 4)) * exp(-HALF), 13)
    raises(ValueError, continuous_wavelet_transform, sin, 0, 0)
    raises(ValueError, continuous_wavelet_transform, sin, 1, 0, "haar")


# groups_and_spheres.py

def test_groups():
    G = cyclic_group(6)
    values = [3, 1, 4, 1, 5, 9]
    S = group_fourier_series(dict(zip(G, values)), G)
    # the same numbers as fft/n, in another order
    key = lambda z: (round(z.real, 30), round(z.imag, 30))
    close(sorted(S.coefficients(), key=key), sorted([v / 6 for v in fft(values)], key=key), 40)
    for G in (symmetric_group(3), quaternion_group(), alternating_group(4)):
        numbers = {x: Num(k * k % 7, k % 2) for k, x in enumerate(G)}
        S = group_fourier_series(numbers, G)
        close([S(x) for x in G], list(numbers.values()), 42)
        close(sum(S.energies()), sum(abs(v) ** 2 for v in numbers.values()) / G.order(), 42)
        first, last = S.part(0), S.part(len(S.characters) - 1)
        close(sum((first[x] * last[x].conjugate() for x in G), Num(0)), 0, 42)
        chi = S.characters[-1]                                        # a character is its own part
        close(list(group_fourier_series(chi, G).part(len(S.characters) - 1).values()), [chi(x) for x in G], 42)
    raises(ValueError, group_fourier_series, {"a": 1}, G)
    raises(TypeError, group_fourier_series, {}, 5)


def test_spheres():
    f = lambda theta, phi: 2 * spherharm(3, -2, theta, phi) - I * spherharm(1, 1, theta, phi) + 4 * spherharm(2, 0, theta, phi)
    S = spherical_harmonic_series(f, 3)
    close([S.c(3, -2), S.c(1, 1), S.c(2, 0), S.c(3, 2), S.c(0, 0)], [2, -I, 4, 0, 0], 13)
    close([S.power(l) for l in range(4)], [0, 1, 16, 4], 13)
    close(S(1, 2), f(1, 2), 13)
    # exp(cos(theta)): c(l, 0) = sqrt(4 pi (2l + 1)) i_l(1)
    S = spherical_harmonic_series(lambda theta, phi: exp(cos(theta)), 2)
    close(S.c(0, 0), sqrt(4 * pi()) * sinh(1), 13)
    close(S.c(1, 0), sqrt(12 * pi()) * (cosh(1) - sinh(1)), 13)
    raises(ValueError, spherical_harmonic_series, f, -1)
    raises(ValueError, S.c, 1, 2)
    raises(ArithmeticError, spherical_harmonic_series, lambda theta, phi: 1 if theta < 1 else 0, 1)


if __name__ == "__main__":
    run(globals())
