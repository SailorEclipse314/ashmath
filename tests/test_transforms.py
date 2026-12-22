"""ashmath.transforms: Fourier series, FFT and integral transforms against known answers."""

from checks import close, raises, run

from ashmath import *

HALF = Num("0.5")


# fft.py

def test_fft():
    assert fft([1, 2, 3, 4]) == [10, -2 + 2 * I, -2, -2 - 2 * I]      # exactly
    assert fft([1, 0, 0, 0]) == [1, 1, 1, 1]
    assert fft([7]) == [7]
    assert fft(Vector(1, 1)) == [2, 0]
    # every kind of length: powers of 2, mixed, prime, and large primes
    for n in (2, 3, 8, 9, 12, 13, 30, 53, 106):
        x = [Num(k * k % 11 - 4, k * 7 % 5) / 3 for k in range(n)]
        straight = [sum((x[j] * exp(-2 * pi() * I * (j * k % n) / n) for j in range(n)), Num(0))
                    for k in range(n)]
        close(fft(x), straight)
        close(ifft(fft(x)), x)
    raises(ValueError, fft, [])


def test_convolve():
    assert convolve([1, 2, 3], [1, 1]) == [1, 3, 5, 3]
    a, b = [k**3 - 50 for k in range(40)], [7 - k * k for k in range(33)]
    straight = [0] * 72
    for i, u in enumerate(a):
        for j, v in enumerate(b):
            straight[i + j] += u * v
    assert convolve(a, b) == straight                                 # exactly


# fourier_series.py

def test_fourier_series():
    S = fourier_series(lambda x: x, terms=3)
    assert repr(S.formula()) == "lambda x: 2*sin(x) - sin(2*x) + 2*sin(3*x)/3"
    assert "2*sin(x)" in repr(S) and isinstance(S, FourierSeries)
    close(S(1), 2 * sin(1) - sin(2) + 2 * sin(3) / 3, 14)
    close(S(1, terms=1), 2 * sin(1), 14)
    close(S.b(50), Num("-0.04"), 15)
    close([S.a(0), S.a(4), S.b(0), S.b(-1), S.c(-2)], [0, 0, 0, -2, -HALF * I], 14)
    slope = derivative(fourier_series(lambda x: x * pi() / 2, terms=2))
    assert repr(slope) == "lambda x: pi()*(cos(x) - cos(2*x))", slope


def test_fourier_series_options():
    square = lambda x: 1 if x > 0 else -1
    assert repr(fourier_series(square, terms=2).formula()) == "lambda x: 4*sin(x)/pi()"
    S = fourier_series(lambda x: x**2, 0, 1, precision=30)            # another period
    close([S.a(0), S.a(3), S.b(3)], [Num(2) / 3, 1 / (9 * pi()**2), -1 / (3 * pi())], 30)
    pulse = fourier_series(lambda x: 1 if abs(x) < 1 else 0, breaks=[-1, 1])
    close([pulse.a(0), pulse.a(2)], [2 / pi(), sin(2) / pi()], 14)
    wave = fourier_series(lambda x: exp(I * x) + 3)                   # complex
    close([wave.c(0), wave.c(1), wave.c(-1)], [3, 1, 0], 14)
    raises(ArithmeticError, lambda: fourier_series(lambda x: 1 if x > 1 else 0)(1))
    raises(ValueError, fourier_series, sin, 1, 0)


# integral_transforms.py

def test_fourier():
    bell = lambda t: exp(-t**2)
    for w in (0, 1, -3):
        close(fourier_transform(bell, w), sqrt(pi()) * exp(-Num(w)**2 / 4), 14)
    F = fourier_transform(lambda t: exp(-abs(t)))                     # a function
    close([F(2), F("0.001")], [Num(2) / 5, 2 / (1 + Num("0.000001"))], 14)
    # slowly dying, a peak away from 0, only on one side, complex
    close(fourier_transform(lambda t: 1 / (1 + t**2), 1), pi() / e(), 14)
    close(fourier_transform(lambda t: 1 / t, 2), -I * pi(), 14)
    close(fourier_transform(lambda t: exp(-(t - 5)**2), 1), sqrt(pi()) * exp(-Num(1) / 4 - 5 * I), 14)
    close(fourier_transform(lambda t: exp(-t) if t > 0 else 0, 3), 1 / (1 + 3 * I), 14)
    close(fourier_transform(lambda t: exp(-t**2 + I * t), 2), sqrt(pi()) * exp(-Num(1) / 4), 14)
    # a tiny value still has all its digits
    small = fourier_transform(lambda t: 1 / (1 + t**2), 20)
    close(small / (pi() * exp(-20)), 1, 13)
    # a jump
    pulse = lambda t: 1 if abs(t) < 1 else 0
    close(fourier_transform(pulse, 2, breaks=[-1, 1]), sin(2), 14)
    raises(ArithmeticError, fourier_transform, lambda t: 1, 0)
    raises(ValueError, fourier_transform, bell, I)
    raises(TypeError, fourier_transform, 3, 1)


def test_fourier_swinging():
    """sin(t)/t gives a pulse: pi for |w| < 1, 0 outside."""
    F = fourier_transform(lambda t: sin(t) / t)
    close([F(HALF), F(-HALF), F("0.9"), F(0)], [pi()] * 4, 14)
    close(F(3), 0, 14)


def test_fourier_precision():
    close(fourier_transform(lambda t: 1 / (1 + t**2), 1, precision=30), pi() / e(), 29)


def test_inverse_fourier():
    close(inverse_fourier_transform(lambda w: 2 / (1 + w**2), 1), exp(-1), 14)
    close(inverse_fourier_transform(lambda w: 1 / (1 + I * w), 2), exp(-2), 14)
    close(inverse_fourier_transform(lambda w: 1 / (1 + I * w), -2), 0, 14)


def test_sine_cosine():
    close(sine_transform(lambda t: exp(-t), 2), Num(2) / 5, 14)
    close(sine_transform(lambda t: exp(-t), -2), -Num(2) / 5, 14)
    close(cosine_transform(lambda t: exp(-t), 2), Num(1) / 5, 14)
    close(sine_transform(lambda t: 1 / sqrt(t), 3), sqrt(pi() / 6), 14)
    close(inverse_sine_transform(lambda w: w / (1 + w**2), 1), exp(-1), 14)
    close(inverse_cosine_transform(lambda w: 1 / (1 + w**2), 1), exp(-1), 14)


def test_laplace():
    close(laplace_transform(sin, 2), Num(1) / 5, 14)
    F = laplace_transform(lambda t: t**2)
    close([F(3), F(1000)], [Num(2) / 27, Num("2e-9")], 14)
    close(F(Num("1e30")) * Num("1e90"), 2, 14)
    close(laplace_transform(lambda t: 1 / sqrt(t), 2), sqrt(pi() / 2), 14)
    close(laplace_transform(ln, 1), -euler_gamma(), 14)
    close(laplace_transform(sin, 2 + 3 * I), 1 / ((2 + 3 * I)**2 + 1), 14)
    close(laplace_transform(lambda t: exp(-2 * t), -1), 1, 14)
    close(laplace_transform(lambda t: 1 if t > 2 else 0, 1, breaks=[2]), exp(-2), 14)
    close(laplace_transform(lambda t: besselj(0, t), 1), 1 / sqrt(2), 14)
    close(laplace_transform(sin, 2, precision=40), Num(1) / 5, 40)
    raises(ArithmeticError, laplace_transform, exp, HALF)


def test_inverse_laplace():
    f = inverse_laplace_transform(lambda s: 1 / (s**2 + 1))
    close([f(2), f(10)], [sin(2), sin(10)], 14)
    close(inverse_laplace_transform(lambda s: 1 / s**2, 5), 5, 14)
    close(inverse_laplace_transform(lambda s: 1 / sqrt(s), 2), 1 / sqrt(2 * pi()), 14)
    close(inverse_laplace_transform(lambda s: ln(s) / s, 2), -euler_gamma() - ln(2), 14)
    close(inverse_laplace_transform(lambda s: 1 / (s - I), 2), exp(2 * I), 14)       # complex f
    delayed = inverse_laplace_transform(lambda s: exp(-s) / s**2)                    # t - 1 after t = 1
    close([delayed(3), delayed(HALF)], [2, 0], 14)
    close(inverse_laplace_transform(lambda s: 1 / (s**2 + 1), 2, precision=30), sin(2), 30)
    raises(ValueError, f, 0)


def test_inverse_laplace_far_right():
    """1/s alone would give 1, but 1/(s - 50) is far to the right of it."""
    value = inverse_laplace_transform(lambda s: 1 / s + 1 / (s - 50), 1)
    close(value, 1 + exp(50), 14)


def test_mellin():
    close(mellin_transform(lambda t: exp(-t), 5), 24, 14)
    close(mellin_transform(lambda t: exp(-t), 2 + 3 * I), gamma(2 + 3 * I), 14)
    close(mellin_transform(lambda t: 1 / (1 + t), HALF), pi(), 14)
    close(mellin_transform(lambda t: 1 / (exp(t) - 1), 3), 2 * zeta(3), 14)
    close(mellin_transform(sin, HALF), sqrt(pi() / 2), 14)
    raises(ArithmeticError, mellin_transform, lambda t: 1 / (1 + t), 2)


def test_inverse_mellin():
    close(inverse_mellin_transform(gamma, 1, 2), exp(-2), 14)
    close(inverse_mellin_transform(gamma, -HALF, 1), exp(-1) - 1, 14)                # another strip
    close(inverse_mellin_transform(lambda s: pi() / sin(pi() * s), HALF, 3), Num(1) / 4, 14)
    raises(ValueError, inverse_mellin_transform, gamma, 1, -1)


def test_hankel():
    close(hankel_transform(lambda r: exp(-r**2 / 2), 1), exp(-HALF), 14)
    close(hankel_transform(lambda r: exp(-r) / r, 1, nu=1), 1 - 1 / sqrt(2), 14)
    close(hankel_transform(lambda r: 1 if r < 1 else 0, 3, breaks=[1]), besselj(1, 3) / 3, 14)
    close(inverse_hankel_transform(lambda k: exp(-k**2 / 2), 2), exp(-2), 14)


def test_hilbert():
    close(hilbert_transform(lambda x: 1 / (1 + x**2), 2), Num(2) / 5, 14)
    close(hilbert_transform(cos, 1), sin(1), 14)
    close(hilbert_transform(lambda x: 1 if abs(x) < 1 else 0, HALF, breaks=[-1, 1]), ln(3) / pi(), 14)
    close(inverse_hilbert_transform(lambda t: t / (1 + t**2), 2), Num(1) / 5, 14)


# formulas.py

def agree(transform, f, text, points, *extra):
    """The formula must read like text and agree with the integral."""
    F = transform(f, *extra)
    assert F.text == text, F.text
    printed = eval(repr(F))                       # the printed formula works as Python
    for x in points:
        close(F(x), F.slow(x), 13)
        close(printed(Num(x)), F(x))


def test_laplace_formulas():
    for f, text in [(sin, "1/(s**2 + 1)"), (lambda t: t**3, "6/s**4"), (lambda t: 1 / sqrt(t), "sqrt(pi())/sqrt(s)"),
                    (lambda t: t * exp(-t) * sin(2 * t), "4*(s + 1)/((s + 1)**2 + 4)**2"),
                    (lambda t: sin(t) / t, "atan(1/s)"), (ln, "-(euler_gamma() + ln(s))/s"),
                    (lambda t: exp(-t**2), "sqrt(pi())*exp(s**2/4)*erfc(s/2)/2"),
                    (lambda t: erf(sqrt(t)), "1/(s*sqrt(s + 1))"), (lambda t: 1 / (t + 2), "exp(2*s)*e1(2*s)")]:
        agree(laplace_transform, f, text, [Num(1, 2)])
    F = laplace_transform(exp)
    close(F(3), HALF)                                                 # all 50 digits
    raises(ArithmeticError, F, HALF)                                  # 1/(s - 1) isn't right there
    shape = laplace_transform(lambda t: 1 if t > 2 else 0, breaks=[2])
    assert "no formula" in repr(shape)
    close(shape(1), exp(-2), 14)


def test_inverse_laplace_formulas():
    for F, text in [(lambda s: 1 / (s**2 + 1)**2, "(sin(t) - t*cos(t))/2"), (lambda s: 1 / (s * (s + 1)), "1 - exp(-t)"),
                    (lambda s: 1 / (s**2 + 2 * s + 5), "exp(-t)*sin(2*t)/2"), (lambda s: ln(s) / s, "-(euler_gamma() + ln(t))"),
                    (lambda s: 1 / sqrt(s), "1/(sqrt(pi())*sqrt(t))"), (lambda s: atan(1 / s), "sin(t)/t"),
                    (lambda s: exp(-sqrt(s)) / s, "erfc(1/(2*sqrt(t)))"), (lambda s: 1 / (s - I), "exp(I*t)")]:
        agree(inverse_laplace_transform, F, text, [HALF, 2])
    assert inverse_laplace_transform(laplace_transform(lambda t: t * cos(t))).text == "t*cos(t)"
    assert "no formula" in repr(inverse_laplace_transform(lambda s: exp(-s) / s))
    f = inverse_laplace_transform(lambda s: 1 / (s**4 + 1))
    close(f(2), f.slow(2), 13)


def test_fourier_formulas():
    for f, text in [(lambda t: exp(-t**2), "sqrt(pi())*exp(-w**2/4)"), (lambda t: exp(-abs(t)), "2/(w**2 + 1)"),
                    (lambda t: 1 / (1 + t**2)**2, "pi()*exp(-abs(w))*(abs(w) + 1)/2"),
                    (lambda t: cos(t) / (1 + t**2), "pi()*(exp(-abs(w - 1)) + exp(-abs(w + 1)))/2"),
                    (lambda t: 1 / cosh(t), "pi()/cosh(pi()*w/2)"),
                    (lambda t: t * exp(-abs(t)), "-4*I*w/(w**2 + 1)**2")]:
        agree(fourier_transform, f, text, [-2])
    agree(inverse_fourier_transform, lambda w: 2 / (1 + w**2), "exp(-abs(t))", [1, -2])
    F = fourier_transform(lambda t: t / (1 + t**2))                   # w/abs(w) in it
    close(F(0), 0, 14)
    raises(ValueError, F, I)
    agree(sine_transform, lambda t: exp(-t), "w/(w**2 + 1)", [2, -1])
    agree(cosine_transform, lambda t: exp(-pi() * t), "pi()/(w**2 + pi()**2)", [2, -1])
    agree(inverse_cosine_transform, lambda w: 1 / (1 + w**2), "exp(-abs(t))", [1])


def test_other_transform_formulas():
    for f, text, s in [(lambda t: exp(-t), "gamma(s)", 2), (lambda t: 1 / (1 + t), "pi()/sin(pi()*s)", HALF),
                       (lambda t: 1 / (exp(t) - 1), "gamma(s)*zeta(s)", 3),
                       (lambda t: 1 / (2 + 3 * t**2), "pi()*1.5**(-s/2)/(4*sin(pi()*s/2))", HALF),
                       (lambda t: ln(1 + t), "pi()/(s*sin(pi()*s))", -HALF)]:
        agree(mellin_transform, f, text, [s])
    raises(ArithmeticError, mellin_transform(lambda t: 1 / (1 + t)), 2)            # outside the strip
    agree(inverse_mellin_transform, gamma, "exp(-x)", [2], 1)
    agree(inverse_mellin_transform, gamma, "exp(-x) - 1", [2], -HALF)
    agree(hankel_transform, lambda r: exp(-r), "1/((k**2 + 1)*sqrt(k**2 + 1))", [2])
    assert hankel_transform(lambda r: r * exp(-r**2), nu=1).text == "k*exp(-k**2/4)/4"
    assert inverse_hankel_transform(lambda k: 1 / k).text == "1/r"
    agree(hilbert_transform, lambda x: 1 / (1 + x**2), "t/(t**2 + 1)", [HALF, 2])
    agree(hilbert_transform, lambda x: exp(-x**2), "2*dawson(t)/sqrt(pi())", [HALF])
    assert inverse_hilbert_transform(sin).text == "cos(x)"


if __name__ == "__main__":
    run(globals())
