"""Checks Itô's formula, stochastic differential equations, Itô integrals and option prices: python tests/test_stochastic_calculus.py

Solutions are put back into Itô's formula, averages are compared with the distributions, and paths with the same random numbers must agree."""

from checks import CORE, close, digits, method_examples, raises, run
from ashmath import *


def test_ito_formula():
    W = ItoProcess.brownian(0, 1)
    # Hermite polynomials with the time in them are fair games, and so is exp(W - t/2)
    for f in (lambda x: x, lambda t, x: x**2 - t, lambda t, x: x**3 - 3*t*x, lambda t, x: x**4 - 6*t*x**2 + 3*t**2, lambda t, x: exp(x - t/2), lambda t, x: exp(t/2)*cos(x)):
        assert W.is_martingale(f), f
    assert not W.is_martingale(lambda x: x**2)
    X = ItoProcess(lambda t, x: sin(x)*t, lambda t, x: 1 + x**2)
    d = X.ito(lambda t, x: exp(x)*t)
    for t, x in ((1, 2), (Num("0.3"), Num("-0.7"))):
        close(d.drift(t, x), exp(x) + t*exp(x)*sin(x)*t + (1 + x**2)**2*t*exp(x)/2, 40)
        close(d.diffusion(t, x), (1 + x**2)*t*exp(x), 40)
    assert ItoProcess.bessel(3).is_martingale(lambda x: 1/x) and ItoProcess.bessel(2).is_martingale(ln)
    circle = ItoProcess(lambda t, x, y: [-x/2, -y/2], lambda t, x, y: [-y, x])
    assert circle.is_martingale(lambda x, y: x**2 + y**2)      # one Brownian motion that turns a point
    assert circle.ito(lambda x, y: x**2 + y**2).diffusion(3, 1, 2) == 0


def test_solutions_solve():
    cases = [(lambda t, x: x*t, lambda t, x: 2*x, "1.5"), (lambda t, x: -x/2, lambda t, x: sqrt(1 - x**2), "0.2"),
             (lambda t, x: x**3, lambda t, x: x**2, "0.3"), (lambda t, x: 1, lambda t, x: 2*sqrt(x), 4)]
    W = ItoProcess.brownian(0, 1)
    for drift, diffusion, start in cases:
        X = ItoProcess(drift, diffusion).solution(start)
        d = W.ito(lambda t, x: X(t, x))
        t, w = Num("0.3"), Num("0.2")
        x = X(t, w)
        close(X(0, 0), Num(start), 30)
        close([d.drift(t, w), d.diffusion(t, w)], [Num(drift(t, x)), diffusion(t, x)], 25)
    raises(ValueError, ItoProcess.ornstein_uhlenbeck(1, 0, 1).solution)


def test_other_rules_of_calculus():
    X = ItoProcess.from_stratonovich(0, lambda t, x: x)        # solved by exp(W), with the usual rules
    close(X.drift(0, 3), Num("1.5"), 40)
    close(X.solution(1)(5, "0.4"), exp(Num("0.4")), 40)
    close(X.stratonovich_drift()(1, 2), 0, 40)
    G = ItoProcess.geometric("0.1", "0.2")
    close(G.girsanov(lambda t, x: x/20)(1, 7), Num("0.25"), 40)          # (mu - r)/sigma
    log = G.changed(ln, exp)
    close([log.drift(0, 1), log.diffusion(0, 1)], [Num("0.08"), Num("0.2")], 40)


def test_averages():
    for X, start in ((ItoProcess.ornstein_uhlenbeck(2, 1, "0.5"), 0), (ItoProcess.geometric("0.1", "0.3"), 2), (ItoProcess.brownian(1, 2), 1)):
        Y = X.at("0.7", start)
        close([X.mean("0.7", start), X.variance("0.7", start)], [Y.mean(), Y.variance()], 30)
        close(X.expected(lambda x: x**4, "0.7", start), Y.moment(4), 20)
    # Cox, Ingersoll and Ross: the formula for the variance from their paper
    k, m, s, x = 2, Num("0.05"), Num("0.2"), Num("0.03")
    rate = ItoProcess.square_root(k, m, s)
    e = exp(-k)
    close(rate.mean(1, x), m + (x - m)*e, 40)
    close(rate.variance(1, x), x*s**2/k*(e - e**2) + m*s**2/(2*k)*(1 - e)**2, 30)
    long_run = rate.stationary()
    close([long_run.mean(), long_run.variance()], [m, m*s**2/(2*k)], 9)
    # The energy of a swing that is pushed at random grows evenly
    swing = ItoProcess(lambda t, x, v: [v, -x], [0, 1])
    close(swing.expected(lambda x, v: x**2 + v**2, 3, [1, 0]), 4, 30)
    raises(ValueError, ItoProcess(lambda t, x: sin(x), 1).mean, 1, 1)


def test_ends():
    with digits(50 if CORE else 25):
        B, pushed = ItoProcess.brownian(1, 2), BrownianMotion(drift=1, sd=2)
        close([B.chance_before(5, -4, 0), B.time_between(5, -4, 0)], [pushed.chance_before(5, -4), pushed.time_between(5, -4)], 12)
        G = ItoProcess.geometric("0.1", "0.3")
        p = 1 - 2*Num("0.1")/Num("0.09")                          # S**p is a fair game
        close(G.chance_before(150, 50, 100), (Num(100)**p - Num(50)**p) / (Num(150)**p - Num(50)**p), 12)
        # Two valleys. Far up there is a wall, so it doesn't matter where exactly the upper end is, though the numbers there are huge
        valleys = ItoProcess(lambda t, x: x - x**3, "0.5")
        close(valleys.time_between(5, 0, 1), valleys.time_between(4, 0, 1), 11)
        count = 300 if CORE else 60
        assert abs(sum(valleys_time(valleys, seed) for seed in range(count))/count - 18.4) < (3 if CORE else 6)
        # With small pushes it takes about pi/sqrt(2) * exp(height/...) (Kramers)
        slow = ItoProcess(lambda t, x: x - x**3, "0.1").time_between(3, 0, 1)
        assert abs(slow/(pi()/sqrt(2)*exp(50)) - 1) < Num("0.02")
        close(ItoProcess.bessel(3).chance_before(2, "0.1", 1), Num(18)/19, 14)
        raises(ValueError, ItoProcess.bessel(3).chance_before, 2, 0, 1)


def valleys_time(process, seed):
    """When a random path gets to 0. It sees only its steps, so it needs small ones."""
    path = process.simulate(150, 1, 15000, seed=seed)
    return next((t for t, x in path if x <= 0), 150)


def test_densities():
    X = ItoProcess.ornstein_uhlenbeck(2, 1, "0.5")
    found, right, wide = X.density(1, 0, -1, 3), X.at(1, 0), 4 / 400
    assert abs(sum(p for _, p in found) * wide - 1) < 1e-9
    assert all(abs(p - float(right.pdf(x))) < 0.004 for x, p in found[::9])
    # The formula for the change of the density is 0 for the one that stays
    p = ItoProcess(lambda t, x: x - x**3, "0.8").stationary_density()
    flow = lambda x: -(x - x**3)*p(x) + derivative(lambda y: p(y))(x)*Num("0.32")
    close([flow(Num(k)/3) for k in range(-4, 5)], [0]*9, 30)


def test_paths():
    G = ItoProcess.geometric("0.1", "0.4")
    # Milstein's method comes much closer than Euler's to the exact path, which has the same average here
    values = G.sample(1, 1, 4000, steps=20, seed=1)
    m = sum(values) / 4000
    assert abs(m - float(exp(Num("0.1")))) < 0.03
    assert G.simulate(1, 1, 50, seed=2) == G.simulate(1, 1, 50, seed=2) != G.simulate(1, 1, 50, seed=3)
    rate = ItoProcess.square_root(1, "0.02", "0.4").simulate(3, "0.02", 500, seed=1)
    assert all(x >= 0 for _, x in rate)
    raises(ValueError, G.simulate, 1, 1, 50, method="guess")


def test_ito_integrals():
    W = ItoProcess.brownian(0, 1)
    close([ito_integral(lambda t, W: t*W).variance(2), ito_integral(lambda W: sin(W)).variance(1)], [4, Num(1)/2 - (1 - exp(-2))/4], 11)
    close(ito_integral(lambda W: W).covariance(ito_integral(lambda t, W: t*W), 1), Num(1)/3, 13)
    for n in range(1, 6):                                      # each is the integral of the one before
        now, before = iterated_ito_integral(n), iterated_ito_integral(n - 1)
        d = W.ito(lambda t, x: now(t, x))
        for t, w in ((2, 3), (Num("0.4"), -1)):
            close([d.drift(t, w), d.diffusion(t, w)], [0, before(t, w)], 40)
    path = BrownianMotion().simulate(1, 20000, seed=3)
    J = ito_integral(lambda W: W)
    end = J.along(path)
    end = end[-1] if isinstance(end, list) else end
    end = end[-1] if isinstance(end, tuple) else end
    assert abs(end - (path[-1][1]**2 - 1) / 2) < 0.02


def test_options():
    # From Hull's book: 42, 40, half a year, 10 %, 20 %
    close([black_scholes(42, 40, "0.5", "0.1", "0.2", kind).value for kind in ("call", "put")], [Num("4.759422"), Num("0.808599")], 5)
    h = Num("1e-12")
    value = lambda S=100, T=2, r=Num("0.03"), s=Num("0.25"): black_scholes(S, 110, T, r, s, "put", "0.01").value
    o = black_scholes(100, 110, 2, "0.03", "0.25", "put", "0.01")
    close(o.delta, (value(100 + h) - value(100 - h))/(2*h), 18)
    close(o.gamma, (value(100 + h) - 2*value() + value(100 - h))/h**2, 18)
    close(o.vega, (value(s=Num("0.25") + h) - value(s=Num("0.25") - h))/(2*h), 18)
    close(implied_volatility(o.value, 100, 110, 2, "0.03", "put", "0.01"), Num("0.25"), 40)
    with digits(50 if CORE else 20):
        # The value solves the equation that Itô's formula gives: discounted, it is a fair game under the interest rate
        stock = ItoProcess.geometric("0.05", "0.2")
        close(stock.expected(lambda S: largest(S - 100, 0), 1, 100)*exp(Num("-0.05")), black_scholes(100, 100, 1, "0.05", "0.2").value, 10)
        assert abs(american_option(36, 40, 1, "0.06", "0.2") - Num("4.478")) < Num("0.01")      # Longstaff and Schwartz
        assert abs(american_option(100, 100, 1, "0.05", "0.2", "call") - black_scholes(100, 100, 1, "0.05", "0.2").value) < Num("0.001")
    raises(ValueError, implied_volatility, 50, 100, 50, 1, "0.03")


def test_early_use():
    """american_option has all the digits it shows. Calls and puts go through different equations, and a call is a put with the price and the
    strike, and the interest and the dividend, in each other's places."""
    def with_digits(n, *args):
        with digits(n):
            return american_option(*args)
    put = with_digits(20, 100, 100, 1, "0.05", "0.2", "put")
    close(put, Num("6.090370590960070749030406509140208298553558962145"), 18)
    for S, K, r, q in ((100, 110, "0.05", "0.02"), (90, 80, "0.02", "0.06")):
        one, other = with_digits(14, S, K, 1, r, "0.3", "call", q), with_digits(18, K, S, 1, q, "0.3", "put", r)
        close(one, other, 12)
    close(american_option(100, 100, 1, "0.05", "0.2", "call"), black_scholes(100, 100, 1, "0.05", "0.2").value, 47)


def test_examples_of_methods():
    method_examples(ItoProcess, ItoIntegral, ItoDifferential, OptionPrice)


if __name__ == "__main__":
    run(globals())
