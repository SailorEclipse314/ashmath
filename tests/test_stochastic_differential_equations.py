"""Checks paths of stochastic differential equations, jumps, and fits to data: python tests/test_stochastic_differential_equations.py

Against solutions as formulas for the same noise, exact averages, and data that was made from known numbers."""

import math

from checks import close, method_examples, raises, run
from ashmath import *


def spread(values):
    """(mean, variance, standard error of the mean)"""
    m = sum(values)/len(values)
    v = sum((x - m)**2 for x in values)/(len(values) - 1)
    return m, v, math.sqrt(v/len(values))


def test_noise():
    ends, middles = [], []
    for seed in range(1500):
        W = BrownianPath(seed=seed)
        end, middle = W(2), W(0.5)                             # later first, so the second one is a bridge
        assert W(2) == end
        ends.append(end)
        middles.append(middle)
    assert abs(spread(ends)[1] - 2) < 0.3 and abs(spread(middles)[1] - 0.5) < 0.08
    together = sum(a*b for a, b in zip(ends, middles))/1500
    assert abs(together - 0.5) < 0.12                          # the covariance is the smaller time
    W = BrownianPath(2, seed=1, correlation="-0.6")
    steps = [(b[0] - a[0], b[1] - a[1]) for a, b in zip(*(lambda v: (v, v[1:]))(W.at(range(4001))))]
    assert abs(sum(a*b for a, b in steps)/4000 + 0.6) < 0.06
    raises(ValueError, BrownianPath, 3, 1, [[1, "0.9", "-0.9"], ["0.9", 1, "0.9"], ["-0.9", "0.9", 1]])
    raises(ValueError, W, -1)


def test_along_a_path():
    G = ItoProcess.geometric("0.1", "0.4")
    for seed in range(5):
        for method in (None, "implicit", "tamed"):
            p = solve_sde(G, 1, 1, error="0.002", seed=seed, method=method)
            right = max(abs(x - math.exp(0.02*t + 0.4*p.noise(t))) for t, x in p.points[::8])
            assert right < 0.01, (seed, method, right)
    # smaller steps with the same noise: the error of Milstein's method gets smaller like the steps, that of Euler's like their root
    def off(method, steps):
        out = 0
        for seed in range(60):
            p = solve_sde(G, 1, 1, steps=steps, seed=seed, method=method)
            out += abs(p(1) - math.exp(0.02 + 0.4*p.noise(1)))
        return out/60
    assert off("milstein", 32) > 10*off("milstein", 512) and off("implicit", 32) > 8*off("implicit", 512)
    assert 2 < off("euler", 32)/off("euler", 512) < 8


def test_many_noises():
    # Two motions that push in ways that depend on their order: y is the integral of W1 dW2
    X = ItoProcess(lambda t, x, y: [0, 0], lambda t, x, y: [[1, 0], [0, x]])
    noise = BrownianPath(2, seed=5)
    p = solve_sde(X, 1, [0, 0], error="0.02", noise=noise)
    w = noise.at([k/2**17 for k in range(2**17 + 1)])
    right = sum(a[0]*(b[1] - a[1]) for a, b in zip(w, w[1:]))
    assert abs(p(1)[1] - right) < 0.04 and abs(p(1)[0] - w[-1][0]) < 1e-9
    # Both push x in the same way, so x = exp(W1 + W2/2 - 5/8*t)
    X = ItoProcess(lambda t, x: 0, lambda t, x: [[x, x/2]])
    p = solve_sde(X, 1, 1, error="0.002", seed=3)
    a, b = p.noise(1)
    assert abs(p(1) - math.exp(a + b/2 - 0.625)) < 0.01


def test_stiff():
    X = ItoProcess(lambda t, x: -5000*(x - t), 1)
    p = solve_sde(X, 1, 0, steps=100, seed=1)
    assert p.method == "implicit" and abs(p(1) - 1) < 0.05
    raises(ArithmeticError, solve_sde, ItoProcess(lambda t, x: -10**6*x, 1), 1, 0, None, 200, 1, "milstein")
    wild = ItoProcess(lambda t, x: -x**3, lambda t, x: x)
    assert abs(solve_sde(wild, 1, 20, steps=400, seed=1, method="tamed")(1)) < 5
    raises(ArithmeticError, solve_sde, wild, 1, 60, None, 50, 1, "euler")
    assert abs(X.simulate(1, 0, 50, seed=1, method="implicit")[-1][1] - 1) < 0.1


def test_jumps():
    X = JumpDiffusion(ItoProcess(lambda t, x: -x, "0.5"), 2, 1)
    # each kick dies out like exp(-t), so these are integrals of exp(-t) and exp(-2*t)
    close([X.mean(1, 0), X.variance(1, 0)], [2*(1 - exp(-1)), (2 + Num("0.25"))*(1 - exp(-2))/2], 45)
    m, v, e = spread(X.sample(1, 0, 6000, 20, seed=1))
    assert abs(m - float(X.mean(1, 0))) < 5*e and abs(v/float(X.variance(1, 0)) - 1) < 0.1
    M = JumpDiffusion.merton("0.1", "0.2", 1, "-0.1", "0.2")
    close(M.mean(2, 100), 100*exp(Num("0.2")), 40)
    # the average of exp(2*z) for the normal z, and the rest as for a geometric Brownian motion
    k, k2 = exp(Num("-0.08")) - 1, exp(Num("-0.2") + Num("0.08")) - 1
    close(M.variance(2, 100), 10000*(exp(2*(2*(Num("0.1") - k) + Num("0.04") + k2)) - exp(Num("0.4"))), 38)
    m, _, e = spread(M.sample(2, 100, 4000, 10, seed=2))
    assert abs(m - float(M.mean(2, 100))) < 5*e
    path = X.simulate(300, 0, 3000, seed=4)
    times = X.jump_times(path)
    assert 500 < len(times) < 700 and times == sorted(times) and path[-1][0] == 300


def test_jumps_that_depend():
    # a rate of 2*t gives t**2 jumps on average
    X = JumpDiffusion(ItoProcess(0, 0), lambda t: 2*t, 1, most=4)
    m, v, e = spread(X.sample(2, 0, 3000, 1, seed=1))
    assert abs(m - 4) < 5*e and abs(v - 4) < 0.6
    # births and deaths: the rate is x, and each jump halves it. Then the average of ln(x) isn't linear, but x stays above 0
    X = JumpDiffusion(ItoProcess(lambda t, x: x, 0), lambda t, x: min(x, 50), RandomVariable.uniform(0, 1), lambda x, z: -z*x, most=50)
    assert all(0 < x < 50 for _, x in X.simulate(20, 1, 500, seed=1))
    X = JumpDiffusion(ItoProcess(lambda t, x, v: [v, -x], [0, 0]), 1, RandomVariable.normal(0, 1), lambda x, v, z: [0, z])
    path = X.simulate(3, [1, 0], 300, seed=1)
    assert all(a[1] == b[1] for a, b in zip(path, path[1:]) if a[0] == b[0])
    raises(ValueError, X.mean, 1, [1, 0])
    raises(ValueError, JumpDiffusion, ItoProcess(0, 1), lambda t: t, 1)
    raises(ValueError, JumpDiffusion(ItoProcess(0, 1), lambda t: t, 1, most="0.5").simulate, 100, 0)


def near(fit, **right):
    for name, v in right.items():
        assert abs(fit.values[name] - Num(v)) < 4*fit.errors[name], (name, fit)


def test_fits():
    data = ItoProcess.ornstein_uhlenbeck(2, 5, 1).simulate(150, 5, steps=15000, seed=3)[::10]
    fit = fit_sde(ItoProcess.ornstein_uhlenbeck(), data, {"theta": 1, "m": 0, "sigma": 2})
    near(fit, theta=2, m=5, sigma=1)
    assert len(fit.residuals) == 1500 and abs(spread(fit.residuals)[1] - 1) < 0.01 and fit.chance() > 0.01
    # the most likely mu and sigma of a Brownian motion are the mean and the spread of its steps
    data = ItoProcess.brownian("0.5", 2).simulate(100, 0, steps=400, seed=1)
    fit = fit_sde(ItoProcess.brownian(), data, {"mu": 0, "sigma": 1})
    steps = [b[1] - a[1] for a, b in zip(data, data[1:])]
    m = sum(steps)/400
    close([fit.values["mu"], fit.values["sigma"]], [Num(repr(4*m)), Num(repr(math.sqrt(sum((x - m)**2 for x in steps)/100)))], 5)
    close(fit.errors["mu"], fit.values["sigma"]/10, 3)
    # a wrong equation: the pull is missing
    data = ItoProcess.ornstein_uhlenbeck(3, 0, 1).simulate(300, 0, steps=9000, seed=5)[::30]
    right = fit_sde(ItoProcess.ornstein_uhlenbeck(), data, {"theta": 1, "m": 0, "sigma": 1})
    wrong = fit_sde(ItoProcess.brownian(), data, {"mu": 0, "sigma": 1})
    assert right.aic < wrong.aic - 10


def test_fits_of_other_kinds():
    X = ItoProcess(lambda t, x, a, b: a*x - b*x**3, lambda t, x, a, b, s: s)
    data = X.put(a=1, b=1, s="0.7").simulate(150, 1, 15000, seed=5)[::10]
    near(fit_sde(X, data, {"a": 0, "b": 0, "s": 1}), a=1, b=1, s="0.7")
    X = ItoProcess(lambda t, x, y, k: [-k*x, x - y], lambda t, x, y, k, s: [[s, 0], [0, s]])
    data = X.put(k=2, s="0.5").simulate(60, [0, 0], 12000, seed=1)[::10]
    near(fit_sde(X, data, {"k": 1, "s": 1}), k=2, s="0.5")
    raises(ValueError, fit_sde, X, data, {"k": 1})
    raises(ValueError, fit_sde, X.put(k=1, s=1), data, {})
    raises(ValueError, fit_sde, X, [(0, 1), (1, 2), (2, 3)], {"k": 1, "s": 1})


def test_bad_arguments():
    X = ItoProcess.brownian(0, 1)
    raises(ValueError, solve_sde, ItoProcess.brownian(), 1, 0)
    raises(TypeError, solve_sde, lambda t, x: x, 1, 0)
    raises(ValueError, solve_sde, X, 1, 0, "0.1", 10)
    raises(ValueError, solve_sde, X, 1, 0, method="guess")
    raises(ValueError, solve_sde, X, 1, 0, noise=BrownianPath(2))


def test_method_examples():
    method_examples(SDEPath, BrownianPath, JumpDiffusion, SDEFit)


if __name__ == "__main__":
    run(globals())
