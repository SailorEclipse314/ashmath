"""Checks integrals and averages from random points, chains, even points and particle filters: python tests/test_monte_carlo.py

The right numbers are known, so the errors that ashmath gives can be checked too. All seeds are fixed, so nothing here depends on chance."""

import random
from math import exp as float_exp

from checks import close, method_examples, raises, run
from ashmath import *


def honest(estimate, right, times=4):
    """The true number must be at most a few errors away."""
    assert abs(float(estimate.value) - float(right)) <= times * float(estimate.error) + 1e-13, f"{estimate} is not {right}"


def test_integrals():
    f, right = lambda x, y: exp(-x*y), float(euler_gamma() - ei(-1))
    errors = {}
    for method in ("sobol", "random", "antithetic", "vegas"):
        found = monte_carlo_integral(f, (0, 1), (0, 1), method=method, count=20000, seed=2)
        honest(found, right)
        errors[method] = found.error
    assert errors["sobol"] < errors["random"] / 20 and errors["antithetic"] < errors["random"]
    honest(monte_carlo_integral(lambda x: exp(-x**2), (-inf, inf), count=5000, seed=1), sqrt(pi()))
    honest(monte_carlo_integral(lambda x: exp(-x), (1, inf), count=5000, seed=1), exp(-1))
    honest(monte_carlo_integral(lambda x, y, z: 1, *[(-1, 1)]*3, where=lambda x, y, z: x**2 + y**2 + z**2 < 1, seed=1), 4*pi()/3)
    # A narrow peak: vegas finds out where it is
    peak = lambda x, y, z: exp(-200*((x - Num("0.3"))**2 + (y - Num("0.6"))**2 + (z - Num("0.5"))**2))
    good, plain = (monte_carlo_integral(peak, *[(0, 1)]*3, method=m, count=20000, seed=1) for m in ("vegas", "random"))
    honest(good, (pi()/200)**Num("1.5"))
    assert good.error < plain.error / 4
    raises(ValueError, monte_carlo_integral, f, (0, 1))
    raises(ValueError, monte_carlo_integral, f, (0, 1), (0, 1), method="dice")


def test_averages():
    set_seed(5)
    X = RandomVariable.exponential(1)
    honest(monte_carlo_mean(lambda x: x**2, X), 2)
    better = monte_carlo_mean(exp, RandomVariable.uniform(0, 1), control=lambda x: x, control_mean="0.5")
    honest(better, exp(1) - 1)
    assert better.error < Num("0.001")
    normal = RandomVariable.normal()
    honest(importance_sampling(lambda x: 1 if x > 5 else 0, normal, RandomVariable.normal(5, 1)), probability(normal > 5))
    honest(importance_sampling(lambda x: x, lambda x: 7*exp(-(x - 1)**2/2), RandomVariable.normal(0, 2), scaled=True), 1)
    points = rejection_sample(lambda x, y: x + y, (0, 1), (0, 1), count=20000, seed=1)
    assert abs(sum(x for x, y in points)/20000 - 7/12) < 0.01


def test_levels():
    stock = ItoProcess.geometric("0.05", "0.2")
    found = multilevel_monte_carlo(stock, lambda S: exp(-0.05)*max(S - 100, 0), 1, 100, error="0.1", seed=2)
    honest(found, black_scholes(100, 100, 1, "0.05", "0.2").value)
    assert found.error <= Num("0.1")


def test_even_points():
    # Each part 1/16 x 1/16, 1/8 x 1/32 and so on has exactly one of 256 points
    points = sobol_points(256, 4)
    for k in range(9):
        assert len({(int(p[0] * 2**k), int(p[1] * 2**(8 - k))) for p in points}) == 256
    for d in range(21):
        assert sorted(int(p[d] * 64) for p in sobol_points(64, 21)) == list(range(64))
    assert points[5:7] == [(0.875, 0.875, 0.125, 0.375), (0.625, 0.125, 0.875, 0.625)]          # the same as scipy
    halton = halton_points(27, 2)
    assert sorted(int(y * 27 + 1e-9) for _, y in halton_points(26, 2)) == list(range(1, 27)) and halton[2] == (0.75, 1/9)
    for p in zip(*latin_hypercube(40, 3, seed=2)):
        assert sorted(int(40 * v) for v in p) == list(range(40))
    # Warnock's formula against the integral itself, for one point: the integral over the square of (part inside - size)**2
    close(discrepancy([(0.5,)]), sqrt(Num(1)/12), 12)


def test_chains():
    normal = lambda x: -(x - 3)**2/8
    for chain in (metropolis(normal, 0, count=20000, seed=1), hamiltonian_sample(normal, 0, count=5000, seed=1)):
        honest(chain.mean(), 3)
        assert abs(chain.sd() - 2) < Num("0.15")
        low, high = chain.interval()
        assert abs(low - (3 - Num("3.92"))) < Num("0.4") and abs(high - (3 + Num("3.92"))) < Num("0.4")
        honest(chain.mean(lambda x: x**2), 13)
    # Neighbors of an autoregression are worth (1 - r)/(1 + r) as much
    rng, x, rows = random.Random(1), 0.0, []
    for _ in range(40000):
        x = 0.8*x + rng.gauss(0, 0.6)
        rows.append(x)
    chain = SampledChain(rows)
    assert abs(chain.effective_size() / 40000 - 1/9) < 0.02 and abs(chain.autocorrelation(1) - 0.8) < 0.02
    one, other = lambda x, y: RandomVariable.normal(0.5*y, sqrt(0.75)), lambda x, y: RandomVariable.normal(0.5*x, sqrt(0.75))
    honest(gibbs_sample([one, other], [0, 0], count=3000, seed=1).mean(lambda x, y: x*y), 0.5)
    raises(ValueError, hamiltonian_sample, lambda x: 0 if x > 0 else None, 1)


def test_searching():
    # Eight queens that don't attack each other
    def attacks(places):
        return sum(abs(places[a] - places[b]) == b - a for a in range(8) for b in range(a + 1, 8))

    def swap(places, rng):
        a, b = rng.sample(range(8), 2)
        out = list(places)
        out[a], out[b] = out[b], out[a]
        return out
    best = simulated_annealing(attacks, swap, list(range(8)), steps=20000, seed=1)
    assert best.value == 0 and attacks(best.x) == 0


def test_particles_against_kalman():
    seen, m, v, rows = [0.5, 1.9, 2.2, 4.1, 3.6], 0.0, 1.0, []
    for y in seen:
        m, v = 0.9*m + 0.5, 0.81*v + 0.25
        gain = v / (v + 1)
        m, v = m + gain*(y - m), v*(1 - gain)
        rows.append((m, v**0.5))
    track = particle_filter(lambda x, rng: 0.9*x + 0.5 + rng.gauss(0, 0.5), lambda y, x: float_exp(-(y - x)**2/2), seen, lambda rng: rng.gauss(0, 1), count=20000, seed=1)
    for (m, s), a, b in zip(rows, track.means, track.sds):
        assert abs(m - a) < 0.04 and abs(s - b) < 0.04, (m, a, s, b)


def test_examples_of_methods():
    method_examples(MonteCarloEstimate, SampledChain, ParticleTrack)


if __name__ == "__main__":
    run(globals())
