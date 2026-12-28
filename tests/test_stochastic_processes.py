"""Checks Markov chains, queues, walks, arrivals, Brownian motion, Gaussian processes and hidden chains: python tests/test_stochastic_processes.py

Against formulas from books, a second way to the same number, and by trying all paths."""

import random
from fractions import Fraction
from itertools import product
from math import comb

import checks
from checks import method_examples, raises, run
from ashmath import *


def as_num(x):
    if isinstance(x, (list, tuple)):
        return [as_num(v) for v in x]
    return Num(x.numerator) / x.denominator if isinstance(x, Fraction) else x


def close(ours, right, digits=45):
    """checks.close, also for fractions."""
    checks.close(as_num(ours), as_num(right), digits)


def random_chain(rng, n):
    rows = [[rng.randint(0, 4) for _ in range(n)] for _ in range(n)]
    for k, row in enumerate(rows):
        row[(k + 1) % n] += 1                          # a circle, so everything can be reached
    return MarkovChain([[Fraction(v, sum(row)) for v in row] for row in rows])


def test_chains_against_their_equations():
    rng = random.Random(4)
    for n in (2, 3, 5):
        chain = random_chain(rng, n)
        P = [[chain.chance(a, b) for b in range(n)] for a in range(n)]
        p = chain.stationary()
        assert sum(p.values()) == 1 and chain.is_irreducible()
        assert all(sum(p[a] * P[a][b] for a in range(n)) == p[b] for b in range(n))
        assert chain.return_times() == {k: 1 / p[k] for k in range(n)}
        times = chain.hitting_times(0)
        assert times[0] == 0 and all(times[a] == 1 + sum(P[a][b] * times[b] for b in range(n)) for a in range(1, n))
        # All paths of 3 steps
        ways = {b: 0 for b in range(n)}
        for a, b, c in product(range(n), repeat=3):
            ways[c] += P[0][a] * P[a][b] * P[b][c]
        assert chain.after(3, 0) == ways
        back = chain.reversed()
        assert all(p[a] * P[a][b] == p[b] * back.chance(b, a) for a in range(n) for b in range(n))
        f = chain.poisson_equation(lambda k: k**2)
        mean = sum(p[k] * k**2 for k in range(n))
        assert all(f[a] - sum(P[a][b] * f[b] for b in range(n)) == a**2 - mean for a in range(n))


def test_known_chains():
    urn = MarkovChain.ehrenfest(6)
    assert urn.stationary() == {k: Fraction(comb(6, k), 64) for k in range(7)}
    assert urn.period() == 2 and urn.is_reversible()
    p = Fraction(2, 5)
    game = MarkovChain.gamblers_ruin(7, p)
    r = (1 - p) / p
    assert game.hitting_chances(7) == {k: (1 - r**k) / (1 - r**7) for k in range(8)}
    assert game.absorption_chances(3)[7] == (1 - r**3) / (1 - r**7)
    assert sorted(game.absorbing_states()) == [0, 7] and not game.is_irreducible()
    fair = MarkovChain.gamblers_ruin(7)
    assert fair.is_martingale(lambda k: k) and not fair.is_martingale(lambda k: k**2)
    walk = MarkovChain.random_walk(Graph.petersen())
    assert set(walk.stationary().values()) == {Fraction(1, 10)}
    close(walk.entropy_rate(), ln(3), 40)
    found = MarkovChain.from_sequence("aabab" * 3)
    assert sum(found.chance("a", b) for b in "ab") == 1
    raises(ValueError, MarkovChain, [["0.5", "0.6"], [0, 1]])


def test_optimal_stopping():
    # The value is the smallest function above the reward that doesn't go up on average
    rng = random.Random(2)
    chain = random_chain(rng, 5)
    reward = [rng.randint(0, 9) for _ in range(5)]
    rule = optimal_stopping(chain, lambda k: reward[k], cost=1)
    for a in range(5):
        on = sum(chain.chance(a, b) * rule.values[b] for b in range(5)) - 1
        assert rule.values[a] == max(reward[a], on)
        assert (a in rule.stop) == (reward[a] >= on)


def test_jumps_and_queues():
    process = MarkovProcess([[-3, 2, 1], [1, -1, 0], [2, 2, -4]])
    p = process.stationary()
    Q = [[-3, 2, 1], [1, -1, 0], [2, 2, -4]]
    assert all(sum(p[a] * Q[a][b] for a in range(3)) == 0 for b in range(3))
    close(process.after(60, 0)[1], p[1], 20)
    close(MarkovProcess([[-2, 2], [3, -3]]).after(1, 0)[0], (3 + 2 * exp(-5)) / 5, 40)
    # Erlang's formulas, against the process itself
    for queue in (Queue(3, 2, servers=2), Queue(3, 2, servers=2, room=5), Queue(3, 2, servers=2, room=2)):
        process = queue.process()
        for n in range(5):
            close(queue.chance(n), process.chance(n), 30)
        close(queue.customers, process.mean(), 30)
    assert Queue(3, 2, servers=2, room=2).chance_lost == Fraction(9, 29)
    # Little: customers = rate * time. Pollaczek and Khinchin for a uniform time
    shop = Queue(2, RandomVariable.uniform(0, "0.6"))
    close(shop.waiting, 2 * shop.waiting_time, 40)
    close(shop.waiting_time, 2 * Num("0.12") / (2 * (1 - Num("0.6"))), 30)
    network = QueueNetwork({"a": 1}, {"a": 3, "b": 4}, {"a": {"b": "1/2"}, "b": {"a": "1/2"}})
    assert network.rates == {"a": Fraction(4, 3), "b": Fraction(2, 3)}
    assert network.time == network.customers == Fraction(4, 5) + Fraction(1, 5)
    herd = BirthDeathProcess(lambda n: n, lambda n: 2 * n)
    assert herd.extinction_chance(3) == 1
    close(herd.extinction_time(1), ln(2), 20)


def test_families():
    family = BranchingProcess({0: "1/4", 1: "1/4", 2: "1/2"})
    chances = family.generation_chances(3, 8)
    close(sum(chances), 1, 40)
    close(sum(k * p for k, p in enumerate(chances)), family.mean**3, 40)
    close(sum(k**2 * p for k, p in enumerate(chances)), family.mean**6 + family.generation_variance(3), 40)
    close(chances[0], family.extinct_by(3), 40)
    # Everyone who ever lived, with Poisson children: Borel's distribution
    small = BranchingProcess(RandomVariable.poisson("0.5"))
    for n, p in enumerate(small.total_chances(5)):
        if n:
            close(p, exp(-Num(n) / 2) * (Num(n) / 2)**(n - 1) / factorial(n), 30)


def test_walks_against_all_paths():
    steps = {1: Fraction(1, 2), -1: Fraction(1, 4), -2: Fraction(1, 4)}
    walk = RandomWalk(steps)
    n, places, tops, back, first = 6, {}, {}, 0, 0
    for path in product(steps, repeat=n):
        chance, x, top, reached, home = Fraction(1), 0, 0, None, None
        for k, s in enumerate(path):
            chance *= steps[s]
            x += s
            top = max(top, x)
            reached = k if x == 2 and reached is None else reached
            home = k if x == 0 and home is None else home
        places[x] = places.get(x, 0) + chance
        tops[top] = tops.get(top, 0) + chance
        back += chance * (home == n - 1)
        first += chance * (reached == n - 1)
    assert walk.after(n) == places and walk.maximum(n) == tops
    assert walk.first_returns(n)[-1] == back and walk.first_passage(2, n)[-1] == first
    assert walk.returns(n)[-1] == places[0]
    assert walk.mean == Fraction(-1, 4) and RandomWalk().chance_before(3, -2) == Fraction(2, 5)
    assert RandomWalk().time_between(3, -2) == 6
    close(lattice_return_chance(3), Num("0.340537329550999142826273184432902896697821"), 30)       # Watson and Glasser
    close(RandomWalk({1: "1/3", -1: "2/3"}).ever_reaches(4), Num(1) / 16, 40)


def test_arrivals():
    rain = PoissonProcess(lambda t: 3 * t**2)
    close(rain.mean(1, 2), 7, 12)
    close(rain.count(0, 1).mean(), 1, 12)
    close(PoissonProcess(4).thinned("0.25").mean(0, 5), 5, 40)
    pay = PoissonProcess(2, {1: "0.5", 2: "0.5"})
    p = pay.total_chances(1, 30)
    close(sum(p), 1, 12)
    close(sum(k * q for k, q in enumerate(p)), 3, 9)
    # Lamps that last a sum of two exponential times: 1/2 (t - 1/2 + exp(-2t)/2) with rate 1
    lamps = RenewalProcess(RandomVariable.gamma(2, 1))
    close(lamps.rate, Num("0.5"), 30)
    assert abs(float(lamps.mean(2)) - float(Num(2) / 2 - Num("0.25") + exp(-4) / 4)) < 1e-4
    times = PoissonProcess(5).simulate(400, seed=3)
    assert times == sorted(times) and abs(len(times) - 2000) < 200


def test_brownian_motion():
    W, X = BrownianMotion(), BrownianMotion(drift="0.5", sd=2, start=1)
    close(W.chance_to_exceed(2, 3), 2 * (1 - probability(RandomVariable.normal() < 2 / sqrt(Num(3)))), 30)
    close(W.chance_before(2, -3), Num("0.6"), 40)
    close(W.time_between(2, -3), 6, 40)
    close(W.zero_chance(1, 4), 2 * acos(Num("0.5")) / pi(), 40)
    assert W.covariance(2, 5) == 2 and W.chance_to_hit(7) == 1
    # exp(-2 drift X/sd^2) doesn't change on average, so stopping it gives the chance
    h = X.chance_before(4, -1)
    m = lambda x: exp(-Num(x) / 4)
    close(h * m(4) + (1 - h) * m(-1), m(1), 40)
    close(h * 4 - (1 - h) - 1, X.time_between(4, -1) / 2, 40)
    path = W.simulate(2, 5000, seed=1)
    assert abs(quadratic_variation(path)[-1] - 2) < 0.2 and W.simulate(2, 5000, seed=1) == path


def test_gaussian_processes():
    W = GaussianProcess.brownian()
    tied = W.given([1], [0])                           # Brownian motion that has to come back is a bridge
    bridge = GaussianProcess.bridge(1)
    for s, t in ((Num("0.2"), Num("0.7")), (Num("0.5"), Num("0.5"))):
        close(tied.covariance(s, t), bridge.covariance(s, t), 30)
        close(bridge.covariance(s, t), min(s, t) - s * t, 40)
        close(GaussianProcess.fractional_brownian("0.5").covariance(s, t), min(s, t), 40)
    sea = GaussianProcess.smooth()
    known = sea.given([0, 2], [1, -1])
    close([known.mean(0), known.mean(2), known.mean(1)], [1, -1, 0], 30)
    X = RandomVariable.normal(0, sqrt(Num(3)))
    close(W.log_chance([3], [2]), ln(X.pdf(2)), 30)


def test_hidden_chains():
    move, show = [["0.7", "0.3"], ["0.2", "0.8"]], [["0.9", "0.1"], ["0.4", "0.6"]]
    model = HiddenMarkovModel(MarkovChain(move), {s: dict(enumerate(row)) for s, row in enumerate(show)})
    seen = [0, 1, 1, 0, 1]
    p = [[Fraction(x) for x in row] for row in move]
    q = [[Fraction(x) for x in row] for row in show]
    begin = MarkovChain(move).stationary()
    total, best, last, second = 0, (0, None), 0, 0
    for path in product(range(2), repeat=5):
        chance = begin[path[0]]
        for k, s in enumerate(path):
            chance *= q[s][seen[k]] * (p[path[k - 1]][s] if k else 1)
        total += chance
        best = max(best, (chance, path))
        last += chance * path[-1]
        second += chance * path[1]
    close(model.chance(seen), as_num(total), 30)
    close(model.log_chance(seen), ln(as_num(total)), 20)
    assert tuple(model.most_likely_path(seen)) == best[1]
    close(model.now(seen)[1], as_num(last / total), 20)
    close(model.states(seen)[1][1], as_num(second / total), 20)
    states, signals = model.simulate(300, seed=5)
    assert model.fit(signals, 15).log_chance(signals) >= model.log_chance(signals) - Num("0.000001")


def test_examples_of_methods():
    method_examples(MarkovChain, MarkovProcess, BirthDeathProcess, BranchingProcess, RandomWalk, PoissonProcess, RenewalProcess, Queue, QueueNetwork,
                    BrownianMotion, GaussianProcess, HiddenMarkovModel, StoppingRule)


if __name__ == "__main__":
    run(globals())
