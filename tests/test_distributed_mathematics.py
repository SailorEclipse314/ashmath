"""Checks laws of speedup, plans, simulated clusters and split-up problems: python tests/test_distributed_mathematics.py"""

import random

from checks import close, method_examples, raises, run
from ashmath import *
from itertools import permutations, product          # ashmath has a permutations too


def test_examples():
    method_examples(ScalingLaw, Schedule, TaskGraph, Cluster, ClusterProcess, ClusterRun, GraphSplit, SchwarzPreconditioner, PararealRun, ConsensusRun)


def test_speedups():
    for n in (1, 2, 7, 100):
        assert amdahl_speedup(0, n) == n == gustafson_speedup(0, n)
        assert amdahl_speedup(1, n) == 1 == gustafson_speedup(1, n)
        close(ScalingLaw("0.1").speedup(n), amdahl_speedup("0.1", n))
        if n > 1:
            close(serial_fraction(amdahl_speedup("0.1", n), n), Num("0.1"))
    # Gustafson's work in Amdahl's words: the serial share of the larger problem is s/(s + (1 - s)*n)
    s, n = Num("0.2"), 50
    close(gustafson_speedup(s, n), amdahl_speedup(s/(s + (1 - s)*n), n))
    law = ScalingLaw("0.03", "0.002", 5)
    assert law.best_cores == max(range(1, 100), key=law.speedup)
    assert ScalingLaw("0.03").best_cores is None and ScalingLaw(1, "0.1").best_cores == 1
    cores = [1, 2, 3, 6, 12, 40]
    found = fit_scaling(cores, [law.time(n) for n in cores])
    close([found.serial, found.crosstalk, found.one_core], [law.serial, law.crosstalk, 5], 40)
    found = fit_scaling(cores, [amdahl_speedup("0.1", n)**-1 for n in cores])
    close([found.serial, found.crosstalk], ["0.1", 0], 40)
    # faster than the law allows: nothing goes below 0
    found = fit_scaling([1, 2, 4], [1, "0.45", "0.2"])
    assert found.serial == 0 == found.crosstalk
    raises(ValueError, amdahl_speedup, 2, 3)
    raises(ValueError, amdahl_speedup, 0, inf)
    raises(ValueError, amdahl_speedup, 0, 0)
    raises(ValueError, serial_fraction, 1, 1)
    raises(ValueError, fit_scaling, [1, 2], [1, 1])


def random_tasks(n, seed):
    r = random.Random(seed)
    return TaskGraph({k: r.randint(1, 6) for k in range(n)}, {k: [j for j in range(k) if r.random() < 0.3] for k in range(n)})


def best_time(T, cores):
    """The shortest time, from all orders of the tasks."""
    best = None
    for order in permutations(T.works):
        free, ends, last = [Num(0)]*cores, {}, Num(0)
        for t in order:
            if any(u not in ends for u in T.after[t]):
                break
            start = max([ends[u] for u in T.after[t]] + [min(free), last])
            core = max((k for k in range(cores) if free[k] <= start), key=lambda k: free[k])
            free[core] = ends[t] = start + T.works[t]
            last = start
        else:
            best = max(free) if best is None else min(best, max(free))
    return best


def test_plans():
    for seed in range(30):
        T = random_tasks(12, seed)
        path = T.critical_path()
        assert sum(T.works[t] for t in path) == T.span and all(a in T.after[b] for a, b in zip(path, path[1:]))
        slack = T.slack()
        assert all(slack[t] == 0 for t in path) and min(slack.values()) == 0
        assert T.schedule(1).time == T.work and T.schedule(12).time == T.span
        for cores in (2, 3):
            plan, (least, most) = T.schedule(cores), T.bounds(cores)         # Schedule checks that nothing overlaps
            assert least <= plan.time <= most and 0 < plan.efficiency <= 1
            assert T.schedule(cores, best=True).time <= plan.time
    for seed in range(8):
        T = random_tasks(6, seed + 100)
        for cores in (2, 3):
            assert T.schedule(cores, best=True).time == best_time(T, cores)
    for n in (2, 3, 7, 100):
        T = TaskGraph.sum_in_pairs(n)
        assert T.work == n - 1 and T.span == ceil(log(n, 2) - Num("1e-30"))
    assert all(len(TaskGraph.fourier(16).after[t]) == 2 for t in TaskGraph.fourier(16).works if t[0])
    for n in (2, 3, 8):
        assert TaskGraph.cholesky(n).work == n**3 and TaskGraph.cholesky(n).span == 9*n - 10
    assert TaskGraph(["a", "b"], {"b": ["a"]}).graph().topological_order() == ["a", "b"]
    raises(ValueError, TaskGraph, ["a", "b"], {"a": ["b"], "b": ["a"]})
    raises(ValueError, TaskGraph, ["a"], {"a": ["b"]})
    raises(ValueError, TaskGraph, {"a": 0})
    T = TaskGraph(["a", "b"], {"b": ["a"]})
    raises(ValueError, Schedule, T, 2, {"a": (0, 0), "b": (1, 0)})
    raises(ValueError, Schedule, TaskGraph(["a", "b"]), 1, {"a": (0, 0), "b": (0, "0.5")})
    raises(ValueError, random_tasks(20, 1).schedule, 2, best=True)


def test_combining():
    words = [chr(97 + k % 26) for k in range(500)]
    assert parallel_reduce(lambda a, b: a + b, words) == "".join(words)           # the order must stay
    assert parallel_scan(lambda a, b: a + b, words)[122] == "".join(words[:123])
    assert parallel_scan(lambda a, b: a + b, []) == [] and parallel_scan(max, [3]) == [3] == [parallel_reduce(max, [3])]
    raises(ValueError, parallel_reduce, max, [])

    def slow(a, b):                                                                # enough work for other processes
        for k in range(3000):
            k*k
        return (a*b) % 1000003
    items = list(range(1, 4000))
    totals = [1]
    for k in items:
        totals.append(totals[-1]*k % 1000003)
    assert parallel_scan(slow, items) == totals[1:]
    assert parallel_reduce(slow, items) == totals[-1]


def test_random_averages():
    f = lambda r: r.random()**2
    a = parallel_monte_carlo(f, 40000, seed=3)
    assert abs(a.value - Num(1)/3) < 4*a.error and a.count == 40000
    assert abs(a.error/sqrt(Num(4)/45/40000) - 1) < Num("0.05")
    with use_cores(1):
        assert parallel_monte_carlo(f, 40000, seed=3).value == a.value
    assert parallel_monte_carlo(f, 1000).value != parallel_monte_carlo(f, 1000).value
    set_seed(5)
    first = parallel_monte_carlo(f, 1000).value
    set_seed(5)
    assert parallel_monte_carlo(f, 1000).value == first
    assert parallel_monte_carlo(lambda r: 1, 2).error == 0
    raises(ValueError, parallel_monte_carlo, f, 1)


def test_messages():
    """Each way to talk together, for many numbers of processes and every root."""
    text = lambda a, b: a + b
    for p in (1, 2, 3, 4, 5, 8, 13):
        cluster = Cluster(p, latency=10, per_number=1)
        name = "".join(chr(97 + k) for k in range(p))

        def program(me, root):
            mine = name[me.rank]
            out = [(yield from me.broadcast(mine if me.rank == root else None, root)), (yield from me.reduce(mine, text, root)), (yield from me.all_reduce(mine, text)),
                   (yield from me.gather(mine, root)), (yield from me.scatter(list(name) if me.rank == root else None, root)), (yield from me.all_gather(mine)),
                   (yield from me.all_to_all([mine + c for c in name])), (yield from me.scan(mine, text)),
                   (yield from me.all_reduce([me.rank*10 + k for k in range(17)], ring=True))]
            yield from me.barrier()
            return out
        for root in {0, p//2, p - 1}:
            result = cluster.run(program, root)
            for r, out in enumerate(result.answers):
                assert out[0] == name[root] and out[1] == (name if r == root else None) and out[2] == name
                assert out[3] == (list(name) if r == root else None) and out[4] == name[r] and out[5] == list(name)
                assert out[6] == [c + name[r] for c in name] and out[7] == name[:r + 1]
                assert out[8] == [10*p*(p - 1)//2 + k*p for k in range(17)]


def test_costs():
    # a broadcast needs log2(p) rounds
    for p in (2, 5, 8, 100):
        result = Cluster(p, latency=7, per_number=2).run(lambda me: (yield from me.broadcast(Vector([1]*10))))
        assert result.time == 27*ceil(log(p, 2) - Num("1e-30")) and result.messages == p - 1 and result.numbers == 10*(p - 1)
    # for long lists the ring sends fewer numbers per process: 2*(p - 1)/p of the list
    both = [Cluster(8, latency=1, per_number=1).run(lambda me, ring: (yield from me.all_reduce([1]*8000, ring=ring)) and 0, ring) for ring in (False, True)]
    assert both[1].time < both[0].time/2
    assert max(n for _, n in both[1].traffic.values()) == 14000

    def wait(me):
        yield me.work(5)
        if me.rank:
            yield me.receive(0)
        else:
            yield me.work(100)
            yield me.send(1, None)
    result = Cluster(2, latency=3).run(wait)
    assert result.clocks == [108, 108] and result.spent(1, "wait") == 103 and result.spent(1) == 5
    close(result.busy, Num(110)/216)

    def hang(me):
        yield me.receive(1 - me.rank)
    raises(RuntimeError, Cluster(2).run, hang)
    raises(TypeError, Cluster(2).run, lambda me: (yield 5))
    raises(ValueError, Cluster(2).run, lambda me: (yield me.send(me.rank, 1)))
    raises(ValueError, Cluster, 0)


def test_products():
    r = random.Random(2)
    for (n, m, k), p in product(((4, 4, 4), (5, 7, 6)), (1, 4, 9, 16)):
        A, B = Matrix([[r.randint(-9, 9) for _ in range(m)] for _ in range(n)]), Matrix([[r.randint(-9, 9) for _ in range(k)] for _ in range(m)])
        for method in ("cannon", "summa"):
            C, result = distributed_product(A, B, p, method)
            assert C == A @ B
            if p > 1 and n == m == k:
                assert max(sum(c for ends, (_, c) in result.traffic.items() if rank in ends) for rank in range(p)) >= communication_bound(n, p)
    raises(ValueError, distributed_product, A, B, 5)
    raises(ValueError, distributed_product, A, B, 36)
    close(communication_bound(1000, 64, 1000), Num(10)**9/(64*sqrt(8000)) - 1000)


def test_distributed_equations():
    A = SparseMatrix.grid_laplacian(6, 7)
    b = [k % 5 - 1 for k in range(42)]
    x = A.solve(b)
    for p in (1, 3, 8):
        close(distributed_conjugate_gradient(A, b, p, precision=40)[0], x, 38)
    raises(ValueError, distributed_conjugate_gradient, [[1, 0], [0, -1]], [1, 1], 2)
    raises(ArithmeticError, distributed_conjugate_gradient, A, b, 2, steps=2)
    assert distributed_conjugate_gradient(A, [0]*42, 2)[0] == Vector([0]*42)


def test_splits():
    for graph, parts, most in ((Graph.grid(10, 10), 2, 10), (Graph.path(50), 5, 4), (Graph.cycle(40), 4, 4), (Graph.grid(12, 12), 4, 26), (Graph.complete(6), 6, 15), (Graph.petersen(), 3, 12)):
        s = split_graph(graph, parts)
        assert sorted(s.order()) == sorted(graph) and len(s.parts) == parts
        assert len(s.cut) <= most and s.balance < Num("1.25"), s
        of = {a: k for k, part in enumerate(s.parts) for a in part}
        assert len(s.cut) == sum(of[a] != of[b] for a, b in graph.edges())
    s = split_graph(Graph([(1, 2), (3, 4)]), 2)
    assert not s.cut
    raises(ValueError, split_graph, Graph.path(3), 4)


def test_split_equations():
    r = random.Random(4)
    A = SparseMatrix.grid_laplacian(9, 8)
    B = A + SparseMatrix({(i, j): Num(r.randint(-5, 5))/20 for i in range(72) for j in (i - 1, i + 9) if 0 <= j < 72}, 72)     # not symmetric
    C = A + SparseMatrix({(i, i): I for i in range(72)}, 72)
    b = [r.randint(-5, 5) for _ in range(72)]
    for M in (A, B, C):
        x = M.solve(b)
        for parts in (1, 2, 5, [[2*k for k in range(36)], [2*k + 1 for k in range(36)]]):
            close(schur_solve(M, b, parts), x, 42)
        for overlap, coarse in ((0, False), (2, True)):
            s = schwarz_solve(M, b, 4, overlap=overlap, coarse=coarse, precision=30)
            assert s.converged
            close(s.x, x, 26)
        close(schur_solve(SparseMatrix(M, fast=True), b, 4), x, 11)
        close(schwarz_solve(SparseMatrix(M, fast=True), b, 4).x, x, 9)
    # one part is everything: one step, and the coarse system keeps the number of steps small
    assert schwarz_solve(A, b, 1).steps == 1
    long = SparseMatrix.diagonals({-1: -1, 0: 2, 1: -1}, 640, fast=True)
    without, using = [schwarz_solve(long, [1]*640, 32, overlap=2, coarse=c, precision=8).steps for c in (False, True)]
    assert using < without
    raises(ValueError, schur_solve, A, b, [[0, 1], [1, 2]])
    raises(ValueError, schur_solve, A, [1, 2])


def test_slices_of_time():
    f = lambda t, x, v: Vector(v, -x - v/5 + sin(t))
    whole = parareal(f, [1, 0], 0, 5, slices=1, fine=80, precision=12)
    run = parareal(f, [1, 0], 0, 5, slices=8, fine=10, precision=12)
    assert run.converged and run.rounds < 8 and len(run.values) == 9 and run.times[-1] == 5
    close(run.values[-1], whole.values[-1], 11)
    close(run.values[-1], solve_ode(lambda t, x, v: f(t, x, v), 0, [1, 0])(5), 5)
    # after as many rounds as slices it is the fine solution, whatever happens
    run = parareal(lambda t, y: 3*y*(1 - y), "0.01", 0, 6, slices=5, fine=4, precision=30)
    whole = parareal(lambda t, y: 3*y*(1 - y), "0.01", 0, 6, slices=1, fine=20, precision=30)
    close(run.values[-1], whole.values[-1], 28)
    assert run.changes == sorted(run.changes, reverse=True) or run.converged
    raises(ValueError, parareal, lambda t, x, y: x, 1, 0, 1)
    raises(ValueError, parareal, lambda t, x: x, 1, 0, 1, slices=0)


def test_agreement():
    values = dict(enumerate([5, 1, 7, 7, 2, 0, 3, 3, 4, 8], 1))
    for graph in (Graph.petersen(), Graph.path(10), Graph.star(10)):
        names = list(graph)
        run = consensus(graph, list(values.values()), precision=8)
        assert run.converged and run.average == 4 and set(run.values) == set(names)
        close(sum(run.values.values()), 40)
        spread = run.spread()
        assert abs(spread[-1]/spread[-2] - run.rate) < Num("0.01") and 0 < run.rate < 1
    run = gossip(Graph.petersen(), values if set(values) == set(Graph.petersen()) else list(values.values()), seed=2)
    assert run.converged and run.spread()[-1] < Num("1e-6")
    raises(ValueError, consensus, Graph([(1, 2), (3, 4)]), [1, 2, 3, 4])
    raises(ValueError, consensus, Graph.path(3), {1: 1, 2: 2})
    assert not consensus(Graph.path(10), range(10), steps=3).converged


if __name__ == "__main__":
    run(globals())
