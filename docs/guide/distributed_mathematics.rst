Parallel and distributed mathematics
====================================

.. currentmodule:: ashmath

:doc:`Several cores and graphics cards <parallel_computing>` is about using the computer that you have. This page is about the mathematics of splitting up work: how much
faster it can get, who does what, how much has to be sent around, and how to cut an equation into parts.

How much faster?
----------------

If 5 percent of the work can't be split, no number of cores makes it more than 20 times as fast. That is Amdahl's law:

>>> amdahl_speedup("0.05", inf)
20
>>> round(amdahl_speedup("0.05", 100), 2)
16.81

`gustafson_speedup` asks the question the other way round: how much more work can be done in the same time?

>>> gustafson_speedup("0.05", 100)
95.05

In practice cores also disturb each other, and at some point more of them make it slower. `fit_scaling` finds the law from measured times:

>>> law = fit_scaling([1, 2, 4, 8, 16], [100, "53.5", "31.75", "23.875", "25.9375"])
>>> law
<speedup law with 5% serial work and crosstalk 0.01>
>>> law.best_cores, round(law.speedup(10), 2)
(10, 4.26)

Who does what
-------------

A `TaskGraph` holds tasks, how long each takes, and which ones must be done before. Its span is the longest chain, and no number of cores can be quicker than that:

>>> work = TaskGraph({"a": 2, "b": 3, "c": 4, "d": 1}, {"c": ["a"], "d": ["b", "c"]})
>>> work.work, work.span, work.critical_path()
(10, 7, ['a', 'c', 'd'])
>>> print(work.schedule(2))
core 0: a 0-2, c 2-6, d 6-7
core 1: b 0-3

`TaskGraph.sum_in_pairs`, `TaskGraph.fourier` and `TaskGraph.cholesky` are ready-made ones, for sums, the fast Fourier transform and a decomposition of matrices.

On all your cores
-----------------

These three run on the cores of your computer:

>>> parallel_reduce(lcm, range(1, 41))
5342931457063200
>>> parallel_scan(lambda a, b: a + b, [3, 1, 4, 1, 5])
[3, 4, 8, 9, 14]
>>> parallel_monte_carlo(lambda r: r.randint(1, 6) + r.randint(1, 6) > 9, 20000, seed=1)
<0.1666 +- 0.0026 from 20000 points>

The answer of `parallel_monte_carlo` is the same for any number of cores, because each part of the work has its own random numbers.

A computer with many processes
------------------------------

Large computers consist of many small ones that send each other messages. A `Cluster` simulates one, so that you can try such programs without having one. A program is a
function with ``yield``. It knows its own number ``me.rank``, and the number of all, ``me.size``:

>>> def program(me, n):
...     mine = range(me.rank + 1, n + 1, me.size)
...     yield me.work(2*len(mine))
...     return (yield from me.reduce(sum(1/Num(k)**2 for k in mine)))
>>> run = Cluster(8).run(program, 10000)
>>> round(run.answers[0], 10), run.messages, run.time
(1.6448340718, 7, 5533)

Time is counted in steps of work. A message costs a fixed time (latency) and a bit more for each number. `ClusterRun.timeline` has all the details, and a program where two processes wait
for each other raises an error.

Matrices in blocks, with Cannon's method, or with "summa":

>>> A = Matrix([[i + j for j in range(6)] for i in range(6)])
>>> C, run = distributed_product(A, A, 9)
>>> C == A @ A, run.messages
(True, 48)

`communication_bound` says how much every method must send at least, and `distributed_conjugate_gradient` solves equations with the rows spread over the processes.

Equations in parts
------------------

`split_graph` cuts a graph, or the grid behind a sparse matrix, into parts of the same size with few connections between them:

>>> split_graph(SparseMatrix.grid_laplacian(30, 10), 3)
<3 parts with 100 to 100 vertices, 20 edges between them>

`schur_solve` first solves for the border between the parts, and then each part by itself, on all cores. That is exact. `schwarz_solve` goes back and forth between
overlapping parts. A `SchwarzPreconditioner` does one such round, which helps `conjugate_gradient`:

>>> A = SparseMatrix.grid_laplacian(24, 24, fast=True)
>>> P = SchwarzPreconditioner(A, 9, overlap=2)
>>> conjugate_gradient(A, [1]*576).steps, conjugate_gradient(A, [1]*576, precondition=P).steps
(53, 32)

Time in parts
-------------

Each moment depends on the one before, so it seems that nobody could begin with tomorrow. `parareal` does: a rough solution says about where to start, all slices of time are worked out at once, and
a few rounds correct the starts:

>>> run = parareal(lambda t, y: y*cos(t), 1, 0, 6, slices=12)
>>> run
<12 slices of time, 3 rounds, last change 7.6e-12>
>>> round(run.speedup, 2)
3.45

Without a boss
--------------

In a network where everyone only talks to neighbors, `consensus` finds the average of all values. How quickly depends on the shape of the network:

>>> values = [k**2 for k in range(16)]
>>> consensus(Graph.cycle(16), values).steps, consensus(Graph.hypercube(4), values).steps
(527, 55)

`gossip` needs no common clock: random pairs meet and take their average.

What to watch out for
---------------------

- A `Cluster` is a simulation in one Python process. It says how long a program would take, but doesn't make it faster. For that, use the
  functions of :doc:`several cores <parallel_computing>`.
- `parallel_reduce` and `parallel_scan` need an operation where the brackets don't matter: (a·b)·c = a·(b·c). Subtraction isn't one.
- `TaskGraph.schedule` finds a good plan, but the very best one is too hard to find for many tasks. `TaskGraph.bounds` says how far off it can be.
- `PararealRun.speedup` counts steps, not the time for sending. Equations that swing for a long time need many rounds.
- `schwarz_solve` needs a symmetric matrix that is positive definite.
