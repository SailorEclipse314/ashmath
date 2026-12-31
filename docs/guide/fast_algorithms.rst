Fast and structured algorithms
==============================

.. currentmodule:: ashmath

Often a large problem has a pattern, and with it the work for n numbers grows like n instead of n**2 or n**3. The fast Fourier transform is the best known example. This page
has the others.

Almost all of them have ``precision=``. Up to 12 digits they use ordinary floats, which is quick, and for more digits they use Nums. ``fast=`` chooses by hand.

Equations on a grid: multigrid
------------------------------

Heat, electricity and pressure on a grid give large sparse systems. `conjugate_gradient` needs more steps for a finer grid. `Multigrid` doesn't, because it solves the smooth
part of the problem on coarser and coarser grids:

>>> for n in (20, 40, 80):
...     A = SparseMatrix.grid_laplacian(n, n, fast=True)
...     b = [k % 5 for k in range(n*n)]
...     print(n*n, conjugate_gradient(A, b, precision=8).steps, Multigrid(A).solve(b, precision=8).steps)
400 55 7
1600 108 7
6400 206 8

It makes the coarser grids from the matrix alone, so the grid can have any shape. You can also give it to a solver, with ``precondition=Multigrid(A)``.

Many points that pull at each other
-----------------------------------

The potential of n charges at n places is a sum over n**2 pairs. `fast_multipole` puts far-away charges together into groups, and only looks at each pair for close ones:

>>> points = [(37*k % 1000/1000, k*k % 997/997) for k in range(1000)]             # all over a square
>>> V = fast_multipole(points, [1]*1000, precision=8)
>>> slow = sum(ln(sqrt((x - points[0][0])**2 + (y - points[0][1])**2)) for x, y in points[1:])
>>> abs(V[0] - slow) < 1e-5
True

This is for points in the plane, where the potential is ln(distance). ``kind="field"`` gives the force.

For any other force, and in any number of dimensions, there is `HierarchicalMatrix`. It is made from a function of two points and multiplies and solves like a matrix. Here it is a
covariance that gets smaller with the distance:

>>> places = [k/1000 for k in range(1000)]
>>> K = HierarchicalMatrix(lambda x, y: exp(-abs(x - y)) + (x == y), places, precision=6)
>>> K
<1000x1000 hierarchical matrix with 250 blocks, rank up to 1, 11% of the numbers>
>>> K.solve([1]*1000, positive=True).converged
True

Matrices of low rank
--------------------

A large smooth table has little in it. `cross_approximation` finds that out from a few rows and columns, and keeps the matrix as a product of a tall and a wide one:

>>> A = cross_approximation(lambda i, j: 1/Num(i + j + 100), 1000, 1000)
>>> A
<1000x1000 matrix of rank 11, 22000 numbers instead of 1000000>

If you have all numbers already, `LowRankMatrix.from_matrix` finds the best one. Sums, products and ``A @ v`` work with the short form, and `LowRankMatrix.shortened` keeps the rank low.

Did a few connections change in a system that you can solve quickly? `solve_with_low_rank` doesn't begin again:

>>> A = SparseMatrix.diagonals({-1: -1, 0: 3, 1: -1}, 100)
>>> change = LowRankMatrix(Matrix([[1]] + [[0]]*99), Matrix([[2] + [0]*99]))       # 2 more in the first corner
>>> x = solve_with_low_rank(A.lu(), change, [4] + [1]*99)
>>> round(5*x[0] - x[1], 40)
4

Tables with many indices
------------------------

A table with 8 indices from 0 to 9 has 100 million numbers. A `TensorTrain` keeps it as a chain of small tables, and finds these from a few thousand of the numbers:

>>> T = TensorTrain.from_function(lambda *i: 1/(1 + sum(i)), (10,)*8)
>>> T.count, round(T.sum()/10**8, 7)
(6180, 0.028566)

Trains can be added and multiplied place by place. `TensorTrain.rounded` makes them short again.

With this an integral over 10 variables gets 8 digits in about a second. Random points would need more than 10**12 calls for that:

>>> round(tensor_train_integral(lambda *x: 1/(1 + sum(x)), *[(0, 1)]*10, precision=9), 8)
0.17081414

The same number on each diagonal
--------------------------------

A `ToeplitzMatrix` only needs its first column and row. It multiplies with the fast Fourier transform and solves in n**2 steps:

>>> A = ToeplitzMatrix([1/Num(k + 1)**2 for k in range(300)])
>>> x = A.solve([1]*300)
>>> norm(A @ x - Vector([1]*300)) < Num("1e-45")
True

If the matrix also wraps around, it is a `CirculantMatrix`, and everything takes only n log(n) steps:

>>> CirculantMatrix([3, 1, 0, 0]).inverse().to_matrix()[0, 0]
0.3375

Measurements at irregular times
-------------------------------

`fft` needs even distances. `nonuniform_fft` doesn't:

>>> times = [k + 0.3*sin(k) for k in range(500)]
>>> signal = [cos(2*pi()*40*t/500) for t in times]
>>> X = nonuniform_fft(signal, [2*pi()*t/500 for t in times], 100)
>>> max(range(100), key=lambda k: abs(X[k]))
40

`nonuniform_fourier_sum` goes the other way, from waves to values at any places.

Together with the solvers
-------------------------

`LowRankMatrix`, `HierarchicalMatrix`, `ToeplitzMatrix` and `CirculantMatrix` can all be given to `conjugate_gradient`, `gmres` and the other solvers of
:doc:`numerical algebra <numerical_algebra>`, which only need ``A @ v``. The best preconditioner for a Toeplitz matrix is a circulant one:

>>> column = [Num(1)/(1 + k)**2 for k in range(400)]
>>> A = ToeplitzMatrix(column, fast=True)
>>> C = CirculantMatrix([column[min(k, 400 - k)] for k in range(400)], fast=True)
>>> conjugate_gradient(A, [1]*400).steps, conjugate_gradient(A, [1]*400, precondition=C.solve).steps
(21, 6)

What to watch out for
---------------------

- The precision is compared with the size of the whole answer, not with each number in it. Where large parts cancel, fewer digits are right.
- `cross_approximation` and `TensorTrain.from_function` only look at some places. A narrow peak can stay hidden, though a TensorTrain is tested at random places at the end.
- A tensor train depends on the order of the indices. Put those next to each other that have to do with each other. Random numbers have no short train at all.
- For small problems the simple way is quicker. For `fast_multipole` that is below about 500 points, and for `HierarchicalMatrix` below about 1000.
- `Multigrid` is made for matrices whose numbers next to the diagonal have the opposite sign, as those of heat and electricity do.
