Numerical algebra
=================

.. currentmodule:: ashmath

The page about :doc:`linear algebra <linear_algebra>` is about full matrices. This one is about large matrices that are mostly 0,
about methods that get closer to the answer step by step, and about how far off an answer can be.

Sparse matrices
---------------

`SparseMatrix` keeps only the numbers that aren't 0. You can give them with their places, or as diagonals:

>>> A = SparseMatrix({(0, 0): 4, (0, 2): 1, (1, 1): 3, (2, 2): 5})
>>> A
<3x3 sparse matrix with 4 numbers that aren't 0>
>>> A @ [1, 1, 1]
Vector(5, 3, 5)
>>> T = SparseMatrix.diagonals({-1: -1, 0: 2, 1: -1}, 5)
>>> T.count, T.bandwidth
(13, 1)

``SparseMatrix.grid_laplacian`` is the matrix behind heat and electricity on a grid, here one of 30 by 30 points. With ``fast=True`` it has
floats inside, which is much quicker and gives about 15 digits:

>>> G = SparseMatrix.grid_laplacian(30, 30, fast=True)
>>> G.shape, G.count
((900, 900), 4380)

``+ - * @`` and ``**`` work, and so do ``.T`` and ``.H``.

Elimination
-----------

``solve`` eliminates in an order that makes few new numbers, and ``lu`` keeps the factors, for many right sides:

>>> T.solve([1, 0, 0, 0, 1])
Vector(1, 1, 1, 1, 1)
>>> F = T.lu()
>>> F.solve([0, 0, 1, 0, 0])
Vector(0.5, 1, 1.5, 1, 0.5)
>>> F.det()
6

``narrow_order`` puts the rows in an order where all numbers are close to the diagonal.

Step by step
------------

For really large matrices elimination takes too much memory. These methods only multiply by the matrix:

.. list-table::
   :header-rows: 1

   * - Method
     - The matrix
   * - `conjugate_gradient`
     - Hermitian, with all eigenvalues above 0
   * - `minimal_residual`
     - Hermitian
   * - `gmres`
     - any. It never gets worse, but it needs more memory with every step
   * - `bicgstab`
     - any. It needs little memory, but it can jump around
   * - `gauss_seidel`
     - with a large diagonal, or Hermitian with all eigenvalues above 0
   * - `sparse_least_squares`
     - any shape, for the x that comes closest

>>> b = [1]*900
>>> s = conjugate_gradient(G, b)
>>> s
<solution after 67 steps>

``s.x`` is the answer, ``s.residual`` says how far A x is from b, and ``s.residuals`` has that for every step.

A `preconditioner` is a rough inverse that is easy to work with. With one it takes about half as many steps here. For larger
grids ``kind="ssor"`` with an omega close to 2 is even better:

>>> conjugate_gradient(G, b, precondition=preconditioner(G)).steps
36

In place of a matrix you can give a function that multiplies by it, so that the matrix doesn't have to exist anywhere:

>>> gmres(lambda v: [2*v[0] + v[1], v[0] + 3*v[1]], [1, 2]).x
Vector(0.2, 0.6)

A few eigenvalues
-----------------

`sparse_eigenvalues` finds the largest ones, or with ``near=`` those that are closest to a number:

>>> sparse_eigenvalues(G, 2, near=0, precision=10)
[0.0205227064324194, 0.0512014707112207]
>>> round(8*sin(pi()/62)**2, 12)
0.020522706432

The second line is the exact formula for the smallest one. With ``vectors=True`` you get the eigenvectors too, and `arnoldi` is the
method behind it.

How far off is the answer?
--------------------------

The condition number says how much larger a relative error in b can get in x. `condition_estimate` finds it without the inverse:

>>> hilbert = Matrix([[Num(1)/(i + j + 1) for j in range(6)] for i in range(6)])
>>> round(condition_estimate(hilbert))
29070279

So with floats up to 8 of the 16 digits are lost. `solution_errors` says how far off a solution can be:

>>> x = [1.001, 0.999]
>>> solution_errors([[2, 1], [1, 3]], [3, 4], x)
<errors: residual 0.002, backward error 0.0003, at most about 0.001 of x is wrong>

`refined_solve` works out what is left over with all digits, and corrects a quick solution until everything is right. It is a fast way
to many digits:

>>> refined_solve(T, [1, 1, 1, 1, 1])
Vector(2.5, 4, 4.5, 4, 2.5)

`proven_solve` and `proven_eigenvalues` give intervals that are sure to hold the true numbers, whatever was rounded on the way:

>>> [v.width < Num("1e-45") for v in proven_solve([[3, 1], [1, 7]], [1, 0])]
[True, True]
>>> 1/Num(3) + 1 in proven_solve([[3]], [4])[0]
True

Even larger systems
-------------------

For equations on a grid, `Multigrid` needs about the same few steps however fine the grid is. It is one of the :doc:`fast and structured algorithms <fast_algorithms>`, together
with matrices of low rank and those with the same number along each diagonal. How to split a system between processors is in
:doc:`parallel and distributed mathematics <distributed_mathematics>`.

What to watch out for
---------------------

- `conjugate_gradient` raises an error if it finds out that the matrix isn't positive definite, but it can't always notice.
- If a method runs out of steps, ``converged`` is False and ``x`` is the best that it had. Try a preconditioner.
- `sparse_eigenvalues` counts an eigenvalue that comes several times only once for matrices that aren't Hermitian.
