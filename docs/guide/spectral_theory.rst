Spectral theory
===============

.. currentmodule:: ashmath

The spectral theorem
--------------------

A normal matrix is a sum of its eigenvalues times projections. So any function can be used on it:

>>> A = spectral_decomposition([[2, 1], [1, 2]])
>>> A.values
[Num('3'), Num('1')]
>>> A.function(lambda x: x**2)
Matrix([[5, 4],
        [4, 5]])
>>> A.measure([1, 0])
<measure: weight 0.5 at 1, weight 0.5 at 3>

`functional_calculus` does the same for matrices that aren't normal, and `joint_spectrum` takes several that commute.

Resolvents and pseudospectra
----------------------------

`resolvent` is the inverse of ``A - z``. Where it's large, a small change of A can bring an eigenvalue. That is the
`pseudospectrum`, and it can reach far from the eigenvalues:

>>> P = pseudospectrum([[-1, 100], [0, -2]], 0.1)
>>> 0 in P, 3 in P
(True, False)
>>> gershgorin_disks([[10, 1], [2, 5]])
[(Num('10'), Num('1')), (Num('5'), Num('2'))]

`riesz_projection` cuts out some eigenvalues, `perturbation_series` says where they go, and `spectral_distance` how far.

Jacobi operators and orthogonal polynomials
-------------------------------------------

A `JacobiOperator` has three diagonals and endlessly many rows. It has a spectral measure, and each measure on the line belongs to one:

>>> J = JacobiOperator(1, [2, 0])                     # only the first number on the diagonal isn't 0
>>> J.essential_spectrum(), J.bound_states()
((Num('-2'), Num('2')), [Num('2.5')])
>>> orthogonal_polynomials(gaussian_measure(), 4)
[lambda x: 1, lambda x: x, lambda x: x**2 - 1, lambda x: x**3 - 3*x]

`stieltjes_inversion` finds the density of a measure from its transform.

Bands and gaps
--------------

Operators with periodic coefficients have a spectrum made of bands:

>>> band_spectrum([1.5, -1.5])
[(Num('-2.5'), Num('-1.5')), (Num('1.5'), Num('2.5'))]

`hill_bands` does this for ``-u'' + q*u`` with a periodic q, and ``RotationAlgebra.bands`` for a lattice in a magnetic field.
`heat_trace` and `functional_determinant` take a whole spectrum together.

What to watch out for
---------------------

- `spectral_decomposition` raises an error for a matrix that isn't normal, also if it's only a little off.
- ``JacobiOperator.density`` needs numbers that have limits. If they get there slowly, it has fewer digits.
- The spectra of shifts, Toeplitz, integral and differential operators are in :doc:`operator_theory`.
