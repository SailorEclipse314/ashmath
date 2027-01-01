Operator theory
===============

.. currentmodule:: ashmath

Matrices as operators
---------------------

`operator_norm`, `schatten_norm`, `spectral_radius` and `numerical_range` say how large a matrix is, and `operator_properties`
what kind it is:

>>> A = Matrix([[0, 4], [1, 0]])
>>> operator_norm(A), spectral_radius(A), operator_norm(A, 1, inf)
(4, 2, 4)
>>> operator_properties(Matrix([[0, 1], [0, 0]]))
['nilpotent', 'contraction', 'partial isometry']

There are also `polar_decomposition`, `unitary_dilation`, `cayley_transform`, `drazin_inverse`, `commutant`,
`solve_sylvester` and `geometric_mean`.

Endless sequences
-----------------

A `SequenceOperator` has finitely many diagonals and endlessly many rows. All of it is exact, so things work that no matrix can do:

>>> S = shift_operator()
>>> (S.H*S).agrees_with(1), (S*S.H).agrees_with(1), fredholm_index(S)
(True, False, -1)
>>> a = annihilation_operator()
>>> commutator(a, a.H).agrees_with(1)
True

`toeplitz_operator` has the same number along each diagonal. Its symbol says all about it:

>>> T = toeplitz_operator({-1: 1, 0: -2.5, 1: 1})
>>> T.norm(), T.index(), T.in_spectrum(-3), T.in_spectrum(0)
(4.5, 0, True, False)

Others are `laurent_operator`, `weighted_shift`, `diagonal_operator` and `JacobiOperator`.

Operators on functions
----------------------

A `FunctionOperator` takes a function and gives another one. With an `UnknownFunction` you see what it does to all of them:

>>> x, D = position_operator(), derivative_operator()
>>> f = UnknownFunction("f")
>>> commutator(D, x)(f)
lambda x: f(x)
>>> p = momentum_operator()
>>> ((p**2 + x**2)/2).eigenvalue_of(lambda x: exp(-x**2/2))
0.5

There are ready-made ones to multiply, put a function inside, translate, modulate, stretch, mirror, integrate and take means.
`deficiency_indices` says if a differential operator can be made self-adjoint.

Integral operators
------------------

An `IntegralOperator` has a kernel. It gives eigenvalues, singular values, traces and Fredholm's determinant, and solves
integral equations:

>>> K = IntegralOperator(lambda s, t: s*t)
>>> f = K.solve(lambda s: s)                          # f(s) = s + integral of s*t*f(t) from 0 to 1
>>> f(0.5)
0.75

Differential operators
----------------------

`SturmLiouvilleOperator` is for finite intervals, and `SchrodingerOperator` for the whole line or half of it:

>>> SturmLiouvilleOperator(on=(0, pi())).eigenvalues(3)
[1, 4, 9]
>>> SchrodingerOperator(lambda x: x**2).eigenvalues(3)
[1, 3, 5]

Both have ``eigenfunctions`` and ``weyl_count``, and the first one ``solve`` and ``green_function`` too.

To solve equations with such integrals, and for Green's functions as formulas, see :doc:`integral_equations`.

What to watch out for
---------------------

- ``A*B`` is first B and then A. ``.H`` is the adjoint.
- The norm of a `SequenceOperator` with several diagonals comes from a finite part of it, so it's a bit too small.
  ``norm_bound`` is a number it can't be above. Toeplitz operators have the exact norm.
- Kernels, potentials and coefficients must be smooth. A kernel may have a corner or a jump where s = t.
- For wave functions, several dimensions, scattering and spin, see :doc:`quantum mechanics <quantum_mechanics>`.
- `SchrodingerOperator` finds only the eigenvalues below the continuous part of the spectrum, and a very weak one can be missed.
- More about spectra is in :doc:`spectral_theory`.
