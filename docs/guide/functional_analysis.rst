Functional analysis
===================

.. currentmodule:: ashmath

Functions and sequences as points of a space with lengths. Each space has ``norm``, says what is in it, and knows its dual:

>>> L3 = LebesgueSpace(3, "[0, 1]")
>>> L3.dual()
<L^1.5 on [0, 1]>
>>> (lambda x: 1/sqrt(x)) in LebesgueSpace("1.5", "(0, 1]"), (lambda x: 1/sqrt(x)) in LebesgueSpace(2, "(0, 1]")
(True, False)
>>> SequenceSpace(2).norm([3, 4])
Num('5')

The spaces:

- sequences: `SequenceSpace`, which has l^p, c, c_0 and weighted ones
- functions: `LebesgueSpace`, `ContinuousFunctions`, `HolderSpace`, `SobolevSpace`, `BoundedVariation`, `LorentzSpace`,
  `OrliczSpace` and `SchwartzSpace`
- analytic functions: `HardySpace`, `BergmanSpace` and `FockSpace`
- from a kernel: `ReproducingKernelSpace`
- finitely many dimensions: `FiniteNormedSpace`
- your own: `NormedSpace` and `InnerProductSpace`, from a norm or an inner product

Those with an inner product have ``gram_schmidt``, ``project`` and ``riesz_representer`` too. Legendre's polynomials come out
of the powers of x:

>>> L2 = LebesgueSpace(2, "[-1, 1]")
>>> P = L2.gram_schmidt([lambda x: 1, lambda x: x, lambda x: x**2])
>>> round(P[2](1)**2, 12)
Num('2.5')

Hahn-Banach and convex sets
---------------------------

A functional that is known on some vectors extends to all of them without getting larger:

>>> f, size = hahn_banach_extension([[1, 1, 0]], [2])
>>> f, size == sqrt(2)
(Vector(1, 1, 0), True)

`separating_hyperplane` puts a plane between two convex sets, `extreme_points` finds the corners, and `minkowski_functional`
makes a norm from a convex set.

Solving equations
-----------------

`fixed_point` finds an x with f(x) = x. By Banach's theorem, a map that brings points closer together has exactly one:

>>> fixed_point(lambda x: exp(-x), 1) == lambertw(1)
True

It also finds the fixed points that repel, where x, f(x), f(f(x)), ... moves away, because it uses Newton's method on f(x) - x:

>>> fixed_point(lambda x: x**2, 1.1), fixed_point(lambda x: x**2, 0.1)
(Num('1'), Num('0'))

`lax_milgram` solves an equation in its weak form. A `Frame` is a basis with too many vectors, that still gives each vector back.

Inequalities and theorems
-------------------------

`norm_inequality` works out both sides of 16 famous inequalities, from Holder's to Heisenberg's:

>>> heisenberg = norm_inequality("heisenberg", lambda x: exp(-x**2/2))
>>> heisenberg.holds, heisenberg.is_equality
(True, True)

`analysis_theorem` has 110 theorems of all six subjects, from measure theory to C*-algebras, in words. `analysis_theorems`
lists their names:

>>> print(analysis_theorem("Riesz lemma"))
Riesz lemma (functional analysis). A normed space whose closed unit ball is compact has finite dimension.
    dist(x, M) > 1 - e for some |x| = 1
In ashmath: NormedSpace

What to watch out for
---------------------

- Norms of functions have about 15 digits. Those of vectors and of many sequences have all of `Num.precision`.
- Whether something is in a space is decided by looking at it in many places, and not by a proof.
- Operators between the spaces are in :doc:`operator_theory`.
