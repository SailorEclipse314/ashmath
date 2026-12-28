Symplectic geometry
===================

.. currentmodule:: ashmath

Ordinary geometry measures lengths. Symplectic geometry measures areas, in a space where every coordinate has a partner, such as its momentum. All of
:doc:`Hamiltonian mechanics <analytical_mechanics>` takes place in such spaces.

One form for the whole space
----------------------------

A `SymplecticSpace` has a form ω(u, v). The standard one has the coordinates q1, ..., qn and then p1, ..., pn:

>>> V = SymplecticSpace(2)
>>> q1, q2, p1, p2 = V.basis
>>> V(q1, p1), V(q1, p2)
(Num('1'), Num('0'))

Subspaces are of different kinds, compared to their complement. The most important ones are Lagrangian: they are as large as they can be with ω = 0:

>>> V.kind(q1, q2), V.kind(q1, p1), V.kind(q1, q2, p1)
('Lagrangian', 'symplectic', 'coisotropic')

You can also give the matrix of a form. In the right basis it is the standard one again:

>>> W = SymplecticSpace([[0, 1, 0, 1], [-1, 0, 0, 0], [0, 0, 0, 1], [-1, 0, -1, 0]])
>>> W.in_basis(*W.darboux_basis()) == SymplecticSpace(2)
True

`SymplecticSpace.keeps` checks if a matrix is symplectic. The group of all of them is ``MatrixGroup("Sp(4)")`` on the page about :doc:`matrix groups <matrix_groups>`.

Springs and ellipsoids
----------------------

`williamson` takes a quadratic energy apart into separate springs, and `symplectic_eigenvalues` are their frequencies:

>>> symplectic_eigenvalues([[2, -1, 0, 0], [-1, 2, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) == [1, sqrt(3)]
True

They also say how large a ball fits into an ellipsoid with a symplectic map. That is Gromov's famous result: a symplectic camel can't go through the eye of a needle,
although its volume would fit:

>>> gromov_width(Matrix.diagonal([1, 0.01, 1, 0.01])) == pi()
True

Forms that change from place to place
-------------------------------------

A `SymplecticManifold` is made from a :doc:`differential form <geometry>`. Every function on it is the energy of a motion:

>>> dx, dy = differentials("x, y")
>>> M = SymplecticManifold((lambda x, y: exp(x))*dx*dy)
>>> M.vector_field(lambda x, y: x*y)
lambda x, y: Vector(x/exp(x), -y/exp(x))
>>> M.bracket(lambda x: x, lambda y: y)
lambda x, y: exp(-x)

There are `SymplecticManifold.cotangent` with coordinates and momenta, `SymplecticManifold.sphere`, `SymplecticManifold.projective` and `SymplecticManifold.half_plane`.
By Darboux's theorem, all of them look the same from close by, and here are the coordinates that show it:

>>> SymplecticManifold.sphere().darboux_coordinates()
[(lambda theta, phi: phi, lambda theta, phi: cos(theta))]

So the area of a zone on a sphere depends only on its height, as Archimedes knew.

Symmetries
----------

The moment map turns symmetries into quantities that stay the same. For a turn of the plane it is the angular momentum:

>>> plane = SymplecticManifold.cotangent("x, y")
>>> plane.moment_map(lambda x, y, p_x, p_y: [-y, x, -p_y, p_x])
[lambda x, y, p_x, p_y: x*p_y - y*p_x]

With a symmetry you can leave out two coordinates: keep the moment at one value, and don't tell points apart that the symmetry moves into each other. The chart says
which points to use. For the angular momentum 3, only the distance and its momentum are left:

>>> plane.reduced(lambda x, y, p_x, p_y: x*p_y - y*p_x, lambda r, p: [r, 0, p, 3/r], 3)
<symplectic manifold with the form dr*dp>

Polytopes
---------

If a manifold of dimension 2n has n symmetries that turn around circles, the values of the moment map are a polytope, and it tells everything about the manifold:

>>> P = MomentPolytope.hirzebruch(1)
>>> P.corners
[(Fraction(0, 1), Fraction(0, 1)), (Fraction(0, 1), Fraction(1, 1)), (Fraction(1, 1), Fraction(1, 1)), (Fraction(2, 1), Fraction(0, 1))]
>>> P.is_delzant(), P.betti_numbers(), P.volume()
(True, [1, 0, 2, 0, 1], Fraction(3, 2))

Motions for a very long time
----------------------------

`symplectic_flow` makes steps that are symplectic maps. Then the energy doesn't drift away, not even after a hundred thousand steps:

>>> path = symplectic_flow(lambda q, p: p**2/2 - cos(q), [2, 0], time=5000, steps=100000)
>>> path.energy_error() < 1e-6
True

``path.points``, ``path["q"]`` and ``path.energies`` are ready for a :doc:`plot <plotting>`.

What to watch out for
---------------------

- Signs differ between books. Here ω(X, .) = dH for the motion X of H, and the bracket of q and p is 1.
- A manifold has one set of coordinates. The sphere has no poles then, and the projective spaces have no points at infinity.
- `SymplecticManifold.darboux_coordinates` needs integrals that have formulas.
- `symplectic_flow` uses floats, and its points can still be late or early on their path. For many digits use `Hamiltonian`.
