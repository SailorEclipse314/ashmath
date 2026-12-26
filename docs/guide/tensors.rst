Tensors and curvature
=====================

.. currentmodule:: ashmath

Tensors
-------

A `Tensor` is a box of numbers with any number of indices. `einsum` says with letters which ones to
sum over. This is the matrix product:

>>> A = Matrix([[1, 2], [3, 4]])
>>> einsum("ij,jk->ik", A, A)
Tensor([[7, 10], [15, 22]])
>>> contract(A, 0, 1)
Num('5')

Distances in a bent space
-------------------------

A `Metric` says how long small steps are. Give the matrix, or only its diagonal. On a sphere of
radius R:

>>> g = Metric(lambda theta, phi, R: [R**2, R**2 * sin(theta)**2])
>>> g.scalar_curvature()
lambda theta, phi, R: 2/R**2

A variable after the coordinates, like R, is a constant. The number of numbers on the diagonal tells
which ones are coordinates.

>>> g.christoffel().nonzero()[0, 1, 1]
lambda theta, phi, R: -sin(theta)*cos(theta)
>>> g.laplacian(lambda theta, phi, R: cos(theta))
lambda theta, phi, R: -2*cos(theta)/R**2

A black hole
------------

The Schwarzschild metric. The Ricci tensor is 0, because space is empty there, but the curvature
isn't:

>>> hole = Metric(lambda t, r, theta, phi, M:
...               [-(1 - 2*M/r), 1/(1 - 2*M/r), r**2, r**2 * sin(theta)**2])
>>> hole.ricci().is_zero()
True
>>> hole.kretschmann()
lambda t, r, theta, phi, M: 48*M**2/r**6

That gets infinite at r = 0, but not at r = 2M. So nothing special happens to space at the horizon.

This metric and 23 other spacetimes are ready-made, see :doc:`general_relativity`.

Fields
------

A `TensorField` has a tensor at every point. `lie_derivative` says how something changes along a
flow. A turn leaves distances to 0 as they are:

>>> turn = TensorField(lambda x, y: [-y, x])
>>> lie_derivative(turn, lambda x, y: x**2 + y**2)
lambda x, y: 0
