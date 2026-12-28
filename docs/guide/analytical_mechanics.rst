Analytical mechanics
====================

.. currentmodule:: ashmath

Newton's laws need every force. Lagrange and Hamilton only need the energies, in any coordinates you like. Here you write
down the energies, and ashmath finds the equations of motion, what stays the same, and the motion itself.

From energies to motion
-----------------------

A `Lagrangian` is the kinetic energy minus the potential energy. Make an `UnknownFunction` for each coordinate. The first
variable is the time, and the others are constants. For a pendulum with the angle theta:

>>> theta = UnknownFunction("theta", "t")
>>> pendulum = Lagrangian(lambda t, m, l, g: m*l**2*derivative(theta)(t)**2/2 + m*g*l*cos(theta(t)))
>>> pendulum.accelerations()
{'theta': lambda t, m, l, g: -g*sin(theta(t))/l}

``solve`` needs where it starts, the velocities (0 if you leave them out) and the constants:

>>> motion = pendulum.solve("60 deg", constants={"m": "200 g", "l": "50 cm", "g": "9.81 m/s^2"})
>>> motion(1)
Num('-0.588096473796862')
>>> motion.energy(0), motion.energy(1)
(Num('-0.4905'), Num('-0.4905'))

Values with units are turned into SI units, and the answers are plain numbers in SI units, so this angle is in radians.
``motion["theta"]`` and ``motion["theta'"]`` are functions that you can plot.

If you know where the masses are, `Lagrangian.from_positions` works out the kinetic energy. Two pendulums, one hanging from
the other:

>>> a, b = UnknownFunction("a", "t"), UnknownFunction("b", "t")
>>> first = lambda t: [sin(a(t)), -cos(a(t))]
>>> second = lambda t: [sin(a(t)) + sin(b(t)), -cos(a(t)) - cos(b(t))]
>>> double = Lagrangian.from_positions([(1, first), (1, second)],
...                                    V=lambda t, g: g*(first(t)[1] + second(t)[1]))
>>> double.solve([2, 2], constants={"g": 9.81})(3)
Vector(1.83106008742514, 1.14633287536208)

Constraints, friction and forces
--------------------------------

``zero`` holds something at 0, and ``multipliers`` gives the strength of the force that this takes. A block on a slope that
rises s meters for each meter:

>>> x, y = UnknownFunction("x", "t"), UnknownFunction("y", "t")
>>> block = Lagrangian(lambda t, m, g, s: m*(derivative(x)(t)**2 + derivative(y)(t)**2)/2 - m*g*y(t),
...                    zero=lambda t, s: y(t) - s*x(t))
>>> block.accelerations()["y"]
lambda t, m, g, s: -g*s**2/(s**2 + 1)
>>> block.multipliers()
{'mu': lambda t, m, g, s: m*g/(s**2 + 1)}

``rolling`` does the same for velocities. A disk that rolls without slipping accelerates only 2/3 as fast as one that
slides:

>>> disk = Lagrangian(lambda t, m, R, f: m*derivative(x)(t)**2/2 + m*R**2*derivative(theta)(t)**2/4 + f*x(t),
...                   rolling=lambda t, R: derivative(x)(t) - R*derivative(theta)(t))
>>> disk.accelerations()["x"]
lambda t, m, R, f: 2*f/(3*m)

``friction`` takes half of the energy that is lost per second, and ``forces`` anything else, such as a push:

>>> pushed = Lagrangian(lambda t, k, c: derivative(x)(t)**2/2 - k*x(t)**2/2,
...                     friction=lambda t, c: c*derivative(x)(t)**2/2, forces={"x": lambda t: cos(t)})
>>> pushed.accelerations()
{'x': lambda t, k, c: cos(t) - k*x(t) - c*derivative(x)(t)}

What stays the same
-------------------

A coordinate that L doesn't depend on is called cyclic, and its momentum stays the same. ``conserved`` also looks for the
energy and others:

>>> r, phi = UnknownFunction("r", "t"), UnknownFunction("phi", "t")
>>> planet = Lagrangian(lambda t, k: (derivative(r)(t)**2 + r(t)**2*derivative(phi)(t)**2)/2 + k/r(t))
>>> planet.cyclic()
['phi']
>>> planet.momenta()["phi"]
lambda t, k: r(t)**2*derivative(phi)(t)
>>> len(planet.conserved())
2

``reduced`` uses that to get rid of the coordinate (Routh's method). What is left is a motion along a line:

>>> planet.reduced("phi").accelerations()
{'r': lambda t, k, p_phi: (p_phi**2 - k*r(t))/r(t)**3}

Small swings
------------

Close to a place where it can rest, a system swings in simple ways, its normal modes. For the double pendulum, both go
together, or against each other:

>>> for frequency, shape in double.small_oscillations(constants={"g": 9.81}):
...     print(f"{frequency:.4}, {shape[0]:.4} : {shape[1]:.4}")
2.397, 0.7071 : 1
5.787, -0.7071 : 1

An imaginary frequency means that the place is unstable, such as a pendulum that stands on its head.

Hamilton's way
--------------

A `Hamiltonian` is the energy, written with momenta instead of velocities. Get it from a Lagrangian, or write it down. ashmath
sees that p goes with q, and p_x or px with x:

>>> pendulum.hamiltonian()
<Hamiltonian: lambda theta, p_theta, m, l, g: p_theta**2/(2*m*l**2) - m*l*g*cos(theta)>
>>> spring = Hamiltonian(lambda q, p, w: p**2/2 + w**2*q**2/2)
>>> spring.equations()
{'q': lambda q, p, w: p, 'p': lambda q, p, w: -q*w**2}

``rate`` tells how fast anything changes along the motion, by its Poisson bracket with H. `poisson_bracket` takes any two
functions:

>>> spring.rate(lambda q, p: q*p)
lambda q, p, w: p**2 - q**2*w**2
>>> spring.is_conserved(spring.H)
True
>>> poisson_bracket(lambda x, y, px, py: x*py - y*px, lambda x, y, px, py: px)
lambda x, y, px, py: py

New variables are fine if they keep all brackets. The right ones can make a problem very easy. Here Q is gone from H, so P
stays the same:

>>> spring.changed(q=lambda Q, P, w: sqrt(2*P/w)*sin(Q), p=lambda Q, P, w: sqrt(2*P*w)*cos(Q))
<Hamiltonian: lambda Q, P, w: P*w>

``period`` and ``action`` are for anything that swings along one coordinate, and don't need the motion. A pendulum with
wide swings takes longer:

>>> swing = Hamiltonian(lambda q, p: p**2/2 - cos(q))
>>> [f"{swing.period(-cos(top)):.5}" for top in (0.1, 1, 3)]
['6.2871', '6.7', '16.156']

``hamilton_jacobi`` writes down the Hamilton-Jacobi equation.

Motion around a center
----------------------

`CentralForce` takes a potential energy that only depends on the distance. In gravity, the angle from the closest to the
farthest point is pi, so that orbits close. A small extra term makes them turn slowly:

>>> CentralForce(lambda r: -1/r).apsidal_angle(energy=-0.3, L=1)
Num('3.14159265358979')
>>> CentralForce(lambda r: -1/r - 0.01/r**2).apsidal_angle(energy=-0.3, L=1)
Num('3.17348781297026')

It also does scattering: how far something is turned that flies past, and the cross section.

>>> gold = CentralForce(lambda r: 1/r)
>>> gold.scattering_angle(energy=1, b=0.5)
Num('1.5707963267949')

Things that spin
----------------

A `RigidBody` has a mass and moments of inertia. There are simple shapes, and `RigidBody.of_points` takes any masses:

>>> book = RigidBody.box("0.6 kg", "20 cm", "14 cm", "3 cm")
>>> [book.is_stable(axis) for axis in "xyz"]
[True, False, True]

Around its middle axis it doesn't spin steadily. It flips over and back, which you can try with a tennis racket or a closed
book:

>>> flip = book.spin([0.01, 10, 0])
>>> [f"{flip.omega(t)[1]:.3f}" for t in (0, 1, 2)]
['10.000', '9.907', '-9.940']
>>> flip.angular_momentum(0) == flip.angular_momentum(2)
True

``flip.rotation(t)`` is the matrix that turns the body into its place. `rotation_from_euler` and `euler_angles` go between
matrices and angles, for all orders of the axes.

Equations
---------

``physics_equations(topic="analytical mechanics")`` and ``topic="rigid bodies"`` have equations to solve for any letter, such
as those of tops and of forces in turning frames:

>>> paris = physics_equation("foucault pendulum")(T_day="23.934 h", phi="48.85 deg")
>>> f"{paris.to('h'):.3}"
'31.8 h'

What to watch out for
---------------------

- With several multipliers, their names are mu1, mu2 and so on, first those of ``zero``.
- ``hamiltonian``, ``reduced``, ``conserved`` and ``small_oscillations`` don't take constraints, friction or other forces.
- ``hamiltonian`` and ``lagrangian`` need velocities or momenta that are at most squared. So relativity only works with
  ``accelerations``, ``energy`` and ``solve``.
- Double pendulums and the like are chaotic. The digits are still checked, but far into the future this takes long, and there
  a tiny change at the start changes everything.
- For fields, such as a string or a sheet, use `euler_lagrange`. See :doc:`variations`.
- For motions over a very long time, and for the geometry behind Hamilton's way, see :doc:`symplectic geometry <symplectic_geometry>`.
