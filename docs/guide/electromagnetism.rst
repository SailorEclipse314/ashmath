Electromagnetism
================

.. currentmodule:: ashmath

An `ElectromagneticField` is an electric field and a magnetic field together, and you can use Maxwell's equations on it: check
them, get the charges and currents that a field needs, or work out how a field goes on in time. There are also the fields of
charges, wires, dipoles, moving charges and waves. The equations for single numbers are on the page :doc:`physics`.

Everything here is in SI units without writing them: meters, seconds, V/m, T, C and A. Where a function takes one number, you can
give text with another unit, like ``"5 cm"``. ``Medium.natural()`` stands for empty space in units where c, epsilon_0 and
mu_0 are 1, which makes formulas much shorter.

Maxwell's equations
-------------------

A field is a function of x, y, z, or of x, y, z, t, that gives a Vector. This is a wave of light:

>>> natural = Medium.natural()
>>> E = lambda x, y, z, t: Vector(0, cos(x - t), 0)
>>> B = lambda x, y, z, t: Vector(0, 0, cos(x - t))
>>> light = ElectromagneticField(E, B, natural)
>>> light.obeys_maxwell()
True

``.maxwell()`` gives what is left of each equation, left side minus right side. Without the magnetic field two of them fail:

>>> for name, left in ElectromagneticField(E, 0, natural).maxwell().items():
...     print(name, left)
gauss lambda x, y, z, t: 0
no poles lambda x, y, z, t: 0
faraday lambda x, y, z, t: Vector(0, 0, -sin(x - t))
ampere lambda x, y, z, t: Vector(0, -sin(x - t), 0)

You can also ask which charges and currents make a field:

>>> f = ElectromagneticField(lambda x, y, z: Vector(x**3, 0, 0), lambda x, y, z: Vector(-y, x, 0), natural)
>>> f.charge_density()
lambda x, y, z, t: 3*x**2
>>> f.current_density()
lambda x, y, z, t: Vector(0, 0, 2)
>>> f.obeys_maxwell(charge=lambda x, y, z: 3*x**2, current=[0, 0, 2])
True

The four laws in the list of equations work the same way. Give them fields:

>>> physics_equation("maxwell faraday law")(E=lambda x, y, z: Vector(-y, 0, 0))      # dB/dt
lambda x, y, z, t: Vector(0, 0, -1)

The laws with integrals give the charge in a ball and the current through a loop:

>>> two = field_of_charges([("3 nC", [0, 0, 0]), ("5 nC", [2, 0, 0])])
>>> two.charge_inside([0, 0, 0], "1 m").to("nC")
Quantity('3 nC')
>>> wire = field_of_wire([(0, 0, -1000), (0, 0, 1000)], current="2 A")
>>> f"{wire.current_through(Vector(cos, sin, 0), 0, 2*pi()):.4}"
'2 A'

`flux` integrates any field over any surface.

From a voltage and a vector potential, two of the laws always hold. `UnknownFunction` shows it for all of them at once:

>>> V = UnknownFunction("V", "x, y, z, t")
>>> ElectromagneticField.from_potentials(V).maxwell()["faraday"]
lambda x, y, z, t: Vector(0, 0, 0)

Solving them
------------

`solve_maxwell` takes the fields at time 0 and gives them for all times, in space without charges. It finds a formula for standing
waves and polynomials:

>>> solve_maxwell(lambda x, y, z: Vector(0, sin(x), 0), 0, natural).E
lambda x, y, z, t: Vector(0, sin(x)*cos(t), 0)

Any other start works too, with numbers:

>>> ring = lambda x, y, z: Vector(-y, x, 0) * exp(-x**2 - y**2 - z**2)
>>> solve_maxwell(ring, 0, natural).E(1, 0, 0, 1)
Vector(0, -0.20878981, 0)

`simulate_light` sends a pulse through different materials. Glass with an index of 1.5 sends 4% of it back:

>>> glass = lambda x: 2.25 if x > 2 else 1
>>> run = simulate_light(lambda x: exp(-(x - 1)**2/0.01), 4, "7 ns", glass)
>>> f"{run.energy(0, 2, '7 ns'):.2}"
'0.04'

Fields of things
----------------

>>> loop = field_of_wire(lambda t: [cos(t), sin(t), 0], "1 A", start=0, end=2*pi())
>>> f"{abs(loop.at([0, 0, 0])[1]).to('uT'):.4}"
'0.6283 uT'

- `field_of_charges` and `field_of_wire` for charges at rest and steady currents.
- `field_of_dipole`, also for one that swings and sends out waves, like an antenna.
- `field_of_moving_charge` for a charge that moves in any way, with the light it sends out.
- `plane_wave` for light, and `Waveguide` for microwaves in a metal pipe.

Fields can be added and multiplied by numbers. ``.at`` gives them with units, ``.energy_density()``, ``.poynting()`` and
``.stress_tensor(place)`` say what they carry, and ``.seen_from(velocity)`` is what someone sees who moves:

>>> magnet = ElectromagneticField(0, [0, 0, 1], natural)
>>> magnet.seen_from(["0.6", 0, 0]).E
lambda x, y, z, t: Vector(0, -0.75, 0)

Charges in a field
------------------

``.force`` is the Lorentz force, and ``.motion`` the way of a charge. In crossed fields it drifts to the side, on a cycloid:

>>> crossed = ElectromagneticField([0, 1, 0], [0, 0, 1], natural)
>>> path = crossed.motion(charge=1, mass=1, place=[0, 0, 0], velocity=[0, 0, 0])
>>> path(2*pi())
Vector(6.28318530718, 0, 0)

What to watch out for
---------------------

- ``.obeys_maxwell`` tries some places with numbers. It isn't a proof, and a field that is large only somewhere else needs
  ``where=``.
- In SI units formulas have long constants in them. Use ``Medium.natural()`` to read them.
- mu_0 is a measured value. epsilon_0 is worked out from it here, so it can differ from `vacuum_permittivity` in the tenth digit.
- An open piece of wire isn't a real steady current, so its magnetic field alone doesn't obey Ampere's law.
- `solve_maxwell` needs a start whose divergence is 0, and a material that is the same everywhere.
