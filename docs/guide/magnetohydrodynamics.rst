Magnetohydrodynamics
====================

.. currentmodule:: ashmath

Fluids that conduct, such as plasmas and liquid metal, in magnetic fields. The equations have the topics
"magnetohydrodynamics", "mhd waves" and "mhd in nature and machines".

>>> f"{physics_equation('hartmann number')(B='0.5 T', L='1 cm', sigma='1e6 S/m', eta='1.5 mPa s'):.4}"
'129.1'

Waves
-----

A `MagnetizedFluid` has a density, a pressure and a field. The field acts like a second pressure, and pulls along its lines.
That gives three waves:

>>> corona = MagnetizedFluid("1.7e-12 kg/m^3", "0.03 Pa", "1 mT")
>>> f"{corona.beta:.3}"
'0.0754'
>>> speeds = corona.slow_speed(45), corona.alfven_wave_speed(45), corona.fast_speed(45)
>>> [f"{v.to('km/s'):.4}" for v in speeds]
['119.3 km/s', '483.8 km/s', '695.2 km/s']

Checking a solution
-------------------

`mhd_residual` puts a velocity, a field and a pressure into the equations of magnetohydrodynamics and gives what is left. If
all of it is 0, it is a solution, like this field that holds a plasma with its own current:

>>> left = mhd_residual(0, lambda x, y, z: [-y, x, 5], lambda x, y, z: -(x**2 + y**2))
>>> [f(1, 2, 3, 0) for f in left["momentum"]]
[Num('0'), Num('0'), Num('0')]

Liquid metal
------------

A field across a channel makes the flow in it flat and slow. `HartmannFlow` is the exact solution between two plates:

>>> mercury = HartmannFlow("1 cm", "0.5 T", "1.5 mPa s", "1e6 S/m", "100 Pa/m")
>>> f"{mercury.speed(0):.4}, {mercury.mean_speed:.4}"
'0.05164 m/s, 0.05124 m/s'

Holding a plasma
----------------

A `ScrewPinch` is a straight column of plasma. Its current squeezes it, and a field along it keeps it from bending. That
works if the safety factor is above 1:

>>> column = ScrewPinch("20 cm", "100 kA", "2 T", length=2*pi(), peaking=2)
>>> f"{column.pressure(0).to('kPa'):.3}, {column.safety_factor('20 cm'):.3}"
'18.7 kPa, 4'

A `TokamakEquilibrium` is a ring with any height and triangular shape. It solves the Grad-Shafranov equation exactly:

>>> ring = TokamakEquilibrium("6.2 m", "2 m", "5.3 T", "15 MA", elongation=1.7, triangularity=0.33)
>>> f"{ring.axis[0]:.4}, {ring.volume:.4}, {ring.safety_factor('0.95'):.3}"
'6.487 m, 798.8 m^3, 2.88'

``ring.surface(part)`` has the points of a magnetic surface for a plot, as in the :doc:`gallery <../gallery>`.
`grad_shafranov_residual` checks your own solutions.

The wind of a star
------------------

A hot corona can't stay at rest. `ParkerWind` is the wind that it makes, and how much the turning star winds up its field:

>>> wind = ParkerWind("1e6 K", solar_mass)
>>> f"{wind.speed(astronomical_unit).to('km/s'):.4}, {wind.spiral_angle(astronomical_unit, '25.38 d'):.3}"
'484.7 km/s, 41.5 deg'

What to watch out for
---------------------

- In `mhd_residual` and `grad_shafranov_residual` mu_0 is 1. For fields in T, give ``mu_0=vacuum_permeability.value``.
- `mhd_residual` is for a fluid that keeps its density.
- The fluid of `MagnetizedFluid` conducts perfectly. If the magnetic Reynolds number isn't far above 1, the field slips
  through a real one.
- The plates of a `HartmannFlow` don't conduct.
- A `TokamakEquilibrium` has a pressure and a current of a simple form, so its current has a jump at the edge.
- For lengths, frequencies and collisions in a plasma, see :doc:`plasma_physics`.
