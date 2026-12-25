Aerodynamics
============

.. currentmodule:: ashmath

The air at each height, wings, airplanes and flows that are faster than sound. The equations have the topics "aerodynamics",
"flight" and "propellers and jets", and :doc:`fluids` has "compressible flow".

>>> f"{physics_equation('stall speed')(W='10.8 kN', rho='1.225 kg/m^3', A='16.2 m^2', C_Lmax=2).to('km/h'):.4}"
'83.98 km/h'

The air
-------

`StandardAir` is the US Standard Atmosphere of 1976, from 5 km below the sea to 86 km:

>>> air = StandardAir("11 km")
>>> f"{air.T:.5}, {air.p.to('kPa'):.5}, {air.rho:.4}"
'216.77 K, 22.7 kPa, 0.3648 kg/m^3'
>>> f"{StandardAir.at_pressure('500 hPa').height.to('km'):.4}"
'5.579 km'

``StandardAir(0, warmer=15)`` is a hot day.

Airfoils
--------

An airfoil is the shape of a wing cut open. `ThinAirfoil` works out its lift from its middle line, and `Airfoil` from the
whole shape, with the pressure at each place:

>>> thin, thick = ThinAirfoil.naca("2412"), Airfoil.naca("2412")
>>> f"{thin.lift_coefficient(4):.3}, {thick.lift_coefficient(4):.3}"
'0.666, 0.739'
>>> f"{thin.zero_lift_angle:.3}"
'-2.08 deg'

Give `Airfoil` your own points, once around the shape from the trailing edge. ``ThinAirfoil.with_flap`` has a flap, and
`JoukowskiAirfoil` in :doc:`fluids` is a shape whose flow is known exactly.

Wings
-----

A real wing has ends, where air flows around to the upper side. That costs lift and makes the induced drag. `Wing` works
both out:

>>> wing = Wing("10 m", "2 m", taper="0.4", airfoil=thin)
>>> air = StandardAir("2 km")
>>> f"{wing.lift(4, '60 m/s', air.rho).to('kN'):.4}"
'13.08 kN'
>>> f"{wing.induced_drag_coefficient(4):.3}, {wing.efficiency(4):.3}"
'0.012, 0.989'

``Wing.elliptic`` has the least drag, with an efficiency of 1. ``.section_lift`` shows which part stalls first.

Faster than sound
-----------------

A `GasFlow` is a fast gas. Its functions give the gas behind a shock, a corner or a nozzle, again as a `GasFlow`:

>>> flow = GasFlow(2, p="1 bar")
>>> flow.normal_shock().p.to("bar")
Quantity('4.5 bar')
>>> f"{flow.shock_angle(10):.5}, {flow.turn(10).Ma:.4}, {flow.turn(-10).Ma:.4}"
'39.314 deg, 1.641, 2.385'

`diamond_airfoil` puts these together to the lift and the wave drag of a thin supersonic wing:

>>> plate = diamond_airfoil(2, attack=4, half_angle=5)
>>> f"{plate['lift']:.3}, {plate['drag']:.3}"
'0.164, 0.0294'

What to watch out for
---------------------

- `Airfoil` and `Wing` have no friction. So there is no stall and no friction drag, and they are for speeds far below that
  of sound.
- `Airfoil` uses ordinary floats, and its answers have 6 digits. More points make it closer to the exact flow.
- Angles are in degrees. A lift slope is for one radian.
- `Wing` is for straight wings that are at least about 4 times as long as wide.
- In `GasFlow.turn` a positive angle is a wedge that squeezes the gas, and a negative one a corner where it spreads out.
