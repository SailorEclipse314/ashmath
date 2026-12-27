General relativity
==================

.. currentmodule:: ashmath

Gravity as curved spacetime: ready-made spacetimes, Einstein's field equations, the ways of light and falling things, black
holes, stars, the universe and gravitational waves. The equations have the topics "curved spacetime", "black holes",
"light in curved space", "cosmology" and "gravitational waves":

>>> f"{physics_equation('schwarzschild radius')(M='1 Msun').to('km'):.4}"
'2.953 km'

Spacetimes
----------

A `Spacetime` is a `Metric` with a time, so everything in :doc:`tensors` works for it too. `spacetimes` lists the ready-made
ones:

>>> len(spacetimes())
24
>>> spacetimes()["alcubierre_spacetime"]
"Alcubierre's warp drive: a bubble of flat spacetime that moves as fast as you like."

- Empty or with only a cosmological constant: `minkowski_spacetime`, `rindler_spacetime`, `de_sitter_spacetime`,
  `anti_de_sitter_spacetime`.
- Black holes: `schwarzschild_spacetime`, `kruskal_spacetime`, `reissner_nordstrom_spacetime`, `kerr_spacetime`,
  `kerr_newman_spacetime`, `schwarzschild_de_sitter_spacetime`, `btz_spacetime`, `taub_nut_spacetime`, `vaidya_spacetime`.
- Wormholes and warp drives: `ellis_wormhole_spacetime`, `morris_thorne_spacetime`, `alcubierre_spacetime`.
- Universes: `friedmann_spacetime`, `kasner_spacetime`, `godel_spacetime`.
- Waves, strings and stars: `gravitational_wave_spacetime`, `plane_wave_spacetime`, `cosmic_string_spacetime`,
  `weak_field_spacetime`, `star_interior_spacetime`.

Their constants are letters until you give numbers. Many also come in other coordinates:

>>> hole = kerr_spacetime()
>>> print(schwarzschild_spacetime().line_element())
ds**2 = -(r - 2*M)/r*dt**2 + r/(r - 2*M)*dr**2 + r**2*dtheta**2 + r**2*sin(theta)**2*dphi**2
>>> hole.is_vacuum()
True
>>> hole.with_values(M=1, a="0.6").horizons
[Num('1.8'), Num('0.2')]
>>> schwarzschild_spacetime(coordinates="painleve-gullstrand").coordinates
('t', 'r', 'theta', 'phi')

For your own spacetime, give the matrix of the metric, or only its diagonal. An `UnknownFunction` in it stays a letter:

>>> U = Spacetime(lambda t, x, y, z, p: [-1, t**(2*p), t**(2*p), t**(2*p)])
>>> U.energy_density()
lambda t, x, y, z, p: 0.375*p**2/(pi()*t**2)

Einstein's field equations
--------------------------

They say that the curvature on the left comes from the energy and momentum on the right: G + Lambda*g = 8*pi*T. You can read
them both ways. ``.energy_momentum`` gives the matter that a spacetime needs. For a wormhole it is less than nothing, as
the throat needs negative energy to stay open:

>>> wormhole = ellis_wormhole_spacetime()
>>> wormhole.energy_density()
lambda t, l, theta, phi, b: -b**2/(8*pi()*(l**2 + b**2)**2)
>>> wormhole.energy_conditions([0, 0, 1, 0], constants=[1])
{'null': False, 'weak': False, 'strong': False, 'dominant': False}

`einstein_field_equations` checks a spacetime with your own matter, and gives what is left. Here the electric field around a
charged black hole fits to its spacetime:

>>> charged = reissner_nordstrom_spacetime()
>>> potential = [lambda t, r, theta, phi, Q: -Q/r, 0, 0, 0]
>>> T = electromagnetic_energy_momentum(charged, potential)
>>> einstein_field_equations(charged, T).is_zero()
True

`perfect_fluid` is the matter of stars and universes, and `scalar_field_energy_momentum` that of a field like the one of
inflation. With unknown functions, what is left are equations for them, such as those of Friedmann:

>>> world = friedmann_spacetime(k=0)
>>> rho, p = UnknownFunction("rho", "t"), UnknownFunction("p", "t")
>>> dust = perfect_fluid(world, lambda t, r, theta, phi: rho(t), lambda t, r, theta, phi: p(t))
>>> einstein_field_equations(world, dust)["t", "t"]
lambda t, r, theta, phi: -(8*pi()*a(t)**2*rho(t) - 3*derivative(a)(t)**2)/a(t)**2

Falling and light
-----------------

Things that fall and light go along geodesics. ``.geodesic_equations`` has the equations, as formulas for the second
derivatives, and ``.conserved_quantities`` what stays the same on the way:

>>> hole = schwarzschild_spacetime()
>>> hole.geodesic_equations()["phi"]
lambda t, r, theta, phi, dt, dr, dtheta, dphi, M: -2*dphi*(r*dtheta*cos(theta) + dr*sin(theta))/(r*sin(theta))
>>> hole.conserved_quantities()["phi"]
lambda t, r, theta, phi, dt, dr, dtheta, dphi, M: r**2*dphi*sin(theta)**2

``.free_fall`` and ``.light_ray`` solve them. Let something fall from r = 10 M to the horizon of a hole with M = 1, in
coordinates that go through it. Its own clock says how long that takes. Light at r = 3 M can go around in a circle, so
its r stays the same:

>>> hole = schwarzschild_spacetime(1, "painleve-gullstrand")
>>> fall = hole.free_fall([0, 10, pi()/2, 0], stop=lambda t, r, theta, phi: r - 2)
>>> f"{fall.end:.8}"
'33.70087'
>>> f"{hole.light_ray([0, 3, pi()/2, 0], [0, 0, 1])(3)[1]:.6}"
'3'

``.clock_rate`` and ``.redshift`` compare clocks, ``.tidal_tensor`` says how a falling thing is pulled apart, and
``.petrov_type`` what kind of field there is. ``.lapse``, ``.shift``, ``.space`` and ``.extrinsic_curvature`` split a
spacetime into space and time.

Black holes
-----------

A `BlackHole` works with units. This one is as heavy as the one in the middle of our galaxy:

>>> hole = BlackHole("4.3e6 Msun", spin="0.9")
>>> f"{hole.horizon.to('au'):.3}, {hole.isco().to('au'):.3}, {hole.efficiency():.3}"
'0.0609 au, 0.0985 au, 0.156'
>>> f"{hole.orbital_period(hole.isco()).to('min'):.3}"
'9.84 min'
>>> f"{BlackHole('1 Msun').temperature:.3}"
'6.17e-8 K'

It also has the way that light bends, the shadow, clocks, falling times, and how fast it evaporates. ``.spacetime()`` gives
its spacetime for everything else. The :doc:`gallery <../gallery>` has pictures.

Light that passes the edge of the sun, as Eddington measured it in 1919:

>>> sun = BlackHole("1 Msun")
>>> f"{sun.light_deflection('695700 km').to('arcsec'):.4}"
'1.751 arcsec'

Stars
-----

A `RelativisticStar` solves the equations of Tolman, Oppenheimer and Volkoff. This star of neutrons is as heavy as they get
if only quantum pressure holds them up:

>>> star = RelativisticStar.neutron_gas("4e18 kg/m^3")
>>> f"{star.mass:.3}, {star.radius:.3}, {star.surface_redshift:.2}"
'0.71 Msun, 9.27 km, 0.14'

The universe
------------

Without inputs, `Universe` is ours. z is the redshift of the light that we see:

>>> ours = Universe()
>>> f"{ours.age().to('Gyr'):.4}, {ours.age(1100).to('yr'):.3}"
'13.79 Gyr, 366000 yr'
>>> f"{ours.luminosity_distance(2).to('Gpc'):.4}, {ours.comoving_distance(2).to('Gpc'):.4}"
'15.93 Gpc, 5.311 Gpc'
>>> f"{Universe(70, matter=1, radiation=0).age().to('Gyr'):.4}"
'9.312 Gyr'

Gravitational waves
-------------------

`CompactBinary` is two heavy things that come closer while they make waves. These are the first ones that were ever
measured:

>>> pair = CompactBinary("36 Msun", "29 Msun", frequency="35 Hz")
>>> f"{pair.chirp_mass.to('Msun'):.4}, {pair.time_to_merger().to('s'):.2}, {pair.strain('410 Mpc'):.2}"
'28.1 Msun, 0.19 s, 8.1e-22'

``.waveform`` gives the wave as two functions of the time.

What to watch out for
---------------------

- `Spacetime` uses units where c = G = 1. `to_geometric` and `from_geometric` change between these and ordinary units:

  >>> f"{to_geometric('1 Msun'):.6}, {from_geometric(1, 'kg'):.4}"
  '1476.63, 1.347e+27 kg'

- The signs are those of Misner, Thorne and Wheeler. Other books have other signs for the metric, the Riemann tensor or T.
- The coordinates of a spacetime can fail where nothing happens, like those of Schwarzschild at the horizon. Take
  ``"eddington-finkelstein"``, ``"painleve-gullstrand"`` or `kruskal_spacetime` to go through.
- A spacetime with an unknown function or many letters can take some seconds, above all the Riemann tensor of
  `kerr_newman_spacetime`.
- `CompactBinary` is only right until shortly before the two touch.
- Without gravity, see :doc:`special_relativity`.
- To watch things and light move around a black hole, and see what one looks like, see `BlackHoleSimulation` and
  `AccretionDiskSimulation` in :doc:`simulations`.
