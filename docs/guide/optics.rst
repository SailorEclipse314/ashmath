Optics and nonlinear optics
===========================

.. currentmodule:: ashmath

Lenses, thin films, polarized light, diffraction, laser beams, and light that is bright enough to make new colors. The equations
for single numbers, like Snell's law, are on the page :doc:`physics`.

Lengths can be text with a unit. Plain numbers are in meters, and plain angles in degrees.

Lenses and mirrors
------------------

Build an `OpticalSystem` in the order in which light meets its parts:

>>> lens = OpticalSystem().lens("10 cm")
>>> place, size = lens.image("30 cm")
>>> place.to("cm"), size
(Quantity('15 cm'), Num('-0.5'))
>>> two = OpticalSystem().lens("10 cm").space("5 cm").lens("20 cm")
>>> f"{two.focal_length.to('cm'):.4}"
'8 cm'

``.surface(R, index)`` makes real, thick lenses, ``.trace(height, angle)`` follows a ray, and ``.is_stable`` says if a laser with
these mirrors works. All of this is for small angles. `refract` bends one ray exactly.

Glasses and crystals
--------------------

An `OpticalMaterial` has the index of refraction for each color:

>>> glass = OpticalMaterial("BK7")
>>> [f"{glass.index(w):.5}" for w in ("450 nm", "550 nm", "650 nm")]
['1.5253', '1.5185', '1.5145']
>>> list(optical_materials())[:5]
['air', 'water', 'fused silica', 'BK7', 'SF11']

Crystals such as calcite have two, "o" and "e". ``.group_index`` and ``.pulse_spreading`` are for short pulses.

Thin films
----------

`thin_films` says how much light a surface reflects, with any number of layers on it. Here is glass, glass with a layer that stops
reflections, and light that can't get out of glass:

>>> thin_films(1, "1.52")
<4.258% reflected, 95.74% through, 0% absorbed>
>>> thin_films(1, "1.52", [("1.38", "99.6 nm")], "550 nm")
<1.26% reflected, 98.74% through, 0% absorbed>
>>> thin_films(1.5, 1, angle=60)
<100% reflected, 0% through, 0% absorbed>

Metals have a complex index, n + ik. 50 nm of silver:

>>> thin_films(1, 1.5, [(0.05 + 3.9j, "50 nm")], "600 nm")
<96.48% reflected, 2.159% through, 1.359% absorbed>

Polarized light
---------------

>>> light = PolarizedLight.linear(0)
>>> light.polarizer(90).brightness, light.polarizer(45).polarizer(90).brightness
(Num('0'), Num('0.25'))
>>> light.wave_plate(90, 45).stokes()
Vector(1, 0, 0, 1)

The four numbers of ``.stokes()`` say that this light is right circular.

Diffraction
-----------

`slit_pattern`, `airy_pattern` and `fresnel_pattern` give functions that you can plot. A grating with 100 lines, at its first
bright line and a little next to it:

>>> grating = slit_pattern("500 nm", "1 um", "2 um", 100)
>>> line = Quantity(asin(Num("0.25")), "rad").to("deg").value
>>> f"{grating(line):.3} {grating(line + 0.2):.2}"
'0.405 0.017'

Laser beams
-----------

>>> laser = GaussianBeam("633 nm", "0.5 mm")
>>> f"{laser.radius('100 m').to('cm'):.3}"
'4.03 cm'
>>> spot = laser.through(OpticalSystem().lens("5 cm"))
>>> f"{spot.waist.to('um'):.4}"
'20.13 um'

New colors
----------

Very bright light in a crystal makes light with twice the frequency. That works only if both stay in step, which
`phase_matching` arranges by the angle of the crystal. `second_harmonic` says how much light is doubled:

>>> match = phase_matching("BBO", "1064 nm")
>>> f"{match['wavelength'].to('nm')} at {match['angle']:.3}"
'532 nm at 22.8 deg'
>>> f"{second_harmonic('1 GW/cm^2', '5 mm', '1064 nm', '2 pm/V', 1.655):.3}"
'0.968'

`wave_mixing` is for three different beams, such as those in an optical amplifier.

Bright light also changes the glass that it goes through. `fiber_pulse` follows a short pulse in a fiber, with its dispersion and
this Kerr effect. A soliton keeps its shape for any length:

>>> peak = physics_equation("soliton peak power")(N=1, beta_2="21.7 ps^2/km", gamma="1.3 1/(W km)", tau="1 ps")
>>> f"{peak:.4}"
'16.69 W'
>>> end = fiber_pulse(lambda t: sqrt(peak.value)/cosh(t), "200 m", width="1 ps")
>>> f"{end.peak_power:.4}"
'16.69 W'

``physics_equations(topic="nonlinear optics")`` lists 25 more equations, such as those of the Kerr and Pockels effects,
self-focusing and Raman scattering.

What to watch out for
---------------------

- The phase of a wave grows with the distance here, so a positive imaginary part of an index means absorption. Some books have
  it the other way around.
- At an angle of 0, ``r_s`` and ``r_p`` of `thin_films` have different signs, although both polarizations are then the same. That is
  the usual choice.
- `second_harmonic` and `wave_mixing` are for wide beams with the same brightness everywhere.
- `fiber_pulse` works with 16-digit numbers, and what leaves its window on one side comes back on the other.
