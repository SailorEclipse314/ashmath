Elasticity and materials
========================

.. currentmodule:: ashmath

How far things stretch, bend and twist under a load, and when they break. There are equations with units, and tools for stress
in all directions, for materials and for beams.

Equations
---------

They work like all :doc:`equations of physics <physics>`. The topics are "materials", "elasticity", "beams", "torsion and
pressure", "strength", "contact" and "viscoelasticity". :doc:`The list <../reference/physics_equations>` has all of them.

At which load does a steel column of 3 m with hinges at both ends suddenly bend?

>>> I = physics_equation("second moment of a tube")(r_1="28 mm", r_2="30 mm")
>>> f"{physics_equation('euler buckling')(E='200 GPa', I=I, K=1, L='3 m').to('kN'):.4}"
'33.65 kN'

How long can a crack in the middle of a plate be at 100 MPa, if the fracture toughness is 50 MPa m\ :sup:`1/2`?

>>> a = physics_equation("stress intensity")(K_I="50 MPa m^(1/2)", Y=1, sigma="100 MPa")
>>> f"{(2*a).to('mm'):.4}"
'159.2 mm'

Stress in all directions
------------------------

A `Stress` has normal stresses on the diagonal and shear stresses beside it. Two rows are enough for a thin sheet:

>>> s = Stress([[80, 30], [30, 0]], "MPa")
>>> s.principal
[Quantity('90 MPa'), Quantity('0 MPa'), Quantity('-10 MPa')]
>>> s.max_shear
Quantity('50 MPa')

The principal stresses are the largest and smallest in any direction, and ``.principal_directions`` says where they act.
Whether metal holds is a question for ``.von_mises``, or for the more careful ``.tresca``:

>>> f"{s.von_mises:.4}"
'95.39 MPa'
>>> f"{s.safety_factor('250 MPa'):.3}"
'2.62'

``.on_plane(normal)`` is the force for each area on a plane, ``.rotated(angle)`` the same stress in turned coordinates, and
``.mohr_circles()`` gives Mohr's circles, which ``p.draw(*s.mohr_circles())`` draws.

Materials
---------

A material that is the same in all directions has two elastic constants. Give any two, and an `ElasticMaterial` knows the
others:

>>> glass = ElasticMaterial(E="70 GPa", nu="0.25")
>>> glass.G.to("GPa"), f"{glass.K.to('GPa'):.4}"
(Quantity('28 GPa'), '46.67 GPa')

`elastic_material` has common ones with typical values, and `elastic_materials` lists their names:

>>> steel = elastic_material("steel")
>>> steel
<steel: E = 200 GPa, nu = 0.3>
>>> f"{steel.p_wave_speed:.4}"
'5856 m/s'

It goes from stress to `Strain` and back, also when it gets warmer:

>>> steel.strain(Stress(["100 MPa", 0, 0]))
Strain([[0.0005, 0, 0], [0, -0.00015, 0], [0, 0, -0.00015]])
>>> steel.stress([0, 0, 0], heating=50).pressure.to("MPa")
Quantity('300 MPa')

`strain_field` gives the strain at every place from how far each place moves, and ``Strain.from_gauges`` works it out from
three strain gauges.

Beams
-----

A `Beam` has a length and supports. Add loads, and it knows the forces:

>>> beam = Beam("6 m", {0: "pin", "6 m": "roller"}, E=steel, I="8e-5 m^4")
>>> beam = beam.load("12 kN", at="2 m").distributed_load("3 kN/m")
>>> for place, (force, moment) in beam.reactions.items():
...     print(place, force.to("kN"))
0 17 kN
6 13 kN
>>> place, moment = beam.max_moment
>>> place, moment.to("kN m")
(Quantity('2 m'), Quantity('28 kN m'))
>>> place, size = beam.max_deflection
>>> f"{size.to('mm'):.3} at {place:.3}"
'-6.05 mm at 2.87 m'

Supports are "pin", "roller" or "fixed". There can be more of them than needed, which textbooks call statically
indeterminate. Loads can be single forces, moments, or spread out, also with a different size at both ends. ``.shear(x)``,
``.moment(x)``, ``.slope(x)``, ``.deflection(x)`` and ``.bending_stress(x, y)`` are the values at a place.

For a plot, ``beam.curve("moment")`` is the diagram as a function of plain numbers. The :doc:`gallery <../gallery>` has one.

What to watch out for
---------------------

- All of this is for small deformations, of materials that are the same in all directions and spring back. For rubber and
  other large deformations, see :doc:`continuum_mechanics`.
- A pull is positive and a push negative. Loads on a beam count downward, deflections upward, so they are negative.
- A bending moment is positive if the beam bends like a smile. Some countries draw it the other way.
- The entries of a Strain beside the diagonal are half of the shear angle.
- The values of `elastic_material` are typical ones. For anything that must hold, use those of its maker.
- Beams have the same E and I all along, and their shear deformation is left out, which is fine if they are much longer than
  high.
