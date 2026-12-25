Continuum mechanics
===================

.. currentmodule:: ashmath

How materials move and deform when the deformation can be large, like that of rubber. For small ones, such as in steel, see
:doc:`elasticity`. There are equations with units in the topic "continuum mechanics", and tools for deformations,
rubber, and stresses and flows that change from place to place.

Deformations
------------

A `Deformation` says how a small piece of a material is stretched, sheared and turned. Make one from the rows of the
deformation gradient F, or with ``.stretching``, ``.shearing`` and ``.turning``:

>>> F = Deformation([[1, "1.5"], [0, 1]])
>>> F.stretches
[Num('2'), Num('1'), Num('0.5')]
>>> F.volume_ratio
Num('1')

This shear makes one direction twice as long. ``.stretch_directions`` says which one, and ``.rotation`` and
``.stretch_tensor`` are the two parts of F = R*U. There are several strains, because large ones can be measured in several
ways: ``.green_strain``, ``.almansi_strain`` and ``.log_strain``. ``.then`` puts one deformation after another:

>>> F.then(F.inverse()).length_ratio((1, 2, 0))
Num('1')

`deformation_field` finds the deformation at every place from where each place goes. Here a block is bent:

>>> bent = deformation_field(lambda x, y: [(2 - y)*sin(x), 2 - (2 - y)*cos(x)])
>>> bent(0, -1).length_ratio((1, 0))
Num('3')

Rubber
------

A `HyperelasticMaterial` stores energy when it is stretched, and its stress follows from that:

>>> rubber = HyperelasticMaterial.neo_hookean("0.4 MPa")
>>> rubber.pull(2).to("MPa")
Quantity('1.4 MPa')
>>> rubber.pull(2, nominal=True).to("MPa")
Quantity('0.7 MPa')

The second one is the force divided by the area at the start, which is what machines measure. The other models are
``.mooney_rivlin``, ``.yeoh`` and ``.gent``, or give your own energy as a function of the invariants I1 and I2. ``.stress``
takes any `Deformation`, and ``.balloon_pressure`` tells you why the first breath into a balloon is the hardest:

>>> pressures = [rubber.balloon_pressure(x, "3 cm", "0.3 mm").to("kPa") for x in ("1.2", "1.4", 2, 3)]
>>> [f"{p:.3}" for p in pressures]
['4.43 kPa', '4.96 kPa', '3.94 kPa', '2.66 kPa']

Balance laws
------------

`equilibrium_residual` is what is left of the balance of forces for a stress that changes from place to place. If it is 0,
the stress is possible. Here is a wall that carries its own weight:

>>> equilibrium_residual(lambda x, y: [[0, 0], [0, 5*y]], force=[0, -5])
[lambda x, y: 0, lambda x, y: 0]

`strain_rate_field` is how fast a flow deforms what is in it, without how fast it turns. `navier_stokes_residual` and
`material_derivative` from :doc:`fluids` belong to this too.

What to watch out for
---------------------

- The rubber here keeps its volume. So a deformation in `HyperelasticMaterial.stress` must have the volume ratio 1.
- A pull is positive, and stresses are true ones unless you say ``nominal=True``.
- ``a.then(b)`` does a first. As matrices that is ``b @ a``.
- The entries of a strain beside the diagonal are half of the shear angle.
