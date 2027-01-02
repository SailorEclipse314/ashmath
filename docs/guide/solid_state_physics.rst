Solid-state physics
===================

.. currentmodule:: ashmath

Crystals and their lattices, what X-rays see, and electrons that move freely in metals. Lengths are in angstrom unless you give a unit. The heat of solids is in :doc:`thermodynamics`
with `debye_heat_capacity`, and stress and strain in :doc:`elasticity`. What electrons and vibrations do in crystals is in :doc:`band_theory`,
:doc:`phonon_theory` and :doc:`condensed_matter`.

Lattices
--------

`CrystalLattice` knows the 14 kinds of Bravais, and takes any three vectors:

>>> copper = CrystalLattice("fcc", "3.615")
>>> copper.neighbors(2), round(copper.packing_fraction(), 4)
([(2.556191014, 12), (3.615, 6)], 0.7405)
>>> copper.plane_spacing(1, 1, 1)
2.0871212231
>>> CrystalLattice([[1, 0, 0], [1, 1, 0], [0, 1, 1]]).system()                   # found from its symmetry
'cubic'

Waves on a lattice live in the reciprocal one. The first Brillouin zone has all that are different:

>>> zone = copper.brillouin_zone()
>>> zone.shape(), round(zone.volume * copper.volume / (2*pi())**3, 9)
('14 sides, 24 corners', 1)
>>> zone.moved_in([4, 0, 0])
Vector(0.52382555619, 0, 0)

Crystals
--------

`Crystal` puts atoms on it. Common ones have a name, and ``Crystal.structure`` builds others:

>>> salt = Crystal("NaCl")
>>> f"{salt.density():.4}", salt.neighbors(0, 2)
('2.163 g/cm^3', [(2.8201, {'Cl': 6}), (3.9882236672, {'Na': 12})])
>>> Crystal.structure("perovskite", ["K", "Ta", "O"], "3.989").formula()
'KTaO3'

The sum over all ions of a crystal never settles down if you just add them up. ``madelung_constant`` does it in the way of Ewald, and ``power_sum`` is for forces that fall faster:

>>> round(salt.madelung_constant({"Na": 1, "Cl": -1}), 9), f"{salt.madelung_energy({'Na': 1, 'Cl': -1}):.3}"
(1.747564595, '-8.92 eV')
>>> [round(Crystal.structure(kind, "Ar", 1).power_sum(6), 5) for kind in ("fcc", "hcp", "bcc")]
[14.45392, 14.4549, 12.25367]

Diffraction
-----------

``powder_pattern`` says where the rings are and how bright. Some planes are dark, because their atoms cancel each other:

>>> [(ring.planes, round(ring.angle * 180/pi(), 1), round(ring.intensity)) for ring in Crystal("Si").powder_pattern("1.5406")[:3]]
[((1, 1, 1), 28.4, 100), ((2, 2, 0), 47.3, 69), ((3, 1, 1), 56.1, 42)]
>>> Crystal("Si").structure_factor(2, 0, 0), Crystal("Si").structure_factor(2, 2, 0)
(0, 112)

X-rays see electrons, as `atomic_form_factor` says. For neutrons give the scattering lengths of the nuclei. They can tell apart what looks the same to X-rays:

>>> salts = Crystal("KCl")
>>> [ring.planes for ring in salts.powder_pattern("1.5406", {"K": 18, "Cl": 18})[:2]]                       # both ions have 18 electrons
[(2, 0, 0), (2, 2, 0)]
>>> [ring.planes for ring in salts.powder_pattern("1.5406", {"K": "3.67", "Cl": "9.58"}, polarized=False)[:2]]
[(1, 1, 1), (2, 0, 0)]

Electrons in metals
-------------------

`DrudeMetal` treats electrons as balls. That's good for currents and light:

>>> metal = DrudeMetal("Cu")
>>> f"{metal.time.to('fs'):.3}", f"{metal.hall_coefficient().to('mm^3/C'):.3}"
('26.9 fs', '-0.0737 mm^3/C')
>>> [round(DrudeMetal("Na").reflectivity(f), 2) for f in ("1000 THz", "2000 THz")]                         # a mirror, and then transparent
[0.99, 0.04]

`SommerfeldMetal` adds Pauli's rule. The electrons are fast even at absolute zero, and hardly take up heat:

>>> gas = SommerfeldMetal("Cu")
>>> f"{gas.fermi_energy:.3}", f"{gas.fermi_velocity.to('km/s'):.4}", round(gas.spacing, 2)
('7.03 eV', '1573 km/s', 2.67)
>>> f"{gas.heat_capacity_constant().to('mJ/(mol K^2)'):.3}", f"{gas.mean_free_path(metal.time).to('nm'):.3}"
('0.503 mJ/(mol K^2)', '42.2 nm')

What to watch out for
---------------------

- Planes (h k l) always belong to the usual cell, also for fcc and bcc, where the smallest cell is another one.
- The reciprocal lattice has the factor 2*pi. Without it the lengths are 1 over the spacing of the planes.
- A powder pattern leaves out that atoms shake, which makes the rings at large angles weaker, and that crystals in a powder can prefer a direction.
- ``structure_factor`` takes the number of electrons for each atom unless you give form factors. ``powder_pattern`` uses `atomic_form_factor`.
- In some metals, such as iron, electrons are far from free. Hall's coefficient even has the wrong sign for zinc and others.
