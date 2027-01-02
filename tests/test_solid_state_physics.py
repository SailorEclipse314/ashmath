"""Solid-state physics against known sums, published numbers, and counting.

Run it with: python tests/test_solid_state_physics.py
"""

from checks import close, method_examples, raises, run

from ashmath import (atomic_form_factor, Crystal, CrystalLattice, DrudeMetal, LatticeCell, madelung_constant, Num, pi, Quantity, Reflection, sin, SommerfeldMetal, sqrt)

ALL = [("sc", 2), ("bcc", 2), ("fcc", 2), ("hexagonal", 2, None, 3), ("rhombohedral", 2, None, None, "70 deg"), ("tetragonal", 2, None, 3), ("bct", 2, None, 3),
       ("orthorhombic", 2, 3, 4), ("base-centered orthorhombic", 2, 3, 4), ("body-centered orthorhombic", 2, 3, 4), ("face-centered orthorhombic", 2, 3, 4),
       ("monoclinic", 2, 3, 4, None, "100 deg"), ("base-centered monoclinic", 2, 3, 4, None, "100 deg"), ("triclinic", 2, 3, 4, "80 deg", "95 deg", "100 deg")]
SYSTEMS = ["cubic"] * 3 + ["hexagonal", "trigonal"] + ["tetragonal"] * 2 + ["orthorhombic"] * 4 + ["monoclinic"] * 2 + ["triclinic"]


def near(found, right, part):
    found = Num(found.value) if isinstance(found, Quantity) else Num(found)
    assert abs(found - Num(right)) <= Num(part) * abs(Num(right)), f"{found} is not close to {right}"


def test_lattices():
    """All 14: their systems, and cells that fill space and have as many corners, edges and sides as Euler says."""
    for given, system in zip(ALL, SYSTEMS):
        lattice = CrystalLattice(*given)
        assert lattice.system() == system, given
        back = lattice.reciprocal()
        close(lattice.volume * back.volume / (2 * pi()) ** 3, 1, 8)
        close(back.reciprocal().vectors[0], lattice.vectors[0], 8)
        assert back.system() == system
        for cell, volume in ((lattice.wigner_seitz_cell(), lattice.volume), (lattice.brillouin_zone(), back.volume)):
            assert isinstance(cell, LatticeCell)
            close(cell.volume / volume, 1, 8)
            assert len(cell.vertices) - len(cell.edges()) + len(cell.faces) == 2
            assert all(cell.contains(v) for v in cell.vertices)
    for kind, packed, shape in (("sc", pi() / 6, "6 sides, 8 corners"), ("bcc", sqrt(3) * pi() / 8, "14 sides, 24 corners"), ("fcc", sqrt(2) * pi() / 6, "12 sides, 14 corners")):
        lattice = CrystalLattice(kind, 3)
        close(lattice.packing_fraction(), packed, 9)
        assert lattice.wigner_seitz_cell().shape() == shape
    assert [n for _, n in CrystalLattice("bcc", 1).neighbors(5)] == [8, 6, 12, 24, 8]
    assert [n for _, n in CrystalLattice("fcc", 1).neighbors(5)] == [12, 6, 24, 12, 24]
    assert len(CrystalLattice("sc", 1).points(2)) == 33
    hexagonal = CrystalLattice("hexagonal", 3, None, 5)
    close(hexagonal.plane_spacing(1, 1, 2), 1 / sqrt(Num(4) / 3 * 3 / 9 + Num(4) / 25), 9)
    close(hexagonal.plane_angle((1, 0, 0), (0, 1, 0)), pi() / 3, 9)
    close(CrystalLattice("sc", "0.5 nm").cell[0][0], 5, 9)
    close(CrystalLattice("fcc", 2).brillouin_zone().moved_in([0, 0, 2 * pi()]), [0, 0, 0], 9)
    # other vectors for the same lattice
    assert CrystalLattice([[1, 0, 0], [5, 1, 0], [7, -3, 1]]).system() == "cubic"
    raises(ValueError, CrystalLattice, "hexagonal", 1)
    raises(ValueError, CrystalLattice, "sc", 1, 2)
    raises(ValueError, CrystalLattice, [[1, 0, 0], [0, 1, 0], [1, 1, 0]])
    raises(ValueError, CrystalLattice, "triclinic", 1, 1, 1, "150 deg", "150 deg", "100 deg")


def test_crystals():
    """Measured densities, and sums that are in every book."""
    for name, density in (("Cu", "8.935"), ("Fe", "7.874"), ("Si", "2.329"), ("NaCl", "2.163"), ("Mg", "1.738"), ("W", "19.25"), ("GaAs", "5.317"), ("SrTiO3", "5.12"), ("C", "3.515")):
        near(Crystal(name).density(), density, "0.004")
    close(Crystal("NaCl").madelung_constant({"Na": 1, "Cl": -1}), madelung_constant(), 9)
    for name, charges, value in (("CsCl", {"Cs": 1, "Cl": -1}, "1.762674773"), ("ZnS", {"Zn": 2, "S": -2}, 4 * Num("1.638055053")), ("CaF2", {"Ca": 2, "F": -1}, "5.038784880")):
        close(Crystal(name).madelung_constant(charges), value, 8)
    for kind, six, twelve in (("sc", "8.401923975", "6.202149045"), ("bcc", "12.25366787", "9.114183268"), ("fcc", "14.45392104", "12.13188020"), ("hcp", "14.45489728", "12.13229377")):
        crystal = Crystal.structure(kind, "Ar", 1)
        close([crystal.power_sum(6), crystal.power_sum(12)], [six, twelve], 7)
    close(Crystal(CrystalLattice("sc", 1)).power_sum(4), "16.532315959", 8)
    assert Crystal("C").neighbors(0, 2)[0][1] == {"C": 4} and Crystal("CaF2").neighbors(1, 1)[0][1] == {"Ca": 4}
    assert Crystal("SrTiO3").formula() == "SrTiO3" and Crystal.structure("graphite", "C", "2.464", "6.711").formula() == "C"
    for name in Crystal.known():
        assert Crystal(name).density().value > 0
    raises(ValueError, Crystal, "Kryptonite")
    raises(ValueError, Crystal("NaCl").madelung_energy, {"Na": 1, "Cl": 1})
    raises(ValueError, Crystal(CrystalLattice("sc", 1)).power_sum, 3)
    raises(ValueError, Crystal, CrystalLattice("sc", 1), [("H", (0, 0, 0)), ("H", (1, 0, 0))])


def test_diffraction():
    """Which planes are dark, where the rings are, and the brightness from the measured cards."""
    allowed = {"fcc": lambda h, k, l: h % 2 == k % 2 == l % 2, "bcc": lambda h, k, l: (h + k + l) % 2 == 0,
               "diamond": lambda h, k, l: h % 2 == k % 2 == l % 2 and ((h + k + l) % 4 != 2)}
    for kind, rule in allowed.items():
        crystal = Crystal.structure(kind, "Si", 5)
        for h in range(4):
            for k in range(4):
                for l in range(4):
                    assert bool(crystal.structure_factor(h, k, l)) == rule(h, k, l), (kind, h, k, l)
    rings = Crystal("Si").powder_pattern("1.5406", highest_angle="80 deg")
    assert all(isinstance(ring, Reflection) for ring in rings)
    measured = [(28.44, 100), (47.30, 55), (56.12, 30), (69.13, 6), (76.38, 11)]           # card 27-1402
    assert len(rings) == len(measured)
    for ring, (angle, bright) in zip(rings, measured):
        close(ring.angle * 180 / pi(), angle, 1)
        assert abs(ring.intensity - bright) < 16
        close(2 * ring.spacing * sin(ring.angle / 2), "1.5406", 7)
    assert [ring.count for ring in rings] == [8, 12, 24, 6, 24]
    quick, good = atomic_form_factor("C"), atomic_form_factor("C", "hartree-fock")
    close([quick(0), good(0)], [6, 6], 6)
    for q, f in ((Num("2.513"), "3.581"), (Num("5.027"), "1.950"), (Num("7.540"), "1.536")):       # International Tables, for 0.2, 0.4 and 0.6
        near(good(q), f, "0.03")
        near(quick(q), f, "0.12")
    raises(ValueError, atomic_form_factor, "Xx")


def test_metals():
    """The tables of Ashcroft and Mermin."""
    for name, time, rs, energy, speed in (("Cu", 27, "2.67", "7.00", "1.57e6"), ("Na", 32, "3.93", "3.24", "1.07e6"), ("Al", "8.0", "2.07", "11.7", "2.03e6"), ("Ag", 40, "3.02", "5.49", "1.39e6")):
        near(DrudeMetal(name).time.to("fs"), time, "0.03")
        metal = SommerfeldMetal(name)
        near(metal.spacing, rs, "0.005")
        near(metal.fermi_energy, energy, "0.01")
        near(metal.fermi_velocity, speed, "0.01")
    metal = SommerfeldMetal("Na")
    near(metal.lorenz_number(), "2.443e-8", "1e-3")
    near(metal.heat_capacity_constant().to("mJ/(mol K^2)"), "1.09", "0.02")
    # 3n/(2E) states, and mu falls as 1 - pi^2/12*(T/T_F)^2
    near(metal.density_of_states().value * metal.fermi_energy.value * 2 / 3, metal.density.value, "1e-9")
    T = metal.fermi_temperature.value / 50
    near(1 - metal.chemical_potential(T).value / metal.fermi_energy.value, pi() ** 2 / 12 / 2500, "0.01")
    near(metal.pressure(), metal.gas.pressure("1 K").to("GPa").value, "1e-6")
    drude = DrudeMetal("1e25 1/m^3", "1 ps", "0.1", 1)
    M = drude.resistivity_matrix(3)
    near(M.entries[1][0], 3 * drude.hall_coefficient().value, "1e-9")
    near(M.entries[0][0] * drude.conductivity().value, 1, "1e-9")
    # a slow field: the skin depth sqrt(2/(mu_0*sigma*omega))
    copper = DrudeMetal("Cu")
    near(copper.skin_depth(1000), sqrt(2 / (4 * pi() * Num("1e-7") * copper.conductivity().value * 2000 * pi())), "1e-6")
    assert copper.reflectivity("1e13") > Num("0.98") and copper.reflectivity(copper.plasma_frequency() * 2) < Num("0.1")
    raises(ValueError, DrudeMetal, "1e28")
    raises(ValueError, SommerfeldMetal, "Wood")


def test_examples():
    method_examples(CrystalLattice, LatticeCell, Crystal, DrudeMetal, SommerfeldMetal)


if __name__ == "__main__":
    run(globals())
