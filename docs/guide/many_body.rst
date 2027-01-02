Quantum many-body theory
========================

.. currentmodule:: ashmath

Many particles that push and pull each other. Their number of states grows so fast that only a few particles can be solved exactly, so there are several ways here: all states of small systems, a mean
field for larger ones, and a few famous chains that have exact solutions for any length. Energies have the unit that you choose, and hbar and Boltzmann's constant are 1. States of one or a few
particles are in :doc:`quantum_mechanics`.

Creators and annihilators
-------------------------

Nobody can tell equal particles apart, so one only says how many are in each state. `creator` puts one in, `annihilator` takes one out, and everything else is made of these:

>>> c, n = annihilator, number_operator
>>> c(0) * c(0).H, c(0) * c(1) + c(1) * c(0)
(1 - c†(0) c(0), 0)
>>> b = annihilator("light", "bosons")
>>> commutator(b, b.H)
1

The label of a state is a number, a word or several of them, as in (3, "up"). Products are always brought into the same order, so you can compare them.

All states of a few particles
-----------------------------

`ManyBodySystem` takes any energy. Here two electrons sit on two places, hop, and push each other:

>>> up, down = [(i, "up") for i in (0, 1)], [(i, "down") for i in (0, 1)]
>>> hop = sum(c(a).H*c(b) + c(b).H*c(a) for a, b in (up, down))
>>> push = n((0, "up"))*n((0, "down")) + n((1, "up"))*n((1, "down"))
>>> pair = ManyBodySystem(4*push - hop, particles=2)
>>> pair.energies(), pair.mean(push)
([-0.8284271247, 0, 0, 0, 4, 4.828427125], 0.1464466094)
>>> pair.entanglement_entropy(up), pair.evolved_mean(push, [(0, "up"), (0, "down")], [0, 1])
(0.4164955307, [1, 0.9762729504])

That is the smallest case of `HubbardModel`. If the repulsion is strong, electrons stay on their places, and neighbors have opposite spins:

>>> ring = HubbardModel(6, interaction=8, up=3, down=3)
>>> ring.double_occupancy(), ring.spin_correlation(0, 1), ring.charge_gap()
(0.0391147903, -0.4185993598, 5.35812679)

`BoseHubbardModel` is the same for bosons, and `SpinModel` has only spins. Everything also works at a temperature:

>>> magnet = SpinModel.heisenberg(8)
>>> magnet.ground_energy, magnet.energy_gap(), magnet.correlation(0, 4, "all")
(-3.651093409, 0.5226743451, 0.1491231867)
>>> [round(magnet.heat_capacity(T), 4) for T in ("0.1", "0.5", 2)]
[0.4387, 2.9066, 0.4269]

Green's functions
-----------------

What does it cost to put in one more particle, or to take one out? Photoemission measures that. `ManyBodySystem.green_function` gives G(z) with its poles:

>>> G = HubbardModel(2, 1, 4, up=1, down=1, chemical_potential=2).green_function((0, "up"))
>>> G.poles
[(-3.828427125, 0.073223305), (-1.828427125, 0.426776695), (1.828427125, 0.426776695), (3.828427125, 0.073223305)]
>>> G(I), round(G.spectral_function(2), 4)
(-0.2058823529i, 0.3462)

``self_energy`` says how the others change the energy of a particle, and ``excitations`` what light or neutrons do. `matsubara_sum` adds over imaginary frequencies, as the theory at a temperature
needs it:

>>> round(matsubara_sum(lambda z: 1/(z - 1), 2) + 0.5, 10), round(1/(exp(0.5) + 1), 10)
(0.3775406688, 0.3775406688)

Without forces
--------------

If the energy has at most two operators in each term, hundreds of states are no problem, also if pairs appear and vanish. `QuadraticSystem` finds the new particles, as Bogoliubov did:

>>> hop, pairs = (sum(f(i) + f(i).H for i in range(49)) for f in (lambda i: c(i).H*c(i + 1), lambda i: c(i)*c(i + 1)))
>>> wire = QuadraticSystem(-hop + pairs)
>>> wire.ground_energy, wire.energies[:2]                                        # one new particle is free: half of it sits at each end
(-49, [0, 2])

`jordan_wigner` turns fermions into spins, so that some chains of spins are free fermions in disguise:

>>> jordan_wigner(c(0).H*c(1) + c(1).H*c(0))
[(1, '+-', 0, 1), (1, '-+', 0, 1)]

The mean field
--------------

In `mean_field` each particle only feels the mean of all others (Hartree and Fock). That's rough, but works for many:

>>> grid = HubbardModel((4, 4), interaction=8)
>>> rough = mean_field(grid.hamiltonian, 16)
>>> rough.energy, rough.gap()
(-5.75951758, 4.50017506)
>>> small = HubbardModel(6, interaction=8, up=3, down=3)
>>> mean_field(small.hamiltonian, 6).energy, small.ground_energy                 # never below the exact one
(-1.47730783, -2.048130886)

Bethe's solutions
-----------------

Some systems on a line can be solved for any length, with all digits. `bethe_spin_ring` has the ring of spins, and `bethe_bose_gas` bosons that push each other when they meet:

>>> round(bethe_spin_ring(8).energy, 9), round(bethe_spin_ring(150).energy/150, 6), round(0.25 - ln(2), 6)
(-3.651093409, -0.443184, -0.443147)
>>> [round(bethe_bose_gas(5, 5, c).energy, 4) for c in ("0.1", 1, 100)]
[0.3846, 3.0068, 15.1785]

An endless Hubbard chain with one electron on each place is an insulator for every repulsion, even where the gap is tiny:

>>> hubbard_chain_energy(4), round(hubbard_chain_gap(4), 10), f"{float(hubbard_chain_gap('0.5')):.2e}"
(-0.573729367898, 1.286727022, '6.46e-06')

What to watch out for
---------------------

- Each place more makes a Hubbard system 4 times as large, and each spin 1/2 doubles a magnet. Fix the numbers of particles or the magnetization if you can. ``blocks`` shows what is left. About 60000 states
  in the largest block take half a minute for the lowest energy.
- Everything at a temperature needs all states, so blocks can have at most 1500 of them.
- If several states have the lowest energy, a mean at temperature 0 is taken over all of them. ``ground_state`` and ``entanglement_entropy`` refuse.
- Small systems aren't large ones: their gaps never vanish, and there are no sharp transitions. Compare several sizes.
- In large blocks a Green's function comes from ``steps`` steps of Lanczos' method. Its outer poles are exact then, and those in the middle stand for many close ones.
- Spins are 1/2 and -1/2 here, not 1 and -1 as in Pauli's matrices. Formulas for the other convention have other factors.
- Two places with ``periodic=True`` still have only one bond. Some books count two.
- A mean field can break a symmetry that the true state keeps, and can stop at a state that isn't the best. Try other starts.
