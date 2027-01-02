Quantum mechanics
=================

.. currentmodule:: ashmath

States and measurements, wave functions, atoms, barriers, scattering, particles that can't be told apart, and sums over paths. Everywhere the units are such that ``hbar`` and
the mass are 1, unless you give others. Hydrogen uses atomic units: lengths in Bohr radii and energies in hartrees.

States and measurements
-----------------------

A `QuantumState` has one amplitude for each level. You give the numbers, and it makes their length 1. What you measure is a Hermitian matrix, such as the three parts of a
spin:

>>> x, y, z = spin_matrices("1/2")
>>> up = spin_state()
>>> up.mean(z), up.spread(z), up.spread(x)
(0.5, 0, 0.5)
>>> up.probabilities(x)
{-0.5: 0.5, 0.5: 0.5}

So along x it's like a coin. ``measure`` also gives the states afterwards, and ``sample`` throws the coin. The spreads of two things that don't commute can't both be small:

>>> value, probability, after = up.measure(x)[1]
>>> value, probability, after == spin_state(axis="x")
(0.5, 0.5, True)
>>> tilted = QuantumState([1, 2])
>>> tilted.spread(x), tilted.spread(y), tilted.uncertainty_bound(x, y)
(0.3, 0.5, 0.15)

With time a state turns, by Schrodinger's equation. The energy may also change with time. Then `evolution_operator` gives the matrix:

>>> H = spin_hamiltonian((0, 0, 1))
>>> spin_state(axis="x").evolve(H, pi()/2) == spin_state(axis="-y")
True
>>> U = evolution_operator(lambda t: t*x, 2)
>>> up.apply(U).probability_of(up) == cos(1)**2
True

Several parts
-------------

``*`` puts two systems next to each other. Some states of two parts aren't products. They are entangled: together they are in a pure state, and each on its own is a mixture.

>>> pair = coupled_state("1/2", "1/2", 0, 0)
>>> pair.entropy(), pair.reduced(0).entropy() == ln(2)
(0, True)
>>> [round(c, 10) for c in pair.schmidt()]
[0.7071067812, 0.7071067812]
>>> (up * tilted).entanglement_entropy()
0

Two spins that are measured along different directions show that no hidden plan can explain this. With such a plan the sum below is at most 2 (Bell's inequality), and here it's
2*sqrt(2):

>>> a, a2, b, b2 = 2*z, 2*x, sqrt(2)*(z + x), sqrt(2)*(z - x)
>>> both = lambda p, q: pair.mean(kron(p, q))
>>> round(abs(both(a, b) + both(a, b2) + both(a2, b) - both(a2, b2)), 10)
2.8284271247

Wave functions
--------------

A `WaveFunction` is made from any function, and normalizes itself. Give ``on`` if it doesn't live on the whole line.

>>> psi = WaveFunction(lambda x: x*(1 - x), on=(0, 1))
>>> psi.probability((0, "1/4")), psi.mean_position()
(0.103515625, 0.5)
>>> psi.energy(), round(QuantumBox(1).energy(1), 10)                 # the lowest possible energy is a bit lower
(5, 4.9348022005)

It can have any number of coordinates, for a particle in space or for several particles. A list of functions means their product, which is quick. One function of all of them
takes longer, from four coordinates on a few seconds. Here two particles in the plane are held together by a spring:

>>> WaveFunction(lambda x, y: exp(-x**2 - y**2 - x*y)).mean(lambda x, y: x*y)
-0.166666666667
>>> pair = WaveFunction(lambda a, b, c, d: exp(-(a*a + b*b + c*c + d*d)/2 - (a - c)**2 - (b - d)**2))
>>> round(pair.mean(lambda a, b, c, d: (a - c)**2 + (b - d)**2), 6)                  # how far from each other, squared
0.4
>>> WaveFunction([lambda x: exp(-x**2)]*10).probability(*[(0, inf)]*10) == Num(1)/2**10
True

A packet moves and spreads with time. Here it meets a wall that is a bit higher than its energy, and a part of it still gets through:

>>> packet = WaveFunction.packet(at=-8, width=1, momentum=2)
>>> packet.mean_momentum(), packet.position_spread() * packet.momentum_spread()
(2, 0.5)
>>> later = packet.evolve(8, lambda x: 2.2*exp(-x**2))
>>> round(later.probability((0, inf)), 6)
0.46776

The potential can also depend on all coordinates. These two particles are each held by a spring, and a third one between them hands the motion of the first one over to the
second one:

>>> two = WaveFunction.packet(at=[1, 0], width=[0.7, 0.7])
>>> moved = two.evolve(3, lambda x, y: (x**2 + y**2 + (x - y)**2)/2)
>>> round(moved.mean_position(0), 5), round(moved.mean_position(1), 5)
(-0.26244, -0.72755)
>>> round((cos(3) + cos(3*sqrt(3)))/2, 5)                                    # the same as for two balls
-0.26244

Boxes, springs and hydrogen
---------------------------

`QuantumBox`, `QuantumOscillator` and `HydrogenAtom` know their energies and wave functions exactly. Each works in any number of dimensions.

>>> QuantumBox(pi(), pi()).levels(3)
[(1, [(1, 1)]), (2.5, [(1, 2), (2, 1)]), (4, [(2, 2)])]
>>> spring = QuantumOscillator(1)
>>> spring.state(4).mean(lambda x: x**2), spring.state(4).momentum_spread()**2
(4.5, 4.5000000000015164334736)

Hydrogen has the states n, l, m, the light between its shells, and the time until an excited atom sends it out:

>>> atom = HydrogenAtom()
>>> atom.energy(2), atom.degeneracy(2), atom.state(2, 1, 0).mean(lambda r: r, 0)
(-0.125, 4, 5)
>>> round(atom.energy_in(1).value, 8)                   # in electronvolts
-13.60569312
>>> [round(atom.wavelength(n, 2).to("nm").value, 1) for n in (3, 4, 5)]
[656.1, 486, 433.9]
>>> round((1/atom.decay_rate((2, 1))).to("ns").value, 4)
1.5953

Any potential
-------------

`energy_levels` finds the lowest levels in any smooth potential that holds the particle, with one coordinate or several. If the potential only depends on the distance from the
middle, `RadialPotential` has more: levels for each angular momentum, and what happens to a beam.

>>> [round(E, 10) for E in energy_levels(lambda x: x**4, count=3)]
[0.6679862592, 2.393644016, 4.696795387]
>>> [round(E, 8) for E in energy_levels(lambda x, y: x**2 + y**2 + x**2*y**2, count=3)]
[1.51769514, 3.111862, 3.111862]
>>> yukawa = RadialPotential(lambda r: -2*exp(-r)/r)
>>> [round(E, 10) for E in yukawa.levels()]
[-0.5924680876]
>>> beam = yukawa.scattering(1)
>>> round(beam.cross_section(), 8), round(beam.cross_section(pi()), 8)
(15.46375863, 0.56166913)

Barriers
--------

If the potential is constant between a few jumps, `PiecewisePotential` gives everything to all digits. Also thin spikes are possible, and for smooth barriers there is
`transmission`. Through two walls with a gap between them, a particle can get through more easily than through one:

>>> wall = PiecewisePotential([0, 1], [0, 5, 0])
>>> two = PiecewisePotential([0, 1, 3, 4], [0, 5, 0, 5, 0])
>>> round(wall.transmission(2.69), 6), round(two.transmission(2.69), 6)
(0.052601, 0.999477)
>>> [round(E, 10) for E in PiecewisePotential([0, 1], [0, -10, 0]).bound_states()]
[-7.7050092507, -1.8628522388]
>>> round(transmission(lambda x: 5*exp(-x**2), 2, (-8, 8)), 10)
0.0012932838

Small changes
-------------

`perturbed_levels` says how the levels move when something small is added, also if some of them are equal, and `matrix_elements` makes its matrix. In an electric field F the
second shell of hydrogen splits into the energies -1/8 + 3F, twice -1/8, and -1/8 - 3F:

>>> states = [atom.state(2, l, m) for l, m in ((0, 0), (1, 0), (1, 1), (1, -1))]
>>> V = matrix_elements(states, [lambda r: r, cos, None])
>>> [level.first for level in perturbed_levels(Matrix.diagonal([atom.energy(2)]*4), V)]
[-3, 0, 0, 3]

`variational_energy` finds the best of a family of guesses, whose energy is never too low. `transition_amplitude`, `golden_rule` and `rabi_probability` say how likely a system
jumps.

Equal particles
---------------

Nobody can tell two electrons apart. Their state changes its sign if two are swapped (fermions), so no two can be in the same state. For bosons it stays the same.

>>> box = QuantumBox(1)
>>> psi = many_particle_wave([box.state(1), box.state(2)])
>>> psi(0.3, 0.3), psi(0.3, 0.7) == -psi(0.7, 0.3)
(0, True)
>>> IdenticalParticles([0, 1, 3], 2).energies(), IdenticalParticles([0, 1, 3], 2, "bosons").energies()
([1, 3, 4], [0, 1, 2, 3, 4, 6])

`IdenticalParticles` also takes a matrix for how they hop between places, and another for how they push each other. For more of them, see :doc:`many_body`.

Spin in a field, and phases
---------------------------

Pauli's equation is Schrodinger's equation for a particle with spin in electric and magnetic fields. `PauliHamiltonian` applies it to a wave function with two parts, and
`landau_level` has the energies in a uniform field:

>>> H = PauliHamiltonian.uniform((0, 0, 1))
>>> lowest = lambda x, y, z: exp(-(x**2 + y**2)/4)
>>> H.eigenvalue_of(lambda x, y, z: 0, lowest), landau_level(0, 1, "-1/2")
(0, 0)

If a field is turned slowly and comes back, the spin gets a phase that only depends on the way: half of the solid angle around it. That is Berry's phase.

>>> x, y, z = pauli_matrices()
>>> circle = lambda t: (sin(pi()/3)*cos(2*pi()*t), sin(pi()/3)*sin(2*pi()*t), cos(pi()/3))
>>> round(berry_phase(lambda a, b, c: a*x + b*y + c*z, circle) / pi(), 10)
0.5

Sums over all paths
-------------------

Feynman: a particle takes all ways at once, and each one counts with a phase. `PathIntegral` adds them up in imaginary time, where the sum converges. It also gives the
behavior at a temperature, and random paths:

>>> paths = PathIntegral(lambda x: x**2/2)
>>> round(paths.kernel(0, 1, 2), 8), round(spring.propagator(0, 1, -2*I), 8)
(0.12470809, 0.12470809)
>>> round(paths.partition_function(2), 8), round(1/(2*sinh(1)), 8)
(0.42545906, 0.42545906)
>>> path = paths.sample(4, seed=1)[0]
>>> len(path), path[0] == path[-1]
(65, True)

What to watch out for
---------------------

- A `WaveFunction` with one coordinate, or a product, has about 14 digits. A joint function of two coordinates has about 12, one of three about 9, and with more
  there are fewer and fewer: about 7 for four, and 3 from eight on. The answers are rounded to that. It also takes longer: seconds for four, and
  10 to 20 seconds for eight. If you can write it as a product, give a list.
- `evolve` of a wave has about 10 digits for one coordinate. With a potential of several coordinates it's a grid: about 7 digits for two, and fewer and
  slower with each one more. Four take about 4 seconds, and a fast wave in a large space needs many points. ``between`` keeps the grid small.
- `energy_levels` has about 10 digits, and fewer with several coordinates.
- A potential for the scattering of a `RadialPotential` must fall faster than any power of 1/r, as exp(-r) does. For the potential 1/r itself, `HydrogenAtom` has the bound states.
- Phase shifts are known only up to whole turns of pi, and Berry's phase only up to whole turns of 2*pi.
- `HydrogenAtom` has no spin, and its nucleus can't move. For a real atom give its reduced mass as ``mass``, and see :doc:`atomic_physics` for
  its spin and for more electrons.
- The phase of a whole state means nothing. ``==`` on two states ignores it, and two ways to compute the same wave function can differ by a sign.
