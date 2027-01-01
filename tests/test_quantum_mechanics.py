"""Quantum mechanics against formulas, other ways to get the same number, and values from books.

Run it with: python tests/test_quantum_mechanics.py
"""

import sys
from random import Random

from checks import close, method_examples, raises, run

from ashmath import (airyai, atan, berry_curvature, berry_phase, coherent_state, cos, coupled_state, energy_levels, evolution_operator, exp, expm,
                     find_root, free_propagator, golden_rule, HydrogenAtom, I, IdenticalParticles, inf, kron, landau_level, many_particle_wave, Matrix,
                     matrix_elements, Num, partial, PathIntegral, pauli_matrices, PauliHamiltonian, perturbed_levels, pi, PiecewisePotential,
                     QuantumBox, QuantumOscillator, QuantumState, rabi_probability, RadialPotential, ScatteredWave, SchrodingerOperator, sin, sinh,
                     spherharm, spin_hamiltonian, spin_matrices, spin_state, sqrt, State, symmetrized_state, tan, tanh, transition_amplitude,
                     transmission, tunneling_probability, variational_energy, Vector, WaveFunction)
from ashmath.operator_theory.finite_operators import _hermitian_eigen

PYTHON = "--python" in sys.argv               # then fewer of the slow ones


def some(rng):
    return Num(round(rng.uniform(-1, 1), 6), round(rng.uniform(-1, 1), 6))


def hermitian(rng, n):
    A = Matrix([[some(rng) for _ in range(n)] for _ in range(n)])
    return A + A.H


def state(rng, n, dims=None):
    return QuantumState([some(rng) for _ in range(n)], dims)


# ----- states -----

def test_measurements():
    rng = Random(1)
    for n in (2, 3, 4):
        s, A, B = state(rng, n), hermitian(rng, n), hermitian(rng, n)
        found = s.measure(A)
        close(sum(m.probability for m in found), 1)
        close(sum(m.probability * m.value for m in found), s.mean(A), 40)
        close(sum(m.probability * m.value**2 for m in found) - s.mean(A)**2, s.variance(A), 40)
        for value, chance, after in found:
            close(after.mean(A), value, 40)
            close(s.probability_of(after), chance, 40)
            assert after.variance(A) < Num("1e-35")
        assert s.spread(A) * s.spread(B) >= s.uncertainty_bound(A, B) >= abs(s.mean((A @ B - B @ A) * I)) / 2
    mixed = QuantumState.mixture([("0.25", state(rng, 3)), ("0.75", state(rng, 3))])
    A = hermitian(rng, 3)
    close(mixed.mean(A), sum(m.probability * m.value for m in mixed.measure(A)), 40)
    close(mixed.entropy(), State(mixed.density).entropy(), 40)
    assert not mixed.is_pure() and mixed.vector is None and mixed.purity() < 1
    assert QuantumState([1, I]) == QuantumState([I, -1]) != QuantumState([1, -I])
    # A measurement with equal values keeps the superposition.
    only, = QuantumState([1, 2, 0]).measure(Matrix.diagonal([1, 1, 5]))
    assert only.state == QuantumState([1, 2, 0]) and only.probability == 1
    values = QuantumState([3, 4]).sample(Matrix.diagonal([0, 1]), 4000, seed=3)
    assert abs(sum(values) / 4000 - Num("0.64")) < 0.03


def test_parts():
    rng = Random(2)
    a, b = state(rng, 2), state(rng, 3)
    both = a * b
    assert both.dims == [2, 3] and both.reduced(0) == a and both.reduced([1]) == b and len(both.schmidt()) == 1
    close(both.mean(kron(hermitian(Random(5), 2), Matrix.identity(3))), a.mean(hermitian(Random(5), 2)), 40)
    c = state(rng, 12, [2, 3, 2])
    close(c.entanglement_entropy(0), c.entanglement_entropy([1, 2]), 35)
    close(sum(x * x for x in c.schmidt(1)), 1, 40)
    half = QuantumState([1, 0, 0, 1], [2, 2]).reduced(1)
    assert half.bloch_vector() == Vector(0, 0, 0) and (half * a).dims == [2, 2] and (half * a).reduced(1) == a
    for bad in (lambda: QuantumState([0, 0]), lambda: QuantumState([1, 2, 3], [2, 2]), lambda: a.overlap(b), lambda: a.apply([[1, 1], [0, 1]]),
                lambda: a.mean([[0, 1], [0, 0]]), lambda: QuantumState([[2, 0], [0, 0]])):
        raises(ValueError, bad)


def test_evolution():
    rng = Random(3)
    H, s = hermitian(rng, 3), state(rng, 3)
    close(evolution_operator(H, "0.7", 2), expm(H * (-I * Num("0.35"))), 40)
    close(s.evolve(H, 3).mean(H), s.mean(H), 40)
    assert s.evolve(H, 1).evolve(H, -1) == s
    # A field that turns around: Rabi's formula, which comes from a frame that turns with it
    w0, w, w1 = Num(2), Num("2.3"), Num("0.8")
    field = spin_hamiltonian(lambda t: (w1 * cos(w * t), -w1 * sin(w * t), w0))
    for t in (Num("0.5"), Num(3)):
        close(spin_state().evolve(field, t).probabilities()[1], rabi_probability(t, w1, w - w0), 13)
    # The same energy at all times, but as a function
    close(evolution_operator(lambda t: H, 1), evolution_operator(H, 1), 14)


def test_spins():
    for j in ("1/2", 1, "3/2"):
        J, n = spin_matrices(j), Vector(Num(2) / 7, Num(3) / 7, Num(6) / 7)
        along = J[0] * n[0] + J[1] * n[1] + J[2] * n[2]
        top = J[0].shape[0]
        for k in range(top):
            m = Num(top - 1) / 2 - k
            s = spin_state(j, m, n)
            close(along @ s.vector, s.vector * m, 40)
    for j1, j2 in ((1, "1/2"), (1, 1)):
        A, B = spin_matrices(j1), spin_matrices(j2)
        one, two = Matrix.identity(A[0].shape[0]), Matrix.identity(B[0].shape[0])
        J = [kron(a, two) + kron(one, b) for a, b in zip(A, B)]
        square = J[0] @ J[0] + J[1] @ J[1] + J[2] @ J[2]
        s = coupled_state(j1, j2, "3/2" if j2 == "1/2" else 1, "1/2" if j2 == "1/2" else 0)
        j = Num("1.5") if j2 == "1/2" else Num(1)
        close(square @ s.vector, s.vector * (j * (j + 1)), 40)
    raises(ValueError, coupled_state, 1, 1, 3, 0)
    raises(ValueError, spin_state, 1, "1/2")
    s = coherent_state(Num(1, 1))
    close([p / q for p, q in zip(s.probabilities()[1:6], s.probabilities())], [Num(2) / n for n in range(1, 6)], 25)
    raises(ValueError, coherent_state, 5, 10)


# ----- wave functions -----

def test_waves_on_a_line():
    psi = WaveFunction(lambda x: x * exp(-x**2 / 2 + 2 * I * x))
    close([psi.mean_position(), psi.mean(lambda x: x**2), psi.mean_momentum(), psi.momentum_spread()**2], [0, 1.5, 2, 1.5], 12)
    close(psi.kinetic_energy(mass=2, hbar=3), Num(9) / 4 * (4 + Num("1.5")), 12)
    close(psi.current(1, mass=2), psi.density(1), 20)
    phi = psi.momentum_wave()
    close([phi.mean_position(), phi.position_spread()**2], [2, 1.5], 11)
    cusp = WaveFunction(lambda x: exp(-abs(x)), breaks=[0])
    close(cusp.mean(lambda x: x**2), 0.5, 13)
    close(cusp.probability((-1, 1)), 1 - exp(-2), 13)
    close(cusp.momentum_wave()(2), sqrt(2 / pi()) / 5, 11)
    far = WaveFunction(lambda x: exp(-9 * (x - 50)**2), at=50, width="0.2")
    close(far.mean_position(), 50, 12)
    raises(ArithmeticError, WaveFunction, lambda x: 1)
    raises(ValueError, WaveFunction, lambda x: 0, on=(0, 1))


def test_more_dimensions():
    # The same wave as a product, as one function, and in polar coordinates
    one = WaveFunction([lambda x: x * exp(-x * x), lambda y: exp(-y * y)])
    two = WaveFunction(lambda x, y: x * exp(-x * x - y * y))
    three = WaveFunction(lambda r, a: r * cos(a) * exp(-r * r), coordinates="polar")
    for psi in (one, two):
        close(psi(0.3, 0.4), three(0.5, atan(Num(4) / 3)), 11)
        close(psi.mean(lambda x, y: x * x + 2 * y * y), 1.25, 11)
        close(psi.mean_momentum(1), 0, 11)
        close(psi.probability((0, inf), (0, inf)), 0.25, 10)
    close(one.kinetic_energy(), three.kinetic_energy(), 10)
    close(one.overlap(two), 1, 11)
    close(one.energy(lambda x, y: 2 * (x * x + y * y)), 4, 11)
    close(three.energy(lambda r: 2 * r * r), 4, 10)
    if not PYTHON:
        close(WaveFunction(lambda x, y, z: exp(-(x * x + y * y + z * z + x * y) / 2)).mean(lambda x, y, z: x * y), -Num(1) / 3, 8)
    raises(ValueError, WaveFunction, lambda x, y: x, coordinates="spherical")


def test_motion():
    spring = QuantumOscillator(1)
    start = spring.coherent_state(2, momenta=[1])
    moved, right = start.evolve("1.3", lambda x: x * x / 2), spring.coherent_state(2, momenta=[1], time="1.3")
    close([moved(x) for x in (-1, 0, 1)], [right(x) for x in (-1, 0, 1)], 10)
    close(moved.mean_momentum(), cos(Num("1.3")) - 2 * sin(Num("1.3")), 10)
    free = WaveFunction.packet(at=1, width=2, momentum=-1).evolve(4, mass=2)
    close([free.mean_position(), free.position_spread()**2], [-1, 4.25], 10)
    t, x = Num(4), Num("0.6")                                  # with the propagator
    begin = WaveFunction.packet(at=1, width=2, momentum=-1)
    from ashmath import integral
    close(free(x), integral(-20, 22, lambda y: free_propagator(x, y, t, mass=2) * begin(y), precision=14), 10)
    wall = WaveFunction.packet(at=-8, width=2, momentum=2).evolve(8, lambda x: 2 * exp(-x * x))
    through = wall.probability((0, inf))
    assert 0.3 < through < 0.7
    close(wall.probability((-inf, 0)) + through, 1, 9)
    close(wall.energy(lambda x: 2 * exp(-x * x)), 2 + Num(1) / 32 + WaveFunction.packet(at=-8, width=2).mean(lambda x: 2 * exp(-x * x)), 8)


# ----- known systems -----

def test_boxes_and_springs():
    box = QuantumBox(1, 2, mass=2, hbar=3)
    close(box.state(2, 3).kinetic_energy(mass=2, hbar=3), box.energy(2, 3), 12)
    close(box.state(2, 3).overlap(box.state(1, 3)), 0, 12)
    close(QuantumBox(1, 1, 1).ground_energy(10), pi()**2 / 2 * (2 * 3 + 6 * 6 + 2 * 9), 40)
    spring = QuantumOscillator(1, 2)
    for n in ((0, 0), (3, 1)):
        close(spring.state(*n).energy(spring.potential), spring.energy(*n), 11)
    close(QuantumOscillator(1).state(4).overlap(QuantumOscillator(1).state(2), lambda x: x * x), sqrt(3), 12)
    assert [len(s) for _, s in QuantumOscillator(1, 1, 1, 1).levels(3)] == [1, 4, 10]
    # The propagator as a sum over states, in imaginary time
    one, x, y = QuantumOscillator("1.5"), Num("0.3"), Num("-0.4")
    total = sum(exp(-4 * one.energy(n)) * one.state(n)(x) * one.state(n)(y) for n in range(16))
    close(one.propagator(x, y, -4 * I), total, 35)
    # Two steps in real time, after half of a period and more
    t = Num("2.7")
    start, end = one.coherent_state(1), one.coherent_state(1, time=t)
    from ashmath import integral
    close(integral(-8, 10, lambda z: one.propagator(x, z, t) * start(z), precision=14), end(x), 11)


def test_hydrogen():
    atom = HydrogenAtom()
    for n, l, m in ((1, 0, 0), (2, 1, -1), (3, 2, 1), (4, 1, 0)):
        psi = atom.state(n, l, m)
        close(psi.energy(lambda r: -1 / r), atom.energy(n), 11)
        close(psi.mean(lambda r: r, 0), Num(3 * n * n - l * (l + 1)) / 2, 11)
        close(atom.mean_power(n, l, -2), 1 / (Num(n)**3 * (l + Num(1) / 2)), 12)
        close(psi(2, 1, 0.5), atom.radial(n, l)(2) * spherharm(l, m, 1, 0.5), 40)
    close(atom.state(3, 2, 1).overlap(atom.state(3, 2, 1)), 1, 12)
    close(atom.state(3, 1, 0).overlap(atom.state(2, 1, 0)), 0, 12)
    close(HydrogenAtom(2).energy(1), -2, 40)
    place = [lambda r, t, a: r * sin(t) * cos(a), lambda r, t, a: r * sin(t) * sin(a), lambda r, t, a: r * cos(t)]
    pairs = [((2, 1, 1), (1, 0, 0)), ((3, 2, -1), (2, 1, 0))] if PYTHON else [
        ((2, 1, 1), (1, 0, 0)), ((1, 0, 0), (2, 1, -1)), ((3, 2, -1), (2, 1, 0)), ((3, 2, 1), (2, 1, 1)), ((2, 1, 0), (3, 2, 1))]
    for a, b in pairs:
        found = atom.dipole(a, b)
        for k, pieces in enumerate(([lambda r: r, sin, cos], [lambda r: r, sin, sin], [lambda r: r, cos, None])):
            close(found[k], atom.state(*a).overlap(atom.state(*b), pieces), 11)
    close(atom.state(2, 1, 0).overlap(atom.state(1), place[2]), atom.dipole((2, 1, 0), (1, 0, 0))[2], 7)
    # NIST, without the motion of the nucleus and the spin: 6.2649e8, 1.6725e8 and 6.4651e7 (here the nucleus can't move)
    for start, end, rate in (((2, 1), (1, 0), 6.2649e8), ((3, 1), (1, 0), 1.6725e8), ((3, 2), (2, 1), 6.4651e7)):
        assert abs(atom.decay_rate(start, end).value / rate - 1) < 1e-3
    assert HydrogenAtom().degeneracy(4) == 16 and HydrogenAtom(dimension=4).degeneracy(2) == 5
    flat = HydrogenAtom(dimension=2)
    close(flat.state(2, 1, -1).energy(lambda r: -1 / r), flat.energy(2), 11)
    real = atom.state(2, 1, 1, real=True)
    close(real(1, pi() / 2, 0), real(1, pi() / 2, pi()) * -1, 30)
    spots = atom.state(1).sample(2000, seed=1)
    assert abs(sum(sqrt(x * x + y * y + z * z) for x, y, z in spots) / 2000 - 1.5) < 0.08
    raises(ValueError, atom.state, 1, 1)
    raises(ValueError, atom.state, 2, 1, 2)


# ----- potentials -----

def test_radial_levels():
    close(RadialPotential(lambda r: -1 / r).levels(1, 2), [-Num(1) / 8, -Num(1) / 18], 12)
    close(RadialPotential(lambda r: r).levels(0, 1)[0], -find_root(airyai, -2.3) / Num(2)**(Num(1) / 3), 11)
    well = RadialPotential(lambda r: -5 if r < 1 else 0, breaks=[1])

    def outside(E):                                            # the condition of books for l = 0
        q, k = sqrt(2 * (E + 5)), sqrt(-2 * E)
        return q * cos(q) + k * sin(q)
    close(well.levels(0), [find_root(outside, (-4, -1))], 11)
    q, k = sqrt(Num(12)), sqrt(Num(2))
    close(well.phase_shift(0, 1), atan(k / q * tan(q)) - k, 12)
    close(well.scattering_length(), 1 - tan(sqrt(Num(10))) / sqrt(Num(10)), 11)
    close(RadialPotential(lambda r: -1, core=0, breaks=[]).potential(3), -1)
    raises(ValueError, RadialPotential(lambda r: -1 / r).phase_shift, 0, 1)
    if PYTHON:
        return
    close(RadialPotential(lambda r: -1 / r, 5).levels(0, 2), [HydrogenAtom(dimension=5).energy(n) for n in (1, 2)], 12)
    close(RadialPotential(lambda r: -2 / r, 2, mass=3, hbar=2).levels(1, 1), [-Num(3) * 4 / (2 * 4 * Num("1.5")**2)], 12)
    R, S = RadialPotential(lambda r: -1 / r).radial(1, 1), HydrogenAtom().radial(3, 1)
    close([R(x) for x in (1, 4)], [S(x) for x in (1, 4)], 11)


def test_scattering():
    push = RadialPotential(lambda r: Num("0.01") * exp(-r * r))             # weak, so Born is right to the first order
    wave = push.scattering(2)
    for angle in (Num("0.3"), Num(2)):
        close(wave.amplitude(angle).real / push.born_amplitude(2, angle), 1, 2)
    strong = RadialPotential(lambda r: -3 * exp(-r * r)).scattering("0.8")
    from ashmath import integral
    close(strong.cross_section(), 4 * pi() / strong.wave_number * strong.amplitude(0).imag, 12)          # the optical theorem
    close(strong.cross_section(), integral(0, pi(), lambda t: 2 * pi() * sin(t) * strong.cross_section(t), precision=14), 12)
    close(abs(strong.s_matrix(1)), 1, 40)
    ball = RadialPotential(0, core=2)
    close(tan(ball.phase_shift(1, 0.5)), (sin(2) - 2 * cos(2)) / (-cos(2) - 2 * sin(2)), 12)            # j_1(2)/y_1(2)
    # In the plane, with an independent way: a well that turns to a wall in 2 dimensions has J_0/Y_0
    from ashmath import besselj, bessely
    close(tan(RadialPotential(0, 2, core=1).phase_shift(0, 0.5)), besselj(0, 1) / bessely(0, 1), 12)
    assert ScatteredWave(1, [0]).cross_section() == 0


def test_any_potential():
    close(energy_levels(lambda x: x**4, count=3, mass=0.5), SchrodingerOperator(lambda x: x**4).eigenvalues(3), 7)
    w = [1, sqrt(3)]                                           # two springs that are coupled
    right = sorted((a + Num("0.5")) * w[0] + (b + Num("0.5")) * w[1] for a in range(4) for b in range(4))[:4]
    close(energy_levels(lambda x, y: (x * x + y * y) / 2 + (x - y)**2 / 2, count=4), right, 7)
    if not PYTHON:
        close(energy_levels(lambda x, y, z: x * x / 2 + 2 * y * y + z * z / 2, count=3), [2, 3, 3], 7)


def test_barriers():
    rng = Random(4)
    for _ in range(4):
        edges = sorted(rng.uniform(-3, 3) for _ in range(4))
        P = PiecewisePotential(edges, [0, rng.uniform(-3, 5), rng.uniform(-3, 5), rng.uniform(-3, 5), 1], {0.1: rng.uniform(-2, 2)}, mass=2)
        for E in (1.5, 4):
            close(P.transmission(E) + P.reflection(E), 1, 40)
            psi, x, h = P.wave(E), Num(edges[1]), Num("1e-20")
            close(psi(x - h), psi(x + h), 15)
    g, k = Num(2), Num("0.7")
    close(PiecewisePotential([], [0], {1: g}).transmission(k * k / 2), 1 / (1 + (g / k)**2), 45)
    well = PiecewisePotential([-1, 1], [5, 0, 5])
    found = well.bound_states()
    assert len(found) == 3                                      # floor(2*sqrt(10)/pi) + 1 = 3
    for n, E in enumerate(found):
        q, s = sqrt(2 * E), sqrt(2 * (5 - E))
        close(q * sin(q) - s * cos(q) if n % 2 == 0 else q * cos(q) + s * sin(q), 0, 35)
    a, b = well.state(0), well.state(2)
    close([a.overlap(b), a.overlap(a)], [0, 1], 12)
    close(b.energy(lambda x: well(x)), found[2], 11)
    close(transmission(lambda x: 2 if 0 < x < 1 else 0, 1, (-1, 2), breaks=[0, 1]), 1 / (1 + sinh(sqrt(2))**2), 12)
    barrier = (lambda x: 3 * exp(-x * x), 1, (-7, 7))
    exact, about = transmission(*barrier), tunneling_probability(*barrier)
    assert 0.5 < exact / about < 2
    thin = PiecewisePotential([-1, 1], [0, 0, 0], {-1: -1, 1: -1}).bound_states()
    close([sqrt(-2 * E) for E in thin], [find_root(lambda k: k - 1 - exp(-2 * k), (0.5, 2)), find_root(lambda k: k - 1 + exp(-2 * k), (0.5, 2))], 40)
    assert PiecewisePotential([0], [0, 3]).bound_states() == []


# ----- changes of the energy -----

def test_perturbation():
    rng = Random(6)
    U = evolution_operator(hermitian(rng, 5), 1)
    H = U @ Matrix.diagonal([0, 0, 0, 2, 3]) @ U.H              # three equal levels, and V splits only one of them off
    V = U @ Matrix([[1, 0, 0, 1, 2], [0, 1, 0, 1, 0], [0, 0, 4, 1, 1], [1, 1, 1, 0, 0], [2, 0, 1, 0, 1]]) @ U.H
    H, V = (H + H.H) / 2, (V + V.H) / 2
    from ashmath import eigenvalues
    t = Num("1e-5")
    exact = sorted((v.real for v in eigenvalues(H + V * t)))
    found = perturbed_levels(H, V)
    close(sorted(x(t) for x in found), exact, 12)
    assert all(abs(a - b) > Num("1e-30") for a, b in zip(sorted(x(t) for x in found), exact))
    for x in found:
        close(x.state.mean(H), x.energy, 35)
        close(x.state.mean(V), x.first, 35)
    spring = QuantumOscillator(1)
    states = [spring.state(n) for n in range(8)]
    levels = perturbed_levels(Matrix.diagonal([spring.energy(n) for n in range(8)]), matrix_elements(states, lambda x: x**4))
    close([levels[0].first, levels[0].second], [0.75, -Num(21) / 8], 10)                                  # known numbers of x^4


def test_variational():
    exact = SchrodingerOperator(lambda x: x**4 / 2, kinetic=0.5).eigenvalues(1)[0]
    best = variational_energy(lambda a: lambda x: exp(-a * x * x), lambda x: x**4 / 2, 1)
    close(best.parameters, (Num(3) / 8)**(Num(1) / 3), 8)                   # the energy is a/2 + 3/(32*a^2)
    assert exact < best.energy < exact * Num("1.03")
    if PYTHON:
        return
    two = variational_energy(lambda a, b: lambda x: (1 + b * x * x) * exp(-a * x * x), lambda x: x**4 / 2, [1, 0.1])
    assert exact < two.energy < best.energy and two.energy < exact * Num("1.002")


def test_transitions():
    H, V = Matrix.diagonal([0, 1, 3]), Matrix([[0, 1, 2], [1, 0, 1], [2, 1, 0]]) * Num("1e-4")
    push = lambda t: V * sin(2 * t)                                                                       # noqa: E731
    exact = QuantumState([1, 0, 0]).evolve(lambda t: H + push(t), 3).probabilities()
    for end in (1, 2):
        close(abs(transition_amplitude(H, push, 0, end, 3))**2 / exact[end], 1, 2)
    # Long after, the rate into many levels is that of the golden rule
    count, step, v, t = 801, Num("0.01"), Num("0.001"), Num(20)
    total = sum((2 * v * sin(w * t / 2) / w)**2 if w else (v * t)**2 for w in (step * (k - count // 2) for k in range(count)))
    close(total / t / golden_rule(v, 1 / step), 1, 1)


# ----- several particles -----

def test_identical():
    rng = Random(7)
    h, W = hermitian(rng, 3), hermitian(rng, 9)
    swap = Matrix([[int(i // 3 == j % 3 and i % 3 == j // 3) for j in range(9)] for i in range(9)])
    W = (W + swap @ W @ swap) / 2                               # the same for both particles
    one = Matrix.identity(3)
    full = kron(h, one) + kron(one, h) + W
    for kind, sign in (("fermions", -1), ("bosons", 1)):
        far = Num(1000)                                         # moves the other kind away
        P = (Matrix.identity(9) + swap * sign) / 2
        levels = sorted(v for v, _ in _hermitian_eigen(P @ full @ P + (Matrix.identity(9) - P) * far) if abs(v - far) > 100)
        close(IdenticalParticles(h, 2, kind, W).energies(), levels, 20)
    gas = IdenticalParticles([0, 1, 2, 3, 5], 3)
    close(gas.energies(3), [3, 4, 5])
    close(IdenticalParticles(h, 3, "bosons").energies()[0], 3 * _hermitian_eigen(h)[-1][0], 30)
    close(sum(IdenticalParticles(h, 2, "bosons", W).occupations()), 2, 30)
    raises(ValueError, IdenticalParticles, [0, 1], 3)
    a, b, c = (state(rng, 3) for _ in range(3))
    total = symmetrized_state([a, b, c])
    close(abs(total.overlap(symmetrized_state([QuantumState([int(i == k) for i in range(3)]) for k in range(3)]))), 1, 30)
    raises(ValueError, symmetrized_state, [a, b, a])


def test_many_waves():
    box = QuantumBox(1)
    f = [box.state(n) for n in (1, 2, 3)]
    psi = many_particle_wave(f)
    x = [Num("0.2"), Num("0.5"), Num("0.9")]
    close(psi(*x), _det([[g(c) for c in x] for g in f]) / sqrt(6), 40)
    close(psi(x[1], x[0], x[2]), -psi(*x), 40)
    bosons = many_particle_wave([f[0], f[0], f[1]], "bosons")
    close(bosons(*x), bosons(x[2], x[0], x[1]), 40)
    close(many_particle_wave([f[0]] * 3, "bosons")(*x), f[0](x[0]) * f[0](x[1]) * f[0](x[2]), 40)
    pair = WaveFunction(lambda a, b: many_particle_wave([f[0], f[0]], "bosons")(a, b), on=(0, 1))
    close(pair(0.2, 0.5), f[0](0.2) * f[0](0.5), 11)


def _det(A):
    from ashmath import det
    return det(Matrix(A))


# ----- fields, phases and paths -----

def test_pauli():
    # For g = 2 the energy is (sigma.(p - q*A))^2/(2*m), for any field
    field = lambda x, y, z: (y * z, x * x + z, x * y * y)                                                  # noqa: E731
    up, down = (lambda x, y, z: exp(-x * x - y * y - z * z + I * x) * (1 + y)), (lambda x, y, z: exp(-x * x - y * y) * (z + I * x))
    q, m = Num(-2), Num(3)

    def turned(f, g):
        def p(h, k):
            return lambda x, y, z, d=partial(h, k): -I * d(x, y, z) - q * field(x, y, z)[k] * h(x, y, z)
        fx, fy, fz, gx, gy, gz = p(f, 0), p(f, 1), p(f, 2), p(g, 0), p(g, 1), p(g, 2)
        return (lambda x, y, z: fz(x, y, z) + gx(x, y, z) - I * gy(x, y, z)), (lambda x, y, z: fx(x, y, z) + I * fy(x, y, z) - gz(x, y, z))

    def plain(f):
        return lambda x, y, z: f(x, y, z)
    one = turned(up, down)
    H = PauliHamiltonian(lambda x, y, z: x * z, field, mass=m, charge=q)
    images, place = H(up, down), (Num("0.3"), Num("-0.5"), Num("0.7"))
    h = Num("1e-12")

    def again(f, g):                                            # turned, with slopes by small steps
        def p(u, k):
            a, b = list(place), list(place)
            a[k] += h
            b[k] -= h
            return -I * (u(*a) - u(*b)) / (2 * h) - q * field(*place)[k] * u(*place)
        return p(f, 2) + p(g, 0) - I * p(g, 1), p(f, 0) + I * p(f, 1) - p(g, 2)
    two = again(*map(plain, one))
    for image, f, g in zip(images, two, (up, down)):
        close(image(*place), f / (2 * m) + place[0] * place[2] * g(*place), 20)
    close(H.magnetic_field(*place), [2 * place[0] * place[1] - 1, place[1] - place[1]**2, 2 * place[0] - place[2]], 40)
    # Landau's levels: z^l*exp(-B*|z|^2/4) in the lowest one, and one in the next
    H = PauliHamiltonian.uniform((0, 0, 2), g=Num("2.1"))
    zero = lambda x, y, z: 0                                                                               # noqa: E731
    low = lambda x, y, z: (x - I * y)**2 * exp(-(x * x + y * y) / 2 + 3 * I * z)                            # noqa: E731
    high = lambda x, y, z: (x + I * y) * exp(-(x * x + y * y) / 2)                                         # noqa: E731
    found = {H.eigenvalue_of(zero, f) for f in (low, lambda x, y, z: low(x, -y, z), high, lambda x, y, z: high(x, -y, z))}
    assert landau_level(1, 2, "-1/2", g=Num("2.1")) in found
    assert H.eigenvalue_of(zero, lambda x, y, z: exp(-x * x)) is None


def test_berry():
    J = spin_matrices(1)
    H = lambda a, b, c: J[0] * a + J[1] * b + J[2] * c                                                      # noqa: E731
    tilt = Num("0.8")
    loop = lambda t: (sin(tilt) * cos(2 * pi() * t), sin(tilt) * sin(2 * pi() * t), cos(tilt))              # noqa: E731
    area = 2 * pi() * (1 - cos(tilt))
    close([berry_phase(H, loop, k) for k in range(3)], [area, 0, -area], 10)
    rng = Random(8)
    A, B, C = (hermitian(rng, 3) for _ in range(3))
    G = lambda a, b: A + B * a + C * b                                                                     # noqa: E731
    place, r = (Num("0.2"), Num("0.1")), Num("0.001")
    around = berry_phase(G, lambda t: (place[0] + r * cos(2 * pi() * t), place[1] + r * sin(2 * pi() * t)), 1)
    close(around / (pi() * r * r), berry_curvature(G, place, 1), 4)
    raises(ValueError, berry_phase, H, lambda t: (t, 0, 1))
    raises(ValueError, berry_curvature, H, (0, 0, 0))


def test_paths():
    spring = PathIntegral(lambda x: 2 * x * x, mass=1, hbar=1)
    close(spring.kernel("0.4", "-0.3", 1), QuantumOscillator(2).propagator("0.4", "-0.3", -I), 8)
    close(spring.partition_function(1), 1 / (2 * sinh(1)), 8)
    close(spring.mean(lambda x: x * x, 1), 1 / (4 * tanh(1)), 8)
    quartic = SchrodingerOperator(lambda x: x**4, kinetic=0.5)
    paths = PathIntegral(lambda x: x**4)
    close(paths.ground_energy(), quartic.eigenvalues(1)[0], 7)
    if not PYTHON:
        close(paths.partition_function(3), sum(exp(-3 * E) for E in quartic.eigenvalues(6)), 8)
    found = spring.sample(1, count=150, slices=16, seed=2)
    places = [x for path in found for x in path[:-1]]
    assert abs(sum(x * x for x in places) / len(places) - 1 / (4 * tanh(1))) < 0.05
    raises(ValueError, PathIntegral(lambda x: 0).ground_energy)


# ----- waves of many coordinates that don't separate -----

def springs(*x):
    """Springs to the middle and from each coordinate to the next one."""
    return sum(c ** 2 for c in x) / 2 + sum((a - b) ** 2 for a, b in zip(x, x[1:])) / 2


def test_joint_waves():
    """exp(-x.Ax/2) for a matrix A: its density is normal with the covariance A ** -1/2."""
    A = Matrix([[3, 0, -2, 0], [0, 3, 0, -2], [-2, 0, 3, 0], [0, -2, 0, 3]])
    psi = WaveFunction(lambda a, b, c, d: exp(-(a * a + b * b + c * c + d * d) / 2 - (a - c) ** 2 - (b - d) ** 2))
    spread = A ** -1 / 2
    close(psi.mean(lambda a, b, c, d: a * c), spread[0, 2], 7)
    close(psi.probability((0, inf), None, None, None), Num(1) / 2, 7)
    close(psi.probability((0, inf), None, (0, inf), None), Num(1) / 4 + atan(spread[0, 2] / sqrt(spread[0, 0] * spread[2, 2] - spread[0, 2] ** 2)) / (2 * pi()), 4)
    close(psi.kinetic_energy(), Num(sum(A[k, k] for k in range(4))) / 4, 6)
    found = psi.sample(2000, seed=1)
    assert abs(sum(x[0] * x[2] for x in found) / 2000 - spread[0, 2]) < 0.03
    if PYTHON:
        return
    moving = WaveFunction(lambda a, b, c, d: exp(-(a * a + b * b + c * c + d * d) / 2 - a * b / 2 + 2 * I * a - I * c * d))
    close(moving.mean_momentum(0), 2, 6)
    for many, digits in ((6, 2), (9, 1)):                                     # more of them are done with points instead of a grid
        chain = WaveFunction(lambda *x: exp(-sum(c * c for c in x) / 2 - sum((a - b) ** 2 for a, b in zip(x, x[1:])) / 4), dimension=many)
        B = Matrix([[(4 if 0 < i < many - 1 else 3) / Num(2) if i == j else Num(-1) / 2 if abs(i - j) == 1 else 0 for j in range(many)] for i in range(many)])
        assert abs(chain.mean(lambda *x: x[0] ** 2) - (B ** -1)[0, 0] / 2) < Num(10) ** -digits / 2


def test_moving_together():
    """The mean place in coupled springs moves as if it were a ball, by Ehrenfest."""
    start = WaveFunction.packet(at=[1, 0], width=["0.7", "0.7"])
    psi = start.evolve(1, springs)
    close(psi.mean_position(0), (cos(1) + cos(sqrt(3))) / 2, 6)
    close(psi.mean_position(1), (cos(1) - cos(sqrt(3))) / 2, 6)
    close(psi.probability(None, None), 1, 7)
    close(psi.energy(springs), start.energy(springs), 5)
    close(abs(psi.evolve(-1, springs).overlap(start)), 1, 5)
    # A list with one potential for each coordinate keeps the product.
    alone = start.evolve(1, [lambda x: x * x / 2, None])
    close(alone.mean_position(0), cos(1), 7)
    if PYTHON:
        return
    for many, place in ((3, cos(1) / 3 + cos(sqrt(2)) / 2 + cos(2) / 6), (4, None)):
        psi = WaveFunction.packet(at=[1] + [0] * (many - 1), width=["0.7"] * many).evolve(1, springs)
        close(psi.probability(*[None] * many), 1, 4)
        if place is None:                                                       # the steps of a chain of 4: 1 + 4*sin(k*pi/8)^2
            modes = [(k, sqrt(1 + 4 * sin(k * pi() / 8) ** 2)) for k in range(4)]
            place = sum((Num(1) / 4 if k == 0 else cos(k * pi() / 8) ** 2 / 2) * cos(w) for k, w in modes)
        close(psi.mean_position(0), place, 4)


def test_methods():
    method_examples(QuantumState, QuantumBox, QuantumOscillator, HydrogenAtom, PiecewisePotential, IdenticalParticles, PauliHamiltonian,
                    ScatteredWave, PathIntegral)


def test_methods_of_waves():
    method_examples(WaveFunction, RadialPotential)


if __name__ == "__main__":
    run(globals())
