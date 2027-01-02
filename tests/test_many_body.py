"""Many particles against matrices that are built in another way, formulas, sum rules, and each way of solving against the others.

Run it with: python tests/test_many_body.py
"""

import random

from checks import close, CORE, method_examples, raises, run

from ashmath import (annihilator, bethe_bose_gas, bethe_spin_ring, BoseHubbardModel, commutator, cos, creator, exp, hubbard_chain_energy, hubbard_chain_gap, HubbardModel, I, IdenticalParticles, inf,
                     integral, inverse, besselj, jordan_wigner, LadderOperator, ln, ManyBodyGreenFunction, ManyBodySystem, matsubara_frequency, matsubara_sum, Matrix, mean_field, MeanFieldState, Num,
                     number_operator, pi, QuadraticSystem, sin, SpinModel, sqrt)
from ashmath.many_body import exact
from ashmath.solid_state_physics.zones import hermitian_values

c, n = annihilator, number_operator


def b(k):
    return annihilator(k, "bosons")


def kron(A, B):
    return [[x * y for x in r for y in s] for r in A for s in B]


def times(A, B):
    columns = list(zip(*B))
    return [[sum(x * y for x, y in zip(r, s)) for s in columns] for r in A]


def plus(A, B, f=1):
    return [[x + f * y for x, y in zip(r, s)] for r, s in zip(A, B)]


def dagger(A):
    return [[complex(x).conjugate() for x in col] for col in zip(*A)]


def unit(k):
    return [[complex(i == j) for j in range(k)] for i in range(k)]


def chain(parts):
    out = [[1]]
    for A in parts:
        out = kron(out, A)
    return out


def fermion_matrices(k):
    """Annihilators as matrices, with the usual factors in front."""
    z, a = [[1, 0], [0, -1]], [[0, 1], [0, 0]]
    return [chain([z] * i + [a] + [unit(2)] * (k - i - 1)) for i in range(k)]


def boson_matrix(size):
    return [[float(sqrt(j)) if j == i + 1 else 0.0 for j in range(size)] for i in range(size)]


def as_matrix(operator, mats):
    """A LadderOperator from the matrices of its annihilators, {label: matrix}."""
    size = len(next(iter(mats.values())))
    total = [[0j] * size for _ in range(size)]
    for x, left, right in operator.terms:
        M = unit(size)
        for m in left:
            M = times(M, dagger(mats[m]))
        for m in right:
            M = times(M, mats[m])
        total = plus(total, M, complex(x))
    return total


def same(A, B, tiny=1e-9):
    assert all(abs(x - y) < tiny for r, s in zip(A, B) for x, y in zip(r, s))


def random_hermitian(rng, k, pairs=3, real=False):
    """One random energy for k fermion states, with forces between two of them."""
    def number():
        return Num(rng.randint(-20, 20)) / 10 + (0 if real else I * rng.randint(-20, 20) / 10)
    H = sum(rng.randint(-20, 20) * n(i) / 10 for i in range(k))
    for i in range(k):
        for j in range(i):
            A = number() * c(i).H * c(j)
            H += A + A.H
    for _ in range(pairs):
        w, x, y, z = (rng.randrange(k) for _ in range(4))
        A = number() * c(w).H * c(x).H * c(y) * c(z)
        H += A + A.H
    return H


def test_algebra():
    """Products of operators are products of matrices."""
    rng = random.Random(1)
    mats = dict(enumerate(fermion_matrices(4)))
    for _ in range(25):
        ops = [rng.choice((c, creator))(rng.randrange(4)) for _ in range(6)]
        A = ops[0] * ops[1] + 2 * ops[2]
        B = ops[3] * ops[4] * ops[5] - I * ops[0]
        same(as_matrix(A * B, mats), times(as_matrix(A, mats), as_matrix(B, mats)))
        same(as_matrix(A.H, mats), dagger(as_matrix(A, mats)))
        assert (A * B).H == B.H * A.H
    # bosons: on few particles the matrix isn't cut off yet
    a = {0: boson_matrix(12)}
    A = b(0) ** 2 * b(0).H ** 3 * b(0) + b(0).H * b(0) ** 2
    right = plus(times(times(times(a[0], a[0]), times(dagger(a[0]), times(dagger(a[0]), dagger(a[0])))), a[0]), times(dagger(a[0]), times(a[0], a[0])))
    found = as_matrix(A, a)
    same([r[:6] for r in found[:6]], [r[:6] for r in right[:6]])
    assert commutator(b(0), b(0).H) == 1 and commutator(b(0), b(1).H) == 0 and commutator(b(0), c(0)) == 0
    assert c("x") * c((1, "y")) == -c((1, "y")) * c("x") and c(0) ** 2 == 0
    assert (n(0) + 1).vacuum_mean() == 1 and (c(0) * c(1)).conserves_particles() is False
    assert not (I * n(0)).is_hermitian() and (I * c(0) - I * c(0).H).is_hermitian()
    assert str(2 * creator((1, "up")) - 3 * b(2) + 1) == "1 - 3 b(2) + 2 c†(1, up)"
    raises(ValueError, c, 0, "anyons")
    raises(ValueError, lambda: c(0) ** -1)


def test_spins_from_fermions():
    """After the way of Jordan and Wigner, all energies stay the same."""
    rng = random.Random(2)
    for _ in range(3):
        H = random_hermitian(rng, 4) + (c(0) * c(2) + creator(2) * creator(0)) / 2
        close(SpinModel(4, jordan_wigner(H)).energies(), ManyBodySystem(H).energies(), 8)
    H = c(0) * c(3) * 2
    up, down = [[0, 1], [0, 0]], [[0, 0], [1, 0]]             # the state up is the first
    letters = {"z": [[0.5, 0], [0, -0.5]], "+": up, "-": down}
    total = [[0j] * 16 for _ in range(16)]
    for x, word, *where in jordan_wigner(H, [0, 1, 2, 3]):
        total = plus(total, chain([letters[word[where.index(k)]] if k in where else unit(2) for k in range(4)]), complex(x))
    # here the filled state comes first, so the factor has the other sign
    full = [chain([[[-1, 0], [0, 1]]] * k + [down] + [unit(2)] * (3 - k)) for k in range(4)]
    same(total, [[2 * x for x in r] for r in times(full[0], full[3])])
    raises(ValueError, jordan_wigner, b(0))
    raises(ValueError, jordan_wigner, c(0), [1])


def test_exact_energies():
    """All energies against full matrices, and against IdenticalParticles."""
    rng = random.Random(3)
    mats = dict(enumerate(fermion_matrices(4)))
    for real in (False, True):
        H = random_hermitian(rng, 4, real=real)
        system = ManyBodySystem(H)
        M = as_matrix(H, mats)
        close(system.energies(), hermitian_values(M), 8)
        # means at a temperature, from exp(-H/T) as a series
        T, step = Num(2), 64
        small, term = unit(16), unit(16)
        for k in range(1, 12):
            term = [[x / k for x in r] for r in times(term, [[-x / (float(T) * step) for x in r] for r in M])]
            small = plus(small, term)
        rho = small
        for _ in range(6):
            rho = times(rho, rho)
        Z = sum(rho[k][k] for k in range(16))
        A = c(0).H * c(2) + n(1) * n(3) + c(0).H * c(1).H * c(2) * c(3)
        found = times(as_matrix(A, mats), rho)
        close(system.mean(A, T), Num(sum(found[k][k] for k in range(16)) / Z), 8)
    # two particles with a matrix for each pair
    h = Matrix([[0, 1, 0], [1, 1, 2], [0, 2, 3]])
    w = [[Num(0)] * 9 for _ in range(9)]
    for i in range(3):
        for k in range(3):
            w[3 * i + k][3 * i + k] = Num(abs(i - k) + 1)
    w[1 * 3 + 0][0 * 3 + 1] = w[0 * 3 + 1][1 * 3 + 0] = Num("0.7")
    for kind, op in (("fermions", c), ("bosons", b)):
        H = sum(h[i, k] * op(i).H * op(k) for i in range(3) for k in range(3))
        H += sum(w[3 * i + k][3 * j + l] / 2 * op(i).H * op(k).H * op(l) * op(j) for i in range(3) for k in range(3) for j in range(3) for l in range(3))
        for count in (2, 3):
            if kind == "bosons" or count < 3:
                close(ManyBodySystem(H, particles=count).energies(), IdenticalParticles(h, count, kind, Matrix(w)).energies(), 8)
    # light and an atom: pairs of levels with a formula
    g = Num("0.2")
    H = b("light").H * b("light") + n("atom") + g * (b("light").H * c("atom") + c("atom").H * b("light"))
    right = sorted([Num(0)] + [k + s * g * sqrt(k) for k in range(1, 20) for s in (-1, 1)])[:7]
    close(ManyBodySystem(H, most=25).energies(7), right, 8)
    assert ManyBodySystem(H, most=3).size == 8
    raises(ValueError, ManyBodySystem, H)
    raises(ValueError, ManyBodySystem, c(0))
    raises(ValueError, ManyBodySystem, c(0) + c(0).H, 1)
    raises(ValueError, ManyBodySystem, n(0), 2)
    raises(ValueError, ManyBodySystem(n(0) + n(1), largest=3).energies)
    raises(ValueError, ManyBodySystem(n(0)).mean, n(1))


def test_large_blocks():
    """The method of Lanczos gives the same as all eigenvalues."""
    def both(make):
        whole, old = make(), exact.DENSE
        result = [f(whole) for f in checks]
        exact.DENSE = 3
        try:
            few = make()
            for f, right in zip(checks, result):
                close(f(few), right, 8)
        finally:
            exact.DENSE = old
    checks = [lambda s: s.energies(6), lambda s: Num(s.degeneracy), lambda s: s.energy_gap(), lambda s: s.mean(n((0, "up")) * n((1, "down"))), lambda s: s.green_function((0, "up"))(1 + I / 2),
              lambda s: s.green_function([(0, "up"), (1, "up")], steps=300)(I)]
    both(lambda: HubbardModel(4, 1, 3, up=2, down=2))
    both(lambda: HubbardModel(4, 1, 3, up=2, down=1, periodic=False))
    flux = -sum((1 + I / 2) * c((i, s)).H * c(((i + 1) % 4, s)) + (1 - I / 2) * c(((i + 1) % 4, s)).H * c((i, s)) for i in range(4) for s in ("up", "down"))
    flux += 3 * sum(n((i, "up")) * n((i, "down")) for i in range(4))
    both(lambda: ManyBodySystem(flux, particles=4))
    checks = [lambda s: s.energies(5), lambda s: Num(s.degeneracy), lambda s: s.correlation(0, 2, "all")]
    both(lambda: SpinModel.heisenberg(5))
    both(lambda: SpinModel.heisenberg(6, coupling=-1))


def test_spin_models():
    """Against products of matrices, and states that are known."""
    for spin in ("1/2", 1):
        s = Num(1) / 2 if spin == "1/2" else Num(1)
        d = int(2 * s) + 1
        m = [float(s) - k for k in range(d)]
        up = [[float(sqrt(s * (s + 1) - Num(m[j]) * (Num(m[j]) + 1))) if i == j - 1 else 0.0 for j in range(d)] for i in range(d)]
        S = {"z": [[m[i] * (i == j) for j in range(d)] for i in range(d)], "x": [[x / 2 for x in r] for r in plus(up, dagger(up))], "y": [[x / 2j for x in r] for r in plus(up, dagger(up), -1)]}
        terms = [(1, "xx", 0, 1), (2, "yy", 1, 2), ("0.5", "zz", 0, 2), ("0.3", "x", 1), ("-0.4", "y", 0), ("0.7", "xyz", 0, 1, 2), ("0.2", "zz", 1, 1)]
        total = [[0j] * d ** 3 for _ in range(d ** 3)]
        for x, word, *where in terms:
            parts = [unit(d)] * 3
            for a, i in zip(word, where):
                parts[i] = times(parts[i], S[a])
            total = plus(total, chain(parts), float(Num(x)))
        close(SpinModel(3, terms, spin).energies(), hermitian_values(total), 8)
    for sites in (4, 6):
        ring = SpinModel.heisenberg(sites)
        close(ring.ground_energy, bethe_spin_ring(sites).energy, 9)
    # a ferromagnet has sites + 1 lowest states, and one of spins 1 has 2*sites + 1
    assert SpinModel.heisenberg(6, -1).degeneracy == 7 and SpinModel.heisenberg(3, -1, spin=1).degeneracy == 7
    close(SpinModel.heisenberg(6, -1).ground_energy, "-1.5", 9)
    # Majumdar and Ghosh: pairs next to each other
    terms = [(x, a * 2, i, (i + k) % 6) for i in range(6) for k, x in ((1, 1), (2, "0.5")) for a in "xyz"]
    pairs = SpinModel(6, terms)
    close(pairs.ground_energy, Num(-9) / 4, 9)
    assert pairs.degeneracy == 2
    # the chain in a field across has free fermions. J/4 for spins of size 1/2
    J, h, L = Num(1), Num("0.3"), 8
    k = [pi() * (2 * j + 1) / L for j in range(L)]
    right = -sum(sqrt((J / 4) ** 2 + (h / 2) ** 2 + J * h / 4 * cos(x)) for x in k)
    close(SpinModel.ising(L, J, h).ground_energy, right, 9)
    close(SpinModel.heisenberg(4, magnetization=1).energies(1), [-1], 9)
    close(SpinModel.heisenberg(4, field=3).magnetic_moment(), 2, 9)
    raises(ValueError, SpinModel, 2, [(1, "+-", 0, 1)])
    raises(ValueError, SpinModel, 2, [(1, "x", 0)], "1/2", 0)
    raises(ValueError, SpinModel, 2, [(1, "xx", 0, 5)])
    raises(ValueError, SpinModel, 2, [(1, "zz", 0, 1)], "0.7")


def test_temperatures():
    """Slopes of the free energy, and the susceptibility from a small field."""
    ring = SpinModel.heisenberg(4, field="0.3")
    T, d = Num("0.7"), Num("0.001")
    close(ring.entropy(T), -(ring.free_energy(T + d) - ring.free_energy(T - d)) / (2 * d), 5)
    close(ring.heat_capacity(T), (ring.energy(T + d) - ring.energy(T - d)) / (2 * d), 5)
    close(ring.free_energy(T), ring.energy(T) - T * ring.entropy(T), 8)
    close(ring.entropy(10 ** 6), ln(16), 6)
    for letter in "zx":
        def moment(extra):
            terms = SpinModel.heisenberg(4, anisotropy="0.5", field="0.3").terms
            return SpinModel(4, terms + [(-extra, letter, i) for i in range(4)]).magnetic_moment(T, letter)
        close(SpinModel.heisenberg(4, anisotropy="0.5", field="0.3").susceptibility(T, letter), (moment(d) - moment(-d)) / (2 * d), 5)
    close(SpinModel(2, [(0, "")], "3/2").susceptibility(3), 2 * Num("3.75") / 9, 9)
    atom = ManyBodySystem(n(0) * 2)
    close(atom.occupations(1)[0], 1 / (exp(2) + 1), 9)
    close(atom.entropy(1), ln(1 + exp(-2)) + 2 / (exp(2) + 1), 9)
    raises(ValueError, atom.free_energy, 0)
    raises(ValueError, atom.mean, n(0), -1)


def test_hubbard():
    """Two places have formulas, and without forces it's a sum over waves."""
    for U in (1, 4, 9):
        pair = HubbardModel(2, 1, U, up=1, down=1)
        root = sqrt(Num(U) ** 2 + 16)
        close(pair.ground_energy, (U - root) / 2, 9)
        close(pair.double_occupancy(), (1 - U / root) / 4, 9)
        close(pair.charge_gap(), U - 2 - (U - root), 8)
    free = HubbardModel(6, 1, 0, up=3, down=3)
    close(free.ground_energy, -8, 9)
    close(free.double_occupancy(), "0.25", 9)
    close(free.spin_correlation(0, 0), "0.375", 9)
    # strong forces leave a magnet: 4*t^2/U*(S.S - 1/4)
    strong = HubbardModel(4, 1, 400, up=2, down=2)
    close(strong.ground_energy * 100, bethe_spin_ring(4).energy - 1, 3)
    # holes and particles are the same on a ring with an even number of places
    half = HubbardModel(2, 1, 5, chemical_potential="2.5")
    close(sum(half.occupations("0.6").values()), 2, 9)
    close(HubbardModel(4, 1, 4, up=3, down=3).ground_energy, HubbardModel(4, 1, 4, up=1, down=1).ground_energy + 8, 8)
    close(sum(half.density_correlation(0, k) for k in range(2)), 0, 8)
    assert {frozenset(x) for x in HubbardModel((2, 3)).bonds} == {frozenset(x) for x in ((0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5))}
    bosons = BoseHubbardModel(2, 1, 4, particles=2)
    close(bosons.energies(), [2 - 2 * sqrt(2), 4, 2 + 2 * sqrt(2)], 9)
    close(BoseHubbardModel(4, 1, 0, particles=3).ground_energy, -6, 9)
    close(BoseHubbardModel(4, 1, 0, particles=3).condensate_fraction(), 1, 9)
    assert BoseHubbardModel(3, particles=4).size == 15 and BoseHubbardModel(3, most=2).size == 27
    raises(ValueError, HubbardModel, 4, up=1)
    raises(ValueError, HubbardModel, 2, up=3, down=0)
    raises(ValueError, BoseHubbardModel, 2)


def test_green_functions():
    """Weights, moments, equations of motion, and the number of particles from sums over frequencies."""
    model = HubbardModel(3, 1, 4, chemical_potential=1, periodic=False)
    T = Num("0.8")
    for temperature in (0, T):
        G = model.green_function(temperature=temperature)
        close(G.weight, Matrix.identity(6), 7)
        # the first moment is the mean field of Hartree
        first = sum(E * R[0, 0] for E, R in G.poles)
        close(first, -1 + 4 * model.occupations(temperature)[(0, "up")], 6)
    G = model.green_function((1, "up"), T)
    close(matsubara_sum(lambda z: sum(w / (z - E) for E, w in G.poles), T) + Num("0.5"), model.occupations(T)[(1, "up")], 7)
    close(integral(-400, 400, lambda E: G.spectral_function(E, 1), precision=5), 1 - 2 / (400 * pi()), 2)
    # z - h - 1/G with the matrices by hand
    G = model.green_function(temperature=T)
    z = Num(1, 2)
    h = Matrix([[-1 if i == k else -1 if abs(i - k) == 2 else 0 for k in range(6)] for i in range(6)])
    close(G.self_energy(z), z * Matrix.identity(6) - h - inverse(G(z)), 6)
    close(HubbardModel(3, 1, 0, up=1, down=1).green_function().self_energy(I), Matrix.zeros(6), 7)
    raises(ValueError, model.green_function((0, "up")).self_energy, I)
    wave = sum(c((i, "up")) for i in range(4)) / 2
    ring = HubbardModel(4, 1, 4, up=2, down=2)
    close(ring.green_function(wave).weight, 1, 8)
    close(HubbardModel(4, 1, 0, up=1, down=1).green_function(wave).self_energy(I), 0, 7)
    # bosons: the weight is the commutator
    gas = BoseHubbardModel(3, 1, 2, particles=3)
    close(gas.green_function(0).weight, 1, 8)
    close(sum(w for E, w in gas.green_function(0).poles if w < 0), -1, 8)
    # lines: their weight is <A+ A>, and their middle a double commutator
    A = n((0, "up")) - n((1, "up"))
    lines = ring.excitations(A)
    close(sum(w for _, w in lines), ring.mean(A * A), 8)
    close(sum(E * w for E, w in lines), ring.mean(commutator(A, commutator(ring.hamiltonian, A))) / 2, 7)
    close(matsubara_frequency(1, 1, "bosons"), 2 * pi())
    close(matsubara_sum(lambda z: 1 / (z - 1), 2, "bosons"), -1 / (exp("0.5") - 1) - Num("0.5"))
    raises(ValueError, ManyBodyGreenFunction, [])
    raises(ValueError, ring.green_function, 7)


def test_time_and_entanglement():
    """A hop that swings back and forth, and entropies of free fermions from their density matrix."""
    hop = ManyBodySystem(-(c(0).H * c(1) + c(1).H * c(0)), particles=1)
    times_ = [0, "0.5", 3, 40, -2]
    close(hop.evolved_mean(n(0), [0], times_), [cos(Num(t)) ** 2 for t in times_], 8)
    spins = SpinModel.heisenberg(6)
    start = ["1/2", "-1/2"] * 3
    close(spins.evolved_mean(spins.terms, start, [0, 1, 7]), [Num("-1.5")] * 3, 8)
    # without forces each electron moves alone
    L, t = 6, Num("1.7")
    free = HubbardModel(L, 1, 0, up=2, down=1)
    got = free.evolved_mean(n((3, "up")), [(0, "up"), (3, "up"), (2, "down")], t)
    right = 0
    for s in (0, 3):
        right += abs(sum(exp(I * (2 * pi() * q / L * (3 - s) + 2 * cos(2 * pi() * q / L) * t)) for q in range(L)) / L) ** 2
    close(got, right, 8)
    rng = random.Random(5)
    H = random_hermitian(rng, 6, pairs=0)
    system = ManyBodySystem(H, particles=3)
    rho = system.density_matrix()
    for part in ([0], [1, 4], [0, 2, 5]):
        p = hermitian_values([[complex(rho[i, k]) for k in part] for i in part])
        right = -sum(x * ln(x) + (1 - x) * ln(1 - x) for x in map(Num, p))
        close(system.entanglement_entropy(part), right, 7)
        close(system.entanglement_entropy([k for k in range(6) if k not in part]), right, 7)
    raises(ValueError, SpinModel.heisenberg(3).entanglement_entropy, [0])
    raises(ValueError, hop.evolved_mean, n(0), [0, 1], 1)
    raises(ValueError, hop.evolved_mean, n(0), [7], 1)


def test_quadratic():
    """Bogoliubov's particles against all states."""
    rng = random.Random(6)
    H = random_hermitian(rng, 5, pairs=0) + Num("0.3")
    for i in range(5):
        for k in range(i):
            A = (Num(rng.randint(-9, 9)) + I * rng.randint(-9, 9)) / 10 * c(i) * c(k)
            H += A + A.H
    few, all_ = QuadraticSystem(H), ManyBodySystem(H)
    A = c(0).H * c(1) * (1 + I) + c(1) * c(3) + n(2) * n(4) + c(0).H * c(1).H * c(2).H * c(3)
    close(few.ground_energy, all_.ground_energy, 8)
    close(few.energies[0], all_.energy_gap(), 8)
    for T in (0, Num("0.9")):
        close(few.mean(A, T), all_.mean(A, T), 7)
        close(few.energy(T), all_.energy(T), 7)
    close(few.free_energy(2), all_.free_energy(2), 7)
    close(few.green_function()(1 + I), all_.green_function()(1 + I), 7)
    close(few.green_function(0).weight, 1, 8)
    # bosons: few are there, so cutting off at 14 changes nothing
    H = b(0).H * b(0) + 2 * b(1).H * b(1) + (b(0) * b(1) + b(0).H * b(1).H) / 5 + (I * b(0).H * b(1) - I * b(1).H * b(0)) / 4 + (b(0) ** 2 + b(0).H ** 2) / 10
    few, all_ = QuadraticSystem(H), ManyBodySystem(H, most=14 if CORE else 11)
    close(few.ground_energy, all_.ground_energy, 7)
    close(few.energies[0], all_.energy_gap(), 7)
    A = b(0).H * b(0) + b(0) * b(1) + I * b(0).H * b(1) + b(0).H * b(1).H * b(0) * b(1)
    close(few.mean(A), all_.mean(A), 6)
    close(few.green_function(0).weight, 1, 8)
    close(QuadraticSystem(b(0).H * b(0) * 2).mean(b(0).H ** 2 * b(0) ** 2, 1), 2 / (exp(2) - 1) ** 2, 8)
    # the chain in a field across, as fermions, for 60 spins
    L, J, h = 60, Num(1), Num("0.5")
    H = L * h / 2 - sum(h * n(i) for i in range(L)) - J / 4 * sum((c(i).H - c(i)) * (c(i + 1).H + c(i + 1)) for i in range(L - 1))
    open_ = QuadraticSystem(H)
    close(open_.ground_energy, (1 - 1 / sin(pi() / (2 * (2 * L + 1)))) / 4, 8)
    close(QuadraticSystem(c(0).H * c(1) + c(1).H * c(0)).energies, [1, 1], 9)
    raises(ValueError, QuadraticSystem, b(0).H * b(0) + b(0) ** 2 + b(0).H ** 2)
    raises(ValueError, QuadraticSystem, n(0) * n(1))
    raises(ValueError, QuadraticSystem, n(0) + b(0).H * b(0))


def test_mean_field():
    """Above the exact energy, with the gap equation of an antiferromagnet, and right without forces."""
    U, L = 4, 6
    ring = HubbardModel(L, 1, U, up=3, down=3)
    found = mean_field(ring.hamiltonian, L)
    energies = [-2 * cos(2 * pi() * k / L) for k in range(L)]
    low, high = Num("1e-9"), Num("0.5")
    for _ in range(60):                                       # 1 = U/(2*L)*sum(1/sqrt(e^2 + (U*m)^2))
        m = (low + high) / 2
        low, high = (m, high) if U * sum(1 / sqrt(e * e + (U * m) ** 2) for e in energies) / (2 * L) > 1 else (low, m)
    close(found.energy, -sum(sqrt(e * e + (U * m) ** 2) for e in energies) + L * U * (Num("0.25") + m * m), 7)
    assert found.energy > ring.ground_energy
    S2 = sum(ring._spin(0, a) * ring._spin(1, b_) * f for a, b_, f in (("z", "z", 1), ("+", "-", Num("0.5")), ("-", "+", Num("0.5"))))
    assert found.mean(S2) < -Num("0.1")
    rng = random.Random(7)
    for T in (0, Num("0.5")):
        H = random_hermitian(rng, 5)
        rough = mean_field(H, 2, T)
        assert rough.energy >= ManyBodySystem(H, particles=2).ground_energy - Num("1e-8")
        close(sum(rough.occupations.values()), 2, 7)
        close(rough.mean(H), rough.energy, 7)
        # its energy for one particle has the same density matrix
        if not T:
            own = ManyBodySystem(rough.hamiltonian, particles=2, modes=[c(k) for k in range(5)])
            close([own.occupations()[k] for k in range(5)], [rough.occupations[k] for k in range(5)], 6)
    H = random_hermitian(rng, 5, pairs=0)
    close(mean_field(H, 2).energy, ManyBodySystem(H, particles=2).ground_energy, 7)
    close(mean_field(H, [(range(5), 2)]).levels, hermitian_values([[complex((commutator(c(i), H) * c(k).H).vacuum_mean()) for k in range(5)] for i in range(5)]), 7)
    atom = 4 * n("up") * n("down")
    even = mean_field(atom, 1, start={"up": "0.5", "down": "0.5"}, temperature=3)
    close(even.occupations["up"], "0.5", 7)
    close(even.energy, 1, 7)
    close(even.free_energy, 1 - 6 * ln(2), 7)
    assert found.gap() > 0
    raises(ValueError, mean_field, b(0).H * b(0), 1)
    raises(ValueError, mean_field, atom, 3)
    raises(ValueError, mean_field, c(0) + c(0).H, 1)
    raises(ValueError, mean_field, atom, 1, start={"left": 1})


def test_bethe():
    """Short rings have all states, and endless chains have integrals."""
    close(bethe_spin_ring(4).energy, -2)
    close(bethe_spin_ring(6).energy, -(5 + sqrt(13)) / 2 + Num("1.5"))
    for flipped in (0, 1, 2, 3):
        close(bethe_spin_ring(7, flipped).energy, SpinModel.heisenberg(7, magnetization=Num("3.5") - flipped).ground_energy, 8)
    for k in (-2, 1):                                         # one flipped spin is a wave
        one = bethe_spin_ring(7, 1, numbers=[k + Num("0.5")])
        close(one.energy, Num(7) / 4 - 1 + cos(one.momentum), 45)
    # the energy of a long ring goes as 1/4 - ln(2) - pi^2/(12*N^2)
    N = 200
    close((bethe_spin_ring(N).energy / N - Num("0.25") + ln(2)) * N ** 2, -pi() ** 2 / 12, 1)
    # bosons: weak and strong forces, and two of them by hand
    close(bethe_bose_gas(4, 2, "1e-6").energy, 4 * 3 * Num("1e-6") / 2, 9)
    close(bethe_bose_gas(5, 1, 10 ** 7).energy, 40 * pi() ** 2 * (1 - Num("4e-7") * 5), 9)
    two = bethe_bose_gas(2, 1, 3)
    k = two.roots[1] - two.roots[0]
    close(exp(I * two.roots[1]), (k + 3 * I) / (k - 3 * I), 40)
    assert two.momentum == 0
    close(bethe_bose_gas(3, 1, 2, numbers=[0, 1, 2]).momentum, 6 * pi())
    for U in (1, 5):
        u = Num(U)
        close(hubbard_chain_gap(U), u - 4 + 8 * integral(0, inf, lambda w: besselj(1, w) / (w * (1 + exp(w * u / 2))) if w else Num("0.25")), 11)
    close(hubbard_chain_energy(5), -4 * integral(0, inf, lambda w: besselj(0, w) * besselj(1, w) / (w * (1 + exp(w * 5 / 2))) if w else Num("0.25")), 11)
    close(hubbard_chain_energy("0.00199999"), hubbard_chain_energy("0.002") - Num("2.5e-9"), 10)       # where the way changes
    close(hubbard_chain_energy(1000) * 1000, -4 * ln(2), 4)
    raises(ValueError, bethe_spin_ring, 6, 4)
    raises(ValueError, bethe_spin_ring, 6, 2, 1, [0, 1])
    raises(ValueError, bethe_bose_gas, 2, 1, 0)


def test_examples():
    method_examples(LadderOperator, ManyBodySystem, HubbardModel, BoseHubbardModel, SpinModel, QuadraticSystem, MeanFieldState, ManyBodyGreenFunction)


if __name__ == "__main__":
    run(globals())
