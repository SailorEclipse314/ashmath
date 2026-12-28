"""Checks symplectic spaces, manifolds, flows and polytopes: python tests/test_symplectic_geometry.py

Against the definitions, Hamiltonian mechanics, and known manifolds."""

import random
from fractions import Fraction
from itertools import combinations

from checks import close, method_examples, raises, run
from ashmath import *

rng = random.Random(8)


def standard(n):
    return Matrix([[int(j == i + n) - int(i == j + n) for j in range(2*n)] for i in range(2*n)])


def some_vector(n):
    return Vector([rng.randint(-4, 4) for _ in range(n)])


def some_symplectic(V, count=5):
    M = Matrix.identity(V.dimension)
    for _ in range(count):
        M = M @ V.transvection(some_vector(V.dimension), Fraction(rng.randint(1, 3), 2).numerator)
    return M


def some_space(n):
    while True:
        A = [[rng.randint(-3, 3) for _ in range(2*n)] for _ in range(2*n)]
        W = Matrix(A) - Matrix(A).T
        if det(W):
            return SymplecticSpace(W)


def test_spaces():
    for n in (1, 2, 3):
        for V in (SymplecticSpace(n), some_space(n)):
            u, v = some_vector(2*n), some_vector(2*n)
            assert V(u, v) == -V(v, u) and V(u, u) == 0
            P = Matrix.from_columns(*V.darboux_basis())
            close(P.T @ V.matrix @ P, standard(n), 40)
            assert V.in_basis(*V.darboux_basis()).kind(*V.basis[:n]) in ("isotropic", "coisotropic", "Lagrangian", "symplectic", "mixed")
            M = some_symplectic(V)
            assert V.keeps(M) and det(M) == 1 and not V.keeps(2*M)
            J = V.complex_structure()
            close(V(u, J(v)), V(v, J(u)), 40)
            assert u == 0*u or V(u, J(u)) > 0
            for k in range(1, 2*n):
                S = [some_vector(2*n) for _ in range(k)]
                C = V.complement(*S)
                close([V(a, b) for a in S for b in C.basis], [0]*(len(S)*len(C.basis)), 40)
                assert len(C.basis) + len(Subspace(S).basis) == 2*n
    for bad in ([[0, 1], [1, 0]], [[0, 0], [0, 0]], [[0, 1, 0], [-1, 0, 0], [0, 0, 0]], [[0, I], [-I, 0]]):
        raises(ValueError, SymplecticSpace, bad)


def test_kinds():
    V = SymplecticSpace(3)
    q1, q2, q3, p1, p2, p3 = V.basis
    M = some_symplectic(V)
    for vectors, kind in (((q1,), "isotropic"), ((q1, q2), "isotropic"), ((q1, p2, q3), "Lagrangian"), ((q1, p1), "symplectic"), ((q1, p1, q2), "mixed"),
                          ((q1, q2, q3, p1), "coisotropic"), ((q1, q2, p1, p2), "symplectic"), ((q1, q2, q3, p1, p2), "coisotropic")):
        assert V.kind(*vectors) == kind, (vectors, kind)
        assert V.kind(*[M @ v for v in vectors]) == kind
    new, chosen = V.reduced(q1, q2, q3, p1, p2)
    assert new.dimension == 4 and all(V(chosen[i], chosen[j]) == new.matrix[i, j] for i in range(4) for j in range(4))
    raises(ValueError, V.reduced, q1, p1)
    raises(ValueError, V.reduced, q1, q2, q3)


def test_quadratic_moment():
    V = SymplecticSpace(2)
    A = V.quadratic_moment([[0, 0, 1, 0], [0, 0, 0, 1], [-1, 0, 0, 0], [0, -1, 0, 0]])
    assert A == Matrix.identity(4)                     # two springs
    raises(ValueError, V.quadratic_moment, Matrix.identity(4))


def test_williamson():
    for n in (1, 2, 3):
        V = SymplecticSpace(n)
        B = Matrix([[rng.randint(-3, 3) for _ in range(2*n)] for _ in range(2*n)])
        A = B.T @ B + Matrix.identity(2*n)
        S, d = williamson(A)
        close(S.T @ A @ S, Matrix.diagonal(d + d), 42)
        close(S.T @ V.matrix @ S, V.matrix, 42)
        assert d == sorted(d)
        close(sorted(v.imag for v in eigenvalues(V.matrix @ A) if v.imag > 0), d, 35)
        M = some_symplectic(V)
        close(symplectic_eigenvalues(M.T @ A @ M), d, 35)
    S, d = williamson(Matrix.identity(6))              # all the same
    close(d, [1, 1, 1])
    assert SymplecticSpace(3).keeps(S)
    close(gromov_width(Matrix.diagonal([1, 4, 1, 4])), pi()/4)
    raises(ValueError, williamson, [[1, 0], [0, -1]])
    raises(ValueError, williamson, [[1, 2], [0, 1]])


def test_manifolds():
    M = SymplecticManifold.cotangent("x, y")
    f, g = (lambda x, y, p_x, p_y: x*p_y - y*p_x), (lambda x, y, p_x, p_y: p_x**2/2 + x*y)
    assert repr(M.bracket(f, g)) == repr(poisson_bracket(f, g))
    # any form: ω(X_f, X_g) is the bracket, and Jacobi's identity holds
    dx, dy, du, dv = differentials("x, y, u, v")
    N = SymplecticManifold((lambda x, y, u, v: 1 + x**2)*dx*du + dy*dv + (lambda x, y, u, v: y)*dx*dy)
    a, b, c = (lambda x, y, u, v: u*y), (lambda x, y, u, v: v**2 + x), (lambda x, y, u, v: u*v)
    point = [Num(1)/2, 2, -1, 3]
    close(N.at(*point)(N.vector_field(a)(*point), N.vector_field(b)(*point)), N.bracket(a, b)(*point), 40)
    total = [N.bracket(p, N.bracket(q, r))(*point) for p, q, r in ((a, b, c), (b, c, a), (c, a, b))]
    close(sum(total, Num(0)), 0, 40)
    assert N.is_symplectic_field(N.vector_field(c))
    for form in (dx*du, lambda x, y: [[0, 0], [0, 0]], (lambda x, y, u, v: u)*dx*dy + du*dv, dx):
        raises(ValueError, SymplecticManifold, form)


def test_known_manifolds():
    for M, area in ((SymplecticManifold.sphere(), 4*pi()), (SymplecticManifold.sphere(2), 16*pi())):
        close(M.form.integral(lambda s, t: [s, t], [0, 0], [pi(), 2*pi()]), area, 12)
    line = SymplecticManifold.projective(1)            # with x = tan(s)*cos(t), y = tan(s)*sin(t)
    close(integral(0, inf, lambda r: 2*pi()*r*line.form["x", "y"](r, 0)), pi(), 12)
    plane = SymplecticManifold.projective(2)
    assert plane.form.is_closed() and plane.dimension == 4
    turn = lambda x1, y1, x2, y2: [-y1, x1, 0, 0]      # turning z1 is a symmetry
    assert plane.is_symplectic_field(turn)
    assert not plane.is_symplectic_field(lambda x1, y1, x2, y2: [x1, y1, 0, 0])
    H = plane.hamiltonian(turn)
    close(plane.vector_field(H)(1, 2, 3, 4), Vector(-2, 1, 0, 0), 40)
    H2 = SymplecticManifold.half_plane()
    assert H2.is_symplectic_map(lambda x, y: [-x/(x**2 + y**2), y/(x**2 + y**2)]) and not H2.is_symplectic_map(lambda x, y: [x, 2*y])


def test_moments_and_flows():
    M = SymplecticManifold.cotangent("x, y")
    spin, = M.moment_map(lambda x, y, p_x, p_y: [-y, x, -p_y, p_x])
    assert repr(spin) in ("lambda x, y, p_x, p_y: x*p_y - y*p_x", "lambda x, y, p_x, p_y: -y*p_x + x*p_y"), spin
    raises(ValueError, M.hamiltonian, lambda x, y, p_x, p_y: [x, y, p_x, p_y])
    S = SymplecticManifold.sphere()
    top = S.flow(lambda theta, phi, a: a*cos(theta)**2/2 + sin(theta)*cos(phi), [1, 0], a=2)
    H = lambda theta, phi: cos(theta)**2 + sin(theta)*cos(phi)
    close(H(*top(5)), H(Num(1), Num(0)), 13)
    raises(ValueError, S.flow, lambda theta, a: a*theta, [1, 0])


def test_kinds_of_surfaces():
    M = SymplecticManifold.cotangent("x, y")
    assert M.kind(lambda x, y: [x, y, 2*x*y, x**2]) == "Lagrangian"           # the slope of x**2*y
    assert M.kind(lambda x, y: [x, y, y, 0]) == "symplectic"
    assert M.kind(lambda t: [t, t**2, 1, t]) == "isotropic"
    assert M.kind(lambda a, b, c: [a, b, c, a*b]) == "coisotropic"


def test_darboux():
    dx, dy, du, dv = differentials("x, y, u, v")
    for M in (SymplecticManifold.sphere(3), SymplecticManifold.half_plane(), SymplecticManifold.projective(1), SymplecticManifold.cotangent("x, y"),
              SymplecticManifold(dx*du + dy*dv + (lambda x, y, u, v: x*y**2)*dx*dy), SymplecticManifold(dx*dy + 2*du*dv + dx*dv + 3*dy*du),
              SymplecticManifold((lambda x, y, u, v: exp(x))*dx*du + (lambda x, y, u, v: 1 + y**2)*dy*dv)):
        pairs = M.darboux_coordinates()
        assert 2*len(pairs) == M.dimension
        for (a, b), (c, d) in combinations(pairs, 2):
            for f, g in ((a, c), (a, d), (b, c), (b, d)):
                assert repr(M.bracket(f, g)).endswith(": 0")
        for Q, P in pairs:
            assert repr(M.bracket(Q, P)).endswith(": 1"), (M, Q, P, M.bracket(Q, P))


def test_reduction():
    # a particle in a plane with the spin L: r and p_r are left
    M = SymplecticManifold.cotangent("x, y")
    spin = lambda x, y, p_x, p_y: x*p_y - y*p_x
    new = M.reduced(spin, lambda r, p: [r, 0, p, 3/r], 3)
    assert list(new.coordinates) == ["r", "p"] and repr(new.form) == "lambda r, p: dr*dp"
    raises(ValueError, M.reduced, spin, lambda r, p: [r, 0, p, 3/r], 2)
    raises(ValueError, M.reduced, spin, lambda r, p: [r, 0, p, 3], 3)
    raises(ValueError, M.reduced, [lambda x: x, lambda p_x: p_x], lambda: [0, 0, 0, 0])


def test_steps():
    spring = lambda q, p: (q**2 + p**2)/2
    errors = {}
    for order in (2, 4, 6):
        errors[order] = [abs(symplectic_flow(spring, [1, 0], 10, steps, order).end[0] - cos(10)) for steps in (50, 100)]
        assert Num("0.7")*2**order < errors[order][0]/errors[order][1] < Num("1.4")*2**order, (order, errors)
    path = symplectic_flow(lambda q, p, k: p**2/2 - k*cos(q), {"q": 1, "p": 0}, 1000, 20000, constants={"k": 2})
    first = max(abs(v - path.energies[0]) for v in path.energies[:2000])
    assert path.energy_error() < 2*first < Num("1e-4")                       # no drift
    exact = Hamiltonian(lambda q, p: (q**2 + 1)*(p**2 + 1)/2).solve(0, 2)
    path = symplectic_flow(lambda q, p: (q**2 + 1)*(p**2 + 1)/2, [0, 2], 3, 600, 6)
    close(path.end[0], exact(3), 9)
    back = symplectic_flow(lambda q, p: (q**2 + 1)*(p**2 + 1)/2, list(path.end), -3, 600, 6)
    close(back.end, Vector(0, 2), 11)
    assert path["t"][-1] == 3 and len(path["q"]) == 601
    raises(ArithmeticError, symplectic_flow, lambda q, p: p**2/2 - q**4, [1, 1], 100, 100)
    raises(ValueError, symplectic_flow, lambda q, p, t: p*t, [1, 1], 1)


def test_polytopes():
    for n in (1, 2, 3, 4):
        P = MomentPolytope.simplex(n)
        assert P.is_delzant() and P.volume() == 1/Fraction(int(factorial(n))) and P.betti_numbers() == [1, 0]*n + [1]
        B = MomentPolytope.box(*range(1, n + 1))
        assert B.volume() == int(factorial(n)) and B.euler_characteristic() == 2**n
        assert B.betti_numbers()[::2] == [int(binomial(n, k)) for k in range(n + 1)]
    for k in (0, 1, 2, 5):
        H = MomentPolytope.hirzebruch(k, 2, 3)
        assert H.is_delzant() and H.volume() == 6 + Fraction(9*k, 2) and H.betti_numbers() == [1, 0, 2, 0, 1]
    weighted = MomentPolytope([([1, 0], 0), ([0, 1], 0), ([-1, -2], 2)])
    assert not weighted.is_delzant() and weighted.is_simple() and weighted.volume() == 1
    octahedron = MomentPolytope([([a, b, c], 1) for a in (1, -1) for b in (1, -1) for c in (1, -1)])
    assert not octahedron.is_simple() and len(octahedron.corners) == 6 and "4 sides meet" in octahedron.why_not_delzant()
    raises(ValueError, octahedron.volume)
    # sides that aren't needed go away
    assert len(MomentPolytope([([1, 0], 0), ([0, 1], 0), ([-1, -1], 1), ([-1, 0], 1), ([-1, 0], 7)]).sides) == 3
    for sides in ([([1, 0], 0), ([0, 1], 0)], [([1, 0], 0), ([0, 1], 0), ([-1, 0], 1)], [([1, 0], 0), ([-1, 0], -1), ([0, 1], 0), ([0, -1], 1)], []):
        raises(ValueError, MomentPolytope, sides)
    M = SymplecticManifold.projective(1)               # the moment map of a turn of CP1 has values in an interval of length 1/2
    H = M.hamiltonian(lambda x, y: [-y, x])
    close(abs(H(Num("1e30"), 0) - H(0, 0)), Num("0.5"), 30)


def test_method_examples():
    method_examples(SymplecticSpace, SymplecticManifold, SymplecticPath, MomentPolytope)


if __name__ == "__main__":
    run(globals())
